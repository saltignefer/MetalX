//! The launcher's state outside the runtime: routing, the game library, per-game overrides,
//! custom runners and app settings, persisted as `library.json` next to `settings.json` in
//! the launcher's Application Support folder. Pure data and rules, so every piece is
//! unit-tested without a window.

use crate::jobs::{Kind, State};
use crate::profile::ProfileId;
use crate::theme::Mode;
use serde::{Deserialize, Serialize};
use std::io;
use std::path::{Path, PathBuf};

pub type GameId = String;

/// Where the window is. `Game` is the details page of one library entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Route {
    Library,
    Game(GameId),
    Saves,
    Warmup,
    Runners,
    Settings(Section),
}

/// The sidebar destination a route lights up.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Nav {
    Library,
    Saves,
    Warmup,
    Runners,
    Settings,
}

impl Route {
    pub fn nav(&self) -> Nav {
        match self {
            Self::Library | Self::Game(_) => Nav::Library,
            Self::Saves => Nav::Saves,
            Self::Warmup => Nav::Warmup,
            Self::Runners => Nav::Runners,
            Self::Settings(_) => Nav::Settings,
        }
    }
}

impl Nav {
    pub fn label(self) -> &'static str {
        match self {
            Self::Library => "Library",
            Self::Saves => "Saves",
            Self::Warmup => "Warm-up",
            Self::Runners => "Runners",
            Self::Settings => "Settings",
        }
    }

    /// The line icon, and the bold one for the selected row.
    pub fn icon(self, selected: bool) -> &'static str {
        match (self, selected) {
            (Self::Library, false) => "library.svg",
            (Self::Library, true) => "library-bold.svg",
            (Self::Saves, false) => "save.svg",
            (Self::Saves, true) => "save-bold.svg",
            (Self::Warmup, false) => "bolt.svg",
            (Self::Warmup, true) => "bolt-bold.svg",
            (Self::Runners, false) => "runner.svg",
            (Self::Runners, true) => "runner-bold.svg",
            (Self::Settings, false) => "gear.svg",
            (Self::Settings, true) => "gear-bold.svg",
        }
    }

    pub fn route(self) -> Route {
        match self {
            Self::Library => Route::Library,
            Self::Saves => Route::Saves,
            Self::Warmup => Route::Warmup,
            Self::Runners => Route::Runners,
            Self::Settings => Route::Settings(Section::Console),
        }
    }
}

/// Settings sections, in the order of their sub-navigation groups.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Section {
    Console,
    Graphics,
    Input,
    Overlay,
    Shaders,
    RunProfile,
    Paths,
    GameFolders,
    Logs,
    About,
}

impl Section {
    pub const GROUPS: [(&'static str, &'static [Section]); 3] = [
        (
            "Play",
            &[Self::Console, Self::Graphics, Self::Input, Self::Overlay],
        ),
        ("Emulation", &[Self::Shaders, Self::RunProfile, Self::Paths]),
        ("Launcher", &[Self::GameFolders, Self::Logs, Self::About]),
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Console => "Console",
            Self::Graphics => "Graphics",
            Self::Input => "Input",
            Self::Overlay => "Overlay",
            Self::Shaders => "Shaders",
            Self::RunProfile => "Run profile",
            Self::Paths => "Runtime paths",
            Self::GameFolders => "Game folders",
            Self::Logs => "Logs & crash reports",
            Self::About => "About",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            Self::Console => "gamepad.svg",
            Self::Graphics => "monitor.svg",
            Self::Input => "keyboard.svg",
            Self::Overlay => "overlay.svg",
            Self::Shaders => "bolt.svg",
            Self::RunProfile => "key.svg",
            Self::Paths => "build.svg",
            Self::GameFolders => "folder.svg",
            Self::Logs => "file.svg",
            Self::About => "info.svg",
        }
    }
}

/// The console model the title sees.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Console {
    SeriesS,
    SeriesX,
}

impl Console {
    pub fn label(self) -> &'static str {
        match self {
            Self::SeriesS => "Series S",
            Self::SeriesX => "Series X",
        }
    }

    pub fn of(profile: ProfileId) -> Self {
        match profile {
            ProfileId::SeriesXRt => Self::SeriesX,
            ProfileId::SeriesSWave7 | ProfileId::SeriesSWave6 => Self::SeriesS,
        }
    }
}

/// The profile a game runs under: the default, or the console its override asks for. A
/// Series S game keeps the default's Series S build (Wave 7 or the certified Wave 6).
pub fn effective_profile(default: ProfileId, console: Option<Console>) -> ProfileId {
    match console {
        None => default,
        Some(Console::SeriesX) => ProfileId::SeriesXRt,
        Some(Console::SeriesS) if Console::of(default) == Console::SeriesS => default,
        Some(Console::SeriesS) => ProfileId::SeriesSWave7,
    }
}

/// The game window's drawable size (`VICTORY_WINDOW_SIZE`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum WindowSize {
    #[serde(rename = "1280x720")]
    Hd,
    #[serde(rename = "1920x1080")]
    FullHd,
    #[serde(rename = "2560x1440")]
    Qhd,
}

impl WindowSize {
    pub const ALL: [Self; 3] = [Self::Hd, Self::FullHd, Self::Qhd];

    pub fn env(self) -> &'static str {
        match self {
            Self::Hd => "1280x720",
            Self::FullHd => "1920x1080",
            Self::Qhd => "2560x1440",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Hd => "720p",
            Self::FullHd => "1080p",
            Self::Qhd => "1440p",
        }
    }
}

/// MetalFX's mode (`VICTORY_METALFX`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Upscaler {
    Temporal,
    Spatial,
    Off,
}

impl Upscaler {
    pub const ALL: [Self; 3] = [Self::Temporal, Self::Spatial, Self::Off];

    pub fn env(self) -> &'static str {
        match self {
            Self::Temporal => "temporal",
            Self::Spatial => "spatial",
            Self::Off => "off",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Temporal => "Temporal",
            Self::Spatial => "Spatial",
            Self::Off => "Off",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Sort {
    #[default]
    Recent,
    Name,
    Size,
}

impl Sort {
    pub const ALL: [Self; 3] = [Self::Recent, Self::Name, Self::Size];

    pub fn label(self) -> &'static str {
        match self {
            Self::Recent => "Recently played",
            Self::Name => "Name",
            Self::Size => "Install size",
        }
    }
}

/// App-wide choices. Games inherit each one unless their overrides say otherwise.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub theme: Mode,
    /// `None`: the profile's own window size.
    pub window: Option<WindowSize>,
    /// `None`: the profile's own MetalFX mode.
    pub upscaler: Option<Upscaler>,
    /// Apple's Metal Performance HUD in the game window (`MTL_HUD_ENABLED`).
    pub hud: bool,
    /// The display the game window opens on (`VICTORY_WINDOW_MONITOR`).
    pub monitor: u8,
    pub mute: bool,
    /// Play warms the shader cache first when it is cold or stale.
    pub warm_before_play: bool,
    pub rescan_on_start: bool,
    pub sort: Sort,
    /// Extra `VICTORY_*` variables every Warm and Play gets, after the profile's switches;
    /// they name the shader cache (`runtime::extra_env_issue` says which are taken).
    pub extra_env: Vec<(String, String)>,
    /// The runner games without their own choice use; `None` is the newest build.
    pub default_runner: Option<String>,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            theme: Mode::default(),
            window: None,
            upscaler: None,
            hud: false,
            monitor: 0,
            mute: false,
            warm_before_play: true,
            rescan_on_start: true,
            sort: Sort::default(),
            extra_env: Vec::new(),
            default_runner: None,
        }
    }
}

/// One game's choices over the app's. `None` everywhere is no override.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Overrides {
    pub console: Option<Console>,
    pub window: Option<WindowSize>,
    pub upscaler: Option<Upscaler>,
    pub hud: Option<bool>,
    pub mute: Option<bool>,
}

impl Overrides {
    pub fn count(&self) -> usize {
        [
            self.console.is_some(),
            self.window.is_some(),
            self.upscaler.is_some(),
            self.hud.is_some(),
            self.mute.is_some(),
        ]
        .into_iter()
        .filter(|set| *set)
        .count()
    }
}

/// The variables a Play of a game adds over its profile: the app's choices with the game's
/// overrides on top. The app's extra variables are not among them: Warm and Play both get
/// those (`Paths::extra_env`).
pub fn play_env(app: &AppSettings, game: &Overrides) -> Vec<(String, String)> {
    let mut env = Vec::new();
    let mut push = |key: &str, value: &str| env.push((key.to_owned(), value.to_owned()));
    if let Some(size) = game.window.or(app.window) {
        push("VICTORY_WINDOW_SIZE", size.env());
    }
    if let Some(mode) = game.upscaler.or(app.upscaler) {
        push("VICTORY_METALFX", mode.env());
    }
    if game.hud.unwrap_or(app.hud) {
        push("MTL_HUD_ENABLED", "1");
    }
    if app.monitor > 0 {
        push("VICTORY_WINDOW_MONITOR", &app.monitor.to_string());
    }
    if game.mute.unwrap_or(app.mute) {
        push("VICTORY_AUDIO_MUTE", "1");
    }
    env
}

/// `NAME=value`, with a name a shell would take.
pub fn parse_env(line: &str) -> Option<(String, String)> {
    let (name, value) = line.trim().split_once('=')?;
    let name = name.trim();
    crate::runtime::valid_env_name(name).then(|| (name.to_owned(), value.trim().to_owned()))
}

/// Settings from a share code, made safe to apply here: only extra variables
/// `runtime::extra_env_issue` takes survive, so a code can never set `PATH`, `DYLD_*`,
/// `WINE*` or a cache-keying switch. How many it dropped.
pub fn sanitize_import(app: &mut AppSettings) -> usize {
    let before = app.extra_env.len();
    app.extra_env = crate::runtime::usable_extra_env(&app.extra_env);
    before - app.extra_env.len()
}

/// How a finished Play ended, for the details page's Last run card.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LastRun {
    pub result: String,
    pub started: u64,
    pub elapsed: u64,
    pub log: PathBuf,
}

pub fn run_result(state: &State) -> &str {
    match state {
        State::Starting => "Starting",
        State::Running => "Running",
        State::Stopping => "Stopping",
        State::Finished => "The game exited",
        State::Cancelled => "Stopped by you",
        State::Failed(message) => message,
    }
}

/// What the library needs of a run in the history.
#[derive(Clone, Debug)]
pub struct RunInfo {
    pub game: PathBuf,
    pub kind: Kind,
    pub started_ms: u64,
    pub elapsed: u64,
    pub state: State,
    pub log: PathBuf,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Game {
    pub id: GameId,
    pub folder: PathBuf,
    pub title: String,
    pub publisher: Option<String>,
    pub version: Option<String>,
    pub title_id: Option<String>,
    /// The title executable MicrosoftGame.config names.
    pub exe: Option<String>,
    /// MicrosoftGame.config's square logo, splash and background colour, relative to the folder.
    pub logo: Option<String>,
    pub splash: Option<String>,
    pub background: Option<String>,
    /// Cover art the player chose, copied into the launcher's folder.
    pub cover: Option<PathBuf>,
    pub added: u64,
    pub played_secs: u64,
    pub last_played: Option<u64>,
    /// The start of the newest Play already counted into `played_secs`, in ms.
    pub counted_through_ms: u64,
    pub last_run: Option<LastRun>,
    /// The runner this game runs with; `None` is the app's default.
    pub runner: Option<String>,
    pub overrides: Overrides,
    pub size: Option<u64>,
}

impl Game {
    pub fn folder_name(&self) -> String {
        self.folder
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    /// The game's files are still where the library found them.
    pub fn present(&self) -> bool {
        self.folder.is_dir()
    }

    /// MetalVI runs this title: its executable is the one the runtime plays.
    pub fn playable(&self) -> bool {
        self.exe
            .as_deref()
            .is_some_and(|exe| exe.eq_ignore_ascii_case(crate::runtime::GAME_EXE))
            && self.folder.join(crate::runtime::GAME_EXE).is_file()
    }

    pub fn splash_path(&self) -> Option<PathBuf> {
        self.splash
            .as_ref()
            .map(|name| self.folder.join(name))
            .filter(|path| path.is_file())
    }

    pub fn logo_path(&self) -> Option<PathBuf> {
        self.logo
            .as_ref()
            .map(|name| self.folder.join(name))
            .filter(|path| path.is_file())
    }

    /// Cover art: the player's choice, then a `cover.*` beside the game.
    pub fn cover_path(&self) -> Option<PathBuf> {
        self.cover
            .clone()
            .filter(|path| path.is_file())
            .or_else(|| {
                ["cover.png", "cover.jpg", "cover.jpeg", "folder.jpg"]
                    .into_iter()
                    .map(|name| self.folder.join(name))
                    .find(|path| path.is_file())
            })
    }

    /// Counts a finished Play of this game once: its time and when it was played.
    fn absorb(&mut self, run: &RunInfo) -> bool {
        if run.kind != Kind::Play || run.state.active() || run.started_ms <= self.counted_through_ms
        {
            return false;
        }
        self.counted_through_ms = run.started_ms;
        self.played_secs += run.elapsed;
        let ended = run.started_ms / 1000 + run.elapsed;
        self.last_played = Some(self.last_played.map_or(ended, |last| last.max(ended)));
        self.last_run = Some(LastRun {
            result: run_result(&run.state).to_owned(),
            started: run.started_ms / 1000,
            elapsed: run.elapsed,
            log: run.log.clone(),
        });
        true
    }
}

/// A game a folder scan found.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Scanned {
    pub folder: PathBuf,
    pub title: String,
    pub publisher: Option<String>,
    pub version: Option<String>,
    pub title_id: Option<String>,
    pub exe: Option<String>,
    pub logo: Option<String>,
    pub splash: Option<String>,
    pub background: Option<String>,
}

/// A victory.exe the player added by hand.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CustomRunner {
    pub id: String,
    pub name: String,
    pub description: String,
    pub path: PathBuf,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Store {
    pub folders: Vec<PathBuf>,
    pub games: Vec<Game>,
    pub runners: Vec<CustomRunner>,
    pub app: AppSettings,
}

/// A stable id for a game folder: FNV-1a of its path.
pub fn game_id(folder: &Path) -> GameId {
    format!(
        "{:016x}",
        crate::profile::fnv1a(folder.as_os_str().as_encoded_bytes().iter().copied())
    )
}

impl Store {
    pub fn load(path: &Path) -> io::Result<Self> {
        match crate::jobs::read_json(path) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Self::default()),
            other => other,
        }
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        crate::jobs::write_json(path, self)
    }

    pub fn game(&self, id: &str) -> Option<&Game> {
        self.games.iter().find(|game| game.id == id)
    }

    pub fn game_mut(&mut self, id: &str) -> Option<&mut Game> {
        self.games.iter_mut().find(|game| game.id == id)
    }

    pub fn add_folder(&mut self, folder: PathBuf) -> bool {
        if self.folders.contains(&folder) {
            return false;
        }
        self.folders.push(folder);
        true
    }

    pub fn remove_folder(&mut self, folder: &Path) {
        self.folders.retain(|f| f != folder);
    }

    /// Merges what a scan found: new games are added, known ones refreshed in place with
    /// their play time and overrides kept. Games the scan did not see stay (their files
    /// may be on a drive that is not mounted). The number of new games.
    pub fn merge(&mut self, found: Vec<Scanned>, now: u64) -> usize {
        let mut added = 0;
        for scanned in found {
            let id = game_id(&scanned.folder);
            let game = match self.games.iter().position(|game| game.id == id) {
                Some(index) => &mut self.games[index],
                None => {
                    added += 1;
                    self.games.push(Game {
                        id: id.clone(),
                        added: now,
                        ..Game::default()
                    });
                    self.games.last_mut().expect("just pushed")
                }
            };
            game.folder = scanned.folder;
            game.title = scanned.title;
            game.publisher = scanned.publisher;
            game.version = scanned.version;
            game.title_id = scanned.title_id;
            game.exe = scanned.exe;
            game.logo = scanned.logo;
            game.splash = scanned.splash;
            game.background = scanned.background;
        }
        added
    }

    pub fn remove_game(&mut self, id: &str) -> Option<Game> {
        let index = self.games.iter().position(|game| game.id == id)?;
        Some(self.games.remove(index))
    }

    /// Counts finished Plays into their games. Whether anything changed.
    pub fn absorb_runs(&mut self, runs: &[RunInfo]) -> bool {
        let mut changed = false;
        // oldest first, so the newest run ends up as the last run
        for run in runs.iter().rev() {
            if let Some(game) = self.games.iter_mut().find(|game| game.folder == run.game) {
                changed |= game.absorb(run);
            }
        }
        changed
    }

    /// The game played last, for "Jump back in".
    pub fn jump_back_in(&self) -> Option<&Game> {
        self.games
            .iter()
            .filter(|game| game.last_played.is_some())
            .max_by_key(|game| game.last_played)
    }

    /// The games whose title, publisher or folder name holds every word of `query`, in
    /// `sort` order.
    pub fn search(&self, query: &str, sort: Sort) -> Vec<&Game> {
        let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
        let mut games: Vec<&Game> = self
            .games
            .iter()
            .filter(|game| {
                let haystack = format!(
                    "{} {} {}",
                    game.title,
                    game.publisher.as_deref().unwrap_or(""),
                    game.folder_name()
                )
                .to_lowercase();
                words.iter().all(|word| haystack.contains(word))
            })
            .collect();
        match sort {
            Sort::Recent => games.sort_by(|a, b| {
                b.last_played
                    .cmp(&a.last_played)
                    .then_with(|| b.added.cmp(&a.added))
                    .then_with(|| a.title.cmp(&b.title))
            }),
            Sort::Name => games.sort_by_key(|game| game.title.to_lowercase()),
            Sort::Size => games.sort_by_key(|game| std::cmp::Reverse(game.size)),
        }
        games
    }
}

/// What a runner is, for its card and the Runs with list.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RunnerEntry {
    pub id: String,
    pub name: String,
    pub detail: String,
    pub path: Option<PathBuf>,
    pub installed: bool,
    pub recommended: bool,
    pub custom: bool,
}

pub const AUTO_RUNNER: &str = "auto";

/// The runners a game can pick: the newest build (the default), each VIctory build on this
/// Mac, then the player's own. `builds` are `(name, victory.exe)` newest first.
pub fn runners(builds: &[(String, PathBuf)], custom: &[CustomRunner]) -> Vec<RunnerEntry> {
    let newest = builds.iter().find(|(_, path)| path.is_file());
    let mut list = vec![RunnerEntry {
        id: AUTO_RUNNER.into(),
        name: "MetalVI".into(),
        detail: match newest {
            Some((name, _)) => format!("Newest VIctory build · {name}"),
            None => "Newest VIctory build · none found".into(),
        },
        path: None,
        installed: newest.is_some(),
        recommended: false,
        custom: false,
    }];
    list.extend(builds.iter().map(|(name, path)| RunnerEntry {
        id: format!("build:{name}"),
        name: format!("VIctory {name}"),
        detail: path.display().to_string(),
        path: Some(path.clone()),
        installed: path.is_file(),
        recommended: newest.is_some_and(|(newest, _)| newest == name),
        custom: false,
    }));
    list.extend(custom.iter().map(|runner| RunnerEntry {
        id: runner.id.clone(),
        name: runner.name.clone(),
        detail: if runner.description.is_empty() {
            runner.path.display().to_string()
        } else {
            runner.description.clone()
        },
        path: Some(runner.path.clone()),
        installed: runner.path.is_file(),
        recommended: false,
        custom: true,
    }));
    list
}

/// The runner a game runs with: its own choice, else the app's default, else the newest
/// build; a choice that is gone falls back the same way.
pub fn chosen_runner<'a>(
    list: &'a [RunnerEntry],
    game: Option<&str>,
    default: Option<&str>,
) -> &'a RunnerEntry {
    [game, default]
        .into_iter()
        .flatten()
        .find_map(|id| {
            list.iter()
                .find(|runner| runner.id == id && (runner.installed || runner.id == AUTO_RUNNER))
        })
        .unwrap_or(&list[0])
}

/// A fresh id for a custom runner.
pub fn custom_runner_id(existing: &[CustomRunner], path: &Path) -> String {
    let base = format!("custom:{}", &game_id(path)[..8]);
    let mut id = base.clone();
    let mut n = 2;
    while existing.iter().any(|runner| runner.id == id) {
        id = format!("{base}-{n}");
        n += 1;
    }
    id
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scanned(folder: &str, title: &str) -> Scanned {
        Scanned {
            folder: PathBuf::from(folder),
            title: title.into(),
            publisher: Some("Rockstar Games".into()),
            ..Scanned::default()
        }
    }

    fn play(game: &str, started_ms: u64, elapsed: u64, state: State) -> RunInfo {
        RunInfo {
            game: PathBuf::from(game),
            kind: Kind::Play,
            started_ms,
            elapsed,
            state,
            log: PathBuf::from("/runs/x/runner.log"),
        }
    }

    #[test]
    fn routes_light_their_sidebar_item_and_back() {
        assert_eq!(Route::Game("x".into()).nav(), Nav::Library);
        assert_eq!(Route::Settings(Section::Logs).nav(), Nav::Settings);
        for nav in [
            Nav::Library,
            Nav::Saves,
            Nav::Warmup,
            Nav::Runners,
            Nav::Settings,
        ] {
            assert_eq!(nav.route().nav(), nav);
            assert_ne!(nav.icon(true), nav.icon(false));
        }
        let grouped: Vec<Section> = Section::GROUPS
            .iter()
            .flat_map(|(_, sections)| sections.iter().copied())
            .collect();
        assert_eq!(grouped.len(), 10);
        assert_eq!(Nav::Settings.route(), Route::Settings(Section::Console));
    }

    #[test]
    fn merge_adds_once_and_keeps_play_time_and_overrides() {
        let mut store = Store::default();
        let found = vec![scanned("/g/a", "Alpha"), scanned("/g/b", "Beta")];
        assert_eq!(store.merge(found, 10), 2);
        let id = game_id(Path::new("/g/a"));
        store.game_mut(&id).unwrap().played_secs = 99;
        store.game_mut(&id).unwrap().overrides.console = Some(Console::SeriesX);
        assert_eq!(store.merge(vec![scanned("/g/a", "Alpha 2")], 20), 0);
        let game = store.game(&id).unwrap();
        assert_eq!(
            (game.title.as_str(), game.played_secs, game.added),
            ("Alpha 2", 99, 10)
        );
        assert_eq!(game.overrides.console, Some(Console::SeriesX));
        assert_eq!(store.games.len(), 2);
        assert!(store.remove_game(&id).is_some());
        assert!(store.game(&id).is_none());
        assert!(store.add_folder("/g".into()));
        assert!(!store.add_folder("/g".into()));
        store.remove_folder(Path::new("/g"));
        assert!(store.folders.is_empty());
    }

    #[test]
    fn search_matches_title_publisher_and_folder_words() {
        let mut store = Store::default();
        store.merge(
            vec![
                scanned("/g/GTA6.Xbox", "Grand Theft Auto VI"),
                scanned("/g/race", "RaceTrack"),
            ],
            1,
        );
        let titles = |q: &str| -> Vec<String> {
            store
                .search(q, Sort::Name)
                .iter()
                .map(|g| g.title.clone())
                .collect()
        };
        assert_eq!(titles(""), ["Grand Theft Auto VI", "RaceTrack"]);
        assert_eq!(titles("auto"), ["Grand Theft Auto VI"]);
        assert_eq!(titles("XBOX grand"), ["Grand Theft Auto VI"]);
        assert_eq!(titles("rockstar").len(), 2);
        assert!(titles("nothing").is_empty());
    }

    #[test]
    fn sorting_puts_recent_play_first() {
        let mut store = Store::default();
        let found = vec![
            scanned("/g/a", "A"),
            scanned("/g/b", "B"),
            scanned("/g/c", "C"),
        ];
        store.merge(found, 1);
        store.games[1].last_played = Some(50);
        store.games[2].last_played = Some(10);
        store.games[0].size = Some(5);
        let order = |sort| -> String {
            store
                .search("", sort)
                .iter()
                .map(|g| g.title.clone())
                .collect()
        };
        assert_eq!(order(Sort::Recent), "BCA");
        assert_eq!(order(Sort::Name), "ABC");
        assert_eq!(order(Sort::Size).chars().next(), Some('A'));
        assert_eq!(store.jump_back_in().unwrap().title, "B");
    }

    #[test]
    fn finished_plays_count_once_into_their_game() {
        let mut store = Store::default();
        store.merge(vec![scanned("/g/a", "A")], 1);
        let runs = vec![
            play("/g/a", 9_000_000, 600, State::Running),
            play("/g/a", 5_000_000, 120, State::Cancelled),
            play("/g/a", 1_000_000, 60, State::Finished),
            play("/g/other", 2_000_000, 1, State::Finished),
        ];
        assert!(store.absorb_runs(&runs));
        let game = &store.games[0];
        assert_eq!(game.played_secs, 180);
        assert_eq!(game.last_played, Some(5_000 + 120));
        assert_eq!(game.last_run.as_ref().unwrap().result, "Stopped by you");
        assert!(!store.absorb_runs(&runs), "already counted");
        let mut later = runs.clone();
        later[0].state = State::Failed("Runner interrupted".into());
        assert!(store.absorb_runs(&later));
        assert_eq!(store.games[0].played_secs, 780);
        assert_eq!(
            store.games[0].last_run.as_ref().unwrap().result,
            "Runner interrupted"
        );
    }

    #[test]
    fn console_overrides_pick_profiles() {
        use ProfileId::*;
        assert_eq!(effective_profile(SeriesSWave6, None), SeriesSWave6);
        assert_eq!(
            effective_profile(SeriesSWave6, Some(Console::SeriesS)),
            SeriesSWave6
        );
        assert_eq!(
            effective_profile(SeriesSWave7, Some(Console::SeriesX)),
            SeriesXRt
        );
        assert_eq!(
            effective_profile(SeriesXRt, Some(Console::SeriesS)),
            SeriesSWave7
        );
        assert_eq!(Console::of(SeriesXRt), Console::SeriesX);
    }

    #[test]
    fn play_env_layers_app_and_game_choices_without_extra_variables() {
        let mut app = AppSettings::default();
        assert!(play_env(&app, &Overrides::default()).is_empty());
        app.window = Some(WindowSize::FullHd);
        app.hud = true;
        app.monitor = 1;
        app.extra_env = vec![("VICTORY_X".into(), "1".into())];
        let game = Overrides {
            window: Some(WindowSize::Qhd),
            upscaler: Some(Upscaler::Off),
            hud: Some(false),
            mute: Some(true),
            ..Overrides::default()
        };
        assert_eq!(game.count(), 4);
        let env = play_env(&app, &game);
        let get = |k: &str| {
            env.iter()
                .find(|(key, _)| key == k)
                .map(|(_, v)| v.as_str())
        };
        assert_eq!(get("VICTORY_WINDOW_SIZE"), Some("2560x1440"));
        assert_eq!(get("MTL_HUD_ENABLED"), None);
        assert_eq!(get("VICTORY_WINDOW_MONITOR"), Some("1"));
        assert_eq!(get("VICTORY_AUDIO_MUTE"), Some("1"));
        assert_eq!(get("VICTORY_METALFX"), Some("off"));
        // extra variables go to Warm and Play through `Paths::extra_env`, not here
        assert_eq!(get("VICTORY_X"), None);
    }

    #[test]
    fn imported_settings_keep_only_safe_extra_variables() {
        let code = r#"{"extra_env":[
            ["VICTORY_FOO=$(id)","1"],["DYLD_INSERT_LIBRARIES","/tmp/x.dylib"],
            ["PATH","/tmp"],["WINEPREFIX","/tmp/p"],["CX_ROOT","/x"],["HOME","/"],
            ["VICTORY_FLOAT_LEAN","0"],["VICTORY_METAL_STAMP_CARRY","1"],
            ["VICTORY_CACHE_DIR","C:\\x"],["VICTORY_A;rm","1"],["victory_lower","1"],
            ["VICTORY_NL","a\nb"],["VICTORY_OK","$(id) 'quoted'"],["VICTORY_OK","2"]
        ]}"#;
        let mut app: AppSettings = serde_json::from_str(code).unwrap();
        assert_eq!(sanitize_import(&mut app), 13);
        assert_eq!(app.extra_env, [("VICTORY_OK".to_owned(), "2".to_owned())]);
    }

    #[test]
    fn env_lines_parse_only_shell_names() {
        assert_eq!(parse_env(" A_1 = x y "), Some(("A_1".into(), "x y".into())));
        assert_eq!(parse_env("_X="), Some(("_X".into(), "".into())));
        for bad in [
            "", "=1", "1A=2", "A-B=1", "NOEQUALS", "A B=1", "A$=1", "A;B=1", "`A`=1", "A\"=1",
        ] {
            assert_eq!(parse_env(bad), None, "{bad}");
        }
    }

    #[test]
    fn overrides_and_settings_round_trip_json() {
        let mut store = Store::default();
        store.merge(vec![scanned("/g/a", "A")], 1);
        store.games[0].overrides = Overrides {
            console: Some(Console::SeriesX),
            window: Some(WindowSize::Hd),
            upscaler: Some(Upscaler::Spatial),
            hud: Some(true),
            mute: None,
        };
        store.games[0].runner = Some("build:veha9-wave9-1".into());
        store.app.theme = Mode::Dark;
        store.runners.push(CustomRunner {
            id: "custom:1".into(),
            name: "Mine".into(),
            description: String::new(),
            path: "/x/victory.exe".into(),
        });
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("library.json");
        store.save(&path).unwrap();
        assert_eq!(Store::load(&path).unwrap(), store);
        let json = std::fs::read_to_string(&path).unwrap();
        assert!(json.contains("\"series-x\""));
        assert!(json.contains("\"1280x720\"") && json.contains("\"spatial\""));
        // a missing file is an empty library; older files without the newer fields still read
        let none = dir.path().join("none.json");
        assert_eq!(Store::load(&none).unwrap(), Store::default());
        std::fs::write(&path, r#"{"folders":["/g"]}"#).unwrap();
        let old = Store::load(&path).unwrap();
        assert_eq!(old.folders, [PathBuf::from("/g")]);
        assert!(old.app.warm_before_play);
    }

    #[test]
    fn runner_selection_falls_back_to_the_newest_build() {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("victory.exe");
        std::fs::write(&exe, b"").unwrap();
        let builds = vec![
            ("veha9-wave9-1".to_owned(), exe.clone()),
            ("veha6-wave6-1".to_owned(), dir.path().join("gone.exe")),
        ];
        let custom = vec![CustomRunner {
            id: "custom:aa".into(),
            name: "Mine".into(),
            description: "Local fork".into(),
            path: exe.clone(),
        }];
        let list = runners(&builds, &custom);
        assert_eq!(list.len(), 4);
        assert_eq!(list[0].id, AUTO_RUNNER);
        assert!(list[0].installed && list[1].recommended && !list[2].installed);
        assert_eq!(list[3].detail, "Local fork");
        assert_eq!(chosen_runner(&list, Some("custom:aa"), None).name, "Mine");
        // a build that is gone falls back to the app default, then to auto
        let picked = chosen_runner(
            &list,
            Some("build:veha6-wave6-1"),
            Some("build:veha9-wave9-1"),
        );
        assert_eq!(picked.id, "build:veha9-wave9-1");
        assert_eq!(chosen_runner(&list, Some("missing"), None).id, AUTO_RUNNER);
        let id = custom_runner_id(&custom, &exe);
        assert!(id.starts_with("custom:"));
        let taken = vec![CustomRunner {
            id: id.clone(),
            ..CustomRunner::default()
        }];
        assert_eq!(custom_runner_id(&taken, &exe), format!("{id}-2"));
        assert!(!runners(&[], &[])[0].installed);
    }
}
