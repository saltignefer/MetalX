//! The launcher window: its state, the refresh that follows runs and the disk, and every
//! action a page can take. Pages and the shell only read this state and call these actions.

use crate::cache::{self, Begin, Next, Readiness};
use crate::jobs::{Kind, Run, WarmMeter, read_json, write_json};
use crate::library::{self, Host, SaveSet};
use crate::model::{
    self, AppSettings, CustomRunner, GameId, Overrides, Route, RunInfo, RunnerEntry, Store,
};
use crate::profile::ProfileId;
use crate::runtime::{Field, Paths, Settings};
use crate::theme::Tone;
use crate::widgets::{FieldEvent, TextField};
use gpui::{
    ClipboardItem, Context, ExternalPaths, FocusHandle, KeyDownEvent, PathPromptOptions, Window,
};
use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

/// A Play waiting on the Warm in `run`: it starts into `paths` once the Warm is ready.
pub struct PendingPlay {
    pub run: PathBuf,
    pub paths: Paths,
    pub game: GameId,
}

/// Drops the pending Play waiting on the Warm in `run`; whether there was one.
fn disarm(pending: &mut Option<PendingPlay>, run: &Path) -> bool {
    if pending.as_ref().is_some_and(|p| p.run.as_path() == run) {
        *pending = None;
        return true;
    }
    false
}

/// Whether a run, a pending Play or a save backup or restore holds the launcher: any one of
/// them keeps the others from starting.
fn occupied(run_active: bool, play_pending: bool, saves_busy: bool) -> bool {
    run_active || play_pending || saves_busy
}

/// What a game can do right now, under its own profile, runner and choices.
#[derive(Clone)]
pub struct GameStatus {
    pub paths: Paths,
    pub readiness: Readiness,
    pub play_issue: Option<String>,
    pub warm_issue: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Popover {
    RunsWith(GameId),
    More(GameId),
    Sort,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Dialog {
    ClearCache {
        path: PathBuf,
        what: String,
    },
    RemoveGame(GameId),
    CustomRunner {
        path: Option<PathBuf>,
    },
    Share(String),
    Import,
    /// `title_id` names the folders; `title` is only shown.
    Restore {
        backup: PathBuf,
        title_id: String,
        title: String,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FieldId {
    Search,
    Env,
    RunnerName,
    RunnerDesc,
    Paste,
}

pub struct Launcher {
    pub focus: FocusHandle,
    pub route: Route,
    pub home: PathBuf,
    pub support: PathBuf,
    pub settings: Settings,
    pub base: Paths,
    pub store: Store,
    pub runs: Vec<Run>,
    /// Which game folder each run played or warmed, read once from its `paths.json`.
    run_games: HashMap<PathBuf, Option<PathBuf>>,
    pub meter: WarmMeter,
    pub pending: Option<PendingPlay>,
    pub status: HashMap<GameId, GameStatus>,
    pub builds: Vec<(String, PathBuf)>,
    pub host: Option<Host>,
    /// Measured sizes by path: caches, game folders, saves.
    pub sizes: HashMap<PathBuf, u64>,
    measuring: HashSet<PathBuf>,
    pub saves: Vec<SaveSet>,
    pub saves_busy: bool,
    pub caches: Vec<PathBuf>,
    pub log_tail: Vec<String>,
    pub search: TextField,
    pub env_field: TextField,
    pub runner_name: TextField,
    pub runner_desc: TextField,
    pub paste_field: TextField,
    pub popover: Option<Popover>,
    pub dialog: Option<Dialog>,
    pub toast: Option<(String, Tone)>,
    pub gpu_locked: bool,
    pub scanning: bool,
}

impl Launcher {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let home = std::env::home_dir().expect("determine local home directory");
        let support = home.join("Library/Application Support/MetalVI Launcher");
        let mut toast = None;
        let settings = match read_json::<Settings>(&support.join("settings.json")) {
            Ok(settings) => settings,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Settings::default(),
            Err(error) => {
                toast = Some((
                    format!("Couldn't read saved paths. Using detected paths. {error}"),
                    Tone::Warning,
                ));
                Settings::default()
            }
        };
        let store = match Store::load(&support.join("library.json")) {
            Ok(store) => store,
            Err(error) => {
                toast = Some((
                    format!("Couldn't read the library. Starting empty. {error}"),
                    Tone::Warning,
                ));
                Store::default()
            }
        };
        let focus = cx.focus_handle();
        focus.focus(window);
        cx.observe_window_appearance(window, |_, _, cx| cx.notify())
            .detach();
        let base = settings.resolve(&home);
        let mut launcher = Self {
            focus,
            route: Route::Library,
            search: TextField::new(cx),
            env_field: TextField::new(cx),
            runner_name: TextField::new(cx),
            runner_desc: TextField::new(cx),
            paste_field: TextField::new(cx),
            home,
            support,
            settings,
            base,
            store,
            runs: Vec::new(),
            run_games: HashMap::new(),
            meter: WarmMeter::default(),
            pending: None,
            status: HashMap::new(),
            builds: Vec::new(),
            host: None,
            sizes: HashMap::new(),
            measuring: HashSet::new(),
            saves: Vec::new(),
            saves_busy: false,
            caches: Vec::new(),
            log_tail: Vec::new(),
            popover: None,
            dialog: None,
            toast,
            gpu_locked: false,
            scanning: false,
        };
        // the detected install is the first library folder
        if launcher.store.folders.is_empty() && launcher.base.has_game() {
            launcher.store.add_folder(launcher.base.game.clone());
            launcher.save_store();
        }
        launcher.refresh(cx);
        if launcher.store.app.rescan_on_start || launcher.store.games.is_empty() {
            launcher.rescan(cx);
        }
        launcher.measure(launcher.base.cache(), cx);
        for game in launcher.store.games.clone() {
            if game.size.is_none() && game.present() {
                launcher.measure(game.folder.clone(), cx);
            }
        }
        let detect = cx.background_executor().spawn(async { Host::detect() });
        cx.spawn(async move |this, cx| {
            let host = detect.await;
            let _ = this.update(cx, |this, cx| {
                this.host = Some(host);
                cx.notify();
            });
        })
        .detach();
        cx.spawn(async |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(650))
                    .await;
                if this.update(cx, Self::refresh).is_err() {
                    break;
                }
            }
        })
        .detach();
        launcher
    }

    // ---- reading state -------------------------------------------------------------

    pub fn active(&self) -> Option<&Run> {
        self.runs.iter().find(|run| run.state().active())
    }

    /// A run, a Warm waiting to start its Play, or a save backup or restore is under way;
    /// each of them excludes the others.
    pub fn busy(&self) -> bool {
        occupied(
            self.active().is_some(),
            self.pending.is_some(),
            self.saves_busy,
        )
    }

    /// The game folder a run belongs to.
    pub fn run_game(&self, run: &Run) -> Option<&Path> {
        self.run_games
            .get(run.dir())
            .and_then(|game| game.as_deref())
    }

    /// The library entry a run belongs to.
    pub fn run_game_id(&self, run: &Run) -> Option<GameId> {
        let folder = self.run_game(run)?;
        self.store
            .games
            .iter()
            .find(|game| game.folder == folder)
            .map(|game| game.id.clone())
    }

    /// The active run of `game`, if it is the one running.
    pub fn active_for(&self, game: &str) -> Option<&Run> {
        self.active()
            .filter(|run| self.run_game_id(run).as_deref() == Some(game))
    }

    pub fn runner_list(&self) -> Vec<RunnerEntry> {
        model::runners(&self.builds, &self.store.runners)
    }

    pub fn runner_for(&self, game: &model::Game) -> RunnerEntry {
        let list = self.runner_list();
        model::chosen_runner(
            &list,
            game.runner.as_deref(),
            self.store.app.default_runner.as_deref(),
        )
        .clone()
    }

    /// `game`'s paths: the saved ones with its folder, profile, runner and choices.
    pub fn game_paths(&self, game: &model::Game) -> Paths {
        let mut paths = self.base.clone();
        paths.game = game.folder.clone();
        paths.set_profile(model::effective_profile(
            self.settings.profile,
            game.overrides.console,
        ));
        if let Some(victory) = self.runner_for(game).path {
            paths.victory = victory;
        }
        paths.play_env = model::play_env(&self.store.app, &game.overrides);
        paths.extra_env = crate::runtime::usable_extra_env(&self.store.app.extra_env);
        paths
    }

    pub fn size_of(&self, path: &Path) -> Option<u64> {
        self.sizes.get(path).copied()
    }

    pub fn is_measuring(&self, path: &Path) -> bool {
        self.measuring.contains(path)
    }

    // ---- the refresh ---------------------------------------------------------------

    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        let mut changed = false;
        if let Ok(runs) = Run::history(&self.support.join("runs"))
            && self.runs != runs
        {
            let warm_finished = self.active().is_some_and(|run| run.kind() == Kind::Warm)
                && !runs
                    .iter()
                    .any(|run| run.kind() == Kind::Warm && run.state().active());
            for run in &runs {
                if !self.run_games.contains_key(run.dir()) {
                    let game = run.paths().map(|paths| paths.game);
                    self.run_games.insert(run.dir().to_path_buf(), game);
                }
            }
            let infos: Vec<RunInfo> = runs
                .iter()
                .filter_map(|run| {
                    Some(RunInfo {
                        game: self.run_games.get(run.dir())?.clone()?,
                        kind: run.kind(),
                        started_ms: run.started_ms(),
                        elapsed: run.elapsed(),
                        state: run.state().clone(),
                        log: run.log(),
                    })
                })
                .collect();
            if self.store.absorb_runs(&infos) {
                self.save_store();
            }
            self.meter.observe(&runs);
            // the history keeps the newest runs only; forget the folders it dropped
            self.run_games
                .retain(|dir, _| runs.iter().any(|run| run.dir() == dir.as_path()));
            self.runs = runs;
            if warm_finished {
                self.measure(self.base.cache(), cx);
                for status in self.status.values().cloned().collect::<Vec<_>>() {
                    self.measure(status.paths.cache(), cx);
                }
            }
            changed = true;
        }
        let builds = self.base.victory_builds();
        if builds != self.builds {
            self.builds = builds;
            changed = true;
        }
        let gpu_locked = self.base.lock().exists();
        changed |= gpu_locked != self.gpu_locked;
        self.gpu_locked = gpu_locked;
        let mut status = HashMap::new();
        for game in &self.store.games {
            let paths = self.game_paths(game);
            let readiness = Readiness::inspect(&paths);
            let play_issue = paths.check(Kind::Play).err();
            let warm_issue = paths.check(Kind::Warm).err();
            let unchanged = self.status.get(&game.id).is_some_and(|old| {
                old.readiness == readiness
                    && old.play_issue == play_issue
                    && old.warm_issue == warm_issue
            });
            changed |= !unchanged;
            status.insert(
                game.id.clone(),
                GameStatus {
                    paths,
                    readiness,
                    play_issue,
                    warm_issue,
                },
            );
        }
        changed |= status.len() != self.status.len();
        self.status = status;
        let tail = self
            .active()
            .map(|run| library::tail(&run.log(), 6))
            .unwrap_or_default();
        if tail != self.log_tail {
            self.log_tail = tail;
            changed = true;
        }
        if self.route == Route::Warmup {
            let caches = cache_dirs(&self.base.runtime.join("launcher/caches"));
            if caches != self.caches {
                for dir in &caches {
                    if !self.sizes.contains_key(dir) {
                        self.measure(dir.clone(), cx);
                    }
                }
                self.caches = caches;
                changed = true;
            }
        }
        self.advance_pending(cx);
        if changed {
            cx.notify();
        }
    }

    /// Plays once the pending Warm is ready; drops the plan if the Warm failed or stopped.
    fn advance_pending(&mut self, cx: &mut Context<Self>) {
        let Some(pending) = &self.pending else {
            return;
        };
        let run = self
            .runs
            .iter()
            .find(|run| run.dir() == pending.run.as_path());
        // read again here: Cancel may have come from another launcher window
        let cancelled = run.is_some_and(Run::cancel_requested);
        match cache::after_warm(
            run.map(Run::state),
            cancelled,
            &Readiness::inspect(&pending.paths),
        ) {
            Next::Wait => {}
            Next::Play => {
                if let Some(pending) = self.pending.take() {
                    self.launch(Kind::Play, &pending.paths, cx);
                }
            }
            Next::Stop(message) => {
                self.pending = None;
                self.toast(message, Tone::Warning, cx);
            }
        }
    }

    pub fn measure(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if !self.measuring.insert(path.clone()) {
            return;
        }
        let target = path.clone();
        let task = cx
            .background_executor()
            .spawn(async move { library::disk_usage(&target) });
        cx.spawn(async move |this, cx| {
            let size = task.await;
            let _ = this.update(cx, |this, cx| {
                this.measuring.remove(&path);
                match size {
                    Some(size) => {
                        this.sizes.insert(path.clone(), size);
                    }
                    None => {
                        this.sizes.remove(&path);
                    }
                }
                let mut touched = false;
                for game in &mut this.store.games {
                    if game.folder == path && game.size != size {
                        game.size = size;
                        touched = true;
                    }
                }
                if touched {
                    this.save_store();
                }
                cx.notify();
            });
        })
        .detach();
        cx.notify();
    }

    // ---- navigation and chrome -------------------------------------------------------

    pub fn navigate(&mut self, route: Route, cx: &mut Context<Self>) {
        self.popover = None;
        if route == Route::Saves {
            self.load_saves(cx);
        }
        if let Route::Game(id) = &route
            && let Some(game) = self.store.game(id)
            && game.size.is_none()
            && game.present()
        {
            let folder = game.folder.clone();
            self.measure(folder, cx);
        }
        self.route = route;
        self.refresh(cx);
        cx.notify();
    }

    pub fn toggle_popover(&mut self, popover: Popover, cx: &mut Context<Self>) {
        self.popover = if self.popover.as_ref() == Some(&popover) {
            None
        } else {
            Some(popover)
        };
        cx.notify();
    }

    pub fn close_overlays(&mut self, cx: &mut Context<Self>) {
        self.popover = None;
        self.dialog = None;
        cx.notify();
    }

    pub fn open_dialog(&mut self, dialog: Dialog, window: &mut Window, cx: &mut Context<Self>) {
        self.popover = None;
        match &dialog {
            Dialog::CustomRunner { .. } => {
                self.runner_name.text.clear();
                self.runner_desc.text.clear();
                self.runner_name.focus.focus(window);
            }
            Dialog::Import => {
                self.paste_field.text.clear();
                self.paste_field.focus.focus(window);
            }
            _ => {}
        }
        self.dialog = Some(dialog);
        cx.notify();
    }

    pub fn toast(&mut self, message: impl Into<String>, tone: Tone, cx: &mut Context<Self>) {
        let message = message.into();
        self.toast = Some((message.clone(), tone));
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(Duration::from_secs(6)).await;
            let _ = this.update(cx, |this, cx| {
                if this.toast.as_ref().is_some_and(|(m, _)| *m == message) {
                    this.toast = None;
                    cx.notify();
                }
            });
        })
        .detach();
    }

    pub fn focus_search(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !matches!(self.route, Route::Library) {
            self.navigate(Route::Library, cx);
        }
        self.search.focus.focus(window);
        cx.notify();
    }

    pub fn field_key(
        &mut self,
        id: FieldId,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let outcome = {
            let field = match id {
                FieldId::Search => &mut self.search,
                FieldId::Env => &mut self.env_field,
                FieldId::RunnerName => &mut self.runner_name,
                FieldId::RunnerDesc => &mut self.runner_desc,
                FieldId::Paste => &mut self.paste_field,
            };
            field.key(event, cx)
        };
        match outcome {
            FieldEvent::Ignored => return,
            FieldEvent::Changed => {}
            FieldEvent::Submit => match id {
                FieldId::Env => self.add_env(cx),
                FieldId::RunnerName | FieldId::RunnerDesc => {
                    if let Some(Dialog::CustomRunner { path }) = self.dialog.clone() {
                        self.add_custom_runner(path, cx);
                    }
                }
                FieldId::Paste => {
                    let code = self.paste_field.text.clone();
                    self.import_settings(&code, cx);
                }
                FieldId::Search => {
                    let first = self
                        .store
                        .search(&self.search.text, self.store.app.sort)
                        .first()
                        .map(|game| game.id.clone());
                    if let Some(id) = first {
                        self.navigate(Route::Game(id), cx);
                    }
                }
            },
            FieldEvent::Escape => {
                if id == FieldId::Search && !self.search.text.is_empty() {
                    self.search.text.clear();
                } else if self.dialog.is_some() {
                    self.dialog = None;
                } else {
                    self.focus.focus(window);
                }
            }
        }
        cx.stop_propagation();
        cx.notify();
    }

    // ---- runs ----------------------------------------------------------------------

    /// Starts `kind` into `paths`; the new run's directory, if it started.
    fn launch(&mut self, kind: Kind, paths: &Paths, cx: &mut Context<Self>) -> Option<PathBuf> {
        if self.active().is_some() {
            return None;
        }
        if let Err(issue) = paths.check(kind) {
            self.toast(issue, Tone::Warning, cx);
            return None;
        }
        match Run::start(&self.support.join("runs"), kind, paths) {
            Ok(run) => {
                let dir = run.dir().to_path_buf();
                self.run_games.insert(dir.clone(), Some(paths.game.clone()));
                self.runs.insert(0, run);
                cx.notify();
                Some(dir)
            }
            Err(error) => {
                self.toast(format!("Couldn't create a run. {error}"), Tone::Danger, cx);
                None
            }
        }
    }

    /// Plays at once into a ready cache; otherwise, with "Warm up before playing" on,
    /// warms the game's profile first and plays after.
    pub fn play(&mut self, id: &str, cx: &mut Context<Self>) {
        if self.busy() {
            return;
        }
        let Some(game) = self.store.game(id).cloned() else {
            return;
        };
        let paths = self.game_paths(&game);
        if let Err(issue) = paths.check(Kind::Play) {
            self.toast(issue, Tone::Warning, cx);
            return;
        }
        let begin = if self.store.app.warm_before_play {
            cache::begin(&Readiness::inspect(&paths))
        } else {
            Begin::Play
        };
        match begin {
            Begin::Play => {
                self.launch(Kind::Play, &paths, cx);
            }
            Begin::WarmThenPlay => {
                if let Some(run) = self.launch(Kind::Warm, &paths, cx) {
                    self.pending = Some(PendingPlay {
                        run,
                        paths,
                        game: game.id,
                    });
                }
            }
        }
    }

    pub fn warm(&mut self, id: &str, cx: &mut Context<Self>) {
        if self.busy() {
            return;
        }
        if let Some(game) = self.store.game(id).cloned() {
            let paths = self.game_paths(&game);
            self.launch(Kind::Warm, &paths, cx);
        }
    }

    pub fn stop(&mut self, cx: &mut Context<Self>) {
        let Some(run) = self.active().cloned() else {
            if self.pending.take().is_some() {
                cx.notify();
            }
            return;
        };
        // before the marker, so no refresh in between can start the game
        if disarm(&mut self.pending, run.dir()) {
            self.toast(
                "Warm-up cancelled. The game will not start.",
                Tone::Neutral,
                cx,
            );
        }
        if let Err(error) = run.cancel() {
            self.toast(
                format!("Couldn't request cancellation. {error}"),
                Tone::Danger,
                cx,
            );
        }
        cx.notify();
    }

    // ---- macOS ---------------------------------------------------------------------

    /// `open <path>`, or `open -R` to reveal it in Finder, or `open -t` for a log.
    pub fn open(&mut self, option: Option<&'static str>, path: &Path, cx: &mut Context<Self>) {
        let target = path.to_path_buf();
        let task = cx.background_executor().spawn(async move {
            let mut cmd = Command::new("/usr/bin/open");
            if let Some(option) = option {
                cmd.arg(option);
            }
            cmd.arg(&target).status()
        });
        let shown = path.display().to_string();
        cx.spawn(async move |this, cx| {
            let error = match task.await {
                Ok(status) if status.success() => return,
                Ok(status) => status.to_string(),
                Err(error) => error.to_string(),
            };
            let _ = this.update(cx, |this, cx| {
                this.toast(format!("Couldn't open {shown}. {error}"), Tone::Danger, cx);
            });
        })
        .detach();
    }

    pub fn copy(&mut self, text: String, what: &str, cx: &mut Context<Self>) {
        cx.write_to_clipboard(ClipboardItem::new_string(text));
        self.popover = None;
        self.toast(format!("{what} copied."), Tone::Success, cx);
    }

    /// A shell line that plays `game` the way the Play button does: it saves the game's
    /// paths to `launch/<game>.json` and hands them to `metalvi-launcher --play`, which
    /// takes the Play lock, links the cache and bridge and starts the runner as a run.
    pub fn launch_command(&self, id: &str) -> Result<String, String> {
        let game = self
            .store
            .game(id)
            .ok_or("That game is no longer in the library.")?;
        let paths = self.game_paths(game);
        paths.check(Kind::Play)?;
        let file = self.support.join("launch").join(launch_file_name(id));
        write_json(&file, &paths).map_err(|error| format!("Couldn't save its paths. {error}"))?;
        let exe = std::env::current_exe()
            .map_err(|error| format!("Couldn't find the launcher. {error}"))?;
        let mut cmd = Command::new(exe);
        cmd.arg("--play").arg(file);
        Ok(shell_line(&cmd))
    }

    pub fn diagnostics(&self) -> String {
        let mut out = String::new();
        let host = self.host.clone().unwrap_or_default();
        out.push_str(&format!(
            "MetalVI Launcher {}\nMac: {} · {} · macOS {} · {} · Apple9 {}\n",
            env!("CARGO_PKG_VERSION"),
            host.chip,
            crate::format::bytes(host.memory),
            host.macos,
            host.cores,
            if host.apple9 { "yes" } else { "no" }
        ));
        out.push_str(&format!("Default profile: {}\n", self.base.profile().name));
        for field in Field::ALL {
            out.push_str(&format!(
                "{}: {}\n",
                field.label(),
                self.base.field(field).display()
            ));
        }
        out.push_str(&format!("Runtime: {}\n", self.base.runtime.display()));
        for game in &self.store.games {
            let status = self.status.get(&game.id);
            out.push_str(&format!(
                "Game: {} · {} · runner {} · {}\n",
                game.title,
                game.folder.display(),
                self.runner_for(game).name,
                match status.map(|s| &s.readiness) {
                    Some(Readiness::WarmReady { .. }) => "shaders ready".into(),
                    Some(Readiness::Stale { reason }) => format!("stale: {reason}"),
                    _ => "cold".into(),
                }
            ));
        }
        for run in self.runs.iter().take(5) {
            out.push_str(&format!(
                "Run: {:?} · {} · {} s · {}\n",
                run.kind(),
                model::run_result(run.state()),
                run.elapsed(),
                run.log().display()
            ));
        }
        out
    }

    // ---- the library ---------------------------------------------------------------

    pub fn save_store(&mut self) {
        if let Err(error) = self.store.save(&self.support.join("library.json")) {
            self.toast = Some((format!("Couldn't save the library. {error}"), Tone::Danger));
        }
    }

    pub fn update_app(&mut self, cx: &mut Context<Self>, change: impl FnOnce(&mut AppSettings)) {
        change(&mut self.store.app);
        self.save_store();
        self.refresh(cx);
        cx.notify();
    }

    pub fn update_overrides(
        &mut self,
        id: &str,
        cx: &mut Context<Self>,
        change: impl FnOnce(&mut Overrides),
    ) {
        if let Some(game) = self.store.game_mut(id) {
            change(&mut game.overrides);
            self.save_store();
            self.refresh(cx);
        }
        cx.notify();
    }

    pub fn set_runner(&mut self, id: &str, runner: Option<String>, cx: &mut Context<Self>) {
        if let Some(game) = self.store.game_mut(id) {
            game.runner = runner.filter(|r| r != model::AUTO_RUNNER);
            self.save_store();
            self.refresh(cx);
        }
        self.popover = None;
        cx.notify();
    }

    pub fn rescan(&mut self, cx: &mut Context<Self>) {
        if self.scanning {
            return;
        }
        self.scanning = true;
        let folders = self.store.folders.clone();
        let task = cx
            .background_executor()
            .spawn(async move { library::scan(&folders) });
        cx.spawn(async move |this, cx| {
            let found = task.await;
            let _ = this.update(cx, |this, cx| {
                this.scanning = false;
                let added = this.store.merge(found, library::unix_now());
                this.save_store();
                for game in this.store.games.clone() {
                    if game.size.is_none() && game.present() {
                        this.measure(game.folder.clone(), cx);
                    }
                }
                if added > 0 {
                    let message = crate::format::count(added, "game", "games");
                    this.toast(
                        format!("Added {message} to the library."),
                        Tone::Success,
                        cx,
                    );
                }
                this.refresh(cx);
                cx.notify();
            });
        })
        .detach();
        cx.notify();
    }

    pub fn add_folders(&mut self, folders: Vec<PathBuf>, cx: &mut Context<Self>) {
        let mut added = false;
        for folder in folders.into_iter().filter(|f| f.is_dir()) {
            added |= self.store.add_folder(folder);
        }
        if added {
            self.save_store();
            self.rescan(cx);
        } else {
            self.toast("That folder is already in the library.", Tone::Neutral, cx);
        }
    }

    pub fn prompt_add_games(&mut self, cx: &mut Context<Self>) {
        let answer = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: true,
            prompt: Some("Add games folder".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = answer.await {
                let _ = this.update(cx, |this, cx| this.add_folders(paths, cx));
            }
        })
        .detach();
    }

    pub fn on_drop(&mut self, paths: &ExternalPaths, cx: &mut Context<Self>) {
        let folders: Vec<PathBuf> = paths
            .paths()
            .iter()
            .map(|path| {
                if path.is_dir() {
                    path.clone()
                } else {
                    path.parent().map(Path::to_path_buf).unwrap_or_default()
                }
            })
            .collect();
        self.add_folders(folders, cx);
    }

    pub fn remove_folder(&mut self, folder: &Path, cx: &mut Context<Self>) {
        self.store.remove_folder(folder);
        self.save_store();
        cx.notify();
    }

    pub fn remove_game(&mut self, id: &str, cx: &mut Context<Self>) {
        if let Some(game) = self.store.remove_game(id) {
            self.save_store();
            self.dialog = None;
            if matches!(&self.route, Route::Game(current) if current == id) {
                self.route = Route::Library;
            }
            self.toast(
                format!(
                    "Removed {} from the library. Its files stay on disk.",
                    game.title
                ),
                Tone::Neutral,
                cx,
            );
        }
        cx.notify();
    }

    /// Lets the player pick cover art; the launcher keeps its own copy.
    pub fn choose_cover(&mut self, id: &str, cx: &mut Context<Self>) {
        self.popover = None;
        let answer = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Choose cover art".into()),
        });
        let id = id.to_owned();
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(paths))) = answer.await else {
                return;
            };
            let Some(source) = paths.into_iter().next() else {
                return;
            };
            let _ = this.update(cx, |this, cx| {
                let ext = source
                    .extension()
                    .and_then(OsStr::to_str)
                    .map(str::to_lowercase)
                    .unwrap_or_default();
                if !["png", "jpg", "jpeg", "webp", "gif"].contains(&ext.as_str()) {
                    this.toast("Choose a PNG, JPEG, WebP or GIF image.", Tone::Warning, cx);
                    return;
                }
                let dir = this.support.join("covers");
                let target = dir.join(format!("{id}-{}.{ext}", library::unix_now()));
                let copied =
                    std::fs::create_dir_all(&dir).and_then(|_| std::fs::copy(&source, &target));
                match copied {
                    Ok(_) => {
                        if let Some(game) = this.store.game_mut(&id)
                            && let Some(old) = game.cover.replace(target)
                        {
                            let _ = std::fs::remove_file(old);
                        }
                        this.save_store();
                        this.toast("Cover art updated.", Tone::Success, cx);
                    }
                    Err(error) => this.toast(
                        format!("Couldn't copy the image. {error}"),
                        Tone::Danger,
                        cx,
                    ),
                }
            });
        })
        .detach();
    }

    // ---- caches --------------------------------------------------------------------

    pub fn clear_cache(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.dialog = None;
        if self.busy() {
            self.toast(
                "Stop the game or warm-up before clearing a cache.",
                Tone::Warning,
                cx,
            );
            return;
        }
        let target = path.clone();
        let task = cx
            .background_executor()
            .spawn(async move { std::fs::remove_dir_all(&target) });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |this, cx| {
                this.sizes.remove(&path);
                match result {
                    Ok(()) => this.toast(
                        "Shader cache cleared. The next run builds it again.",
                        Tone::Success,
                        cx,
                    ),
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                        this.toast("That cache was already empty.", Tone::Neutral, cx)
                    }
                    Err(error) => this.toast(
                        format!("Couldn't clear the cache. {error}"),
                        Tone::Danger,
                        cx,
                    ),
                }
                this.refresh(cx);
            });
        })
        .detach();
        cx.notify();
    }

    // ---- saves ---------------------------------------------------------------------

    pub fn saves_data(&self) -> PathBuf {
        self.base.worker_dir().join("data")
    }

    pub fn backups_root(&self) -> PathBuf {
        self.support.join("save-backups")
    }

    pub fn load_saves(&mut self, cx: &mut Context<Self>) {
        let (data, backups) = (self.saves_data(), self.backups_root());
        let task = cx
            .background_executor()
            .spawn(async move { library::saves(&data, &backups) });
        cx.spawn(async move |this, cx| {
            let saves = task.await;
            let _ = this.update(cx, |this, cx| {
                this.saves = saves;
                cx.notify();
            });
        })
        .detach();
    }

    /// Why a save backup or restore may not start now, if it may not.
    fn saves_blocked(&self) -> Option<&'static str> {
        if self.saves_busy {
            Some("Another backup or restore is still working.")
        } else if self.busy() {
            Some("Close the game or stop the warm-up before working with saves.")
        } else {
            None
        }
    }

    pub fn back_up(&mut self, set: &SaveSet, cx: &mut Context<Self>) {
        if let Some(reason) = self.saves_blocked() {
            self.toast(reason, Tone::Warning, cx);
            return;
        }
        self.saves_busy = true;
        let (paths, data, backups, title_id) = (
            self.base.clone(),
            self.saves_data(),
            self.backups_root(),
            set.title_id.clone(),
        );
        let task = cx.background_executor().spawn(async move {
            paths.with_play_stage(|| {
                library::back_up(&data, &backups, &title_id, library::unix_now())
            })
        });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |this, cx| {
                this.saves_busy = false;
                match result {
                    Ok(_) => this.toast("Backed up.", Tone::Success, cx),
                    Err(error) => {
                        this.toast(format!("Couldn't back up. {error}"), Tone::Danger, cx)
                    }
                }
                this.load_saves(cx);
            });
        })
        .detach();
        cx.notify();
    }

    /// Restores `backup` as the saves of `title_id`: the Title ID, never a display name,
    /// names the folders, and `library::restore` refuses one that is not an ID.
    pub fn restore(&mut self, backup: PathBuf, title_id: String, cx: &mut Context<Self>) {
        self.dialog = None;
        if let Some(reason) = self.saves_blocked() {
            self.toast(reason, Tone::Warning, cx);
            return;
        }
        self.saves_busy = true;
        let (paths, data, backups) = (self.base.clone(), self.saves_data(), self.backups_root());
        let task = cx.background_executor().spawn(async move {
            paths.with_play_stage(|| {
                library::restore(&backup, &data, &backups, &title_id, library::unix_now())
            })
        });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |this, cx| {
                this.saves_busy = false;
                match result {
                    Ok(_) => this.toast(
                        "Restored. The saves it replaced were backed up first.",
                        Tone::Success,
                        cx,
                    ),
                    Err(error) => {
                        this.toast(format!("Couldn't restore. {error}"), Tone::Danger, cx)
                    }
                }
                this.load_saves(cx);
            });
        })
        .detach();
        cx.notify();
    }

    // ---- settings ------------------------------------------------------------------

    pub fn save_settings(&mut self, settings: Settings, cx: &mut Context<Self>) {
        match write_json(&self.support.join("settings.json"), &settings) {
            Ok(()) => {
                self.base = settings.resolve(&self.home);
                self.settings = settings;
                self.measure(self.base.cache(), cx);
                self.refresh(cx);
            }
            Err(error) => self.toast(format!("Couldn't save settings. {error}"), Tone::Danger, cx),
        }
        cx.notify();
    }

    pub fn select_profile(&mut self, profile: ProfileId, cx: &mut Context<Self>) {
        if self.busy() || self.settings.profile == profile {
            return;
        }
        let mut settings = self.settings.clone();
        settings.profile = profile;
        self.save_settings(settings, cx);
    }

    pub fn choose_path(&mut self, field: Field, cx: &mut Context<Self>) {
        let files = field.picks_file();
        let answer = cx.prompt_for_paths(PathPromptOptions {
            files,
            directories: !files,
            multiple: false,
            prompt: Some(format!("Choose {}", field.label()).into()),
        });
        cx.spawn(async move |this, cx| {
            let result = answer.await;
            let _ = this.update(cx, |this, cx| match result {
                Ok(Ok(Some(paths))) => {
                    if let Some(path) = paths.into_iter().next() {
                        let mut settings = this.settings.clone();
                        settings.set(field, path);
                        this.save_settings(settings, cx);
                    }
                }
                Ok(Ok(None)) => {}
                _ => this.toast("Couldn't open the path picker.", Tone::Danger, cx),
            });
        })
        .detach();
    }

    pub fn add_env(&mut self, cx: &mut Context<Self>) {
        match model::parse_env(&self.env_field.text) {
            Some((key, value)) => {
                if let Some(issue) = crate::runtime::extra_env_issue(&key, &value) {
                    self.toast(issue, Tone::Warning, cx);
                    return;
                }
                self.env_field.text.clear();
                self.update_app(cx, |app| {
                    app.extra_env.retain(|(k, _)| *k != key);
                    app.extra_env.push((key, value));
                });
            }
            None => self.toast("Write it as NAME=value.", Tone::Warning, cx),
        }
    }

    pub fn share_code(&self) -> String {
        let json = serde_json::to_string(&self.store.app).unwrap_or_default();
        format!("metalvi-settings:{json}")
    }

    pub fn import_settings(&mut self, code: &str, cx: &mut Context<Self>) {
        let json = code
            .trim()
            .strip_prefix("metalvi-settings:")
            .unwrap_or(code.trim());
        match serde_json::from_str::<AppSettings>(json) {
            Ok(mut app) => {
                // the runner a code names may not exist here
                app.default_runner = self.store.app.default_runner.clone();
                let dropped = model::sanitize_import(&mut app);
                self.dialog = None;
                self.update_app(cx, |current| *current = app);
                if dropped == 0 {
                    self.toast("Settings imported.", Tone::Success, cx);
                } else {
                    self.toast(
                        format!(
                            "Settings imported without {}: only VICTORY_* variables the profile and launcher leave alone are taken.",
                            crate::format::count(dropped, "extra variable", "extra variables")
                        ),
                        Tone::Warning,
                        cx,
                    );
                }
            }
            Err(_) => self.toast("That isn't a MetalVI settings code.", Tone::Warning, cx),
        }
    }

    pub fn choose_runner_exe(&mut self, cx: &mut Context<Self>) {
        let answer = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Choose victory.exe".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = answer.await
                && let Some(path) = paths.into_iter().next()
            {
                let _ = this.update(cx, |this, cx| {
                    if let Some(Dialog::CustomRunner { path: slot }) = &mut this.dialog {
                        *slot = Some(path);
                    }
                    cx.notify();
                });
            }
        })
        .detach();
    }

    pub fn add_custom_runner(&mut self, path: Option<PathBuf>, cx: &mut Context<Self>) {
        let Some(path) = path else {
            self.toast("Choose the runner's victory.exe first.", Tone::Warning, cx);
            return;
        };
        if !path.is_file() {
            self.toast(format!("No file at {}.", path.display()), Tone::Warning, cx);
            return;
        }
        let name = match self.runner_name.text.trim() {
            "" => path
                .parent()
                .and_then(Path::file_name)
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "Custom runner".into()),
            name => name.to_owned(),
        };
        let runner = CustomRunner {
            id: model::custom_runner_id(&self.store.runners, &path),
            name: name.clone(),
            description: self.runner_desc.text.trim().to_owned(),
            path,
        };
        self.store.runners.push(runner);
        self.save_store();
        self.dialog = None;
        self.toast(
            format!("Added {name}. Pick it in Runs with on a game."),
            Tone::Success,
            cx,
        );
        self.refresh(cx);
    }

    pub fn remove_custom_runner(&mut self, id: &str, cx: &mut Context<Self>) {
        self.store.runners.retain(|runner| runner.id != id);
        for game in &mut self.store.games {
            if game.runner.as_deref() == Some(id) {
                game.runner = None;
            }
        }
        if self.store.app.default_runner.as_deref() == Some(id) {
            self.store.app.default_runner = None;
        }
        self.save_store();
        self.refresh(cx);
        cx.notify();
    }
}

/// The cache folders under `launcher/caches`, newest first.
fn cache_dirs(root: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.path().is_dir())
        .filter_map(|entry| Some((entry.metadata().ok()?.modified().ok()?, entry.path())))
        .collect();
    dirs.sort_by(|a, b| b.cmp(a));
    dirs.into_iter().map(|(_, path)| path).collect()
}

/// The file name `launch_command` keeps a game's paths under: its ID with anything but
/// letters, digits, `_` and `-` replaced.
fn launch_file_name(id: &str) -> String {
    let safe: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!("{safe}.json")
}

/// `text` in single quotes, a quote in it closed, escaped and reopened.
fn shell_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

/// A command as one shell line: its `VICTORY_*` and `MTL_*` variables whose names a shell
/// takes as they are (others are left out), then the program and its arguments. Every
/// value, program and argument is single-quoted.
pub fn shell_line(cmd: &Command) -> String {
    let mut parts: Vec<String> = cmd
        .get_envs()
        .filter_map(|(key, value)| {
            let key = key.to_str()?;
            let keep = crate::runtime::valid_env_name(key)
                && ["VICTORY_", "MTL_"].iter().any(|p| key.starts_with(p));
            let value = value?.to_string_lossy();
            keep.then(|| format!("{key}={}", shell_quote(&value)))
        })
        .collect();
    parts.sort();
    parts.push(shell_quote(&cmd.get_program().to_string_lossy()));
    parts.extend(
        cmd.get_args()
            .map(|arg| shell_quote(&arg.to_string_lossy())),
    );
    parts.join(" ")
}

/// The window's root key handling: Esc closes a popover or dialog.
pub fn root_key(this: &mut Launcher, event: &KeyDownEvent, cx: &mut Context<Launcher>) {
    if event.keystroke.key == "escape" && (this.popover.is_some() || this.dialog.is_some()) {
        this.close_overlays(cx);
        cx.stop_propagation();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancel_disarms_only_the_matching_pending_play() {
        let paths = Settings::default().resolve(Path::new("/tmp/metalvi-launcher-ui-test"));
        let mut plan = Some(PendingPlay {
            run: PathBuf::from("/runs/run-warm"),
            paths,
            game: "g".into(),
        });
        assert!(!disarm(&mut plan, Path::new("/runs/run-other")));
        assert!(plan.is_some());
        assert!(disarm(&mut plan, Path::new("/runs/run-warm")));
        assert!(plan.is_none());
        assert!(!disarm(&mut plan, Path::new("/runs/run-warm")));
    }

    #[test]
    fn shell_lines_quote_every_value_and_drop_unsafe_names() {
        let mut cmd = Command::new("/opt/run worker.sh");
        cmd.arg("--play")
            .arg("it's.json")
            .env("VICTORY_WINDOW_SIZE", "1920x1080")
            .env("VICTORY_GAME_EXE_WIN", "Z:\\Games\\GTA VI\\game.exe")
            .env("VICTORY_X", "$(id)`id`;rm -rf ~")
            .env("VICTORY_FOO=$(id)", "1")
            .env("DYLD_INSERT_LIBRARIES", "/tmp/x.dylib")
            .env("HOME", "/Users/x");
        let line = shell_line(&cmd);
        assert_eq!(
            line,
            "VICTORY_GAME_EXE_WIN='Z:\\Games\\GTA VI\\game.exe' VICTORY_WINDOW_SIZE='1920x1080' \
             VICTORY_X='$(id)`id`;rm -rf ~' '/opt/run worker.sh' '--play' 'it'\\''s.json'"
        );
        assert!(!line.contains("DYLD_") && !line.contains("HOME=") && !line.contains("FOO"));
    }

    #[test]
    fn launch_files_are_named_inside_their_folder() {
        assert_eq!(launch_file_name("gta-vi_1"), "gta-vi_1.json");
        assert_eq!(launch_file_name("../x/y"), "___x_y.json");
    }

    #[test]
    fn saves_runs_and_pending_plays_exclude_each_other() {
        assert!(!occupied(false, false, false));
        for (run, pending, saves) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
            (true, true, true),
        ] {
            assert!(occupied(run, pending, saves), "{run} {pending} {saves}");
        }
    }

    #[test]
    fn cache_dirs_lists_folders_only() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("series-s-wave7-abc")).unwrap();
        std::fs::write(root.path().join("file"), b"").unwrap();
        assert_eq!(
            cache_dirs(root.path()),
            [root.path().join("series-s-wave7-abc")]
        );
        assert!(cache_dirs(&root.path().join("none")).is_empty());
    }
}
