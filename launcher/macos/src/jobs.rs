use crate::runtime::Paths;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::fs::MetadataExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// `eprintln!` that never panics: `--play` runs the worker and its monitor in the
/// terminal's process, whose stderr a closed terminal (or pipe) breaks.
macro_rules! status {
    ($($arg:tt)*) => {{
        let _ = writeln!(io::stderr(), $($arg)*);
    }};
}

const POLL: Duration = Duration::from_millis(250);
const WINE_DRAIN_LIMIT: Duration = Duration::from_secs(900);
const STOP_GRACE: Duration = Duration::from_secs(4);
/// How long one `wineserver -k` may run before it is killed, so a stuck one never holds up
/// the stop ([`Run::drain`]).
const WINE_KILL_LIMIT: Duration = Duration::from_secs(2);
/// How long a run's processes may outlive the request to stop them (a cancel, or the Wine
/// cleanup of a stage that did not finish) before the run fails instead of reporting
/// Cancelled, and a Warm keeps its GPU lock ([`Stop`]).
const KILL_LIMIT: Duration = Duration::from_secs(30);
const HISTORY_SIZE: usize = 20;

/// How a run's processes are stopped: SIGKILL (and `wineserver -k`) again every `grace`
/// until they are gone, and one `deadline`, set when the stop is first asked for, after
/// which [`Run::monitor`] and [`Run::drain`] give up and the run fails.
struct Stop {
    grace: Duration,
    limit: Duration,
    signal: fn(u32, libc::c_int),
    deadline: Option<Instant>,
}

impl Default for Stop {
    fn default() -> Self {
        Self {
            grace: STOP_GRACE,
            limit: KILL_LIMIT,
            signal: signal_group,
            deadline: None,
        }
    }
}

impl Stop {
    /// The deadline, started at `now` by the first call.
    fn start(&mut self, now: Instant) -> Instant {
        *self.deadline.get_or_insert(now + self.limit)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Kind {
    Play,
    Warm,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum State {
    Starting,
    Running,
    Stopping,
    Finished,
    Cancelled,
    Failed(String),
}

impl State {
    pub fn active(&self) -> bool {
        matches!(self, Self::Starting | Self::Running | Self::Stopping)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Progress {
    pub done: u64,
    pub total: u64,
    pub pipelines: u64,
    pub refused: u64,
    pub scanning: bool,
}

impl Progress {
    /// A Metal warm-up sample: `[done/total] P% translated=.. vmsc=.. pso=N hits=.. refused=N`,
    /// with a trailing `scanning` while the file scan still adds work. Metrics are read by
    /// name, so a new metric or a new order keeps parsing; `pso` and `refused` are required.
    fn parse(line: &str) -> Option<Self> {
        let (count, metrics) = line.trim().strip_prefix('[')?.split_once(']')?;
        let (done, total) = count.split_once('/')?;
        let done = done.trim().parse().ok()?;
        let total = total.trim().parse().ok()?;
        let (mut pipelines, mut refused, mut scanning) = (None, None, false);
        for token in metrics.split_whitespace() {
            if let Some(percent) = token.strip_suffix('%') {
                if percent.parse::<u8>().ok()? > 100 {
                    return None;
                }
            } else if token == "scanning" {
                scanning = true;
            } else if let Some(value) = token.strip_prefix("pso=") {
                pipelines = Some(value.parse().ok()?);
            } else if let Some(value) = token.strip_prefix("refused=") {
                refused = Some(value.parse().ok()?);
            }
        }
        (done <= total).then_some(Self {
            done,
            total,
            pipelines: pipelines?,
            refused: refused?,
            scanning,
        })
    }

    pub fn percent(self) -> Option<u64> {
        if self.scanning || self.total == 0 {
            return None;
        }
        Some(self.done.saturating_mul(100) / self.total)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ScanPhase {
    Files,
    Graphics,
    Sources,
    Complete,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ScanProgress {
    pub phase: ScanPhase,
    pub files_done: u64,
    pub files_total: u64,
    pub sources_done: u64,
    pub sources_total: u64,
}

impl ScanProgress {
    fn parse(line: &str) -> Option<Self> {
        let mut fields = line
            .trim()
            .strip_prefix("warm-scan phase=")?
            .split_ascii_whitespace();
        let phase = match fields.next()? {
            "files" => ScanPhase::Files,
            "graphics" => ScanPhase::Graphics,
            "sources" => ScanPhase::Sources,
            "complete" => ScanPhase::Complete,
            _ => return None,
        };
        let mut number = |name: &str| fields.next()?.strip_prefix(name)?.parse::<u64>().ok();
        let files_done = number("files_done=")?;
        let files_total = number("files_total=")?;
        number("bytes_done=")?;
        number("bytes_total=")?;
        let sources_done = number("sources_done=")?;
        let sources_total = number("sources_total=")?;
        (files_done <= files_total && sources_done <= sources_total).then_some(Self {
            phase,
            files_done,
            files_total,
            sources_done,
            sources_total,
        })
    }

    pub fn describe(self) -> String {
        let files = format!("Files {}/{}", self.files_done, self.files_total);
        let unit = match self.phase {
            ScanPhase::Complete => return format!("{files} · scan complete"),
            ScanPhase::Files => return files,
            ScanPhase::Graphics => "pipeline records",
            ScanPhase::Sources => "shader candidates",
        };
        if self.sources_total == 0 {
            format!("{files} · indexing {unit}")
        } else {
            format!(
                "{files} · {unit} {}/{} in current file",
                self.sources_done, self.sources_total
            )
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
struct Summary {
    kind: Kind,
    started_ms: u64,
    worker_pid: Option<u32>,
    elapsed: u64,
    state: State,
    progress: Option<Progress>,
    eta: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scan: Option<ScanProgress>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Run {
    dir: PathBuf,
    summary: Summary,
}

impl Run {
    pub fn start(root: &Path, kind: Kind, paths: &Paths) -> io::Result<Self> {
        let exe = std::env::current_exe()?;
        let (mut run, log) = Self::create(root, kind, paths)?;
        match Command::new(exe)
            .arg("--run-job")
            .arg(&run.dir)
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log)
            .process_group(0)
            .spawn()
        {
            Ok(mut child) => {
                thread::spawn(move || {
                    let _ = child.wait();
                });
            }
            Err(error) => {
                run.summary.state = State::Failed(format!("Couldn't start runner: {error}"));
                run.save()?;
            }
        }
        Ok(run)
    }

    /// A new run folder under `root` with its `paths.json`, summary and empty log; the
    /// log, opened for appending.
    fn create(root: &Path, kind: Kind, paths: &Paths) -> io::Result<(Self, fs::File)> {
        fs::create_dir_all(root)?;
        let dir = tempfile::Builder::new().prefix("run-").tempdir_in(root)?;
        let mut run = Self {
            dir: dir.path().to_path_buf(),
            summary: Summary {
                kind,
                started_ms: unix_ms(),
                worker_pid: None,
                elapsed: 0,
                state: State::Starting,
                progress: None,
                eta: None,
                scan: None,
            },
        };
        write_json(&run.dir.join("paths.json"), paths)?;
        let log = OpenOptions::new()
            .create_new(true)
            .append(true)
            .open(run.log())?;
        run.save()?;
        run.dir = dir.keep();
        Ok((run, log))
    }

    pub fn history(root: &Path) -> io::Result<Vec<Self>> {
        let entries = match fs::read_dir(root) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        let mut runs: Vec<_> = entries
            .flatten()
            .filter_map(|entry| Self::load(entry.path()).ok())
            .collect();
        runs.sort_unstable_by_key(|run| {
            std::cmp::Reverse((run.summary.started_ms, run.dir.clone()))
        });
        runs.truncate(HISTORY_SIZE);
        for run in &mut runs {
            let summary = &mut run.summary;
            if summary.state.active()
                && match summary.worker_pid {
                    Some(pid) => !process_exists(pid),
                    None => unix_ms().saturating_sub(summary.started_ms) > 10_000,
                }
            {
                summary.state = State::Failed("Runner interrupted".into());
                summary.eta = None;
            }
        }
        Ok(runs)
    }

    fn load(dir: PathBuf) -> io::Result<Self> {
        let summary = read_json(&dir.join("run.json"))?;
        Ok(Self { dir, summary })
    }

    fn save(&self) -> io::Result<()> {
        write_json(&self.dir.join("run.json"), &self.summary)
    }

    pub fn cancel(&self) -> io::Result<()> {
        File::create(self.dir.join("cancel")).map(drop)
    }

    pub fn cancel_requested(&self) -> bool {
        let marker = self.dir.join("cancel");
        marker.is_file() || signal_cancelled(&marker)
    }

    fn absolute_cancel_path(&self) -> Result<PathBuf, String> {
        let cancel = self.dir.join("cancel");
        if cancel.is_absolute() {
            Ok(cancel)
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(cancel))
                .map_err(|error| format!("Could not resolve cancel path: {error}"))
        }
    }

    fn outcome_cancelled(&self, status: ExitStatus, signalled: bool) -> bool {
        signalled
            || (self.kind() == Kind::Play
                && status.code() == Some(128 + libc::SIGTERM)
                && self.cancel_requested())
    }

    pub fn cancellation_pending(&self) -> bool {
        self.state().active() && self.cancel_requested()
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn log(&self) -> PathBuf {
        self.dir.join("runner.log")
    }

    /// The paths the run started with: which game, profile and runner it ran.
    pub fn paths(&self) -> Option<Paths> {
        read_json(&self.dir.join("paths.json")).ok()
    }

    pub fn started_ms(&self) -> u64 {
        self.summary.started_ms
    }

    pub fn kind(&self) -> Kind {
        self.summary.kind
    }

    pub fn started(&self) -> u64 {
        self.summary.started_ms / 1000
    }

    pub fn elapsed(&self) -> u64 {
        self.summary.elapsed
    }

    pub fn state(&self) -> &State {
        &self.summary.state
    }

    pub fn progress(&self) -> Option<Progress> {
        self.summary.progress
    }

    pub fn scan(&self) -> Option<ScanProgress> {
        self.summary.scan
    }

    pub fn eta(&self) -> Option<u64> {
        self.summary.eta
    }
}

/// Measured by the window so reopening the launcher also works for an older running worker.
#[derive(Default)]
pub struct WarmMeter {
    run_dir: Option<PathBuf>,
    samples: VecDeque<(u64, u64)>,
    previous_total: Option<u64>,
}

impl WarmMeter {
    pub fn observe(&mut self, runs: &[Run]) {
        let Some(run) = runs
            .iter()
            .find(|run| run.kind() == Kind::Warm && run.state().active())
        else {
            *self = Self::default();
            return;
        };
        if self.run_dir.as_ref() != Some(&run.dir) {
            self.samples.clear();
            self.run_dir = Some(run.dir.clone());
            self.previous_total = previous_full_total(run, runs);
        }
        if let Some(progress) = run.progress() {
            self.record(run.elapsed(), progress.done);
        }
    }

    fn record(&mut self, elapsed: u64, done: u64) {
        if self.samples.back().is_some_and(|&(sec, _)| sec == elapsed) {
            return;
        }
        self.samples.push_back((elapsed, done));
        while self.samples.len() > 1 && self.samples[1].0 + 20 <= elapsed {
            self.samples.pop_front();
        }
    }

    pub fn rate(&self) -> Option<f64> {
        let (start, first) = *self.samples.front()?;
        let (end, last) = *self.samples.back()?;
        let seconds = end.checked_sub(start)?;
        (seconds >= 3).then(|| last.saturating_sub(first) as f64 / seconds as f64)
    }

    pub fn prior_total(&self, p: Progress) -> Option<u64> {
        self.previous_total.filter(|&n| p.scanning && n > p.total)
    }
}

/// A run's `paths.json` as a Warm sees it: without `play_env`, which only Play reads, so
/// a changed Play choice (or a file from before it existed) keeps the Warm history.
fn warm_view(mut paths: serde_json::Value) -> serde_json::Value {
    if let Some(fields) = paths.as_object_mut() {
        fields.remove("play_env");
    }
    paths
}

// A manifest-limited run, cancelled run or changed archive is not a full-run baseline.
fn previous_full_total(run: &Run, history: &[Run]) -> Option<u64> {
    let paths = read_json::<serde_json::Value>(&run.dir.join("paths.json")).ok()?;
    if paths.get("warm_cache").is_some() {
        return None;
    }
    let victory = Path::new(paths.get("victory")?.as_str()?);
    let archive = Path::new(paths.get("game")?.as_str()?).join("shaders.rpf");
    let inputs_updated = [victory, archive.as_path()]
        .iter()
        .map(|p| {
            fs::metadata(p)
                .ok()?
                .modified()
                .ok()?
                .duration_since(UNIX_EPOCH)
                .ok()
                .map(|d| d.as_secs())
        })
        .collect::<Option<Vec<_>>>()?
        .into_iter()
        .max()?;
    history
        .iter()
        .filter(|old| {
            old.kind() == Kind::Warm
                && *old.state() == State::Finished
                && old.started() < run.started()
                && old.started() >= inputs_updated
        })
        .find_map(|old| {
            let p = old.progress()?;
            if p.scanning || p.total == 0 || p.done != p.total {
                return None;
            }
            let old_paths = read_json::<serde_json::Value>(&old.dir.join("paths.json")).ok()?;
            (warm_view(old_paths) == warm_view(paths.clone())).then_some(p.total)
        })
}

#[cfg(test)]
mod meter_tests {
    use super::*;
    #[test]
    fn archive_counts_do_not_replace_shader_job_progress() {
        let l = "warm-scan phase=graphics files_done=27 files_total=35 bytes_done=3410342724 bytes_total=4016251412 sources_done=16653 sources_total=25471 oversized=8 errors=0";
        let scan = ScanProgress::parse(l).unwrap();
        assert_eq!(
            scan.describe(),
            "Files 27/35 · pipeline records 16653/25471 in current file"
        );
        assert!(Progress::parse(l).is_none());
        assert!(
            ScanProgress::parse(&l.replace("sources_done=16653", "sources_done=25472")).is_none()
        );
    }

    #[test]
    fn metal_warm_samples_parse_and_other_warm_output_does_not() {
        let sample = "[1520/24000] 6% translated=1400 vmsc=1390 pso=812 hits=96 refused=4";
        let progress = Progress::parse(sample).unwrap();
        assert_eq!(
            progress,
            Progress {
                done: 1520,
                total: 24000,
                pipelines: 812,
                refused: 4,
                scanning: false
            }
        );
        assert_eq!(progress.percent(), Some(6));
        let scanning = Progress::parse(&format!("{sample} scanning")).unwrap();
        assert!(scanning.scanning);
        assert_eq!(scanning.percent(), None);
        // new metrics or a new order still parse
        assert_eq!(
            Progress::parse("[3/9] 33% pso=2 refused=0 hits=1 archive=5 scanning"),
            Some(Progress {
                done: 3,
                total: 9,
                pipelines: 2,
                refused: 0,
                scanning: true
            })
        );
        for other in [
            "warm-scan phase=sources files_done=3 files_total=35 bytes_done=1 bytes_total=2 sources_done=0 sources_total=4 oversized=0 errors=0",
            "warm         412 translated, 3 refused; 90 compute pipelines, 0 refused; 61 s",
            "    120 s  2000 shaders",
            "[5/4] 100% translated=5 vmsc=5 pso=5 hits=0 refused=0",
            "[1/2] 101% translated=1 vmsc=1 pso=1 hits=0 refused=0",
            "[1/2] 50% translated=1 vmsc=1 hits=0 refused=0",
            "[1/2] 50% translated=1 pso=x refused=0",
        ] {
            assert_eq!(Progress::parse(other), None, "{other}");
        }
    }

    #[test]
    fn full_run_estimate_excludes_manifest_runs_and_incomplete_work() {
        let root = tempfile::tempdir().unwrap();
        let game = root.path().join("game");
        fs::create_dir(&game).unwrap();
        let exe = root.path().join("victory.exe");
        fs::write(&exe, []).unwrap();
        fs::write(game.join("shaders.rpf"), []).unwrap();
        let paths = serde_json::json!({"victory": exe, "game": game});
        let at = unix_ms() + 2000;
        let progress = Progress {
            done: 100,
            total: 100,
            pipelines: 60,
            refused: 0,
            scanning: false,
        };
        let make_run = |name: &str, start, state, input: &serde_json::Value| {
            let dir = root.path().join(name);
            fs::create_dir(&dir).unwrap();
            write_json(&dir.join("paths.json"), input).unwrap();
            Run {
                dir,
                summary: Summary {
                    kind: Kind::Warm,
                    started_ms: start,
                    state,
                    progress: Some(progress),
                    worker_pid: None,
                    elapsed: 20,
                    eta: None,
                    scan: None,
                },
            }
        };
        let current = make_run("running", at + 4000, State::Running, &paths);
        let mut filtered = paths.clone();
        filtered["warm_cache"] = "manifest-only".into();
        let old_mode = make_run("filtered", at + 2000, State::Finished, &filtered);
        let cancelled = make_run("cancelled", at + 1000, State::Cancelled, &paths);
        let full = make_run("full", at, State::Finished, &paths);
        assert_eq!(previous_full_total(&current, &[old_mode, cancelled]), None);
        // a Play-only choice, or a file from before play_env, keeps the Warm baseline
        let mut played = paths.clone();
        played["play_env"] = serde_json::json!([["VICTORY_WINDOW_SIZE", "2560x1440"]]);
        let current_play = make_run("running-play", at + 5000, State::Running, &played);
        let older = make_run("full-old", at - 1000, State::Finished, &paths);
        assert_eq!(previous_full_total(&current_play, &[older]), Some(100));
        // an extra variable reaches Warm, so it does not
        let mut extra = paths.clone();
        extra["extra_env"] = serde_json::json!([["VICTORY_X", "1"]]);
        let current_extra = make_run("running-extra", at + 6000, State::Running, &extra);
        let older = make_run("full-old2", at - 1000, State::Finished, &paths);
        assert_eq!(previous_full_total(&current_extra, &[older]), None);
        let mut meter = WarmMeter::default();
        meter.observe(&[current, full]);
        assert_eq!(
            meter.prior_total(Progress {
                total: 80,
                scanning: true,
                ..progress
            }),
            Some(100)
        );
        assert_eq!(
            meter.prior_total(Progress {
                total: 101,
                scanning: true,
                ..progress
            }),
            None
        );
        assert_eq!(meter.prior_total(progress), None);
    }

    #[test]
    fn rate_reflects_recent_work_and_stops_during_stalls() {
        let mut meter = WarmMeter::default();
        for sec in 0..=30 {
            meter.record(sec, sec.min(10) * 10 + sec.saturating_sub(10) * 2);
        }
        assert_eq!(meter.rate(), Some(2.0));
        for sec in 31..=51 {
            meter.record(sec, 140);
        }
        assert_eq!(meter.rate(), Some(0.0));
    }
}

// External jobs use the same worker executable but keep their logs under
// runtime/workers. Link the original run in history so progress stays live.
fn register_worker_history(dir: &Path, home: &Path, runtime: &Path) -> io::Result<()> {
    if runtime != home.join("metalvi-runtime")
        || dir.parent() != Some(runtime.join("workers").as_path())
    {
        return Ok(());
    }
    let history = home.join("Library/Application Support/MetalVI Launcher/runs");
    fs::create_dir_all(&history)?;
    let link = history.join(dir.file_name().ok_or(io::ErrorKind::InvalidInput)?);
    match std::os::unix::fs::symlink(dir, &link) {
        Err(err)
            if err.kind() == io::ErrorKind::AlreadyExists
                && fs::read_link(&link).ok().as_deref() == Some(dir) =>
        {
            Ok(())
        }
        result => result,
    }
}

#[test]
fn external_worker_history_tracks_the_original_file_without_copying() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path();
    let runtime = home.join("metalvi-runtime");
    let job = runtime.join("workers/run-external");
    fs::create_dir_all(&job).unwrap();
    let linked =
        home.join("Library/Application Support/MetalVI Launcher/runs/run-external/run.json");
    fs::write(job.join("run.json"), b"starting").unwrap();
    register_worker_history(&job, home, &runtime).unwrap();
    register_worker_history(&job, home, &runtime).unwrap();
    fs::write(job.join("run.json"), b"finished").unwrap();
    assert_eq!(fs::read(linked).unwrap(), b"finished");
}

/// `metalvi-launcher --play <paths.json>`, the launcher's copied launch command: a Play of
/// the saved paths as a run in the launcher's history, in this process, through the same
/// preparation as the Play button (`Run::execute`: the Play lock, the cache and bridge
/// links, the runner wrapper). Refuses while another run is under way.
pub fn play_from(file: &Path) -> io::Result<PlayEnd> {
    let paths: Paths = read_json(file)?;
    let home = std::env::home_dir()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no home folder"))?;
    let root = home.join("Library/Application Support/MetalVI Launcher/runs");
    if let Some(run) = Run::history(&root)?
        .into_iter()
        .find(|run| run.state().active())
    {
        return Err(io::Error::other(format!(
            "A {:?} is already under way in {}. Stop it first.",
            run.kind(),
            run.dir().display()
        )));
    }
    let (run, _log) = Run::create(&root, Kind::Play, &paths)?;
    cancel_on_signals(&run.dir.join("cancel"))?;
    status!("Playing. The runner log is {}", run.log().display());
    let (state, saved) = work(run.dir.clone())?;
    play_outcome(&state, saved)
}

/// How a `--play` run ended, when it ended without a failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlayEnd {
    Finished,
    /// Ctrl-C, a closed terminal, `kill` or a Cancel from the window stopped it.
    Cancelled,
}

impl PlayEnd {
    /// The launcher's exit status: 0, or 130 for a cancelled Play, as a shell reports a
    /// command Ctrl-C stopped (128 + SIGINT).
    pub fn exit_code(self) -> i32 {
        match self {
            Self::Finished => 0,
            Self::Cancelled => 128 + libc::SIGINT,
        }
    }
}

/// The Play's end from its in-memory outcome: a `run.json` that could not be saved (a full
/// volume) is reported, not turned into a failure, so a cancelled Play still exits 130.
fn play_outcome(state: &State, saved: io::Result<()>) -> io::Result<PlayEnd> {
    if let Err(error) = saved {
        status!("Could not save the Play's outcome: {error}");
    }
    play_end(state)
}

fn play_end(state: &State) -> io::Result<PlayEnd> {
    match state {
        State::Finished => Ok(PlayEnd::Finished),
        State::Cancelled => Ok(PlayEnd::Cancelled),
        state => Err(io::Error::other(format!("The Play ended: {state:?}"))),
    }
}

pub fn worker(dir: PathBuf) -> io::Result<()> {
    work(dir)?.1
}

/// Runs the job in `dir`. Returns its final state beside the result of saving it, so a
/// caller can act on the outcome even when `run.json` could not be written.
fn work(dir: PathBuf) -> io::Result<(State, io::Result<()>)> {
    let mut run = Run::load(dir)?;
    run.summary.worker_pid = Some(std::process::id());
    run.save()?;
    let start = Instant::now();
    run.summary.state = match read_json::<Paths>(&run.dir.join("paths.json")) {
        Ok(paths) => run.execute(&paths, start).unwrap_or_else(|message| {
            status!("{message}");
            State::Failed(message)
        }),
        Err(error) => State::Failed(format!("Couldn't read runner settings: {error}")),
    };
    run.summary.elapsed = start.elapsed().as_secs();
    run.summary.eta = None;
    let saved = run.save();
    Ok((run.summary.state, saved))
}

impl Run {
    fn execute(&mut self, paths: &Paths, start: Instant) -> Result<State, String> {
        let kind = self.kind();
        paths.check(kind)?;
        if self.cancel_requested() {
            return Ok(State::Cancelled);
        }
        // Play holds the Play lock from its first relink until its runner exits.
        let (warm, play_stage) = if kind == Kind::Warm {
            // Before anything runs: the stamp names what this Warm started from, so a file
            // replaced while it runs reads as stale instead of as warmed.
            let inputs = crate::cache::Inputs::snapshot(paths)?;
            let lock = GpuLock::acquire(paths.lock())?;
            paths
                .prepare_warm_prefix()
                .map_err(|err| format!("Could not create the warm-up Wine prefix folder: {err}"))?;
            if let Some(home) = std::env::home_dir()
                && let Err(error) = register_worker_history(&self.dir, &home, &paths.runtime)
            {
                status!("Could not add this warm-up to launcher history: {error}");
            }
            let baseline = paths
                .gpu_status(None)
                .map_err(|err| format!("GPU preflight failed: {err}"))?;
            let recovery = String::from_utf8_lossy(&baseline.stdout)
                .split_whitespace()
                .find_map(|field| field.strip_prefix("recoveryCount=")?.parse::<u64>().ok())
                .filter(|_| baseline.status.success())
                .ok_or("GPU recovery count unavailable. Check the runtime's gpu-status tool.")?;
            let preflight = paths
                .gpu_status(Some(recovery))
                .map_err(|err| format!("GPU preflight failed: {err}"))?;
            status!("{}", String::from_utf8_lossy(&preflight.stdout).trim_end());
            if !preflight.status.success() {
                status!("{}", String::from_utf8_lossy(&preflight.stderr).trim_end());
                return Err("GPU preflight failed. See the runner log.".into());
            }
            (Some((lock, inputs)), None)
        } else {
            let play_stage = paths.lock_play_stage()?;
            paths
                .prepare_play(&play_stage)
                .map_err(|err| format!("Could not link the game to its cache and bridge: {err}"))?;
            (None, Some(play_stage))
        };
        if self.cancel_requested() {
            return Ok(State::Cancelled);
        }
        let log = OpenOptions::new()
            .append(true)
            .open(self.log())
            .map_err(|e| e.to_string())?;
        let mut progress = LogProgress::open(&self.log()).map_err(|e| e.to_string())?;
        let Some((mut lock, inputs)) = warm else {
            let mut command = paths.command(kind);
            if let Some(play_stage) = &play_stage {
                // the runner's wrapper starts in the runtime directory, so resolve
                // the cancel marker to an absolute path even when `--run-job` got a
                // relative directory.
                let cancel_file = self.absolute_cancel_path()?;
                command = play_stage
                    .runner(&command, Some(&cancel_file))
                    .map_err(|error| format!("Could not hand the Play lock to the runner: {error}"))?;
            }
            return Ok(self
                .monitor(command, &log, &mut progress, start, &mut Stop::default(), None)?
                .state());
        };
        let mut stop = Stop::default();
        // the cache of the bridge the snapshot saw, not of whatever is there now
        let cache = paths.cache_named(&inputs.bridge_hash);
        // Each stage only after the one before finished; any other end stops the Warm
        // without a stamp, so a half-warmed cache never reads ready.
        let direct_msl = paths.direct_msl();
        let plan = paths.warm_plan();
        if plan.contains(&crate::runtime::WarmStage::CompileAir) {
            // The stages rewrite the cache's libraries and archives in turn: from here until
            // the last one finished, an older stamp would let a Play into a half-warmed cache.
            crate::cache::invalidate_stamp(&cache)
                .map_err(|error| format!("Couldn't remove the old warm-up stamp: {error}"))?;
        }
        for (index, &stage) in plan.iter().enumerate() {
            if self.cancel_requested() {
                return Ok(State::Cancelled);
            }
            if plan.len() > 1 {
                status!("warm stage {}/{}: {}", index + 1, plan.len(), stage.label());
            }
            let mut command = paths.warm_stage_command(stage, &cache)?;
            if stage.runs_victory() {
                command.env(
                    "VICTORY_DATA_DIR",
                    crate::runtime::wine_path(&self.dir.join("data")),
                );
            }
            let outcome = self.monitor(command, &log, &mut progress, start, &mut stop, Some(&mut lock))?;
            if outcome.survivors {
                // A process of the stage may still use the GPU: no other worker may start
                // while its group lasts.
                lock.hold(&[outcome.pgid]);
            }
            let state = if stage.runs_victory() {
                let pgid = outcome.pgid;
                let state = outcome.state();
                self.drain_warm(paths, state, pgid, &mut lock, &mut stop)?
            } else {
                outcome.state_of(stage.label())
            };
            if state != State::Finished {
                if plan.len() > 1 {
                    status!("warm stage {}/{} ({}) did not finish: no warm stamp", index + 1, plan.len(), stage.label());
                }
                return Ok(state);
            }
        }
        // a cancel that came after the last stage ended still leaves no stamp
        if self.cancel_requested() {
            return Ok(State::Cancelled);
        }
        // Play and the readiness badge trust the cache only with this stamp.
        let direct_msl = if plan.contains(&crate::runtime::WarmStage::CompileAir) {
            direct_msl
        } else {
            crate::runtime::DirectMsl::default()
        };
        let scan = || {
            if crate::cache::Inputs::snapshot(paths).as_ref() != Ok(&inputs) {
                return Err(
                    "victory.exe, the Metal bridge or the game changed during the warm-up. Warm up again."
                        .to_owned(),
                );
            }
            if direct_msl.any() {
                crate::cache::direct_msl_air(&cache.join("metal"), direct_msl)
                    .map_err(|issue| format!("Couldn't record the warm-up stamp: the Direct MSL warm-up is incomplete: {issue}"))?;
            }
            Ok(())
        };
        let write = || {
            crate::cache::write_stamp(&cache, paths.profile(), inputs.clone(), unix_ms() / 1000, direct_msl)
                .map_err(|error| format!("Couldn't record the warm-up stamp: {error}"))
        };
        let Some(stamp) = self.stamp_unless_cancelled(scan, write, || crate::cache::invalidate_stamp(&cache))? else {
            return Ok(State::Cancelled);
        };
        status!(
            "warm stamp: profile={:?} switches={} shaders={} metal_files={} metal_bytes={}",
            stamp.profile,
            stamp.switch_hash,
            stamp.shaders,
            stamp.metal_files,
            stamp.metal_bytes
        );
        if let Some(air) = stamp.direct_msl_air {
            status!(
                "warm stamp: direct MSL sources={} refused={} archives={} (every source has its .dmsl.metallib)",
                air.sources,
                air.refused,
                air.archives
            );
        }
        Ok(State::Finished)
    }

    /// Runs the Warm's last checks (`scan`: its inputs unchanged, its cache's census), then,
    /// unless the run was cancelled meanwhile, `write`s its stamp. `None` when cancelled: no
    /// stamp written, or one written while the cancel came during `write`'s own scan removed
    /// again (`unstamp`).
    fn stamp_unless_cancelled<T>(
        &self,
        scan: impl FnOnce() -> Result<(), String>,
        write: impl FnOnce() -> Result<T, String>,
        unstamp: impl FnOnce() -> io::Result<()>,
    ) -> Result<Option<T>, String> {
        scan()?;
        if self.cancel_requested() {
            return Ok(None);
        }
        let stamp = write()?;
        if self.cancel_requested() {
            unstamp().map_err(|error| format!("Couldn't remove the warm-up stamp of a cancelled warm-up: {error}"))?;
            return Ok(None);
        }
        Ok(Some(stamp))
    }

    /// Waits for the warm-up Wine prefix to empty after a stage that ran VIctory in the
    /// process group `pgid`, stopping it ([`Self::drain`]) once the stage did not finish.
    /// `wineserver -w` that cannot be started, or whose group cannot be recorded in `lock`
    /// (it is killed then), fails the drain, which still stops the stage's group first.
    fn drain_warm(
        &mut self,
        paths: &Paths,
        state: State,
        pgid: u32,
        lock: &mut GpuLock,
        stop: &mut Stop,
    ) -> Result<State, String> {
        let mut wait = paths.warm_wine("wineserver");
        // its own group, which lasts while the prefix's wineserver does ([`GpuLock::hold`])
        wait.arg("-w").stdin(Stdio::null()).process_group(0);
        let waiter = lock
            .spawn_recorded(&mut wait)
            .map_err(|err| format!("`wineserver -w` could not be started: {err}"));
        let waiter = waiter.and_then(|(waiter, recorded)| Self::record_waiter(waiter, recorded, lock, stop));
        // Verified only by a `wineserver -k` that exited 0.
        let stop_wine = |limit: Duration| match paths.warm_wine("wineserver").arg("-k").stdin(Stdio::null()).spawn() {
            Ok(kill) => wait_within(kill, limit)
                .inspect_err(|why| status!("`wineserver -k` {why}."))
                .is_ok(),
            Err(err) => {
                status!("Could not stop the warm-up Wine prefix: {err}");
                false
            }
        };
        self.drain(waiter, state, pgid, lock, stop, stop_wine)
    }

    /// Takes the `wineserver -w` wait once its process group was `recorded` in `lock`
    /// ([`GpuLock::spawn_recorded`]). Unrecorded, the group is SIGKILLed until it is gone (at
    /// most until `stop`'s deadline; a group still there then is held in the lock,
    /// [`GpuLock::hold`]) and the drain fails.
    fn record_waiter(
        waiter: std::process::Child,
        recorded: io::Result<()>,
        lock: &mut GpuLock,
        stop: &mut Stop,
    ) -> Result<std::process::Child, String> {
        let error = match recorded {
            Ok(()) => return Ok(waiter),
            Err(error) => error,
        };
        let pgid = waiter.id();
        let deadline = stop.start(Instant::now());
        if !kill_group(waiter, stop.signal, stop.grace, deadline) {
            lock.hold(&[pgid]);
        }
        Err(format!("the `wineserver -w` wait's process group could not be recorded in the GPU lock: {error}"))
    }

    /// Waits for `waiter` (`wineserver -w`) to exit. Once the stage did not finish (or the run
    /// is cancelled, `wineserver -w` failed or could not run (`Err`), or the wait passes
    /// [`WINE_DRAIN_LIMIT`]) the Wine prefix is stopped (`stop_wine`, `wineserver -k`, given at
    /// most [`WINE_KILL_LIMIT`] and never past the deadline) and group `pgid` SIGKILLed every
    /// `stop.grace` until both are gone (`kill(-pgid, 0)` answers ESRCH), even when `wineserver
    /// -w` was gone first; still there at `stop`'s deadline, the run fails and `lock` stays held
    /// for whichever group remains. Never `Finished` once the run is cancelled or the wait failed.
    /// `stop_wine` answers whether `wineserver -k` ran and exited: with the wait failed and no
    /// `wineserver -k` that did, nothing shows the prefix's other processes gone, so the run
    /// fails and `lock` stays held ([`GpuLock::keep`]) once the stage's group is gone.
    fn drain(
        &mut self,
        waiter: Result<std::process::Child, String>,
        mut state: State,
        pgid: u32,
        lock: &mut GpuLock,
        stop: &mut Stop,
        mut stop_wine: impl FnMut(Duration) -> bool,
    ) -> Result<State, String> {
        let drain_start = Instant::now();
        let (mut waiter, mut wine_error) = match waiter {
            Ok(waiter) => (Some(waiter), None),
            Err(error) => (None, Some(error)),
        };
        let mut stopped: Option<Instant> = None;
        let mut wine_stopped = false;
        loop {
            let now = Instant::now();
            if let Some(child) = waiter.as_mut() {
                match child.try_wait() {
                    Ok(None) => {}
                    Ok(Some(status)) => {
                        waiter = None;
                        if !status.success() {
                            wine_error.get_or_insert_with(|| format!("`wineserver -w` ended with {status}"));
                        }
                    }
                    Err(err) => {
                        wine_error.get_or_insert_with(|| format!("`wineserver -w` could not be waited for: {err}"));
                    }
                }
            }
            if state == State::Finished {
                if self.cancel_requested() {
                    state = State::Cancelled;
                } else if let Some(error) = &wine_error {
                    status!("Could not wait for the warm-up Wine prefix: {error}");
                    state = State::Failed(format!("Could not wait for the warm-up Wine prefix: {error}. See the runner log."));
                }
            }
            // A finished stage is done once Wine drained. Any other (failed, cancelled, or
            // its Wine wait failed, the prefix then stopped at least once) only once its group
            // is gone too, whenever `wineserver -w` exited.
            let done = waiter.is_none()
                && (state == State::Finished
                    || ((wine_error.is_none() || stopped.is_some()) && !group_exists(pgid)));
            if done {
                if let Some(error) = wine_error.as_ref().filter(|_| !wine_stopped) {
                    let why = format!(
                        "Wine shutdown could not be verified ({error}; no `wineserver -k` succeeded): the GPU lock at {} stays held",
                        lock.path.display()
                    );
                    lock.keep(&why);
                    status!("{why}.");
                    return Ok(State::Failed(format!("{why}. See the runner log.")));
                }
                return Ok(state);
            }
            match stopped {
                None if state != State::Finished || drain_start.elapsed() >= WINE_DRAIN_LIMIT => {
                    if state == State::Finished {
                        state = State::Failed("Wine cleanup timed out. See the runner log.".into());
                    }
                    let deadline = stop.start(now);
                    self.summary.state = State::Stopping;
                    self.summary.eta = None;
                    if let Err(err) = self.save() {
                        status!("Could not save runner status: {err}");
                    }
                    (stop.signal)(pgid, libc::SIGKILL);
                    wine_stopped |= stop_wine(WINE_KILL_LIMIT.min(deadline.saturating_duration_since(Instant::now())));
                    stopped = Some(now);
                }
                Some(_) if stop.deadline.is_some_and(|deadline| now >= deadline) => {
                    let mut left = vec![pgid];
                    if let Some(waiter) = &waiter {
                        // `wineserver -w` lasts as long as the prefix's wineserver
                        left.push(waiter.id());
                    }
                    lock.hold(&left);
                    status!(
                        "Processes of the stopped warm-up were still running {} s after it was stopped (process groups {left:?}).",
                        stop.limit.as_secs()
                    );
                    // Verified only by a `wineserver -w` that exited 0 or a `wineserver -k`
                    // that did. A `-w` still running proves nothing: it may exit later, and
                    // the Wine prefix's other processes are in none of those groups.
                    let wine_verified = wine_stopped || (waiter.is_none() && wine_error.is_none());
                    if !wine_verified {
                        let error = wine_error.as_deref().unwrap_or("`wineserver -w` still running at the deadline");
                        let why = format!(
                            "Wine shutdown could not be verified ({error}; no `wineserver -k` succeeded): the GPU lock at {} stays held",
                            lock.path.display()
                        );
                        lock.keep(&why);
                        status!("{why}.");
                    }
                    return Ok(survivors_state(stop.limit));
                }
                Some(last) if now.duration_since(last) >= stop.grace => {
                    (stop.signal)(pgid, libc::SIGKILL);
                    let left = stop.deadline.map_or(Duration::ZERO, |deadline| deadline.saturating_duration_since(Instant::now()));
                    wine_stopped |= stop_wine(WINE_KILL_LIMIT.min(left));
                    stopped = Some(now);
                }
                _ => {}
            }
            thread::sleep(POLL.min(stop.grace));
        }
    }

    /// Runs `command` in its own process group, recorded in a Warm's GPU `lock` as soon as it
    /// is spawned ([`GpuLock::record`]; unrecorded, the group is killed and the stage fails).
    /// Once the run is cancelled, its group is sent SIGTERM, a Warm's SIGKILL after
    /// `stop.grace` and again while it lasts; a group still there at `stop`'s deadline (its
    /// leader stuck, a Play's too, or a descendant) leaves the run failed
    /// ([`Outcome::survivors`]).
    fn monitor(
        &mut self,
        mut command: Command,
        log: &File,
        progress: &mut LogProgress,
        start: Instant,
        stop: &mut Stop,
        lock: Option<&mut GpuLock>,
    ) -> Result<Outcome, String> {
        command
            .stdin(Stdio::null())
            .stdout(log.try_clone().map_err(|e| e.to_string())?)
            .stderr(log.try_clone().map_err(|e| e.to_string())?)
            .process_group(0);
        // A Warm's stage is spawned under the lock's `spawning` marker and recorded before it
        // goes: a launcher that dies in between leaves the lock busy ([`GpuLock::spawn_recorded`]).
        let (mut child, recorded) = match lock {
            Some(lock) => {
                let (child, recorded) = lock
                    .spawn_recorded(&mut command)
                    .map_err(|e| format!("Could not start VIctory's process group: {e}"))?;
                (child, Some((recorded, lock)))
            }
            None => (command.spawn().map_err(|e| format!("Could not start VIctory: {e}"))?, None),
        };
        let pgid = child.id();
        if let Some((Err(error), lock)) = recorded {
            // no process of the stage may use the GPU without the lock naming its group
            let deadline = stop.start(Instant::now());
            if !kill_group(child, stop.signal, stop.grace, deadline) {
                lock.hold(&[pgid]);
            }
            return Err(format!("Could not record the stage's process group in the GPU lock: {error}"));
        }
        let mut stopped = None;
        loop {
            let now = Instant::now();
            let previous = self.summary.clone();
            let status = child
                .try_wait()
                .map_err(|e| format!("Could not wait for VIctory: {e}"))?;
            if self.kind() == Kind::Warm {
                progress.poll(now);
                self.summary.scan = progress.scan;
                self.summary.progress = progress.latest.map(|(_, sample)| sample);
                self.summary.eta = progress.eta(now);
            }
            if let Some(status) = status {
                // A cancelled group's leader may leave before a descendant that ignores
                // SIGTERM (an `xcrun metal` under the Direct MSL compile): the run reports
                // Cancelled only once none is left (`kill(-pgid, 0)` answers ESRCH), else it
                // fails ([`Outcome::survivors`]).
                let survivors = stopped.is_some_and(|stopped| {
                    status!("Waiting for the cancelled run's processes to exit.");
                    let deadline = stop.start(stopped);
                    let signal = stop.signal;
                    !reap(
                        || group_exists(pgid),
                        || signal(pgid, libc::SIGKILL),
                        stopped,
                        stop.grace,
                        deadline,
                    )
                });
                if survivors {
                    status!(
                        "Some processes of the cancelled run were still running {} s after it was cancelled.",
                        stop.limit.as_secs()
                    );
                }
                return Ok(Outcome {
                    status: Some(status),
                    cancelled: self.outcome_cancelled(status, stopped.is_some()),
                    survivors,
                    pgid,
                });
            }
            if self.cancel_requested() && stopped.is_none() {
                // The group first: nothing written to a closed stderr may delay it.
                (stop.signal)(pgid, libc::SIGTERM);
                stopped = Some(now);
                stop.start(now);
                status!("Cancelling VIctory.");
            }
            if let Some(when) = stopped {
                if stop.deadline.is_some_and(|deadline| now >= deadline) {
                    // the leader itself never left (stuck in the kernel, or a Play's runner
                    // that ignores SIGTERM)
                    status!(
                        "The cancelled run was still running {} s after it was cancelled.",
                        stop.limit.as_secs()
                    );
                    return Ok(Outcome {
                        status: None,
                        cancelled: true,
                        survivors: true,
                        pgid,
                    });
                }
                // a Play's runner gets SIGTERM alone, to save and clean up
                if self.kind() == Kind::Warm && now.duration_since(when) >= stop.grace {
                    (stop.signal)(pgid, libc::SIGKILL);
                }
            }
            self.summary.state = if stopped.is_some() {
                State::Stopping
            } else {
                State::Running
            };
            self.summary.elapsed = start.elapsed().as_secs();
            if self.summary != previous
                && let Err(error) = self.save()
            {
                status!("Could not save runner status: {error}");
            }
            thread::sleep(POLL.min(stop.grace));
        }
    }
}

/// Waits up to `limit` for `child` to exit, killing it after four fifths of it and polling for
/// it to be reaped until `limit`, never past: a child stuck in the kernel is left behind.
/// `Ok` only once it exited by itself with status 0 (`try_wait` answered a success); a
/// nonzero exit, a `try_wait` error or a timeout says why it did not.
fn wait_within(child: std::process::Child, limit: Duration) -> Result<(), String> {
    wait_within_with(child, limit, |child| {
        let _ = child.kill();
    })
}

/// [`wait_within`] with the kill given (tests give one that reaches nothing).
fn wait_within_with(
    mut child: std::process::Child,
    limit: Duration,
    kill: impl FnOnce(&mut std::process::Child),
) -> Result<(), String> {
    let begun = Instant::now();
    let mut answer = Ok(None);
    let _ = poll_until(begun + limit - limit / 5, || {
        answer = child.try_wait();
        !matches!(answer, Ok(None))
    });
    let why = match answer {
        Ok(Some(status)) if status.success() => return Ok(()),
        Ok(Some(status)) => return Err(format!("ended with {status}")),
        Ok(None) => format!("was still running after {} ms; stopped it", limit.as_millis()),
        Err(error) => format!("could not be waited for: {error}"),
    };
    kill(&mut child);
    let _ = poll_until(begun + limit, || !matches!(child.try_wait(), Ok(None)));
    Err(why)
}

/// Polls `done` every 20 ms (at most) until it answers true or `deadline` passes. Whether it did.
fn poll_until(deadline: Instant, mut done: impl FnMut() -> bool) -> bool {
    loop {
        if done() {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        thread::sleep(Duration::from_millis(20).min(deadline - now));
    }
}

/// SIGKILLs (`signal`) the process group `child` leads, again every `grace`, polling the leader
/// with `try_wait` until it is reaped and the group is gone (`kill(-pgid, 0)` answers ESRCH), or
/// `deadline` passes. Whether all of it is gone; never blocks past `deadline`.
fn kill_group(mut child: std::process::Child, signal: fn(u32, libc::c_int), grace: Duration, deadline: Instant) -> bool {
    let pgid = child.id();
    let mut reaped = false;
    let mut last_kill: Option<Instant> = None;
    poll_until(deadline, || {
        let now = Instant::now();
        if last_kill.is_none_or(|last| now.duration_since(last) >= grace) {
            signal(pgid, libc::SIGKILL);
            last_kill = Some(now);
        }
        reaped = reaped || !matches!(child.try_wait(), Ok(None));
        reaped && !group_exists(pgid)
    })
}

/// A run whose processes outlived [`Stop`]'s deadline.
fn survivors_state(limit: Duration) -> State {
    State::Failed(format!(
        "The stopped run's processes were still running {} s after it was stopped; the GPU lock stays held \
         until they are gone (see the runner log).",
        limit.as_secs()
    ))
}

struct Outcome {
    /// `None` when the group's leader itself outlived [`Stop`]'s deadline.
    status: Option<ExitStatus>,
    cancelled: bool,
    /// A process of the cancelled group (its leader, or a descendant) was still there at
    /// [`Stop`]'s deadline: the run failed, whatever the leader's status, and a Warm keeps its
    /// GPU lock for the group ([`GpuLock::hold`]).
    survivors: bool,
    /// The run's process group (its leader's pid).
    pgid: u32,
}

impl Outcome {
    /// [`Self::state`] of a stage that is not VIctory: its failure names `what`.
    fn state_of(self, what: &str) -> State {
        match self.status {
            Some(status) if !self.survivors && !self.cancelled && !status.success() => {
                State::Failed(format!("{what} ended with {status}. See the runner log."))
            }
            _ => self.state(),
        }
    }

    fn state(self) -> State {
        let status = match self.status {
            Some(status) if !self.survivors => status,
            _ => return survivors_state(KILL_LIMIT),
        };
        if self.cancelled {
            State::Cancelled
        } else if status.success() {
            State::Finished
        } else if status.code() == Some(87) {
            State::Failed("Another GPU worker is active. Try again after it finishes.".into())
        } else {
            State::Failed(format!("VIctory ended with {status}. See the runner log."))
        }
    }
}

/// The cancel marker `cancel_on_signals` writes.
static SIGNAL_CANCEL: std::sync::OnceLock<std::ffi::CString> = std::sync::OnceLock::new();

/// Set by the `cancel_on_signals` handler before it writes the marker, so a signal cancels
/// the run even where the marker cannot be made (a full volume, a removed run folder).
static SIGNAL_CANCELLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a signal `cancel_on_signals` caught cancels the run whose marker is `marker`.
fn signal_cancelled(marker: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    SIGNAL_CANCELLED.load(std::sync::atomic::Ordering::SeqCst)
        && SIGNAL_CANCEL
            .get()
            .is_some_and(|signalled| signalled.as_bytes() == marker.as_os_str().as_bytes())
}

/// `--play` runs its game in its own process group, out of reach of the terminal's
/// Ctrl-C. Ctrl-C, a closed terminal and a plain `kill` of the launcher instead write the
/// run's `cancel` marker, which the monitor answers with the same group SIGTERM as a
/// Cancel from the window, and the launcher exits once the game has.
fn cancel_on_signals(marker: &Path) -> io::Result<()> {
    use std::os::unix::ffi::OsStrExt;
    extern "C" fn on_signal(_: libc::c_int) {
        // A lock-free atomic store, `open` and `close` alone: all async-signal-safe. `errno`
        // is saved and restored around them so the interrupted thread's value survives.
        SIGNAL_CANCELLED.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(marker) = SIGNAL_CANCEL.get() {
            // SAFETY: `marker` is a NUL-terminated path that lives for the process, and
            // `__error` returns this thread's `errno` slot.
            unsafe {
                let errno = *libc::__error();
                let fd = libc::open(
                    marker.as_ptr(),
                    libc::O_WRONLY | libc::O_CREAT | libc::O_CLOEXEC,
                    0o644 as libc::c_uint,
                );
                if fd >= 0 {
                    libc::close(fd);
                }
                *libc::__error() = errno;
            }
        }
    }
    let path = std::ffi::CString::new(marker.as_os_str().as_bytes())
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    if SIGNAL_CANCEL.get_or_init(|| path.clone()) != &path {
        return Err(io::Error::other("Signals already cancel another run."));
    }
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        // SAFETY: a zeroed `sigaction` with an empty mask and a handler that only calls
        // async-signal-safe functions.
        let failed = unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
            action.sa_flags = libc::SA_RESTART;
            libc::sigemptyset(&mut action.sa_mask);
            libc::sigaction(signal, &action, std::ptr::null_mut()) != 0
        };
        if failed {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Whether `pgid` can name a process group of a worker's: above 1 and within `pid_t`.
/// `kill(-1, ..)` reaches every process this user may signal and `kill(0, ..)` this
/// launcher's own group, so 0 and 1 are never signalled nor probed as a group.
pub(crate) fn valid_pgid(pgid: u32) -> bool {
    pgid > 1 && pgid <= i32::MAX as u32
}

fn signal_group(pid: u32, signal: libc::c_int) {
    // process_group(0) gives this child and its descendants their own process group.
    if valid_pgid(pid) {
        unsafe { libc::kill(-(pid as libc::pid_t), signal) };
    }
}

/// Whether any process is left in the process group `pid` leads (or led): `kill(-pgid, 0)`
/// answers anything but ESRCH ([`answers_alive`]). Never for 0 or 1 ([`valid_pgid`]).
pub(crate) fn group_exists(pid: u32) -> bool {
    valid_pgid(pid) && answers_alive(kill_probe(-(pid as libc::pid_t)))
}

/// `kill(target, 0)`: a process (`target` above 0) or a process group (below 0) asked about,
/// nothing sent. The error it answered, if any.
pub(crate) fn kill_probe(target: libc::pid_t) -> io::Result<()> {
    // SAFETY: signal 0 sends nothing; it only checks that `target` can be signalled.
    if unsafe { libc::kill(target, 0) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Whether a [`kill_probe`] answer may name a live process or group: anything but ESRCH.
/// EPERM is one of another user's; any other error cannot prove it gone either.
pub(crate) fn answers_alive(answer: io::Result<()>) -> bool {
    !matches!(answer, Err(error) if error.raw_os_error() == Some(libc::ESRCH))
}

/// After the leader of a group exited, with SIGTERM sent to the group at `stopped`: waits
/// until the group is gone (`exists` is false: `kill(-pgid, 0)` answers ESRCH), sending it
/// SIGKILL (`kill`) once `grace` has passed since `stopped`, even though its leader is gone,
/// and again every `grace` after (a process forked meanwhile). Whether the group is gone;
/// `false` only when a process is still there at `deadline` (one stuck in the kernel).
fn reap(exists: impl Fn() -> bool, kill: impl Fn(), stopped: Instant, grace: Duration, deadline: Instant) -> bool {
    let mut last_kill: Option<Instant> = None;
    loop {
        if !exists() {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        if last_kill.map_or(now.duration_since(stopped) >= grace, |last| now.duration_since(last) >= grace) {
            kill();
            last_kill = Some(now);
        }
        thread::sleep(Duration::from_millis(20));
    }
}

/// Whether process `pid` may be alive: `kill(pid, 0)` answers anything but ESRCH
/// ([`answers_alive`]).
pub(crate) fn process_exists(pid: u32) -> bool {
    // A positive PID is required so the existence check never addresses a group.
    pid != 0 && pid <= i32::MAX as u32 && answers_alive(kill_probe(pid as libc::pid_t))
}

struct GpuLock {
    path: PathBuf,
    identity: (u64, u64),
    /// Kept past the drop ([`Self::hold`]).
    held: bool,
}

impl GpuLock {
    /// run-worker.sh's GPU lock folder, taken as a Play takes it: refused while its holder
    /// lives, a stale one removed first ([`crate::runtime::take_gpu_lock`]).
    fn acquire(path: PathBuf) -> Result<Self, String> {
        let identity = crate::runtime::take_gpu_lock(&path, "metalvi-launcher-warm")?;
        Ok(Self { path, identity, held: false })
    }

    /// Adds the process group `pgid` (a stage just spawned, or its `wineserver -w` wait) to the
    /// lock's `pgid` file before it may touch the GPU, so the lock holds while the group lasts
    /// even if this worker dies; groups recorded before and gone since are dropped.
    fn record(&mut self, pgid: u32) -> io::Result<()> {
        let mut recorded = crate::runtime::lock_pgids(&self.path);
        recorded.retain(|&old| group_exists(old));
        self.write_pgids(recorded, &[pgid])
    }

    /// Spawns `command` (in a process group of its own) and records its group ([`Self::record`])
    /// under a `spawning` marker, made before the spawn and removed only once the group is
    /// recorded: a launcher that dies between the two leaves it, and the lock busy until it is
    /// removed by hand ([`crate::runtime::gpu_lock_holder`]), so no later worker overlaps a stage
    /// the lock never named. `Err` with nothing started when the marker cannot be made or the
    /// spawn fails; with the record failed the marker stays until the caller has the group gone
    /// (this lock's drop) or holds the lock for it ([`Self::hold`]).
    fn spawn_recorded(&mut self, command: &mut Command) -> io::Result<(std::process::Child, io::Result<()>)> {
        let marker = self.path.join("spawning");
        fs::write(&marker, b"")?;
        let child = match command.spawn() {
            Ok(child) => child,
            Err(error) => {
                let _ = fs::remove_file(&marker);
                return Err(error);
            }
        };
        let recorded = self.record(child.id());
        if recorded.is_ok()
            && let Err(error) = fs::remove_file(&marker)
        {
            status!("The GPU lock's `spawning` marker could not be removed ({error}); it stays busy until removed by hand.");
        }
        Ok((child, recorded))
    }

    /// Leaves the lock in place when it drops: a process of the process groups `pgids` may
    /// still use the GPU ([`Outcome::survivors`]). They join its `pgid` file, so the lock
    /// holds while any of them lasts after this worker (its `pid`) exits, and reads stale once
    /// none does ([`crate::runtime::gpu_lock_holder`]). A group already there is never written
    /// again, so a full volume leaves the groups [`Self::record`] wrote in place.
    fn hold(&mut self, pgids: &[u32]) {
        self.held = true;
        let recorded = crate::runtime::lock_pgids(&self.path);
        if pgids.iter().all(|pgid| !valid_pgid(*pgid) || recorded.contains(pgid)) {
            return;
        }
        if let Err(error) = self.write_pgids(recorded, pgids) {
            let body: String = pgids.iter().map(|pgid| format!("{pgid}\n")).collect();
            status!("Could not record the surviving process groups {pgids:?} in the GPU lock: {error}");
            self.mark_held(&body);
        }
    }

    /// Leaves the lock in place for processes it cannot name (Wine's, once their shutdown
    /// could not be verified), with a `held` marker that says `why`.
    fn keep(&mut self, why: &str) {
        self.held = true;
        self.mark_held(&format!("{why}\n"));
    }

    /// Makes the lock read busy after this worker exits, until it is removed by hand
    /// ([`crate::runtime::gpu_lock_holder`]): a `held` marker, or where none can be written
    /// (a full volume, no inodes left, a read-only folder) its `pid` removed, which needs no
    /// new block: a folder without a `pid` is never stale. Where `pid` cannot be removed either
    /// (a folder this user may not write), it is overwritten in place, which needs no write to
    /// the folder: emptied, or saying `held`, it names no process and is never stale.
    fn mark_held(&self, body: &str) {
        self.mark_held_with(body, |held, body| fs::write(held, body));
    }

    /// [`Self::mark_held`], the marker written by `write` (tests give one that fails).
    fn mark_held_with(&self, body: &str, write: impl FnOnce(&Path, &str) -> io::Result<()>) {
        match write(&self.path.join("held"), body) {
            Ok(()) => status!("The GPU lock is kept with a `held` marker until it is removed by hand."),
            Err(marker) => {
                let pid = self.path.join("pid");
                let unpid = fs::remove_file(&pid).map(|()| "removed").or_else(|unlink| {
                    // truncated first: an emptied `pid` is busy even if the write then fails
                    OpenOptions::new()
                        .write(true)
                        .truncate(true)
                        .open(&pid)
                        .map(|mut file| {
                            let _ = file.write_all(b"held\n");
                            "overwritten"
                        })
                        .map_err(|overwrite| format!("{unlink}; nor overwritten: {overwrite}"))
                });
                status!(
                    "The GPU lock's `held` marker could not be written ({marker}); {}",
                    match unpid {
                        Ok(how) => format!("its `pid` was {how}, so it stays held until it is removed by hand"),
                        Err(error) => format!("nor could its `pid` be removed: {error}"),
                    }
                );
            }
        }
    }

    /// Replaces the `pgid` file with `recorded` and `added` through a renamed temporary file:
    /// a failed write leaves the file as it was, never truncated.
    fn write_pgids(&self, mut recorded: Vec<u32>, added: &[u32]) -> io::Result<()> {
        recorded.extend(added.iter().copied().filter(|&pgid| valid_pgid(pgid)));
        recorded.sort_unstable();
        recorded.dedup();
        let body: String = recorded.iter().map(|pgid| format!("{pgid}\n")).collect();
        let temporary = self.path.join("pgid.tmp");
        let written = fs::write(&temporary, body).and_then(|()| fs::rename(&temporary, self.path.join("pgid")));
        if written.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        written
    }
}

impl Drop for GpuLock {
    fn drop(&mut self) {
        if !self.held
            && fs::symlink_metadata(&self.path)
            .is_ok_and(|meta| self.identity == (meta.dev(), meta.ino()))
        {
            for file in ["worker", "pid", "pgid", "pgid.tmp", "spawning"] {
                let _ = fs::remove_file(self.path.join(file));
            }
            let _ = fs::remove_dir(&self.path);
        }
    }
}

struct LogProgress {
    scan: Option<ScanProgress>,
    reader: BufReader<File>,
    line: Vec<u8>,
    first_stable: Option<(Instant, Progress)>,
    latest: Option<(Instant, Progress)>,
}

impl LogProgress {
    fn open(path: &Path) -> io::Result<Self> {
        Ok(Self {
            scan: None,
            reader: BufReader::new(File::open(path)?),
            line: Vec::new(),
            first_stable: None,
            latest: None,
        })
    }

    fn poll(&mut self, now: Instant) {
        while let Ok(1..) = self.reader.read_until(b'\n', &mut self.line) {
            if self.line.last() != Some(&b'\n') {
                break;
            }
            let line = String::from_utf8_lossy(&self.line);
            if let Some(scan) = ScanProgress::parse(&line) {
                self.scan = Some(scan);
            } else if let Some(current) = Progress::parse(&line) {
                if current.scanning {
                    self.first_stable = None;
                } else if self
                    .first_stable
                    .is_none_or(|(_, first)| first.total != current.total)
                {
                    self.first_stable = Some((now, current));
                }
                self.latest = Some((now, current));
            }
            self.line.clear();
        }
    }

    fn eta(&self, now: Instant) -> Option<u64> {
        let (first_time, first) = self.first_stable?;
        let (last_time, last) = self.latest?;
        let observed = last_time.duration_since(first_time).as_secs_f64();
        let delta = last.done.checked_sub(first.done)?;
        let remaining = last.total - last.done;
        if observed < 3.0
            || delta == 0
            || remaining == 0
            || now.duration_since(last_time).as_secs() > 10
        {
            return None;
        }
        let rate = delta as f64 / observed;
        Some((remaining as f64 / rate).ceil() as u64)
    }
}

pub fn read_json<T: DeserializeOwned>(path: &Path) -> io::Result<T> {
    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}

pub fn write_json(path: &Path, value: &impl Serialize) -> io::Result<()> {
    let dir = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
    fs::create_dir_all(dir)?;
    let mut staged = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer_pretty(&mut staged, value)?;
    staged.flush()?;
    staged.persist(path)?;
    Ok(())
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[cfg(test)]
mod cancel_tests {
    use super::*;
    use std::os::unix::process::ExitStatusExt;

    /// W12-222b: the leader of a cancelled Warm stage (the Direct MSL compiler) exits at
    /// SIGTERM, a descendant that ignores it (an `xcrun metal`) does not: the group is SIGKILLed
    /// after the grace period even though its leader is gone, and the run waits for it to go.
    #[test]
    fn a_cancelled_group_outlives_no_term_resistant_descendant() {
        let mut leader = Command::new("/bin/sh")
            .args(["-c", "trap '' TERM; sleep 30 & echo started; exit 0"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .process_group(0)
            .spawn()
            .unwrap();
        let mut started = String::new();
        BufReader::new(leader.stdout.take().unwrap()).read_line(&mut started).unwrap();
        assert_eq!(started.trim(), "started");
        let pid = leader.id();
        let stopped = Instant::now();
        signal_group(pid, libc::SIGTERM);
        assert!(leader.wait().unwrap().success(), "the leader is gone");
        thread::sleep(Duration::from_millis(100));
        assert!(group_exists(pid), "the descendant ignored SIGTERM");
        assert!(reap_group(pid, stopped, Duration::from_millis(300)));
        assert!(!group_exists(pid));
        assert!(stopped.elapsed() >= Duration::from_millis(300), "SIGKILL only after the grace period");
        // a group already gone is reaped at once
        let mut quick = Command::new("/bin/sh").args(["-c", "exit 0"]).process_group(0).spawn().unwrap();
        let quick_pid = quick.id();
        quick.wait().unwrap();
        let begun = Instant::now();
        assert!(reap_group(quick_pid, begun, Duration::from_secs(5)));
        assert!(begun.elapsed() < Duration::from_secs(1));
    }

    /// The group of `pid`, SIGKILLed as a Warm stage's is ([`reap`]), with a 10 s deadline.
    fn reap_group(pid: u32, stopped: Instant, grace: Duration) -> bool {
        reap(
            || group_exists(pid),
            || signal_group(pid, libc::SIGKILL),
            stopped,
            grace,
            stopped + Duration::from_secs(10),
        )
    }

    /// A [`Stop`] with short waits whose signals reach no process: the run's processes
    /// outlive it as one stuck in the kernel would.
    fn stuck_stop() -> Stop {
        fn ignore(_: u32, _: libc::c_int) {}
        Stop {
            grace: Duration::from_millis(40),
            limit: Duration::from_millis(400),
            signal: ignore,
            deadline: None,
        }
    }

    /// `sleep 30` in a process group of its own, which it leads.
    fn sleeper() -> std::process::Child {
        Command::new("/bin/sleep")
            .arg("30")
            .stdin(Stdio::null())
            .process_group(0)
            .spawn()
            .unwrap()
    }

    fn end(mut child: std::process::Child) {
        signal_group(child.id(), libc::SIGKILL);
        let _ = child.wait();
    }

    fn warm_run(dir: PathBuf) -> Run {
        let mut run = play_run(dir);
        run.summary.kind = Kind::Warm;
        run
    }

    /// W12-222c: a descendant still there after SIGKILL (one stuck in the kernel) is SIGKILLed
    /// again while the wait lasts, and at the deadline the stage fails instead of reporting
    /// Cancelled, and a Warm keeps its GPU lock; once the group answers ESRCH it is Cancelled.
    #[test]
    fn a_survivor_of_sigkill_fails_the_run_and_keeps_the_gpu_lock() {
        use std::cell::Cell;
        let kills = Cell::new(0);
        let begun = Instant::now();
        let grace = Duration::from_millis(40);
        let deadline = begun + Duration::from_millis(240);
        assert!(!reap(|| true, || kills.set(kills.get() + 1), begun, grace, deadline));
        assert!(Instant::now() >= deadline);
        assert!(kills.get() >= 3, "SIGKILL again while it lasts: {}", kills.get());
        // gone after the second SIGKILL: reaped
        let (alive, kills) = (Cell::new(true), Cell::new(0));
        let kill = || {
            kills.set(kills.get() + 1);
            alive.set(kills.get() < 2);
        };
        let now = Instant::now();
        assert!(reap(|| alive.get(), kill, now, grace, now + Duration::from_secs(10)));
        assert_eq!(kills.get(), 2);

        let killed = ExitStatus::from_raw(libc::SIGKILL);
        let outcome = |survivors| Outcome { status: Some(killed), cancelled: true, survivors, pgid: 7 };
        assert_eq!(outcome(false).state(), State::Cancelled);
        assert_eq!(outcome(false).state_of("compile_dmsl_air.py"), State::Cancelled);
        let stuck = || Outcome { status: None, cancelled: true, survivors: true, pgid: 7 };
        for state in [
            outcome(true).state(),
            outcome(true).state_of("compile_dmsl_air.py"),
            stuck().state(),
            stuck().state_of("compile_dmsl_air.py"),
        ] {
            let State::Failed(message) = state else { panic!("{state:?}") };
            assert!(message.contains("still running") && message.contains("GPU lock stays held"), "{message}");
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("gpu.lock");
        drop(GpuLock::acquire(path.clone()).unwrap());
        assert!(!path.exists(), "released");
        let mut lock = GpuLock::acquire(path.clone()).unwrap();
        lock.hold(&[7, 9]);
        lock.hold(&[7]);
        drop(lock);
        assert!(path.join("pid").exists(), "held past the drop");
        assert_eq!(crate::runtime::lock_pgids(&path), [7, 9]);
        assert!(GpuLock::acquire(path).is_err(), "no other worker takes it while this one lives");
    }

    /// W12-222d: the 30 s deadline starts at the cancel, so a group leader that never exits
    /// (stuck in the kernel; here, signals that reach nothing) ends the monitor at the
    /// deadline with the run failed and its group named, instead of SIGKILLing forever.
    #[test]
    fn a_stuck_leader_fails_the_cancelled_run_at_the_deadline() {
        let dir = tempfile::tempdir().unwrap();
        let mut run = warm_run(dir.path().to_path_buf());
        run.cancel().unwrap();
        let log_path = run.log();
        let log = File::create(&log_path).unwrap();
        let mut progress = LogProgress::open(&log_path).unwrap();
        let mut command = Command::new("/bin/sleep");
        command.arg("30");
        let mut stop = stuck_stop();
        let begun = Instant::now();
        let outcome = run.monitor(command, &log, &mut progress, begun, &mut stop, None).unwrap();
        let waited = begun.elapsed();
        let pgid = outcome.pgid;
        let alive = group_exists(pgid);
        signal_group(pgid, libc::SIGKILL);
        assert!(alive, "the leader never got a signal");
        assert!(outcome.survivors && outcome.status.is_none());
        assert!(waited >= stop.limit && waited < Duration::from_secs(5), "{waited:?}");
        assert!(stop.deadline.is_some_and(|deadline| deadline <= begun + stop.limit + POLL));
        let State::Failed(message) = outcome.state() else { panic!() };
        assert!(message.contains("GPU lock stays held"), "{message}");
        // reap the zombie
        unsafe { libc::waitpid(pgid as libc::pid_t, std::ptr::null_mut(), 0) };
    }

    /// W12-222d: a Wine process of a stopped Warm stage that outlives `wineserver -k` is
    /// stopped again (`wineserver -k`, SIGKILL to its group) every grace, and at the deadline
    /// the run fails and the GPU lock is kept for its group and the `wineserver -w` wait;
    /// once both are gone (ESRCH) the drain returns the stage's own state.
    #[test]
    fn a_wine_survivor_fails_the_drain_at_the_deadline_and_holds_its_groups() {
        use std::cell::Cell;
        let dir = tempfile::tempdir().unwrap();
        let mut run = warm_run(dir.path().to_path_buf());
        let lock_path = dir.path().join("gpu.lock");
        let mut lock = GpuLock::acquire(lock_path.clone()).unwrap();
        let (victim, drain) = (sleeper(), sleeper());
        let (victim_pgid, drain_pgid) = (victim.id(), drain.id());
        let stops = Cell::new(0);
        let mut stop = stuck_stop();
        let begun = Instant::now();
        let state = run
            .drain(Ok(drain), State::Failed("boom".into()), victim_pgid, &mut lock, &mut stop, |_| {
                stops.set(stops.get() + 1);
                true
            })
            .unwrap();
        let waited = begun.elapsed();
        let recorded = crate::runtime::lock_pgids(&lock_path);
        end(victim);
        signal_group(drain_pgid, libc::SIGKILL);
        unsafe { libc::waitpid(drain_pgid as libc::pid_t, std::ptr::null_mut(), 0) };
        let State::Failed(message) = state else { panic!("{state:?}") };
        assert!(message.contains("GPU lock stays held"), "{message}");
        assert!(waited >= stop.limit && waited < Duration::from_secs(5), "{waited:?}");
        assert!(stops.get() >= 3, "wineserver -k again while it lasts: {}", stops.get());
        let mut expected = vec![victim_pgid, drain_pgid];
        expected.sort_unstable();
        assert_eq!(recorded, expected);
        drop(lock);
        assert!(lock_path.exists(), "held past the drop");

        // the drain done and the group gone: the stage's state, the lock released
        let mut lock = GpuLock::acquire(dir.path().join("other.lock")).unwrap();
        let mut gone = Command::new("/bin/sh").args(["-c", "exit 0"]).process_group(0).spawn().unwrap();
        let gone_pgid = gone.id();
        gone.wait().unwrap();
        let quick = Command::new("/bin/sh").args(["-c", "exit 0"]).spawn().unwrap();
        let state = run
            .drain(Ok(quick), State::Failed("boom".into()), gone_pgid, &mut lock, &mut stuck_stop(), |_| true)
            .unwrap();
        assert_eq!(state, State::Failed("boom".into()));
        drop(lock);
        assert!(!dir.path().join("other.lock").exists());
    }

    /// W12-222d: a lock kept for a surviving process group stays live after its worker's pid
    /// exits, for as long as the group lasts; a Warm refuses it naming the group, and once the
    /// pid and every group are gone (ESRCH) a Warm removes it as stale and takes the GPU.
    #[test]
    fn a_warm_waits_for_a_held_locks_process_group_then_reclaims_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("gpu.lock");
        let mut exited = Command::new("/usr/bin/true").spawn().unwrap();
        let dead_pid = exited.id();
        exited.wait().unwrap();
        let survivor = sleeper();
        let pgid = survivor.id();
        fs::create_dir(&path).unwrap();
        fs::write(path.join("pid"), format!("{dead_pid}\n")).unwrap();
        fs::write(path.join("worker"), "metalvi-launcher-warm\n").unwrap();
        fs::write(path.join("pgid"), format!("{pgid}\n")).unwrap();
        let refused = GpuLock::acquire(path.clone()).err().unwrap();
        assert!(refused.contains(&format!("process group {pgid} still running")), "{refused}");
        assert!(path.join("pgid").exists(), "a live lock is left alone");

        end(survivor);
        assert!(!group_exists(pgid));
        let lock = GpuLock::acquire(path.clone()).unwrap();
        assert!(!path.join("pgid").exists(), "the stale lock was removed");
        assert_eq!(
            fs::read_to_string(path.join("pid")).unwrap().trim(),
            std::process::id().to_string()
        );
        drop(lock);
        assert!(!path.exists());
        assert_eq!(lock_dir_leftovers(dir.path()), [] as [String; 0], "no folder renamed aside is left");
    }

    /// What is beside the GPU locks in `dir` but their turn files (`<lock>.flock`).
    fn lock_dir_leftovers(dir: &Path) -> Vec<String> {
        fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| !name.ends_with(".flock"))
            .collect()
    }

    /// A GPU lock folder at `path` left by a worker that died (its `pid` gone), with `pgid`.
    fn dead_lock(path: &Path, pgid: &str) {
        let mut exited = Command::new("/usr/bin/true").spawn().unwrap();
        let dead_pid = exited.id();
        exited.wait().unwrap();
        fs::create_dir(path).unwrap();
        fs::write(path.join("pid"), format!("{dead_pid}\n")).unwrap();
        fs::write(path.join("worker"), "metalvi-launcher-warm\n").unwrap();
        fs::write(path.join("pgid"), pgid).unwrap();
    }

    /// W12-222e: launchers judge, reclaim and take the GPU lock one at a time (a `flock` on
    /// `<lock>.flock`): of many Warms racing for one stale lock exactly one takes it, none
    /// renames the winner's live lock aside, and nothing is left beside it.
    #[test]
    fn racing_reclaimers_never_both_take_nor_displace_the_gpu_lock() {
        use std::os::unix::fs::MetadataExt;
        for _ in 0..40 {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("gpu.lock");
            dead_lock(&path, "");
            let gate = std::sync::Barrier::new(8);
            let taken: Vec<_> = thread::scope(|scope| {
                let racers: Vec<_> = (0..8)
                    .map(|_| scope.spawn(|| {
                        gate.wait();
                        GpuLock::acquire(path.clone())
                    }))
                    .collect();
                racers.into_iter().map(|racer| racer.join().unwrap()).collect()
            });
            let winners: Vec<_> = taken.iter().filter_map(|taken| taken.as_ref().ok()).collect();
            assert_eq!(winners.len(), 1, "{:?}", taken.iter().map(|t| t.as_ref().err()).collect::<Vec<_>>());
            let meta = fs::symlink_metadata(&path).unwrap();
            assert_eq!(winners[0].identity, (meta.dev(), meta.ino()), "the winner's lock is still in place");
            assert_eq!(fs::read_to_string(path.join("pid")).unwrap().trim(), std::process::id().to_string());
            assert_eq!(lock_dir_leftovers(dir.path()), ["gpu.lock"]);
            drop(taken);
            assert!(!path.exists());
        }
        // a launcher's turn holds every other one off until it ends
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("gpu.lock");
        let turn = crate::runtime::GpuLockTurn::wait(&path).unwrap();
        let (done, waited) = std::sync::mpsc::channel();
        let claimer = {
            let path = path.clone();
            thread::spawn(move || done.send(crate::runtime::claim_gpu_lock(&path)).unwrap())
        };
        assert!(waited.recv_timeout(Duration::from_millis(300)).is_err(), "no claim during another's turn");
        drop(turn);
        assert_eq!(waited.recv_timeout(Duration::from_secs(5)).unwrap(), Ok(()));
        claimer.join().unwrap();
    }

    /// W12-222e: 0 and 1 never name a process group: `kill(-1, 0)` would ask about every
    /// process this user may signal, so no group 0 or 1 is ever probed, signalled or recorded.
    /// W12-222g: a lock whose `pgid` says one (its `pid` gone) is busy, not stale: a record
    /// this launcher never writes cannot prove its groups gone.
    #[test]
    fn pgid_one_is_never_probed_nor_recorded() {
        assert!(!valid_pgid(0) && !valid_pgid(1) && valid_pgid(2));
        assert!(!valid_pgid(i32::MAX as u32 + 1) && valid_pgid(i32::MAX as u32));
        assert!(!group_exists(1) && !group_exists(0));
        // a no-op: signalled, group 1 would be every process of this user, this test included
        signal_group(1, libc::SIGTERM);
        signal_group(0, libc::SIGTERM);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("gpu.lock");
        dead_lock(&path, "1\n0\n-1\n4294967295\n");
        assert!(crate::runtime::lock_pgids(&path).is_empty());
        let crate::runtime::GpuLockHolder::Busy(holder) = crate::runtime::gpu_lock_holder(&path) else { panic!() };
        assert!(holder.contains("not a process group"), "{holder}");
        fs::write(path.join("pgid"), "").unwrap();
        assert_eq!(crate::runtime::gpu_lock_holder(&path), crate::runtime::GpuLockHolder::Stale);
        let mut lock = GpuLock::acquire(path.clone()).unwrap();
        lock.hold(&[0, 1]);
        assert!(!path.join("pgid").exists(), "no group 0 or 1 recorded");
        lock.record(1).unwrap();
        assert_eq!(fs::read_to_string(path.join("pgid")).unwrap(), "");
    }

    /// W12-222e: a Warm stage's process group is in the GPU lock's `pgid` while the stage runs,
    /// so a worker that dies mid-stage leaves a lock that holds while the stage's group lasts.
    /// Unrecorded (here, a lock folder this user cannot write; a full volume alike), the stage
    /// is killed at once and fails; and a group that cannot be added later never costs the
    /// groups already recorded.
    #[test]
    fn a_warm_stage_is_recorded_in_the_gpu_lock_before_it_runs() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let mut run = warm_run(dir.path().to_path_buf());
        let log_path = run.log();
        let log = File::create(&log_path).unwrap();
        let mut progress = LogProgress::open(&log_path).unwrap();
        let path = dir.path().join("gpu.lock");
        let mut lock = GpuLock::acquire(path.clone()).unwrap();
        let seen = dir.path().join("seen");
        let mut command = Command::new("/bin/sh");
        command.arg("-c").arg(format!("sleep 0.3; cat '{}' > '{}'", path.join("pgid").display(), seen.display()));
        let outcome = run
            .monitor(command, &log, &mut progress, Instant::now(), &mut Stop::default(), Some(&mut lock))
            .unwrap();
        let pgid = outcome.pgid;
        assert_eq!(outcome.state(), State::Finished);
        assert_eq!(fs::read_to_string(&seen).unwrap(), format!("{pgid}\n"));

        // the next stage's group replaces the one gone
        let next = sleeper();
        lock.record(next.id()).unwrap();
        assert_eq!(crate::runtime::lock_pgids(&path), [next.id()]);
        fs::set_permissions(&path, fs::Permissions::from_mode(0o500)).unwrap();
        let unwritable = fs::write(path.join("probe"), "").is_err();
        if unwritable {
            lock.hold(&[next.id() + 1]);
            assert_eq!(crate::runtime::lock_pgids(&path), [next.id()], "the recorded group is kept");
            let mut command = Command::new("/bin/sleep");
            command.arg("30");
            let begun = Instant::now();
            let failed = run.monitor(command, &log, &mut progress, begun, &mut Stop::default(), Some(&mut lock));
            assert!(failed.is_err_and(|error| error.contains("process group")));
            assert!(begun.elapsed() < Duration::from_secs(5), "the stage was killed, not waited for");
        }
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        end(next);
        assert!(unwritable, "the lock folder was writable (running as root?)");
    }

    /// W12-222e: `wineserver -k` runs at most its limit, never past the stop's deadline: a
    /// stuck one is killed, and the drain goes on signalling and ends at the deadline.
    #[test]
    fn a_stuck_wineserver_kill_never_holds_up_the_drain() {
        let stuck = sleeper();
        let begun = Instant::now();
        assert!(wait_within(stuck, Duration::from_millis(100)).is_err_and(|why| why.contains("still running")));
        assert!(begun.elapsed() < Duration::from_secs(2));
        let quick = Command::new("/bin/sh").args(["-c", "exit 0"]).spawn().unwrap();
        assert_eq!(wait_within(quick, Duration::from_secs(5)), Ok(()));

        let dir = tempfile::tempdir().unwrap();
        let mut run = warm_run(dir.path().to_path_buf());
        let mut lock = GpuLock::acquire(dir.path().join("gpu.lock")).unwrap();
        let (victim, drain) = (sleeper(), sleeper());
        let (victim_pgid, drain_pgid) = (victim.id(), drain.id());
        let mut stop = stuck_stop();
        let limits = std::cell::RefCell::new(Vec::new());
        let begun = Instant::now();
        let state = run
            .drain(Ok(drain), State::Failed("boom".into()), victim_pgid, &mut lock, &mut stop, |limit| {
                limits.borrow_mut().push(limit);
                // as long as it may: a `wineserver -k` that hangs
                thread::sleep(limit);
                false
            })
            .unwrap();
        let waited = begun.elapsed();
        end(victim);
        signal_group(drain_pgid, libc::SIGKILL);
        unsafe { libc::waitpid(drain_pgid as libc::pid_t, std::ptr::null_mut(), 0) };
        assert!(matches!(state, State::Failed(ref message) if message.contains("GPU lock stays held")), "{state:?}");
        assert!(waited >= stop.limit && waited < stop.limit + Duration::from_millis(600), "{waited:?}");
        // the first one already given what was left of the deadline
        let limits = limits.into_inner();
        assert!(!limits.is_empty(), "{limits:?}");
        assert!(limits.iter().all(|&limit| limit <= stop.limit && limit <= WINE_KILL_LIMIT), "{limits:?}");
    }

    /// W12-222e: a Play whose runner never exits after its cancel (SIGTERM ignored) ends the
    /// monitor at the 30 s deadline as a Warm does, failed with its group named, instead of
    /// polling forever; a Play's runner still gets SIGTERM alone, never SIGKILL.
    #[test]
    fn a_stuck_play_ends_the_monitor_at_the_deadline() {
        static KILLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        fn count(_: u32, signal: libc::c_int) {
            if signal == libc::SIGKILL {
                KILLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let mut run = play_run(dir.path().to_path_buf());
        run.cancel().unwrap();
        let log_path = run.log();
        let log = File::create(&log_path).unwrap();
        let mut progress = LogProgress::open(&log_path).unwrap();
        let mut command = Command::new("/bin/sleep");
        command.arg("30");
        let mut stop = Stop { signal: count, ..stuck_stop() };
        let begun = Instant::now();
        let outcome = run.monitor(command, &log, &mut progress, begun, &mut stop, None).unwrap();
        let waited = begun.elapsed();
        signal_group(outcome.pgid, libc::SIGKILL);
        unsafe { libc::waitpid(outcome.pgid as libc::pid_t, std::ptr::null_mut(), 0) };
        assert!(outcome.survivors && outcome.status.is_none());
        assert!(waited >= stop.limit && waited < Duration::from_secs(5), "{waited:?}");
        assert_eq!(KILLS.load(std::sync::atomic::Ordering::SeqCst), 0, "a Play's runner is never SIGKILLed");
        assert!(matches!(outcome.state(), State::Failed(_)));
    }

    /// W12-222e: a stage that failed while a process of its group lives on is stopped even when
    /// `wineserver -w` was gone first: its group is SIGKILLed until it goes and the lock is
    /// released then, or, still there at the deadline, the run fails and the lock stays held for
    /// the group; never released while it lives.
    #[test]
    fn a_failed_stages_survivor_is_stopped_after_wine_drained() {
        let dir = tempfile::tempdir().unwrap();
        let mut run = warm_run(dir.path().to_path_buf());
        let path = dir.path().join("gpu.lock");
        let drained = || exited_with(0);
        // signals that work: the survivor is killed, then the stage's own state
        let mut lock = GpuLock::acquire(path.clone()).unwrap();
        let pgid = orphan();
        let mut stop = Stop { grace: Duration::from_millis(40), limit: Duration::from_secs(10), ..Stop::default() };
        let state = run
            .drain(Ok(drained()), State::Failed("boom".into()), pgid, &mut lock, &mut stop, |_| true)
            .unwrap();
        let alive = group_exists(pgid);
        signal_group(pgid, libc::SIGKILL);
        assert_eq!(state, State::Failed("boom".into()));
        assert!(!alive, "the survivor was killed before the drain returned");
        assert!(stop.deadline.is_some(), "stopped");
        drop(lock);
        assert!(!path.exists(), "released once the group is gone");

        // a cancelled stage alike, its survivor outliving the deadline: failed, the lock held
        let mut lock = GpuLock::acquire(path.clone()).unwrap();
        let pgid = orphan();
        let mut stop = stuck_stop();
        let state = run
            .drain(Ok(drained()), State::Cancelled, pgid, &mut lock, &mut stop, |_| true)
            .unwrap();
        let alive = group_exists(pgid);
        signal_group(pgid, libc::SIGKILL);
        assert!(alive);
        assert!(matches!(state, State::Failed(ref message) if message.contains("GPU lock stays held")), "{state:?}");
        assert_eq!(crate::runtime::lock_pgids(&path), [pgid]);
        drop(lock);
        assert!(path.exists(), "held past the drop");
    }

    /// A child that already exited with `code` (a `wineserver -w` that is done).
    fn exited_with(code: i32) -> std::process::Child {
        let mut quick = Command::new("/bin/sh").arg("-c").arg(format!("exit {code}")).spawn().unwrap();
        quick.wait().unwrap();
        quick
    }

    /// A `sleep 30` left alone in a group whose leader exited (as a stage's descendant is): not
    /// this test's child, so it is reaped once killed and the group answers ESRCH.
    fn orphan() -> u32 {
        let mut leader = Command::new("/bin/sh")
            .args(["-c", "sleep 30 & echo started"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .process_group(0)
            .spawn()
            .unwrap();
        let mut started = String::new();
        BufReader::new(leader.stdout.take().unwrap()).read_line(&mut started).unwrap();
        leader.wait().unwrap();
        leader.id()
    }

    /// A [`Stop`] whose SIGKILLs work, with a short grace.
    fn working_stop() -> Stop {
        Stop { grace: Duration::from_millis(40), limit: Duration::from_secs(10), ..Stop::default() }
    }

    /// W12-222f: `wineserver -w` that exits nonzero, or that could not be started, fails the
    /// drain, and the drain still stops the stage's surviving group: killed, it returns once the
    /// group is gone and the lock is released; outliving the deadline, the lock stays held for it.
    #[test]
    fn a_failed_wine_wait_still_stops_the_stages_group() {
        let dir = tempfile::tempdir().unwrap();
        let mut run = warm_run(dir.path().to_path_buf());
        let path = dir.path().join("gpu.lock");
        let waits: [fn() -> Result<std::process::Child, String>; 2] = [
            || Ok(exited_with(3)),
            || Err("`wineserver -w` could not be started: No such file or directory".into()),
        ];
        for wait in waits {
            let mut lock = GpuLock::acquire(path.clone()).unwrap();
            let pgid = orphan();
            let stops = std::cell::Cell::new(0);
            let mut stop = working_stop();
            let state = run
                .drain(wait(), State::Finished, pgid, &mut lock, &mut stop, |_| {
                    stops.set(stops.get() + 1);
                    true
                })
                .unwrap();
            let alive = group_exists(pgid);
            signal_group(pgid, libc::SIGKILL);
            assert!(!alive, "the stage's group was gone before the drain returned");
            assert!(
                matches!(state, State::Failed(ref message) if message.contains("Could not wait for the warm-up Wine prefix")),
                "{state:?}"
            );
            assert!(stops.get() >= 1, "the Wine prefix was stopped");
            drop(lock);
            assert!(!path.exists(), "released once the group is gone");

            // the group outlives the deadline: failed, the lock held for it
            let mut lock = GpuLock::acquire(path.clone()).unwrap();
            let pgid = orphan();
            let mut stop = stuck_stop();
            let begun = Instant::now();
            let state = run.drain(wait(), State::Finished, pgid, &mut lock, &mut stop, |_| true).unwrap();
            let waited = begun.elapsed();
            let alive = group_exists(pgid);
            signal_group(pgid, libc::SIGKILL);
            assert!(alive);
            assert!(matches!(state, State::Failed(ref message) if message.contains("GPU lock stays held")), "{state:?}");
            assert!(waited >= stop.limit && waited < Duration::from_secs(5), "{waited:?}");
            assert_eq!(crate::runtime::lock_pgids(&path), [pgid]);
            drop(lock);
            assert!(path.exists(), "held past the drop");
            fs::remove_dir_all(&path).unwrap();
        }
    }

    /// W12-222f: a `wineserver -w` wait whose group cannot be recorded in the GPU lock (here its
    /// `pgid.tmp` is a folder) is killed at once and fails the drain, which stops the stage's group;
    /// the groups that cannot be recorded leave a `held` marker that keeps the lock live.
    #[test]
    fn an_unrecorded_wine_wait_is_killed_and_fails_the_drain() {
        let dir = tempfile::tempdir().unwrap();
        let mut run = warm_run(dir.path().to_path_buf());
        let path = dir.path().join("gpu.lock");
        let mut lock = GpuLock::acquire(path.clone()).unwrap();
        fs::create_dir(path.join("pgid.tmp")).unwrap();
        let waiter = sleeper();
        let waiter_pgid = waiter.id();
        let mut stop = working_stop();
        let begun = Instant::now();
        let recorded = lock.record(waiter_pgid);
        let waited = Run::record_waiter(waiter, recorded, &mut lock, &mut stop);
        assert!(waited.as_ref().is_err_and(|error| error.contains("could not be recorded")), "{:?}", waited.as_ref().err());
        assert!(!group_exists(waiter_pgid), "the unrecorded wait was killed");
        assert!(begun.elapsed() < Duration::from_secs(2));
        let pgid = orphan();
        let state = run.drain(waited, State::Finished, pgid, &mut lock, &mut stop, |_| true).unwrap();
        let alive = group_exists(pgid);
        signal_group(pgid, libc::SIGKILL);
        assert!(!alive);
        assert!(matches!(state, State::Failed(ref message) if message.contains("could not be recorded")), "{state:?}");

        // a group that cannot be recorded nor killed: `held`, live after this worker
        lock.hold(&[pgid]);
        assert_eq!(fs::read_to_string(path.join("held")).unwrap(), format!("{pgid}\n"));
        drop(lock);
        fs::remove_dir(path.join("pgid.tmp")).unwrap();
        fs::write(path.join("pid"), "999999999\n").unwrap();
        let crate::runtime::GpuLockHolder::Busy(holder) = crate::runtime::gpu_lock_holder(&path) else { panic!() };
        assert!(holder.contains("could not record"), "{holder}");
    }

    /// W12-222f: the two waits left after a SIGKILL poll `try_wait` against a deadline: a stage
    /// whose group cannot be recorded and whose leader never dies (signals that reach nothing, so
    /// `try_wait` answers `Ok(None)` throughout) ends the monitor at `stop`'s deadline, its lock
    /// held; a `wineserver -k` whose kill reaches nothing ends `wait_within` within its limit.
    #[test]
    fn waits_after_sigkill_never_pass_their_deadline() {
        let dir = tempfile::tempdir().unwrap();
        let mut run = warm_run(dir.path().to_path_buf());
        let log_path = run.log();
        let log = File::create(&log_path).unwrap();
        let mut progress = LogProgress::open(&log_path).unwrap();
        let path = dir.path().join("gpu.lock");
        let mut lock = GpuLock::acquire(path.clone()).unwrap();
        fs::create_dir(path.join("pgid.tmp")).unwrap();
        let mut command = Command::new("/bin/sleep");
        command.arg("30");
        let mut stop = stuck_stop();
        let begun = Instant::now();
        let failed = run.monitor(command, &log, &mut progress, begun, &mut stop, Some(&mut lock));
        let waited = begun.elapsed();
        let held = fs::read_to_string(path.join("held")).unwrap_or_default();
        let pgid: u32 = held.trim().parse().unwrap();
        signal_group(pgid, libc::SIGKILL);
        unsafe { libc::waitpid(pgid as libc::pid_t, std::ptr::null_mut(), 0) };
        assert!(failed.is_err_and(|error| error.contains("process group")));
        assert!(waited >= stop.limit && waited < stop.limit + Duration::from_millis(500), "{waited:?}");
        assert!(lock.held, "the lock stays held for the group");

        let stuck = sleeper();
        let stuck_pgid = stuck.id();
        let begun = Instant::now();
        assert!(wait_within_with(stuck, Duration::from_millis(300), |_| {}).is_err());
        let waited = begun.elapsed();
        signal_group(stuck_pgid, libc::SIGKILL);
        unsafe { libc::waitpid(stuck_pgid as libc::pid_t, std::ptr::null_mut(), 0) };
        assert!(waited >= Duration::from_millis(300) && waited < Duration::from_millis(500), "{waited:?}");
    }

    /// W12-222f: a cancel that came while the last stage finished: the Wine wait done and the
    /// stage's group gone, the drain still reports Cancelled, never Finished, so no warm stamp is
    /// written after it.
    #[test]
    fn a_pending_cancel_never_drains_to_finished() {
        let dir = tempfile::tempdir().unwrap();
        let mut run = warm_run(dir.path().to_path_buf());
        run.cancel().unwrap();
        let mut lock = GpuLock::acquire(dir.path().join("gpu.lock")).unwrap();
        let mut gone = Command::new("/bin/sh").args(["-c", "exit 0"]).process_group(0).spawn().unwrap();
        let gone_pgid = gone.id();
        gone.wait().unwrap();
        let stops = std::cell::Cell::new(0);
        let state = run
            .drain(Ok(exited_with(0)), State::Finished, gone_pgid, &mut lock, &mut working_stop(), |_| {
                stops.set(stops.get() + 1);
                true
            })
            .unwrap();
        assert_eq!(state, State::Cancelled);
        assert_eq!(stops.get(), 0, "nothing was left to stop");
        drop(lock);
        assert!(!dir.path().join("gpu.lock").exists());
    }

    /// W12-222g: a lock that can record neither its groups nor a `held` marker (a full volume,
    /// no inodes left) has its `pid` removed, which needs no new block: it reads busy, never
    /// stale, for every later Play or Warm, whatever its age, until it is removed by hand.
    #[test]
    fn a_lock_that_cannot_be_marked_held_loses_its_pid_and_stays_busy() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("gpu.lock");
        let mut lock = GpuLock::acquire(path.clone()).unwrap();
        lock.held = true;
        lock.mark_held_with("7\n", |_, _| Err(io::Error::from(io::ErrorKind::StorageFull)));
        assert!(!path.join("pid").exists(), "its pid was removed");
        assert!(!path.join("held").exists());
        drop(lock);
        assert!(path.is_dir(), "held past the drop");
        File::open(&path)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - Duration::from_secs(3600))
            .unwrap();
        let crate::runtime::GpuLockHolder::Busy(holder) = crate::runtime::gpu_lock_holder(&path) else { panic!() };
        assert!(holder.contains("no `pid`"), "{holder}");
        assert!(crate::runtime::claim_gpu_lock(&path).is_err());
        assert!(GpuLock::acquire(path.clone()).is_err());
        assert!(path.is_dir(), "never reclaimed");

        // `hold` takes that way once `pgid` cannot be replaced (`pgid.tmp` a folder) and the
        // marker is refused too (here a folder where `held` goes, so the write fails)
        let other = dir.path().join("other.lock");
        let mut lock = GpuLock::acquire(other.clone()).unwrap();
        fs::create_dir(other.join("pgid.tmp")).unwrap();
        lock.hold(&[7]);
        assert!(other.join("held").is_file(), "a `held` marker where it can be written");
        fs::remove_file(other.join("held")).unwrap();
        fs::create_dir(other.join("held")).unwrap();
        lock.hold(&[8]);
        assert!(!other.join("pid").exists(), "its pid was removed");
        drop(lock);
        for leftover in ["held", "pgid.tmp"] {
            fs::remove_dir(other.join(leftover)).unwrap();
        }
        assert!(matches!(crate::runtime::gpu_lock_holder(&other), crate::runtime::GpuLockHolder::Busy(_)));
    }

    /// W12-222g: `wineserver -w` failed and no `wineserver -k` could run: once the stage's group
    /// is gone nothing shows the prefix's other processes gone, so the drain fails and the GPU
    /// lock stays held (busy after this worker's `pid` is gone); a `wineserver -k` that ran
    /// releases it.
    #[test]
    fn an_unverified_wine_shutdown_fails_the_drain_and_holds_the_gpu_lock() {
        let dir = tempfile::tempdir().unwrap();
        let mut run = warm_run(dir.path().to_path_buf());
        let path = dir.path().join("gpu.lock");
        let waits: [fn() -> Result<std::process::Child, String>; 2] = [
            || Ok(exited_with(3)),
            || Err("`wineserver -w` could not be started: No such file or directory".into()),
        ];
        let mut gone = Command::new("/usr/bin/true").spawn().unwrap();
        let gone_pid = gone.id();
        gone.wait().unwrap();
        for wait in waits {
            let mut lock = GpuLock::acquire(path.clone()).unwrap();
            let pgid = orphan();
            let kills = std::cell::Cell::new(0);
            let state = run
                .drain(wait(), State::Finished, pgid, &mut lock, &mut working_stop(), |_| {
                    kills.set(kills.get() + 1);
                    false
                })
                .unwrap();
            let alive = group_exists(pgid);
            signal_group(pgid, libc::SIGKILL);
            assert!(!alive, "the stage's group was gone first");
            assert!(kills.get() >= 1, "`wineserver -k` was tried");
            let State::Failed(message) = state else { panic!("{state:?}") };
            assert!(message.contains("Wine shutdown could not be verified"), "{message}");
            assert!(lock.held);
            drop(lock);
            assert!(path.is_dir(), "held past the drop");
            // this worker gone too: still busy
            fs::write(path.join("pid"), format!("{gone_pid}\n")).unwrap();
            let crate::runtime::GpuLockHolder::Busy(holder) = crate::runtime::gpu_lock_holder(&path) else { panic!() };
            assert!(holder.contains("could not record"), "{holder}");
            assert!(GpuLock::acquire(path.clone()).is_err());
            fs::remove_dir_all(&path).unwrap();

            // a `wineserver -k` that ran: the stage's own failure, the lock released
            let mut lock = GpuLock::acquire(path.clone()).unwrap();
            let pgid = orphan();
            let state = run.drain(wait(), State::Finished, pgid, &mut lock, &mut working_stop(), |_| true).unwrap();
            signal_group(pgid, libc::SIGKILL);
            assert!(matches!(state, State::Failed(ref message) if message.contains("Could not wait")), "{state:?}");
            drop(lock);
            assert!(!path.exists(), "released");
        }
    }

    /// A `gone` pid: one of a process that exited and was reaped.
    fn gone_pid() -> u32 {
        let mut gone = Command::new("/usr/bin/true").spawn().unwrap();
        let pid = gone.id();
        gone.wait().unwrap();
        pid
    }

    /// Waits up to 5 s for the process group `pgid` to answer ESRCH.
    fn wait_gone(pgid: u32) {
        assert!(poll_until(Instant::now() + Duration::from_secs(5), || !group_exists(pgid)), "group {pgid} lasts");
    }

    /// Whether the lock at `path` reads busy with its owner's `pid` swapped for one that is gone.
    fn busy_once_its_owner_is_gone(path: &Path) -> String {
        fs::write(path.join("pid"), format!("{}\n", gone_pid())).unwrap();
        let crate::runtime::GpuLockHolder::Busy(holder) = crate::runtime::gpu_lock_holder(path) else { panic!("stale") };
        assert!(GpuLock::acquire(path.to_path_buf()).is_err() && path.is_dir(), "never reclaimed");
        holder
    }

    /// W12-222h: a stage is spawned under the lock's `spawning` marker, removed only once its
    /// group is recorded, so a launcher that died between the spawn and the record leaves a
    /// lock that reads busy (its `pid` dead, nothing recorded), never stale. A spawn that fails
    /// leaves no marker; a record that fails leaves it until the lock is dropped or held.
    #[test]
    fn a_launcher_dead_between_spawn_and_record_leaves_the_gpu_lock_busy() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("gpu.lock");
        dead_lock(&path, "");
        assert_eq!(crate::runtime::gpu_lock_holder(&path), crate::runtime::GpuLockHolder::Stale);
        fs::write(path.join("spawning"), "").unwrap();
        let crate::runtime::GpuLockHolder::Busy(holder) = crate::runtime::gpu_lock_holder(&path) else { panic!("stale") };
        assert!(holder.contains("before it was recorded"), "{holder}");
        assert!(crate::runtime::claim_gpu_lock(&path).is_err() && path.is_dir(), "never reclaimed");
        fs::remove_dir_all(&path).unwrap();

        let mut lock = GpuLock::acquire(path.clone()).unwrap();
        let mut command = Command::new("/bin/sleep");
        command.arg("30").stdin(Stdio::null()).process_group(0);
        let (child, recorded) = lock.spawn_recorded(&mut command).unwrap();
        assert!(recorded.is_ok());
        assert!(!path.join("spawning").exists(), "removed once recorded");
        assert_eq!(crate::runtime::lock_pgids(&path), [child.id()]);
        end(child);
        assert!(lock.spawn_recorded(&mut Command::new(dir.path().join("missing"))).is_err());
        assert!(!path.join("spawning").exists(), "nothing started, no marker");
        fs::create_dir(path.join("pgid.tmp")).unwrap();
        let (child, recorded) = lock.spawn_recorded(&mut command).unwrap();
        assert!(recorded.is_err());
        assert!(path.join("spawning").exists(), "an unrecorded group keeps the marker");
        end(child);
        fs::remove_dir(path.join("pgid.tmp")).unwrap();
        drop(lock);
        assert!(!path.exists(), "released once the group is gone");
    }

    /// Paths whose Wine's `wineserver` (`-w` and `-k` alike) exits 1.
    fn failing_wine(dir: &Path) -> Paths {
        use std::os::unix::fs::PermissionsExt;
        let bin = dir.join("wine/bin");
        fs::create_dir_all(&bin).unwrap();
        fs::write(bin.join("wineserver"), "#!/bin/sh\nexit 1\n").unwrap();
        fs::set_permissions(bin.join("wineserver"), fs::Permissions::from_mode(0o755)).unwrap();
        serde_json::from_value(serde_json::json!({
            "runtime": dir, "victory": dir, "wine": dir.join("wine"), "play_stage": dir,
            "warm_bridge": dir, "warm_prefix": dir.join("prefix"), "game": dir,
        }))
        .unwrap()
    }

    /// W12-222h: `wineserver -k` verifies the Wine shutdown only by exiting 0. With `wineserver
    /// -w` and `-k` both exiting 1, the drain fails, the lock keeps a `held` marker, and it stays
    /// busy once the stage's group and its owner are gone.
    #[test]
    fn a_failing_wineserver_kill_never_verifies_the_wine_shutdown() {
        let failed = Command::new("/bin/sh").args(["-c", "exit 1"]).spawn().unwrap();
        assert!(wait_within(failed, Duration::from_secs(5)).is_err_and(|why| why.contains("ended with")));
        let dir = tempfile::tempdir().unwrap();
        let mut run = warm_run(dir.path().to_path_buf());
        let paths = failing_wine(dir.path());
        let path = dir.path().join("gpu.lock");
        let mut lock = GpuLock::acquire(path.clone()).unwrap();
        let pgid = orphan();
        let state = run.drain_warm(&paths, State::Finished, pgid, &mut lock, &mut working_stop()).unwrap();
        let alive = group_exists(pgid);
        signal_group(pgid, libc::SIGKILL);
        assert!(!alive, "the stage's group was gone first");
        let State::Failed(message) = state else { panic!("{state:?}") };
        assert!(message.contains("Wine shutdown could not be verified"), "{message}");
        assert!(lock.held && path.join("held").is_file());
        assert!(!path.join("spawning").exists(), "the `wineserver -w` wait was recorded");
        drop(lock);
        assert!(busy_once_its_owner_is_gone(&path).contains("could not record"));
    }

    /// W12-222h: both Wine commands fail and the stage outlives the deadline: the lock holds the
    /// stage's group and keeps a `held` marker too, since the prefix's other processes are in no
    /// recorded group; busy after the stage and its owner are gone.
    #[test]
    fn an_unverified_wine_shutdown_at_the_deadline_keeps_the_gpu_lock() {
        let dir = tempfile::tempdir().unwrap();
        let mut run = warm_run(dir.path().to_path_buf());
        let path = dir.path().join("gpu.lock");
        let mut lock = GpuLock::acquire(path.clone()).unwrap();
        let pgid = orphan();
        let failed = Err("`wineserver -w` could not be started: No such file or directory".into());
        let state = run.drain(failed, State::Finished, pgid, &mut lock, &mut stuck_stop(), |_| false).unwrap();
        let alive = group_exists(pgid);
        signal_group(pgid, libc::SIGKILL);
        assert!(alive);
        assert!(matches!(state, State::Failed(ref message) if message.contains("GPU lock stays held")), "{state:?}");
        assert_eq!(crate::runtime::lock_pgids(&path), [pgid]);
        assert!(lock.held && path.join("held").is_file(), "a `held` marker beside the groups");
        drop(lock);
        wait_gone(pgid);
        assert!(busy_once_its_owner_is_gone(&path).contains("could not record"));
    }

    /// W12-222i: `wineserver -w` still running at the deadline and every `wineserver -k`
    /// exiting 1 verify nothing, so the lock keeps a `held` marker beside the groups: after the
    /// wait exits (9) and its group is gone, the next Warm still finds it busy.
    #[test]
    fn a_wine_wait_still_running_at_the_deadline_keeps_the_gpu_lock() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let mut run = warm_run(dir.path().to_path_buf());
        let paths = failing_wine(dir.path());
        let path = dir.path().join("gpu.lock");
        let mut lock = GpuLock::acquire(path.clone()).unwrap();
        let release = dir.path().join("release-waiter");
        let waiter_pid = dir.path().join("waiter-pid");
        assert!(Command::new("mkfifo").arg(&release).status().unwrap().success());
        let wineserver = dir.path().join("wine/bin/wineserver");
        fs::write(
            &wineserver,
            format!(
                "#!/bin/sh\nif [ \"$1\" = \"-k\" ]; then exit 1; fi\necho \"$$\" > '{}'\nIFS= read -r value < '{}'\nexit 9\n",
                waiter_pid.display(),
                release.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&wineserver, fs::Permissions::from_mode(0o755)).unwrap();
        let state = run.drain_warm(&paths, State::Cancelled, gone_pid(), &mut lock, &mut stuck_stop()).unwrap();
        assert!(matches!(state, State::Failed(_)), "{state:?}");
        assert!(lock.held && path.join("held").is_file(), "a `held` marker beside the groups");
        let held = fs::read_to_string(path.join("held")).unwrap();
        assert!(held.contains("still running at the deadline"), "{held}");
        let waiter: libc::pid_t = fs::read_to_string(&waiter_pid).unwrap().trim().parse().unwrap();
        drop(lock);
        fs::write(&release, "finish\n").unwrap();
        let mut status = 0;
        // SAFETY: `status` is a live out-parameter; `waiter` is this process's child.
        assert_eq!(unsafe { libc::waitpid(waiter, &mut status, 0) }, waiter);
        assert!(libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 9);
        wait_gone(waiter as u32);
        assert!(busy_once_its_owner_is_gone(&path).contains("could not record"));
    }

    /// W12-222h: a folder this user may not write (`0o555`) takes neither `pgid` nor `held`
    /// and keeps its `pid`, so `hold` overwrites `pid` in place: it names no process, and the
    /// lock reads busy after the folder is writable again and its owner is gone.
    #[test]
    fn a_lock_that_cannot_unlink_its_pid_overwrites_it() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("gpu.lock");
        let mut lock = GpuLock::acquire(path.clone()).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o555)).unwrap();
        let unwritable = fs::write(path.join("probe"), "").is_err();
        if unwritable {
            lock.hold(&[7]);
        }
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(unwritable, "the lock folder was writable (running as root?)");
        assert!(!path.join("held").exists() && !path.join("pgid").exists());
        assert_eq!(fs::read_to_string(path.join("pid")).unwrap(), "held\n");
        assert!(lock.held);
        drop(lock);
        assert!(path.join("pid").exists(), "held past the drop");
        let gone = |_: libc::pid_t| Err(io::Error::from_raw_os_error(libc::ESRCH));
        let crate::runtime::GpuLockHolder::Busy(holder) = crate::runtime::gpu_lock_holder_with(&path, gone) else {
            panic!("stale once every process is gone")
        };
        assert!(holder.contains("not a process"), "{holder}");
        assert!(GpuLock::acquire(path.clone()).is_err() && path.is_dir(), "never reclaimed");
    }

    /// W12-222g: the stamp is written only after the Warm's last scans, and only if no cancel
    /// came during them; one that came while the stamp was written removes it again.
    #[test]
    fn a_cancel_during_the_last_scans_skips_the_warm_stamp() {
        use std::cell::Cell;
        let dir = tempfile::tempdir().unwrap();
        let run = warm_run(dir.path().to_path_buf());
        let stamp = dir.path().join("stamp");
        let wrote = Cell::new(false);
        let write = || {
            wrote.set(true);
            fs::write(&stamp, "").map_err(|error| error.to_string())
        };
        let unstamp = || fs::remove_file(&stamp);
        let stamped = run.stamp_unless_cancelled(|| Ok(()), write, unstamp).unwrap();
        assert_eq!(stamped, Some(()));
        assert!(stamp.exists());
        fs::remove_file(&stamp).unwrap();

        wrote.set(false);
        let scan = || {
            run.cancel().unwrap();
            Ok(())
        };
        assert_eq!(run.stamp_unless_cancelled(scan, write, unstamp).unwrap(), None);
        assert!(!wrote.get(), "no stamp written after a cancel during the scans");
        assert!(!stamp.exists());
        fs::remove_file(run.dir.join("cancel")).unwrap();

        // a scan that fails: no stamp
        assert!(run.stamp_unless_cancelled(|| Err("changed".into()), write, unstamp).is_err());
        assert!(!wrote.get());

        // the cancel lands while the stamp is written: removed again
        let late = || {
            write()?;
            run.cancel().map_err(|error| error.to_string())
        };
        assert_eq!(run.stamp_unless_cancelled(|| Ok(()), late, unstamp).unwrap(), None);
        assert!(wrote.get());
        assert!(!stamp.exists(), "the stamp was removed again");
    }

    /// Ctrl-C in a `--play` terminal writes the run's cancel marker instead of killing the
    /// launcher and leaving the game behind; the monitor then stops the runner's group.
    /// One test: the handler and its marker are the process's.
    #[test]
    fn play_signals_write_the_cancel_marker() {
        let dir = tempfile::tempdir().unwrap();
        // the run folder is missing, so the handler's `open(O_CREAT)` fails, as on a full
        // volume: the signal still cancels the run
        let run = play_run(dir.path().join("run"));
        let other = play_run(dir.path().join("other"));
        cancel_on_signals(&run.dir.join("cancel")).unwrap();
        assert!(!run.cancel_requested());
        // SAFETY: the handler installed above catches it; the defaults come back after.
        unsafe { libc::raise(libc::SIGINT) };
        assert!(!run.dir.join("cancel").exists());
        assert!(run.cancel_requested());
        assert!(
            !other.cancel_requested(),
            "another run's monitor is not cancelled"
        );
        // with its folder there, the signal writes the marker too
        SIGNAL_CANCELLED.store(false, std::sync::atomic::Ordering::SeqCst);
        fs::create_dir_all(&run.dir).unwrap();
        assert!(!run.cancel_requested());
        // SAFETY: as above.
        unsafe { libc::raise(libc::SIGHUP) };
        assert!(run.dir.join("cancel").is_file());
        assert!(run.cancel_requested());
        // another run's marker is refused while these signals cancel this one
        assert!(cancel_on_signals(&dir.path().join("other/cancel")).is_err());
        for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
            // SAFETY: back to the default disposition for the rest of the test process.
            unsafe { libc::signal(signal, libc::SIG_DFL) };
        }
    }

    /// A cancelled `--play` exits as a shell reports Ctrl-C (130), not as a failure.
    #[test]
    fn a_cancelled_play_ends_with_exit_status_130() {
        assert_eq!(play_end(&State::Cancelled).unwrap(), PlayEnd::Cancelled);
        assert_eq!(PlayEnd::Cancelled.exit_code(), 130);
        assert_eq!(play_end(&State::Finished).unwrap(), PlayEnd::Finished);
        assert_eq!(PlayEnd::Finished.exit_code(), 0);
        let failed = play_end(&State::Failed("boom".into()))
            .unwrap_err()
            .to_string();
        assert!(failed.contains("boom"), "{failed}");
    }

    /// A `run.json` a full volume refuses after a cancel keeps the in-memory `Cancelled`,
    /// so `--play` still exits 130 instead of 1.
    #[test]
    fn a_cancelled_play_whose_save_fails_still_ends_cancelled() {
        let full = || Err(io::Error::from(io::ErrorKind::StorageFull));
        let end = play_outcome(&State::Cancelled, full()).unwrap();
        assert_eq!(end, PlayEnd::Cancelled);
        assert_eq!(end.exit_code(), 130);
        assert_eq!(
            play_outcome(&State::Finished, full()).unwrap(),
            PlayEnd::Finished
        );
        assert!(play_outcome(&State::Failed("boom".into()), full()).is_err());
    }

    fn play_run(dir: PathBuf) -> Run {
        Run {
            dir,
            summary: Summary {
                kind: Kind::Play,
                state: State::Running,
                started_ms: 0,
                elapsed: 0,
                worker_pid: None,
                progress: None,
                scan: None,
                eta: None,
            },
        }
    }

    #[test]
    fn play_exit_143_with_cancel_file_classifies_as_cancelled_even_before_sigterm() {
        let dir = tempfile::tempdir().unwrap();
        let run = play_run(dir.path().to_path_buf());
        let exit_143 = ExitStatus::from_raw((128 + libc::SIGTERM) << 8);
        // Without the cancel marker, an un-signalled 143 exit is still a failure.
        let uncancelled = Outcome {
            status: Some(exit_143),
            cancelled: run.outcome_cancelled(exit_143, false),
            survivors: false,
            pgid: 0,
        };
        assert!(matches!(uncancelled.state(), State::Failed(_)));

        // Once the cancel marker exists (e.g. wrapper exited 143 before monitor
        // sent SIGTERM), the run records Cancelled instead of Failed.
        run.cancel().unwrap();
        let cancelled = Outcome {
            status: Some(exit_143),
            cancelled: run.outcome_cancelled(exit_143, false),
            survivors: false,
            pgid: 0,
        };
        assert_eq!(cancelled.state(), State::Cancelled);
    }

    #[test]
    fn relative_run_dir_resolves_cancel_marker_to_absolute_path() {
        let run = play_run(PathBuf::from("runs/play-rel"));
        let abs = run.absolute_cancel_path().unwrap();
        assert!(abs.is_absolute(), "{}", abs.display());
        assert!(abs.ends_with("runs/play-rel/cancel"), "{}", abs.display());
    }
}
