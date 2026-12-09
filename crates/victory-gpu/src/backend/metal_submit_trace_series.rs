//! #5906 V8a: a series of `.vmst` submit traces, one file per 3D frame, and
//! the manifest that names them.
//!
//! `VICTORY_METAL_SUBMIT_TRACE_FRAME=<A>..<B>` (inclusive, at most
//! [`MAX_SERIES_FRAMES`] frames) with `VICTORY_METAL_SUBMIT_TRACE_OUT=<dir>`
//! writes `<dir>/frame-<3d>.vmst` for every 3D frame of the range and
//! rewrites `<dir>/manifest.txt` after each one, so an interrupted run still
//! leaves a manifest that lists the frames on disk.
//!
//! Manifest format (UTF-8 text, one record per line, `#` lines ignored):
//!
//! ```text
//! vmst-series 1
//! range <first_3d> <last_3d>
//! build exe_blake3=<hex|unknown> exe_name=<file name> crate_version=<x.y.z>
//! env <NAME>=<value>            one line per VICTORY_* variable, sorted;
//!                               `%`, CR and LF in values are %-escaped
//! frame 3d=<n> present=<n> file=<name> bytes=<n> blake3=<hex> started=<0|1> capped=<0|1>
//! ```
//!
//! `frame` lines are sorted by `3d`. `present` is the presenter's frame
//! number (all presents, 2D included); `0` when the frame closed without its
//! own present (the next 3D frame's submissions arrived first).

use std::path::{Path, PathBuf};

use super::metal_submit_trace::SubmitTrace;

pub const MAX_SERIES_FRAMES: u64 = 60;
pub const MANIFEST_NAME: &str = "manifest.txt";
pub const MANIFEST_MAGIC: &str = "vmst-series 1";

pub fn frame_file_name(frame_3d: u64) -> String {
    format!("frame-{frame_3d:06}.vmst")
}

/// `N` (one frame) or `A..B` (inclusive range). Returns `(first, last, series)`.
pub fn parse_frames(value: &str) -> Result<(u64, u64, bool), String> {
    let value = value.trim();
    let num = |s: &str| {
        s.trim()
            .parse::<u64>()
            .map_err(|_| format!("bad 3D frame number '{s}' in '{value}'"))
    };
    let (first, last, series) = match value.split_once("..") {
        Some((a, b)) => (num(a)?, num(b)?, true),
        None => {
            let n = num(value)?;
            (n, n, false)
        }
    };
    if first == 0 {
        return Err(format!("3D frames count from 1, got '{value}'"));
    }
    if last < first {
        return Err(format!("empty frame range '{value}'"));
    }
    if last - first + 1 > MAX_SERIES_FRAMES {
        return Err(format!(
            "frame range '{value}' spans {} frames, the limit is {MAX_SERIES_FRAMES}",
            last - first + 1
        ));
    }
    Ok((first, last, series))
}

/// Build identity of the running executable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildId {
    pub exe_blake3: String,
    pub exe_name: String,
    pub crate_version: String,
}

impl BuildId {
    /// Hashes `std::env::current_exe()`; `unknown` when it cannot be read.
    pub fn current() -> Self {
        let exe = std::env::current_exe().ok();
        let exe_blake3 = exe
            .as_deref()
            .and_then(|p| std::fs::read(p).ok())
            .map_or_else(|| "unknown".to_owned(), |b| blake3::hash(&b).to_hex().to_string());
        let exe_name = exe
            .as_deref()
            .and_then(Path::file_name)
            .map_or_else(|| "unknown".to_owned(), |n| n.to_string_lossy().into_owned());
        Self { exe_blake3, exe_name, crate_version: env!("CARGO_PKG_VERSION").to_owned() }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameEntry {
    pub frame_3d: u64,
    pub present: u64,
    pub file: String,
    pub bytes: u64,
    pub blake3: String,
    pub started: bool,
    pub capped: bool,
}

impl FrameEntry {
    pub fn new(frame_3d: u64, present: u64, encoded: &[u8], started: bool, capped: bool) -> Self {
        Self {
            frame_3d,
            present,
            file: frame_file_name(frame_3d),
            bytes: encoded.len() as u64,
            blake3: blake3::hash(encoded).to_hex().to_string(),
            started,
            capped,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub first: u64,
    pub last: u64,
    pub build: BuildId,
    /// `(name, value)` of every `VICTORY_*` variable, sorted by name.
    pub env: Vec<(String, String)>,
    pub frames: Vec<FrameEntry>,
}

/// Every `VICTORY_*` environment variable, sorted (the lever snapshot).
pub fn victory_env() -> Vec<(String, String)> {
    let mut env: Vec<(String, String)> = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.to_string_lossy().into_owned())))
        .filter(|(k, _)| k.starts_with("VICTORY_"))
        .collect();
    env.sort();
    env
}

fn escape(v: &str) -> String {
    v.replace('%', "%25").replace('\r', "%0D").replace('\n', "%0A")
}

fn unescape(v: &str) -> String {
    v.replace("%0A", "\n").replace("%0D", "\r").replace("%25", "%")
}

fn fields(rest: &str) -> impl Iterator<Item = (&str, &str)> {
    rest.split_ascii_whitespace().filter_map(|kv| kv.split_once('='))
}

impl Manifest {
    pub fn new(first: u64, last: u64, build: BuildId, env: Vec<(String, String)>) -> Self {
        Self { first, last, build, env, frames: Vec::new() }
    }

    /// Adds or replaces the entry of `entry.frame_3d`, keeping frames sorted.
    pub fn upsert(&mut self, entry: FrameEntry) {
        match self.frames.binary_search_by_key(&entry.frame_3d, |f| f.frame_3d) {
            Ok(i) => self.frames[i] = entry,
            Err(i) => self.frames.insert(i, entry),
        }
    }

    pub fn to_text(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        let _ = writeln!(out, "{MANIFEST_MAGIC}");
        let _ = writeln!(out, "range {} {}", self.first, self.last);
        let _ = writeln!(
            out,
            "build exe_blake3={} exe_name={} crate_version={}",
            self.build.exe_blake3,
            escape(&self.build.exe_name).replace(' ', "%20"),
            self.build.crate_version
        );
        for (k, v) in &self.env {
            let _ = writeln!(out, "env {k}={}", escape(v));
        }
        for f in &self.frames {
            let _ = writeln!(
                out,
                "frame 3d={} present={} file={} bytes={} blake3={} started={} capped={}",
                f.frame_3d,
                f.present,
                f.file,
                f.bytes,
                f.blake3,
                u8::from(f.started),
                u8::from(f.capped)
            );
        }
        out
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let mut lines = text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#'));
        if lines.next().map(str::trim) != Some(MANIFEST_MAGIC) {
            return Err(format!("not a vmst series manifest (first line must be '{MANIFEST_MAGIC}')"));
        }
        let mut range = None;
        let mut build = None;
        let mut env = Vec::new();
        let mut frames: Vec<FrameEntry> = Vec::new();
        for line in lines {
            let (tag, rest) = line.split_once(' ').unwrap_or((line, ""));
            match tag {
                "range" => {
                    let mut it = rest.split_ascii_whitespace().map(str::parse::<u64>);
                    match (it.next(), it.next()) {
                        (Some(Ok(a)), Some(Ok(b))) if a <= b => range = Some((a, b)),
                        _ => return Err(format!("bad manifest line '{line}'")),
                    }
                }
                "build" => {
                    let mut b = BuildId {
                        exe_blake3: String::new(),
                        exe_name: String::new(),
                        crate_version: String::new(),
                    };
                    for (k, v) in fields(rest) {
                        match k {
                            "exe_blake3" => b.exe_blake3 = v.to_owned(),
                            "exe_name" => b.exe_name = unescape(&v.replace("%20", " ")),
                            "crate_version" => b.crate_version = v.to_owned(),
                            _ => {}
                        }
                    }
                    build = Some(b);
                }
                "env" => {
                    let (k, v) = rest.split_once('=').ok_or_else(|| format!("bad manifest line '{line}'"))?;
                    env.push((k.to_owned(), unescape(v)));
                }
                "frame" => {
                    let mut f = FrameEntry {
                        frame_3d: 0,
                        present: 0,
                        file: String::new(),
                        bytes: 0,
                        blake3: String::new(),
                        started: false,
                        capped: false,
                    };
                    let num = |v: &str| v.parse::<u64>().map_err(|_| format!("bad manifest line '{line}'"));
                    for (k, v) in fields(rest) {
                        match k {
                            "3d" => f.frame_3d = num(v)?,
                            "present" => f.present = num(v)?,
                            "file" => f.file = v.to_owned(),
                            "bytes" => f.bytes = num(v)?,
                            "blake3" => f.blake3 = v.to_owned(),
                            "started" => f.started = v == "1",
                            "capped" => f.capped = v == "1",
                            _ => {}
                        }
                    }
                    if f.frame_3d == 0 || f.blake3.is_empty() {
                        return Err(format!("manifest frame line lacks 3d= or blake3=: '{line}'"));
                    }
                    // Only plain file names: a manifest never points outside its directory.
                    if f.file.is_empty() || f.file.contains(['/', '\\']) || f.file.starts_with('.') {
                        return Err(format!("manifest frame file must be a plain name: '{line}'"));
                    }
                    frames.push(f);
                }
                _ => {}
            }
        }
        let (first, last) = range.ok_or("manifest has no 'range' line")?;
        let build = build.ok_or("manifest has no 'build' line")?;
        frames.sort_by_key(|f| f.frame_3d);
        if frames.windows(2).any(|w| w[0].frame_3d == w[1].frame_3d) {
            return Err("manifest lists a 3D frame twice".to_owned());
        }
        Ok(Self { first, last, build, env, frames })
    }

    /// Atomic rewrite via a sibling temp file and rename.
    pub fn write(&self, dir: &Path) -> Result<(), String> {
        let path = dir.join(MANIFEST_NAME);
        let tmp = dir.join(format!(".{MANIFEST_NAME}.{}.tmp", std::process::id()));
        std::fs::write(&tmp, self.to_text())
            .map_err(|e| format!("writing {}: {e}", tmp.display()))?;
        #[cfg(windows)]
        let _ = std::fs::remove_file(&path);
        std::fs::rename(&tmp, &path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("renaming {} -> {}: {e}", tmp.display(), path.display())
        })
    }
}

/// One loaded frame of a series.
#[derive(Clone, Debug)]
pub struct SeriesFrame {
    pub frame_3d: u64,
    pub present: u64,
    pub path: PathBuf,
    pub trace: SubmitTrace,
}

/// A loaded series: from a manifest directory, or one `.vmst` file.
#[derive(Clone, Debug)]
pub struct Series {
    pub manifest: Option<Manifest>,
    pub frames: Vec<SeriesFrame>,
}

impl Series {
    /// Loads `path`: a directory with `manifest.txt` (every listed file is
    /// checked against its size and BLAKE3) or a single `.vmst` file.
    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.is_dir() {
            let trace = SubmitTrace::read_from_path(path)?;
            return Ok(Self {
                manifest: None,
                frames: vec![SeriesFrame { frame_3d: trace.frame, present: 0, path: path.to_owned(), trace }],
            });
        }
        let mpath = path.join(MANIFEST_NAME);
        let text = std::fs::read_to_string(&mpath)
            .map_err(|e| format!("reading {}: {e}", mpath.display()))?;
        let manifest = Manifest::parse(&text).map_err(|e| format!("{}: {e}", mpath.display()))?;
        if manifest.frames.is_empty() {
            return Err(format!("{} lists no frames", mpath.display()));
        }
        let mut frames = Vec::with_capacity(manifest.frames.len());
        for f in &manifest.frames {
            let fpath = path.join(&f.file);
            let meta = std::fs::metadata(&fpath).map_err(|e| format!("stat {}: {e}", fpath.display()))?;
            if meta.len() != f.bytes || meta.len() > super::metal_submit_trace::MAX_VMST_FILE_BYTES {
                return Err(format!(
                    "{}: {} bytes on disk, manifest says {}",
                    fpath.display(),
                    meta.len(),
                    f.bytes
                ));
            }
            let bytes = std::fs::read(&fpath).map_err(|e| format!("reading {}: {e}", fpath.display()))?;
            let hash = blake3::hash(&bytes).to_hex().to_string();
            if hash != f.blake3 {
                return Err(format!("{}: BLAKE3 {hash} differs from the manifest's {}", fpath.display(), f.blake3));
            }
            let trace = SubmitTrace::decode(&bytes).map_err(|e| format!("{}: {e}", fpath.display()))?;
            frames.push(SeriesFrame { frame_3d: f.frame_3d, present: f.present, path: fpath, trace });
        }
        Ok(Self { manifest: Some(manifest), frames })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build() -> BuildId {
        BuildId { exe_blake3: "ab".repeat(32), exe_name: "victory.exe".into(), crate_version: "0.1.0".into() }
    }

    #[test]
    fn parse_frames_accepts_one_frame_and_inclusive_ranges() {
        assert_eq!(parse_frames(" 300 "), Ok((300, 300, false)));
        assert_eq!(parse_frames("300..359"), Ok((300, 359, true)));
        assert_eq!(parse_frames("7..7"), Ok((7, 7, true)));
        assert!(parse_frames("0").is_err());
        assert!(parse_frames("0..3").is_err());
        assert!(parse_frames("10..9").is_err());
        assert!(parse_frames("1..61").unwrap_err().contains("limit is 60"));
        assert!(parse_frames("abc").is_err());
        assert!(parse_frames("").is_err());
    }

    #[test]
    fn manifest_roundtrips_and_keeps_frames_sorted() {
        let mut m = Manifest::new(
            300,
            302,
            build(),
            vec![("VICTORY_A".into(), "x=1 %y\nz".into()), ("VICTORY_RT".into(), "native".into())],
        );
        m.upsert(FrameEntry::new(302, 1802, b"two", true, false));
        m.upsert(FrameEntry::new(300, 1800, b"zero", true, true));
        m.upsert(FrameEntry::new(302, 1803, b"two again", true, false));
        assert_eq!(m.frames.iter().map(|f| f.frame_3d).collect::<Vec<_>>(), vec![300, 302]);
        assert_eq!(m.frames[1].present, 1803);
        let text = m.to_text();
        assert_eq!(text.lines().filter(|l| l.starts_with("env ")).count(), 2, "{text}");
        assert_eq!(Manifest::parse(&text).unwrap(), m);
    }

    #[test]
    fn manifest_rejects_paths_and_duplicates() {
        let base = format!("{MANIFEST_MAGIC}\nrange 1 2\nbuild exe_blake3=x exe_name=v crate_version=1\n");
        let line = |file: &str, d: u64| format!("frame 3d={d} present=0 file={file} bytes=1 blake3=aa started=1 capped=0\n");
        assert!(Manifest::parse(&(base.clone() + &line("../x.vmst", 1))).is_err());
        assert!(Manifest::parse(&(base.clone() + &line("/abs.vmst", 1))).is_err());
        assert!(Manifest::parse(&(base.clone() + &line("a.vmst", 1) + &line("b.vmst", 1))).is_err());
        assert!(Manifest::parse("vmst-series 2\n").is_err());
        assert!(Manifest::parse(&(base + &line("a.vmst", 1))).is_ok());
    }

    #[test]
    fn series_load_checks_hashes_and_sizes() {
        let dir = tempfile::tempdir().unwrap();
        let mut m = Manifest::new(5, 6, build(), Vec::new());
        for f in [5u64, 6] {
            let bytes = SubmitTrace::empty(f).encode();
            std::fs::write(dir.path().join(frame_file_name(f)), &bytes).unwrap();
            m.upsert(FrameEntry::new(f, 100 + f, &bytes, true, false));
        }
        m.write(dir.path()).unwrap();
        let s = Series::load(dir.path()).unwrap();
        assert_eq!(s.frames.iter().map(|f| (f.frame_3d, f.trace.frame)).collect::<Vec<_>>(), vec![(5, 5), (6, 6)]);

        // Same size, different content: the hash catches it.
        let p6 = dir.path().join(frame_file_name(6));
        let mut other = SubmitTrace::empty(6);
        other.seed = 1;
        let other = other.encode();
        assert_eq!(other.len() as u64, m.frames[1].bytes);
        std::fs::write(&p6, other).unwrap();
        assert!(Series::load(dir.path()).unwrap_err().contains("BLAKE3"));

        // One file instead of a directory: a one-frame series without a manifest.
        let one = Series::load(&dir.path().join(frame_file_name(5))).unwrap();
        assert!(one.manifest.is_none());
        assert_eq!(one.frames.len(), 1);
    }
}
