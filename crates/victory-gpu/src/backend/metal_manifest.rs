//! Shaders bound by the title, used to limit graphics warmup on the next run.

use std::collections::BTreeSet;
use std::io;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

type ShaderId = (&'static str, u64);

pub(super) struct UsedShaders {
    path: Option<PathBuf>,
    previous_run: BTreeSet<ShaderId>,
    filter_compute: bool,
    current: Mutex<Current>,
}

struct Current {
    entries: BTreeSet<ShaderId>,
    dirty: bool,
    last_attempt: Instant,
}

fn shader_id(stage: &str, hash: &str) -> Option<ShaderId> {
    let stage = match stage {
        "compute" => "compute",
        "vertex" => "vertex",
        "pixel" => "pixel",
        "mesh" => "mesh",
        "amplification" => "amplification",
        "domain" => "domain",
        "hull" => "hull",
        "geometry" => "geometry",
        _ => return None,
    };
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some((stage, u64::from_str_radix(hash, 16).ok()?))
}

impl UsedShaders {
    pub(super) fn open(path: Option<PathBuf>) -> Self {
        let previous_run: BTreeSet<_> = match path.as_deref().map(std::fs::read_to_string) {
            Some(Ok(contents)) => Self::parse(&contents),
            Some(Err(error)) if error.kind() != io::ErrorKind::NotFound => {
                tracing::warn!(%error, ?path, "Metal used-pipeline manifest could not be read");
                BTreeSet::new()
            }
            _ => BTreeSet::new(),
        };
        Self::from_entries(path, previous_run, false)
    }

    fn from_entries(path: Option<PathBuf>, previous_run: BTreeSet<ShaderId>, used_compute: bool) -> Self {
        let filter_compute = used_compute
            && previous_run.range(("compute", 0)..=("compute", u64::MAX)).next().is_some();
        Self {
            path,
            filter_compute,
            current: Mutex::new(Current {
                entries: previous_run.clone(),
                dirty: false,
                last_attempt: Instant::now(),
            }),
            previous_run,
        }
    }

    #[cfg(windows)]
    pub(super) fn read(path: &std::path::Path) -> io::Result<Self> {
        let contents = std::fs::read_to_string(path)?;
        let used_compute = std::env::var_os("VICTORY_METAL_PREWARM").is_some_and(|v| v == "used");
        Ok(Self::from_entries(None, Self::parse(&contents), used_compute))
    }

    fn parse(contents: &str) -> BTreeSet<ShaderId> {
        contents.lines().filter_map(|line| {
            let (stage, hash) = line.split_once(' ')?;
            shader_id(stage, hash)
        }).collect()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.previous_run.is_empty()
    }

    pub(super) fn prewarm_compute(&self, hash: &str) -> bool {
        !self.filter_compute || hash == super::metal_pso_worker::HEAD_MAP_SHADER || self.is_manifest_shader("compute", hash)
    }

    pub(super) fn is_manifest_shader(&self, stage: &str, hash: &str) -> bool {
        shader_id(stage, hash).is_some_and(|id| self.previous_run.contains(&id))
    }

    pub(super) fn record_used_shader(&self, stage: &str, hash: &str) {
        if self.path.is_none() {
            return;
        }
        if let Some(id) = shader_id(stage, hash) {
            let mut current = self.current.lock().unwrap();
            current.dirty |= current.entries.insert(id);
            self.flush_pending(&mut current, false);
        }
    }

    pub(super) fn flush(&self, force: bool) {
        self.flush_pending(&mut self.current.lock().unwrap(), force);
    }

    fn flush_pending(&self, current: &mut Current, force: bool) {
        let Some(path) = &self.path else { return };
        if !current.dirty || (!force && current.last_attempt.elapsed() < Duration::from_secs(30)) {
            return;
        }
        current.last_attempt = Instant::now();

        use std::fmt::Write;
        let mut contents = String::new();
        for (stage, hash) in &current.entries {
            let _ = writeln!(contents, "{stage} {hash:016x}");
        }
        let temp = path.with_extension(format!("{}.tmp", std::process::id()));
        let saved = crate::make_dir(path.parent().unwrap())
            .and_then(|()| std::fs::write(&temp, contents))
            .and_then(|()| std::fs::rename(&temp, path));
        match saved {
            Ok(()) => current.dirty = false,
            Err(error) => {
                let _ = std::fs::remove_file(&temp);
                tracing::warn!(%error, path = %path.display(), "Metal used-pipeline manifest save failed");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn focused_compute_warmup_requires_previous_compute_bindings() {
        let known = "0123456789abcdef";
        let other = "fedcba9876543210";
        for text in ["", "pixel 0123456789abcdef"] {
            assert!(UsedShaders::from_entries(None, UsedShaders::parse(text), true).prewarm_compute(other));
        }
        let entries = UsedShaders::parse("compute 0123456789abcdef");
        let focused = UsedShaders::from_entries(None, entries.clone(), true);
        assert!(focused.prewarm_compute(known));
        assert!(focused.prewarm_compute(super::super::metal_pso_worker::HEAD_MAP_SHADER));
        assert!(!focused.prewarm_compute(other));
        assert!(UsedShaders::from_entries(None, entries, false).prewarm_compute(other));
    }

    #[test]
    fn loads_and_atomically_updates_sorted_unique_bindings() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("used-pipelines.manifest");
        let original = "vertex 0000000000000002\nvertex 0000000000000002\ninvalid\n";
        std::fs::write(&path, original).unwrap();
        let manifest = UsedShaders::open(Some(path.clone()));
        assert!(!manifest.is_empty());
        assert!(manifest.is_manifest_shader("vertex", "0000000000000002"));
        assert!(!manifest.is_manifest_shader("pixel", "0000000000000002"));
        manifest.record_used_shader("compute", "ABCDEF0000000001");
        manifest.record_used_shader("compute", "abcdef0000000001");
        assert!(!manifest.is_manifest_shader("compute", "abcdef0000000001"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);

        manifest.flush(true);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "compute abcdef0000000001\nvertex 0000000000000002\n"
        );
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
        let next = UsedShaders::open(Some(path));
        assert!(next.is_manifest_shader("compute", "abcdef0000000001"));
    }

    #[test]
    fn failed_replacement_preserves_previous_manifest_and_can_retry() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("used-pipelines.manifest");
        std::fs::write(&path, "compute 0000000000000001\n").unwrap();
        let manifest = UsedShaders::open(Some(path.clone()));
        let temp = path.with_extension(format!("{}.tmp", std::process::id()));
        std::fs::create_dir(&temp).unwrap();
        manifest.record_used_shader("compute", "0000000000000002");
        manifest.flush(true);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "compute 0000000000000001\n"
        );
        std::fs::remove_dir(temp).unwrap();
        manifest.flush(true);
        assert!(UsedShaders::open(Some(path)).is_manifest_shader("compute", "0000000000000002"));
    }
}
