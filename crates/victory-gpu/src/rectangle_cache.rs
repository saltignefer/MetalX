//! Best-effort disk caching for Metal shader artifacts and binding metadata.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{Read, Write};
use std::sync::Mutex;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[cfg(windows)]
pub(crate) static OBJECT: CacheStats = CacheStats::new();
#[cfg(windows)]
pub(crate) static MESH: CacheStats = CacheStats::new();
pub(crate) static PIXEL: CacheStats = CacheStats::new();

pub(crate) struct CacheStats {
    hits: AtomicU64,
    misses: AtomicU64,
    writers: [Mutex<()>; 64],
}

impl CacheStats {
    pub(crate) const fn new() -> Self {
        Self {
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            writers: [const { Mutex::new(()) }; 64],
        }
    }

    pub(crate) fn get_or_build<T, E>(
        &self,
        path: Option<&Path>,
        decode: impl Fn(&[u8]) -> Option<T>,
        encode: impl FnOnce(&T) -> Vec<u8>,
        build: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        self.get_or_build_with_read(path, None, |p| crate::read_file(p).ok(), decode, encode, || build().map(|a| (a, true)))
    }

    /// Like [`Self::get_or_build`], but caps the streamed file read at
    /// `max_bytes`: any oversized (e.g. sparse or corrupt) cache file is
    /// treated as a miss before reaching EOF.
    pub(crate) fn get_or_build_bounded<T, E>(
        &self,
        path: Option<&Path>,
        max_bytes: u64,
        decode: impl Fn(&[u8]) -> Option<T>,
        encode: impl FnOnce(&T) -> Vec<u8>,
        build: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        self.get_or_build_with_read(path, None, |p| read_bounded(p, max_bytes), decode, encode, || build().map(|a| (a, true)))
    }

    /// [`Self::get_or_build`] for a build that says whether its artifact is
    /// the full-quality one (`victory_shader::budget`): one that is not is
    /// never published at `path`, only at `degraded` when given, and an
    /// artifact there is read only while `path` holds none.
    pub(crate) fn get_or_build_kept<T, E>(
        &self,
        path: Option<&Path>,
        degraded: Option<&Path>,
        decode: impl Fn(&[u8]) -> Option<T>,
        encode: impl FnOnce(&T) -> Vec<u8>,
        build: impl FnOnce() -> Result<(T, bool), E>,
    ) -> Result<T, E> {
        self.get_or_build_with_read(path, degraded, |p| crate::read_file(p).ok(), decode, encode, build)
    }

    fn get_or_build_with_read<T, E>(
        &self,
        path: Option<&Path>,
        degraded: Option<&Path>,
        read_bytes: impl Fn(&Path) -> Option<Vec<u8>>,
        decode: impl Fn(&[u8]) -> Option<T>,
        encode: impl FnOnce(&T) -> Vec<u8>,
        build: impl FnOnce() -> Result<(T, bool), E>,
    ) -> Result<T, E> {
        let Some(path) = path else {
            self.misses.fetch_add(1, Relaxed);
            return build().map(|(artifact, _)| artifact);
        };
        let read = |at: &Path| read_bytes(at).and_then(|bytes| decode(&bytes));
        let lookup = || read(path).or_else(|| degraded.and_then(&read));
        if let Some(artifact) = lookup() {
            self.hits.fetch_add(1, Relaxed);
            return Ok(artifact);
        }
        // Two PSO workers can ask for the same rectangle object simultaneously.
        let mut hash = DefaultHasher::new();
        path.hash(&mut hash);
        let _writer = self.writers[hash.finish() as usize % self.writers.len()]
            .lock().unwrap_or_else(|e| e.into_inner());
        if let Some(artifact) = lookup() {
            self.hits.fetch_add(1, Relaxed);
            return Ok(artifact);
        }
        self.misses.fetch_add(1, Relaxed);
        let (artifact, full) = build()?;
        if let Some(at) = if full { Some(path) } else { degraded }
            && let Err(error) = publish(at, &encode(&artifact))
        {
            tracing::debug!(path = %at.display(), %error, "Metal shader artifact cache write failed");
        }
        Ok(artifact)
    }

    pub(crate) fn counts(&self) -> (u64, u64) {
        (self.hits.load(Relaxed), self.misses.load(Relaxed))
    }
}

fn read_bounded(path: &Path, max_bytes: u64) -> Option<Vec<u8>> {
    let file = std::fs::File::open(path).ok()?;
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1)).read_to_end(&mut bytes).ok()?;
    (bytes.len() as u64 <= max_bytes).then_some(bytes)
}

fn publish(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    #[cfg(any(windows, test))]
    {
        let mut temp =
            tempfile::NamedTempFile::new_in(path.parent().expect("cache path has a parent"))?;
        temp.write_all(bytes)?;
        drop(temp.persist(path)?);
        Ok(())
    }
    #[cfg(not(any(windows, test)))]
    {
        std::fs::write(path, bytes)
    }
}


#[cfg(test)]
#[test]
fn concurrent_pipeline_requests_build_one_cold_artifact() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("object");
    let stats = CacheStats::new();
    let start = std::sync::Barrier::new(8);
    let builds = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                start.wait();
                let object = stats.get_or_build(Some(&path), |bytes| bytes.first().copied(), |byte| vec![*byte], || {
                    builds.fetch_add(1, Relaxed);
                    Ok::<_, ()>(45)
                }).unwrap();
                assert_eq!(object, 45);
            });
        }
    });
    assert_eq!(builds.load(Relaxed), 1);
    assert_eq!(stats.counts(), (7, 1));
}
