use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use anyhow::{Context, Result};

use crate::Converter;

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(blake3::Hash);

impl CacheKey {
    pub fn new(converter: &dyn Converter, input: &[u8]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(converter.id().as_bytes());
        h.update(&[0]);
        h.update(&converter.version().to_le_bytes());
        h.update(input);
        CacheKey(h.finalize())
    }

    pub fn to_hex(&self) -> String {
        self.0.to_hex().to_string()
    }
}

type PendingConversions = Mutex<HashMap<CacheKey, Weak<Mutex<()>>>>;
type CacheConversions = Mutex<HashMap<PathBuf, Weak<PendingConversions>>>;

fn shared_conversions(root: &Path) -> Result<Arc<PendingConversions>> {
    static CACHES: OnceLock<CacheConversions> = OnceLock::new();
    let canonical = std::fs::canonicalize(root)?;
    let mut caches = CACHES
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if let Some(conversions) = caches.get(&canonical).and_then(Weak::upgrade) {
        return Ok(conversions);
    }
    caches.retain(|_, conversions| conversions.strong_count() != 0);
    let conversions = Arc::new(PendingConversions::default());
    caches.insert(canonical, Arc::downgrade(&conversions));
    Ok(conversions)
}

/// Content-addressed store under the user's cache directory.
#[derive(Debug, Clone)]
pub struct Cache {
    root: PathBuf,
    conversions: Arc<PendingConversions>,
}

/// Whether a finished entry is at `path`. On Windows a folder does not
/// open as a file, so opening tells; elsewhere `is_file` is fine.
fn published(path: &std::path::Path) -> bool {
    if cfg!(windows) {
        std::fs::File::open(path).is_ok()
    } else {
        path.is_file()
    }
}

impl Cache {
    /// Opens (creating) a cache at `root`. Refuses locations inside the repo.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        victory_core::ensure_outside_repo(&root)?;
        std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        let conversions = shared_conversions(&root)?;
        Ok(Cache { root, conversions })
    }

    pub fn path_for(&self, key: &CacheKey) -> PathBuf {
        let hex = key.to_hex();
        self.root.join(&hex[..2]).join(&hex[2..])
    }

    /// Returns the cached output for `input`, converting it first if needed.
    pub fn get_or_convert(&self, converter: &dyn Converter, input: &[u8]) -> Result<PathBuf> {
        self.convert_into(converter, input, false)
    }

    /// Re-runs `converter` for `input` and atomically replaces any existing entry
    /// on disk once the new output is written. Used to repair a corrupt entry
    /// without pre-deleting a sibling worker's fresh repair.
    pub fn replace(&self, converter: &dyn Converter, input: &[u8]) -> Result<PathBuf> {
        self.convert_into(converter, input, true)
    }

    fn convert_into(&self, converter: &dyn Converter, input: &[u8], force: bool) -> Result<PathBuf> {
        let key = CacheKey::new(converter, input);
        let path = self.path_for(&key);
        // Asks for no metadata (a Wine mount-manager call that has hung the
        // pipeline workers, see `victory_gpu::read_file`): opened instead.
        if !force && published(&path) {
            tracing::trace!(converter = converter.id(), key = %key.to_hex(), "cache hit");
            return Ok(path);
        }
        let conversion = {
            let mut running = self
                .conversions
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            if let Some(conversion) = running.get(&key).and_then(Weak::upgrade) {
                conversion
            } else {
                running.retain(|_, conversion| conversion.strong_count() != 0);
                let conversion = Arc::new(Mutex::new(()));
                running.insert(key, Arc::downgrade(&conversion));
                conversion
            }
        };
        let _in_progress = conversion.lock().unwrap_or_else(|error| error.into_inner());
        if !force && published(&path) {
            return Ok(path);
        }
        let output = converter
            .convert(input)
            .with_context(|| format!("converter {} v{}", converter.id(), converter.version()))?;
        let dir = path.parent().expect("hashed path has a parent");
        match std::fs::create_dir(dir) {
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => std::fs::create_dir_all(dir)?,
            made => made?,
        }
        // Write-then-rename so readers never see partial output.
        let tmp = tempfile_in(dir);
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        let written = file.write_all(&output);
        drop(file);
        if let Err(error) = written {
            let _ = std::fs::remove_file(&tmp);
            return Err(error.into());
        }
        if let Err(error) = std::fs::rename(&tmp, &path) {
            let _ = std::fs::remove_file(&tmp);
            // Another cache instance or process may have published this key.
            if force || !published(&path) {
                return Err(error.into());
            }
        }
        Ok(path)
    }
}

fn tempfile_in(dir: &Path) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".tmp-{}-{n}", std::process::id()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Upper {
        version: u32,
        runs: AtomicUsize,
    }

    impl Converter for Upper {
        fn id(&self) -> &'static str {
            "test.upper"
        }
        fn version(&self) -> u32 {
            self.version
        }
        fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
            self.runs.fetch_add(1, Ordering::Relaxed);
            Ok(input.to_ascii_uppercase())
        }
    }

    #[test]
    fn converts_once_then_hits() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let a = cache.get_or_convert(&conv, b"abc").unwrap();
        let b = cache.get_or_convert(&conv, b"abc").unwrap();
        assert_eq!(a, b);
        assert_eq!(std::fs::read(&a).unwrap(), b"ABC");
        assert_eq!(conv.runs.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn concurrent_misses_for_one_key_share_a_conversion() {
        struct SlowUpper(Upper);

        impl Converter for SlowUpper {
            fn id(&self) -> &'static str {
                self.0.id()
            }

            fn version(&self) -> u32 {
                self.0.version()
            }

            fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
                std::thread::sleep(std::time::Duration::from_millis(30));
                self.0.convert(input)
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let converter = SlowUpper(Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        });
        let start = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let cache = cache.clone();
                let (start, converter) = (&start, &converter);
                scope.spawn(move || {
                    start.wait();
                    let path = cache.get_or_convert(converter, b"abc").unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), b"ABC");
                });
            }
        });
        assert_eq!(converter.0.runs.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn independent_cache_instances_share_conversions() {
        struct SlowUpper(Upper);

        impl Converter for SlowUpper {
            fn id(&self) -> &'static str {
                self.0.id()
            }

            fn version(&self) -> u32 {
                self.0.version()
            }

            fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
                std::thread::sleep(std::time::Duration::from_millis(30));
                self.0.convert(input)
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("cache");
        let cache = Cache::open(&root).unwrap();
        let converter = SlowUpper(Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        });
        let start = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let cache = Cache::open(&root).unwrap();
                let (start, converter) = (&start, &converter);
                scope.spawn(move || {
                    start.wait();
                    let path = cache.get_or_convert(converter, b"abc").unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), b"ABC");
                });
            }
        });
        assert_eq!(converter.0.runs.load(Ordering::Relaxed), 1);
        let path = cache.path_for(&CacheKey::new(&converter, b"abc"));
        assert_eq!(std::fs::read(path).unwrap(), b"ABC");
    }

    #[test]
    fn failed_publication_removes_the_staging_file() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::open(tmp.path().join("cache")).unwrap();
        let conv = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let path = cache.path_for(&CacheKey::new(&conv, b"abc"));
        std::fs::create_dir_all(&path).unwrap();

        assert!(cache.get_or_convert(&conv, b"abc").is_err());
        assert!(path.is_dir());
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            1
        );
    }

    #[test]
    fn version_bump_invalidates() {
        let v1 = Upper {
            version: 1,
            runs: AtomicUsize::new(0),
        };
        let v2 = Upper {
            version: 2,
            runs: AtomicUsize::new(0),
        };
        assert_ne!(CacheKey::new(&v1, b"x"), CacheKey::new(&v2, b"x"));
    }

    #[test]
    fn refuses_cache_inside_repo() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("cache");
        assert!(Cache::open(inside).is_err());
    }
}
