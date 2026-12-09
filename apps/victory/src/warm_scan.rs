//! File discovery shared by Metal warm-up and the read-only inventory.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::Result;

use crate::shader::{MAX_FILE, native_stage, sources};
use crate::translate::may_hold_shaders;

/// Full `[u8; 32]` BLAKE3 index of scanned DXBC/SGD5 shader containers, used to
/// replay `<cache_dir>/metal/pso-manifest.v2` during offline Metal warm-up.
#[derive(Default)]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct ContainerIndex {
    wanted: Option<HashSet<[u8; 32]>>,
    containers: HashMap<[u8; 32], Vec<u8>>,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl ContainerIndex {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Indexes only containers whose full BLAKE3 hash is in `wanted`.
    pub(crate) fn filtered(wanted: HashSet<[u8; 32]>) -> Self {
        Self {
            wanted: Some(wanted),
            containers: HashMap::new(),
        }
    }

    /// Records `bytes` under its full `[u8; 32]` BLAKE3 hash if wanted and not yet stored.
    pub(crate) fn insert(&mut self, bytes: &[u8]) {
        if let Some(wanted) = &self.wanted
            && wanted.is_empty()
        {
            return;
        }
        let hash = *blake3::hash(bytes).as_bytes();
        if let Some(wanted) = &self.wanted
            && !wanted.contains(&hash)
        {
            return;
        }
        self.containers.entry(hash).or_insert_with(|| bytes.to_vec());
    }

    pub(crate) fn get(&self, hash: &[u8; 32]) -> Option<&[u8]> {
        self.containers.get(hash).map(Vec::as_slice)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.containers.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.containers.is_empty()
    }
}

#[derive(Default)]
pub(crate) struct Counts {
    files_done: usize,
    files_total: usize,
    bytes_done: u64,
    bytes_total: u64,
    oversized: usize,
    errors: usize,
}

type GraphicsProgress<'a> = &'a mut dyn FnMut(usize, usize);

/// Report scan work independently of the number of compile jobs it admits.
pub(crate) fn scan(
    paths: Vec<PathBuf>,
    mut graphics: Option<impl FnMut(&[u8], &Path, GraphicsProgress<'_>)>,
    mut submit: impl FnMut(Cow<'_, [u8]>) -> Result<(), String>,
    mut emit: impl FnMut(&str),
) -> Result<Counts, String> {
    let mut counts = Counts::default();
    let mut files = Vec::new();
    for root in paths {
        for entry in walkdir::WalkDir::new(root) {
            let Ok(entry) = entry else {
                counts.errors += 1;
                continue;
            };
            if !entry.file_type().is_file() || !may_hold_shaders(entry.path()) {
                continue;
            }
            let size = entry.metadata().map_or_else(
                |_| {
                    counts.errors += 1;
                    0
                },
                |meta| meta.len(),
            );
            if size > MAX_FILE {
                counts.oversized += 1;
                continue;
            }
            counts.bytes_total += size;
            files.push((entry.into_path(), size));
        }
    }
    counts.files_total = files.len();

    let mut report = |counts: &Counts, phase, sources_done, sources_total| {
        emit(&format!(
            "warm-scan phase={phase} files_done={} files_total={} bytes_done={} bytes_total={} \
             sources_done={sources_done} sources_total={sources_total} oversized={} errors={}",
            counts.files_done,
            counts.files_total,
            counts.bytes_done,
            counts.bytes_total,
            counts.oversized,
            counts.errors
        ));
        Instant::now()
    };
    let mut last = report(&counts, "files", 0, 0);

    for (path, size) in files {
        let Ok(data) = std::fs::read(&path) else {
            counts.files_done += 1;
            counts.errors += 1;
            continue;
        };
        if let Some(graphics) = &mut graphics
            && path
                .file_name()
                .is_some_and(|name| name.eq_ignore_ascii_case("shaders.rpf"))
        {
            last = report(&counts, "graphics", 0, 0);
            graphics(&data, &path, &mut |done, total| {
                if total > 0
                    && (done == 0 || done == total || last.elapsed() >= Duration::from_secs(1))
                {
                    last = report(&counts, "graphics", done, total);
                }
            });
        }
        let sources = sources(&data);
        let total = sources.len();
        if total > 0 {
            last = report(&counts, "sources", 0, total);
        }
        for (index, source) in sources.into_iter().enumerate() {
            if let Some(bytes) = source.container_bytes() {
                submit(bytes)?;
            }
            if last.elapsed() >= Duration::from_secs(1) || index + 1 == total {
                last = report(&counts, "sources", index + 1, total);
            }
        }
        counts.files_done += 1;
        counts.bytes_done += size;
        if last.elapsed() >= Duration::from_secs(1) {
            last = report(&counts, "files", 0, 0);
        }
    }
    report(&counts, "complete", 0, 0);
    Ok(counts)
}

pub(crate) fn inventory(paths: Vec<PathBuf>) -> Result<()> {
    let paths = crate::default_paths(paths)?;
    let mut seen = HashSet::new();
    let mut stages = BTreeMap::new();
    let counts = scan(
        paths,
        None::<fn(&[u8], &Path, GraphicsProgress<'_>)>,
        |bytes| {
            if let Some(stage) = native_stage(&bytes)
                && seen.insert(blake3::hash(&bytes))
            {
                *stages.entry(stage).or_insert(0) += 1;
            }
            Ok(())
        },
        |_| {},
    )
    .map_err(anyhow::Error::msg)?;

    println!(
        "{} unique standalone shaders eligible for Metal warm-up ({stages:?})",
        seen.len()
    );
    println!(
        "{} scan inputs visited, {} bytes scanned, {} oversized files skipped, {} errors",
        counts.files_done, counts.bytes_done, counts.oversized, counts.errors
    );
    anyhow::ensure!(counts.errors == 0, "shader inventory incomplete");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_reports_files_and_archive_candidates() {
        let dir = tempfile::tempdir().unwrap();
        let mut dxbc = [0; 0x20];
        dxbc[..4].copy_from_slice(b"DXBC");
        dxbc[0x18] = 0x20;
        let mut contents = dxbc.repeat(2);
        contents.extend_from_slice(b"DXBCtruncated");
        let archive = dir.path().join("shaders.rpf");
        std::fs::write(&archive, &contents).unwrap();
        std::fs::write(dir.path().join("texture.DDS"), &contents).unwrap();
        std::fs::File::create(dir.path().join("large.rpf"))
            .unwrap()
            .set_len(MAX_FILE + 1)
            .unwrap();

        let mut records = Vec::new();
        let mut lines = Vec::new();
        let mut archives = Vec::new();
        scan(
            vec![dir.path().to_owned()],
            Some(|data: &[u8], path: &Path, progress: GraphicsProgress<'_>| {
                archives.push((path.to_owned(), data.len()));
                progress(0, 2);
                progress(2, 2);
            }),
            |bytes| {
                records.push(bytes.into_owned());
                Ok(())
            },
            |line| lines.push(line.to_owned()),
        )
        .unwrap();

        assert_eq!(archives, [(archive, contents.len())]);
        assert_eq!(records, [dxbc, dxbc]);
        assert_eq!(
            lines,
            [
                "warm-scan phase=files files_done=0 files_total=1 bytes_done=0 bytes_total=77 sources_done=0 sources_total=0 oversized=1 errors=0",
                "warm-scan phase=graphics files_done=0 files_total=1 bytes_done=0 bytes_total=77 sources_done=0 sources_total=0 oversized=1 errors=0",
                "warm-scan phase=graphics files_done=0 files_total=1 bytes_done=0 bytes_total=77 sources_done=0 sources_total=2 oversized=1 errors=0",
                "warm-scan phase=graphics files_done=0 files_total=1 bytes_done=0 bytes_total=77 sources_done=2 sources_total=2 oversized=1 errors=0",
                "warm-scan phase=sources files_done=0 files_total=1 bytes_done=0 bytes_total=77 sources_done=0 sources_total=2 oversized=1 errors=0",
                "warm-scan phase=sources files_done=0 files_total=1 bytes_done=0 bytes_total=77 sources_done=2 sources_total=2 oversized=1 errors=0",
                "warm-scan phase=complete files_done=1 files_total=1 bytes_done=77 bytes_total=77 sources_done=0 sources_total=0 oversized=1 errors=0",
            ]
        );
    }

    #[test]
    fn failed_submission_does_not_report_scan_complete() {
        let dir = tempfile::tempdir().unwrap();
        let mut dxbc = [0; 0x20];
        dxbc[..4].copy_from_slice(b"DXBC");
        dxbc[0x18] = 0x20;
        let path = dir.path().join("shader.bin");
        std::fs::write(&path, dxbc).unwrap();

        let mut lines = Vec::new();
        let result = scan(
            vec![path],
            None::<fn(&[u8], &Path, GraphicsProgress<'_>)>,
            |_| Err("test submission error".to_owned()),
            |line| lines.push(line.to_owned()),
        );

        assert_eq!(result.err().as_deref(), Some("test submission error"));
        assert!(lines.iter().all(|line| !line.contains("phase=complete")));
    }

    #[test]
    fn container_index_indexes_full_blake3_and_filters_wanted() {
        let mut a = [0u8; 0x20];
        a[..4].copy_from_slice(b"DXBC");
        a[0x18] = 0x20;
        let mut b = a;
        b[0x1f] = 1;

        let hash_a = *blake3::hash(&a).as_bytes();
        let hash_b = *blake3::hash(&b).as_bytes();

        let mut all = ContainerIndex::new();
        all.insert(&a);
        all.insert(&b);
        all.insert(&a);
        assert_eq!(all.len(), 2);
        assert_eq!(all.get(&hash_a), Some(&a[..]));
        assert_eq!(all.get(&hash_b), Some(&b[..]));

        let mut filtered = ContainerIndex::filtered(HashSet::from([hash_b]));
        filtered.insert(&a);
        filtered.insert(&b);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered.get(&hash_a), None);
        assert_eq!(filtered.get(&hash_b), Some(&b[..]));

        let mut empty_filter = ContainerIndex::filtered(HashSet::new());
        empty_filter.insert(&a);
        assert!(empty_filter.is_empty());
    }
}
