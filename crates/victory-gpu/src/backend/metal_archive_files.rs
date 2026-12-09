use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub(super) const MAX_RENDER_GENERATIONS: usize = 32;
pub(super) const WARM_CHECKPOINT_INTERVAL: Duration = Duration::from_secs(180);

pub(super) fn should_checkpoint(elapsed: Duration, interval: Duration) -> bool {
    elapsed >= interval
}

pub(super) fn render_save_due(
    collected: u64,
    elapsed: Duration,
    since_failure: Option<Duration>,
    force: bool,
) -> bool {
    let ready = collected >= 64 || elapsed >= Duration::from_secs(120);
    let retry_due = since_failure.is_none_or(|elapsed| elapsed >= Duration::from_secs(30));
    collected > 0 && (force || (ready && retry_due))
}

/// The file stem of an archive kind (`legacy`). Hinted graphics pipelines
/// (`VICTORY_METAL_MESH_PSO_HINTS`) have their own keys, so their render and
/// mesh archives get their own files: a full unhinted shard never blocks
/// saving them. Off, the stem is the legacy one.
pub(super) fn archive_prefix(legacy: &'static str, graphics_hints: bool) -> std::borrow::Cow<'static, str> {
    if graphics_hints { format!("{legacy}-hints").into() } else { legacy.into() }
}

/// The file stem of a compute archive. Direct MSL pipelines
/// (`VICTORY_SHADER_DIRECT_MSL=1`) are collected in shards of their own
/// (`compute-pso-dmsl-v2`), so they and MSC's pipelines never fill each other's
/// shards nor seed each other's warm archives; `-flags` with the archive flags lever.
/// The direct stem carries a version: v1 shards (`compute-pso-dmsl[-flags]`) hold
/// pipelines compiled as MSL 3.1, whose safe math pragma did not apply, and a run
/// never opens them. `rays` (`VICTORY_SHADER_RT_OPT=1`) gives the direct stem `-rtopt2`:
/// its programs' sources differ, but their pipeline keys are MSC's, so the two forms
/// never share a shard. `2` (W12-179): their sources have canonical value names, so no
/// pipeline collected from a source printed with the names as printed (`-rtopt`) is kept.
/// Off, and for MSC's stems, the names are as before.
pub(super) fn compute_archive_prefix(direct: bool, flags: bool, rays: bool) -> &'static str {
    match (direct, flags, rays && direct) {
        (false, false, _) => "compute-pso",
        (false, true, _) => "compute-pso-flags",
        (true, false, false) => "compute-pso-dmsl-v2",
        (true, true, false) => "compute-pso-dmsl-v2-flags",
        (true, false, true) => "compute-pso-dmsl-v2-rtopt2",
        (true, true, true) => "compute-pso-dmsl-v2-flags-rtopt2",
    }
}

/// MSC's compute `prefix` with `-tgcap` when its pipelines carry their threadgroup size
/// (`VICTORY_METAL_PSO_TG_CAP`): their descriptors differ, so they never fill or seed the
/// shards of a run without it; off, `prefix`.
pub(super) fn tg_cap_prefix(prefix: &'static str, tg_cap: bool) -> std::borrow::Cow<'static, str> {
    if tg_cap { format!("{prefix}-tgcap").into() } else { prefix.into() }
}

/// The mesh `prefix` with `-mtcap` when mesh pipelines carry their threadgroup sizes
/// (`VICTORY_METAL_MESH_TG_CAP`): their descriptors differ, so they never fill or seed
/// the shards of a run without it; off, `prefix`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn mesh_tg_cap_prefix(prefix: std::borrow::Cow<'static, str>, mesh_tg_cap: bool) -> std::borrow::Cow<'static, str> {
    if mesh_tg_cap { format!("{prefix}-mtcap").into() } else { prefix }
}

/// `prefix` with `-nfcmp` when direct MSL runs under native compares (`native_fcmp`), so
/// those pipelines never fill or seed the shards of a run without them; off, `prefix`.
pub(super) fn native_fcmp_prefix(prefix: std::borrow::Cow<'static, str>, native_fcmp: bool) -> std::borrow::Cow<'static, str> {
    if native_fcmp { format!("{prefix}-nfcmp").into() } else { prefix }
}

/// The base file of `shard`; shard 0 drops its index unless `numbered`.
pub(super) fn archive_file_name(prefix: &str, shard: usize, numbered: bool) -> String {
    if shard != 0 || numbered {
        format!("{prefix}-{shard}.metallib")
    } else {
        format!("{prefix}.metallib")
    }
}

pub(super) struct RenderArchiveFiles {
    base: PathBuf,
    base_name: Option<String>,
    generations: Vec<(u64, String)>,
}

impl RenderArchiveFiles {
    pub(super) fn scan(base: &Path) -> io::Result<Self> {
        let base_name = base.file_name().and_then(|name| name.to_str()).unwrap();
        let stem = base_name.strip_suffix(".metallib").unwrap();
        let generation_prefix = format!("{stem}.g");
        let mut found_base = None;
        let mut generations = Vec::new();
        for entry in std::fs::read_dir(base.parent().unwrap())? {
            let Ok(name) = entry?.file_name().into_string() else {
                continue;
            };
            if name.eq_ignore_ascii_case(base_name) {
                if found_base.is_none() || name == base_name {
                    found_base = Some(name);
                }
            } else if let Some(index) = generation_index(&generation_prefix, &name) {
                generations.push((index, name));
            }
        }
        generations.sort_unstable();
        Ok(Self {
            base: base.to_owned(),
            base_name: found_base,
            generations,
        })
    }

    pub(super) fn names(&self) -> impl Iterator<Item = &str> {
        self.base_name
            .as_deref()
            .into_iter()
            .chain(self.generations.iter().map(|(_, name)| name.as_str()))
    }

    pub(super) fn next_destination(&self) -> Option<PathBuf> {
        if self.generations.len() >= MAX_RENDER_GENERATIONS {
            return None;
        }
        if self.base_name.is_none() {
            return Some(self.base.clone());
        }
        let next_gen = self
            .generations
            .last()
            .map_or(0, |(index, _)| *index)
            .checked_add(1)?;
        let stem = self.base.file_stem().unwrap().to_str().unwrap();
        Some(
            self.base
                .with_file_name(format!("{stem}.g{next_gen}.metallib")),
        )
    }

    fn fills_last_slot(&self) -> bool {
        self.base_name.is_some() && self.generations.len() + 1 == MAX_RENDER_GENERATIONS
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Publication {
    Saved,
    SavedAtLimit,
    AtLimit,
}

pub(super) fn publish(
    staging: &Path,
    base: &Path,
    fallback: impl Fn(&Path) -> io::Result<()>,
) -> io::Result<Publication> {
    loop {
        let files = RenderArchiveFiles::scan(base)?;
        let Some(destination) = files.next_destination() else {
            return Ok(Publication::AtLimit);
        };
        // A hard link publishes the complete file atomically and fails if
        // another process claimed this name. The staging directory is temporary.
        let result = match std::fs::hard_link(staging, &destination) {
            Err(error) if can_retry_with_rename(&error) => fallback(&destination),
            result => result,
        };
        match result {
            Ok(()) if files.fills_last_slot() => return Ok(Publication::SavedAtLimit),
            Ok(()) => return Ok(Publication::Saved),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
}

fn can_retry_with_rename(error: &io::Error) -> bool {
    if matches!(error.kind(), io::ErrorKind::PermissionDenied | io::ErrorKind::Unsupported) {
        return true;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{ERROR_GEN_FAILURE, ERROR_INVALID_FUNCTION};
        // Wine maps unrecognized host errno values, including ENOTSUP, to STATUS_UNSUCCESSFUL.
        matches!(
            error.raw_os_error().map(|code| code as u32),
            Some(ERROR_GEN_FAILURE | ERROR_INVALID_FUNCTION)
        )
    }
    #[cfg(not(windows))]
    false
}

fn generation_index(prefix: &str, name: &str) -> Option<u64> {
    let (head, rest) = name.split_at_checked(prefix.len())?;
    if !head.eq_ignore_ascii_case(prefix) {
        return None;
    }
    let index = rest.to_ascii_lowercase();
    let index = index.strip_suffix(".metallib")?;
    if !index.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    index.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hard_link_only(_: &Path) -> io::Result<()> {
        panic!("host filesystem should support hard links")
    }

    #[test]
    fn warm_checkpoints_repeat_after_each_interval() {
        let interval = WARM_CHECKPOINT_INTERVAL;
        assert_eq!(interval, Duration::from_secs(180));
        let mut last_checkpoint = Duration::ZERO;
        let mut checkpoints = Vec::new();
        for seconds in 0..=540 {
            let now = Duration::from_secs(seconds);
            if should_checkpoint(now - last_checkpoint, interval) {
                checkpoints.push(seconds);
                last_checkpoint = now;
            }
        }
        assert_eq!(checkpoints, [180, 360, 540]);
    }

    #[test]
    fn render_saves_batch_small_collectors_and_flush_on_shutdown() {
        let interval = Duration::from_secs(120);
        assert!(!render_save_due(0, interval, None, true));
        assert!(!render_save_due(
            63,
            interval - Duration::from_millis(1),
            None,
            false
        ));
        assert!(render_save_due(64, Duration::ZERO, None, false));
        assert!(render_save_due(1, interval, None, false));
        assert!(render_save_due(1, Duration::ZERO, None, true));
    }

    #[test]
    fn failed_render_save_backs_off_until_retry_or_shutdown() {
        let interval = Duration::from_secs(120);
        let backoff = Duration::from_secs(30);
        let too_soon = Some(backoff - Duration::from_millis(1));
        assert!(!render_save_due(64, Duration::ZERO, too_soon, false));
        assert!(!render_save_due(1, interval, too_soon, false));
        assert!(render_save_due(64, Duration::ZERO, Some(backoff), false));
        assert!(render_save_due(1, Duration::ZERO, too_soon, true));
    }

    #[test]
    fn opens_only_matching_generations_in_numeric_order() {
        let dir = tempfile::tempdir().unwrap();
        for name in [
            "render-pso.metallib",
            "render-pso.g10.metallib",
            "render-pso.g1.metallib",
            "render-pso.g2.metallib",
            "render-pso.g.metallib",
            "render-pso.g+4.metallib",
            "render-pso.g11.tmp.metallib",
            "render-pso.g12.metallib.tmp",
            "render-pso-3.g2.metallib",
            "mesh-pso.g1.metallib",
        ] {
            std::fs::write(dir.path().join(name), []).unwrap();
        }
        let files = RenderArchiveFiles::scan(&dir.path().join("render-pso.metallib")).unwrap();
        assert_eq!(
            files.names().collect::<Vec<_>>(),
            [
                "render-pso.metallib",
                "render-pso.g1.metallib",
                "render-pso.g2.metallib",
                "render-pso.g10.metallib",
            ]
        );
        assert_eq!(
            files.next_destination(),
            Some(dir.path().join("render-pso.g11.metallib"))
        );

        let base = dir.path().join("render-pso-3.metallib");
        let files = RenderArchiveFiles::scan(&base).unwrap();
        assert_eq!(
            files.names().collect::<Vec<_>>(),
            ["render-pso-3.g2.metallib"]
        );
        assert_eq!(files.next_destination(), Some(base.clone()));
        std::fs::write(&base, []).unwrap();
        let files = RenderArchiveFiles::scan(&base).unwrap();
        assert_eq!(
            files.next_destination(),
            Some(dir.path().join("render-pso-3.g3.metallib"))
        );
    }

    #[test]
    fn generation_cap_keeps_all_existing_files_available() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("mesh-pso.metallib");
        std::fs::write(&base, []).unwrap();
        for index in 1..MAX_RENDER_GENERATIONS {
            std::fs::write(dir.path().join(format!("mesh-pso.g{index}.metallib")), []).unwrap();
        }
        let staging = dir.path().join("staged.tmp");
        std::fs::write(&staging, b"collector").unwrap();
        assert_eq!(publish(&staging, &base, hard_link_only).unwrap(), Publication::SavedAtLimit);
        assert_eq!(
            std::fs::read(dir.path().join("mesh-pso.g32.metallib")).unwrap(),
            b"collector"
        );
        assert_eq!(publish(&staging, &base, hard_link_only).unwrap(), Publication::AtLimit);
        std::fs::write(
            dir.path()
                .join(format!("mesh-pso.g{}.metallib", MAX_RENDER_GENERATIONS + 1)),
            [],
        )
        .unwrap();
        let files = RenderArchiveFiles::scan(&base).unwrap();
        assert_eq!(files.names().count(), 2 + MAX_RENDER_GENERATIONS);
        assert!(files.next_destination().is_none());
        assert_eq!(
            publish(&dir.path().join("unused"), &base, hard_link_only).unwrap(),
            Publication::AtLimit
        );
    }

    #[test]
    fn hints_off_keeps_the_legacy_archive_names() {
        for (legacy, shard, name) in [
            ("render-pso", 0, "render-pso.metallib"),
            ("render-pso", 3, "render-pso-3.metallib"),
            ("mesh-pso", 0, "mesh-pso.metallib"),
            ("mesh-pso", 5, "mesh-pso-5.metallib"),
        ] {
            assert_eq!(archive_file_name(&archive_prefix(legacy, false), shard, false), name);
        }
        assert_eq!(archive_file_name(&archive_prefix("compute-pso", false), 0, true), "compute-pso-0.metallib");
    }

    #[test]
    fn direct_msl_compute_archives_never_open_msl_3_1_shards() {
        // v1 shards hold pipelines compiled as MSL 3.1 (no safe math); MSC's names stay.
        for shard in 0..super::super::metal_pso_worker::ARCHIVE_SHARDS {
            for flags in [false, true] {
                let direct = archive_file_name(compute_archive_prefix(true, flags, false), shard, true);
                let v1 = if flags { "compute-pso-dmsl-flags" } else { "compute-pso-dmsl" };
                assert_ne!(direct, format!("{v1}-{shard}.metallib"));
                assert_ne!(direct, format!("{v1}.metallib"));
            }
        }
        assert_eq!(compute_archive_prefix(false, false, false), "compute-pso");
        assert_eq!(compute_archive_prefix(false, true, false), "compute-pso-flags");
    }

    #[test]
    fn direct_msl_compute_archives_have_their_own_names() {
        for (direct, flags, rays, shard, name) in [
            (false, false, false, 0, "compute-pso-0.metallib"),
            (false, true, false, 7, "compute-pso-flags-7.metallib"),
            (true, false, false, 0, "compute-pso-dmsl-v2-0.metallib"),
            (true, false, false, 7, "compute-pso-dmsl-v2-7.metallib"),
            (true, true, false, 7, "compute-pso-dmsl-v2-flags-7.metallib"),
            // VICTORY_SHADER_RT_OPT=1: direct MSL alone moves; MSC's names stay.
            (false, false, true, 0, "compute-pso-0.metallib"),
            (false, true, true, 7, "compute-pso-flags-7.metallib"),
            (true, false, true, 0, "compute-pso-dmsl-v2-rtopt2-0.metallib"),
            (true, true, true, 7, "compute-pso-dmsl-v2-flags-rtopt2-7.metallib"),
        ] {
            assert_eq!(archive_file_name(compute_archive_prefix(direct, flags, rays), shard, true), name);
        }
        // No compute stem is another's, nor a graphics one.
        let stems = [
            compute_archive_prefix(false, false, false),
            compute_archive_prefix(false, true, false),
            compute_archive_prefix(true, false, false),
            compute_archive_prefix(true, true, false),
            compute_archive_prefix(true, false, true),
            compute_archive_prefix(true, true, true),
            "render-pso",
            "mesh-pso",
        ];
        for (i, a) in stems.iter().enumerate() {
            for b in &stems[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    #[test]
    fn hinted_archives_have_their_own_names() {
        for (legacy, shard, name) in [
            ("render-pso", 0, "render-pso-hints.metallib"),
            ("render-pso", 3, "render-pso-hints-3.metallib"),
            ("mesh-pso", 0, "mesh-pso-hints.metallib"),
            ("mesh-pso", 5, "mesh-pso-hints-5.metallib"),
        ] {
            assert_eq!(archive_file_name(&archive_prefix(legacy, true), shard, false), name);
        }
    }

    #[test]
    fn full_unhinted_shard_does_not_block_hinted_saves() {
        let dir = tempfile::tempdir().unwrap();
        for shard in [0, 3] {
            let legacy = dir.path().join(archive_file_name("mesh-pso", shard, false));
            let stem = legacy.file_stem().unwrap().to_str().unwrap().to_owned();
            std::fs::write(&legacy, []).unwrap();
            for index in 1..=MAX_RENDER_GENERATIONS {
                std::fs::write(dir.path().join(format!("{stem}.g{index}.metallib")), []).unwrap();
            }
            assert!(RenderArchiveFiles::scan(&legacy).unwrap().next_destination().is_none());

            let hinted = dir.path().join(archive_file_name(&archive_prefix("mesh-pso", true), shard, false));
            let files = RenderArchiveFiles::scan(&hinted).unwrap();
            assert_eq!(files.names().count(), 0);
            assert_eq!(files.next_destination(), Some(hinted.clone()));
            let staging = dir.path().join("hinted.tmp");
            std::fs::write(&staging, b"hinted").unwrap();
            assert_eq!(publish(&staging, &hinted, hard_link_only).unwrap(), Publication::Saved);
            std::fs::remove_file(&staging).unwrap();
            // the legacy shard still sees only its own files
            assert_eq!(RenderArchiveFiles::scan(&legacy).unwrap().names().count(), MAX_RENDER_GENERATIONS + 1);
        }
    }

    #[test]
    fn concurrent_publication_preserves_both_collectors() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("render-pso.metallib");
        let first = dir.path().join("first.tmp");
        let second = dir.path().join("second.tmp");
        std::fs::write(&first, b"first").unwrap();
        std::fs::write(&second, b"second").unwrap();
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let (start, base) = (&start, &base);
            for staging in [&first, &second] {
                scope.spawn(move || {
                    start.wait();
                    assert_eq!(publish(staging, base, hard_link_only).unwrap(), Publication::Saved);
                });
            }
        });
        let mut contents = [
            std::fs::read(&base).unwrap(),
            std::fs::read(dir.path().join("render-pso.g1.metallib")).unwrap(),
        ];
        contents.sort();
        assert_eq!(contents, [b"first".to_vec(), b"second".to_vec()]);
    }
}
