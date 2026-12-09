//! What direct MSL compute pipelines (`VICTORY_SHADER_DIRECT_MSL=1`,
//! [`super::metal_direct_msl`]) keep between runs, and what they count.
//!
//! * **`.vmsl` entries.** The printer's answer for one program, in the Metal cache folder
//!   beside MSC's `.vmsc` conversions: the MSL source, or why the program has none. The key
//!   ([`key`]) hashes the printer's version ([`printer_version`]: every translator source,
//!   which includes the printer's), the translated DXIL the MSC path converts, the top-level
//!   layout the source reads its roots at, the threadgroup MSC reflects, and the math mode
//!   the source asks for (`VICTORY_SHADER_DIRECT_MSL_FAST_MATH`). A warm boot reads the entry
//!   and neither translates the container again nor prints it.
//! * **`.dmsl.metallib` entries.** The optional binary Metal library of a compute `.vmsl`
//!   source, compiled offline and stored under the same key. It avoids compiling MSL source
//!   to obtain the library for pipeline archive lookup. Readers fall back to source when the
//!   library is invalid or fails to load and leave the cached file in place.
//! * **Archive.** A direct pipeline is collected in compute `MTLBinaryArchive` shards of its
//!   own, `compute-pso-dmsl-v2[-flags]-N.metallib`, never in MSC's `compute-pso` shards: the two
//!   kinds neither fill each other's shards nor seed each other's warm archives. The stem is
//!   versioned: v1 shards (`compute-pso-dmsl[-flags]`) hold MSL 3.1 pipelines without safe
//!   math, and a run never opens them (keys keep the MSC shard byte, so only the stem
//!   separates the two). A program
//!   the printer refuses, or whose source Metal does not compile, keeps MSC's pipeline in
//!   MSC's shard. Its key is [`pso_key`]: the program's MSC key with a domain tag of its own
//!   per math mode, so MSC, safe direct and fast direct pipelines never share a key. It keeps the MSC key's shard index (the first
//!   byte), the one the PSO job's scheduler slot was taken for. A render or mesh pipeline
//!   with a direct fragment (`VICTORY_SHADER_DIRECT_MSL_PS=1`) takes [`fragment_pso_key`]:
//!   the MSC pair's key under fragment tags, again one per math mode, none shared with compute.
//! * **Telemetry.** `[vm-direct-msl]` lines ([`Stats::line`]), only with the switch on.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::msl::{Binding, Location, MathMode};

/// The entries' file suffix.
pub(super) const SUFFIX: &str = "vmsl";

/// Bumped when the entries' encoding changes.
const FORMAT: u8 = 1;
const MAGIC: &[u8; 4] = b"VMSL";
const SOURCE: u8 = 0;
const REFUSED: u8 = 1;

/// What identifies the printer and the translator under it: the BLAKE3 of the translator's
/// sources (`msl` included, [`victory_shader::sources`]) and dependencies, and of this file
/// (the entries' encoding).
pub(super) fn printer_version() -> &'static [u8; 32] {
    static VERSION: OnceLock<[u8; 32]> = OnceLock::new();
    VERSION.get_or_init(|| printer_version_of(victory_shader::sources()))
}

fn printer_version_of<'a>(sources: impl Iterator<Item = &'a str>) -> [u8; 32] {
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL printer version");
    for source in sources.chain([include_str!("metal_direct_msl_cache.rs")]) {
        hash.update(&(source.len() as u64).to_le_bytes());
        hash.update(source.as_bytes());
    }
    hash.update(victory_shader::DEPENDENCY_HASH.as_bytes());
    hash.update(&[FORMAT]);
    *hash.finalize().as_bytes()
}

/// What identifies the printer's 64-bit narrowing (`msl/narrow.rs`,
/// [`victory_shader::msl::NARROW64_SOURCE`]), which [`printer_version`] leaves out: only a form
/// printed with `narrow64` on reads it, and only that form's keys hash this
/// (`metal_direct_msl::narrow_apart`).
pub(super) fn narrow64_version() -> &'static [u8; 32] {
    static VERSION: OnceLock<[u8; 32]> = OnceLock::new();
    VERSION.get_or_init(|| *blake3::Hasher::new_derive_key("victory-gpu direct MSL narrow64 version").update(victory_shader::msl::NARROW64_SOURCE.as_bytes()).finalize().as_bytes())
}

/// The `.vmsl` key of a program translated as `dxil`, printed for the top-level `layout`
/// with `threadgroup` threads in `math` mode, by the printer `version`.
pub(super) fn key(
    version: &[u8; 32],
    dxil: &[u8],
    layout: &[Location],
    threadgroup: [u32; 3],
    math: MathMode,
) -> blake3::Hash {
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL source v1");
    hash.update(version);
    hash.update(&(dxil.len() as u64).to_le_bytes());
    hash.update(dxil);
    hash.update(&(layout.len() as u32).to_le_bytes());
    for location in layout {
        let (kind, slot) = match location.binding {
            Binding::UserData => (0u8, 0u8),
            Binding::RootCbv(s) => (1, s),
            Binding::RootSrv(s) => (2, s),
            Binding::RootUav(s) => (3, s),
            Binding::TableSrv(s) => (4, s),
            Binding::TableUav(s) => (5, s),
            Binding::StaticSamplers => (6, 0),
        };
        hash.update(&[kind, slot]);
        hash.update(&location.offset.to_le_bytes());
    }
    for n in threadgroup {
        hash.update(&n.to_le_bytes());
    }
    hash.update(&[match math {
        MathMode::Safe => 0u8,
        MathMode::Fast => 1,
    }]);
    hash.finalize()
}

/// The file name of `key`'s entry in the Metal cache folder.
pub(super) fn name(key: &blake3::Hash) -> String {
    format!("{}.{SUFFIX}", &key.to_hex()[..32])
}

/// The entry of `key` in the Metal cache folder `dir`.
pub(super) fn path(dir: &Path, key: &blake3::Hash) -> PathBuf {
    dir.join(name(key))
}

/// The offline-compiled Metal library beside the `.vmsl` entry.
pub(super) fn air_path(dir: &Path, key: &blake3::Hash) -> PathBuf {
    dir.join(format!("{}.dmsl.metallib", &key.to_hex()[..32]))
}

/// The MTLB header is 88 bytes and records the total file size at offset 0x10.
pub(super) fn has_air_header(bytes: &[u8]) -> bool {
    bytes.len() >= 88
        && bytes.starts_with(b"MTLB")
        && u64::from_le_bytes(bytes[0x10..0x18].try_into().unwrap()) == bytes.len() as u64
}

pub(super) fn emit_only_for(value: Option<&str>) -> bool {
    value == Some("1")
}

/// The key a direct pipeline in `math` mode of the program whose MSC compute key is `msc` has
/// in the direct MSL compute archive (see the module notes). Never equal to `msc`; same shard
/// index.
pub(super) fn pso_key(msc: [u8; 32], math: MathMode) -> [u8; 32] {
    domain_key(
        match math {
            MathMode::Safe => "victory-gpu direct MSL compute PSO v2",
            MathMode::Fast => "victory-gpu direct MSL compute PSO fast math v2",
        },
        msc,
    )
}

/// The archive key of a graphics pipeline whose fragment is direct MSL in `math` mode: the
/// MSC pair's key with a domain tag of its own (one per mode, none shared with compute) and
/// the same shard (the first byte).
pub(super) fn fragment_pso_key(msc: [u8; 32], math: MathMode) -> [u8; 32] {
    domain_key(
        match math {
            MathMode::Safe => "victory-gpu direct MSL fragment PSO v2",
            MathMode::Fast => "victory-gpu direct MSL fragment PSO fast math v2",
        },
        msc,
    )
}

fn domain_key(domain: &str, msc: [u8; 32]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new_derive_key(domain);
    hash.update(&msc);
    let mut key = *hash.finalize().as_bytes();
    key[0] = msc[0];
    if key == msc {
        key[31] ^= 1;
    }
    key
}

/// The printer's answer for one program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Entry {
    /// The complete MSL source.
    Source(String),
    /// Why the program has no direct MSL (it stays on MSC).
    Refused(String),
}

pub(super) fn encode(entry: &Entry) -> Vec<u8> {
    let (kind, text) = match entry {
        Entry::Source(text) => (SOURCE, text),
        Entry::Refused(text) => (REFUSED, text),
    };
    let mut bytes = Vec::with_capacity(10 + text.len());
    bytes.extend(MAGIC);
    bytes.push(FORMAT);
    bytes.push(kind);
    bytes.extend((text.len() as u32).to_le_bytes());
    bytes.extend(text.as_bytes());
    bytes
}

/// `None` for anything [`encode`] did not write whole.
pub(super) fn decode(bytes: &[u8]) -> Option<Entry> {
    let rest = bytes.strip_prefix(MAGIC)?;
    let (&[format, kind], rest) = rest.split_first_chunk::<2>()?;
    let (len, text) = rest.split_first_chunk::<4>()?;
    if format != FORMAT || u32::from_le_bytes(*len) as usize != text.len() {
        return None;
    }
    let text = String::from_utf8(text.to_vec()).ok()?;
    match kind {
        SOURCE if !text.is_empty() => Some(Entry::Source(text)),
        REFUSED => Some(Entry::Refused(text)),
        _ => None,
    }
}

/// The entry at `path`; `None` when there is none or it does not read back whole (a damaged
/// one is removed, the caller prints the program again and writes it anew).
pub(super) fn load(path: &Path) -> Option<Entry> {
    let bytes = crate::read_file(path).ok()?;
    let entry = decode(&bytes);
    if entry.is_none() {
        tracing::debug!(path = %path.display(), "unreadable direct MSL cache entry; printing again");
        let _ = std::fs::remove_file(path);
    }
    entry
}

/// Writes `entry` at `path` atomically: a reader sees the old entry, none, or the new one.
pub(super) fn store(path: &Path, entry: &Entry) -> Result<(), String> {
    let bytes = encode(entry);
    let mut file = tempfile::Builder::new()
        .prefix("vmsl-")
        .suffix(".tmp")
        .tempfile_in(path.parent().unwrap_or_else(|| Path::new(".")))
        .map_err(|error| format!("creating temp for {}: {error}", path.display()))?;
    file.write_all(&bytes)
        .map_err(|error| format!("writing {}: {error}", file.path().display()))?;
    // Close the handle before renaming (Wine).
    let tmp = file.into_temp_path();
    if let Err(error) = tmp.persist(path) {
        // Another writer's identical entry may hold the name (Wine); accept only that.
        if !crate::read_file(path).is_ok_and(|published| published == bytes) {
            return Err(format!("publishing {}: {error}", path.display()));
        }
    }
    Ok(())
}

/// One counted outcome of a direct MSL program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Event {
    /// A `.vmsl` entry was read (a source or a refusal); nothing was translated or printed.
    HitDisk,
    /// A direct pipeline was compiled by Metal (no archive, or not in it).
    Compiled,
    /// A direct pipeline came from the compute binary archive.
    ArchiveHit,
    /// An offline-compiled direct Metal library loaded successfully.
    AirHit,
    /// The printer refused the program (now or in the entry read): MSC's pipeline is kept.
    FallbackUnsupported,
    /// Metal did not compile the source or its pipeline: MSC's pipeline is kept.
    FallbackMetalErr,
}

/// The `[vm-direct-msl]` counters.
#[derive(Default)]
pub(super) struct Stats {
    hits_disk: AtomicU64,
    compiled: AtomicU64,
    archive_hits: AtomicU64,
    air_hits: AtomicU64,
    fallback_unsupported: AtomicU64,
    fallback_metal_err: AtomicU64,
}

impl Stats {
    pub(super) const fn new() -> Self {
        Self {
            hits_disk: AtomicU64::new(0),
            compiled: AtomicU64::new(0),
            archive_hits: AtomicU64::new(0),
            air_hits: AtomicU64::new(0),
            fallback_unsupported: AtomicU64::new(0),
            fallback_metal_err: AtomicU64::new(0),
        }
    }

    fn counter(&self, event: Event) -> &AtomicU64 {
        match event {
            Event::HitDisk => &self.hits_disk,
            Event::Compiled => &self.compiled,
            Event::ArchiveHit => &self.archive_hits,
            Event::AirHit => &self.air_hits,
            Event::FallbackUnsupported => &self.fallback_unsupported,
            Event::FallbackMetalErr => &self.fallback_metal_err,
        }
    }

    /// Counts `event`; whether a line is due now (the first eight events, then every 64th).
    pub(super) fn note(&self, event: Event) -> bool {
        self.counter(event).fetch_add(1, Ordering::Relaxed);
        let total = self.total();
        total <= 8 || total.is_multiple_of(64)
    }

    fn total(&self) -> u64 {
        [
            &self.hits_disk,
            &self.compiled,
            &self.archive_hits,
            &self.air_hits,
            &self.fallback_unsupported,
            &self.fallback_metal_err,
        ]
        .iter()
        .map(|n| n.load(Ordering::Relaxed))
        .sum()
    }

    pub(super) fn get(&self, event: Event) -> u64 {
        self.counter(event).load(Ordering::Relaxed)
    }

    pub(super) fn line(&self) -> String {
        format!(
            "[vm-direct-msl] hits_disk={} compiled={} archive_hits={} air_hits={} fallback_unsupported={} fallback_metal_err={}",
            self.get(Event::HitDisk),
            self.get(Event::Compiled),
            self.get(Event::ArchiveHit),
            self.get(Event::AirHit),
            self.get(Event::FallbackUnsupported),
            self.get(Event::FallbackMetalErr),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// W12-196: a printer edit (here a comment) keeps the DXIL key ([`crate::legacy_shader_cache`])
    /// and changes the printer version; an edit of any DXIL source changes both.
    #[test]
    fn an_msl_edit_keeps_the_dxil_key_and_a_dxil_edit_changes_both() {
        use victory_shader::{DXIL_SOURCES, MSL_SOURCES, Source};
        let keys = |edited: Option<&str>| {
            let text = |&(path, text): &Source| {
                if edited == Some(path) { format!("{text}\n// an edited comment\n") } else { text.to_owned() }
            };
            let dxil: Vec<String> = DXIL_SOURCES.iter().map(text).collect();
            // (`msl/narrow.rs` is keyed apart, by `narrow64_version`: W12-201b; `msl/lean.rs` by
            // `metal_direct_msl_lean::version`: W12-227; `msl/fast_bounds.rs` by
            // `metal_direct_msl_fast_bounds::version`: W12-242; `msl/bounds_v2.rs` by
            // `metal_direct_msl_bounds_v2::version`: W12-250; `msl/tex_read.rs` by
            // `metal_direct_msl_tex_read::version`: W12-255; `msl/bool_fold.rs` by
            // `metal_direct_msl_remat_v3::version`: W12-265; `msl/agx_uniform.rs` by
            // `metal_direct_msl_agx_uniform::version`: W12-284; `msl/agx_vec_ballot.rs` by
            // `metal_direct_msl_agx_vec_ballot::version`: W12-294)
            let apart = [
                victory_shader::NARROW64_PATH,
                victory_shader::LEAN_PATH,
                victory_shader::FAST_BOUNDS_PATH,
                victory_shader::BOUNDS_V2_PATH,
                victory_shader::BOUNDS_V3_PATH,
                victory_shader::TEX_READ_PATH,
                victory_shader::BOOL_FOLD_PATH,
                victory_shader::AGX_UNIFORM_PATH,
                victory_shader::AGX_VEC_BALLOT_PATH,
            ];
            let msl: Vec<String> = MSL_SOURCES
                .iter()
                .filter(|s| !apart.contains(&s.0))
                .map(text)
                .collect();
            let translator = crate::legacy_shader_cache::translator_sources(dxil.iter().map(String::as_str));
            (*translator.finalize().as_bytes(), printer_version_of(dxil.iter().chain(&msl).map(String::as_str)))
        };
        let unedited = keys(None);
        let translator = crate::legacy_shader_cache::translator_sources(victory_shader::dxil_sources());
        assert_eq!(unedited, (*translator.finalize().as_bytes(), *printer_version()), "the keys the cache uses");
        assert!(!MSL_SOURCES.is_empty());
        for &(path, _) in MSL_SOURCES {
            let (dxil, printer) = keys(Some(path));
            assert_eq!(dxil, unedited.0, "{path} kept the DXIL key");
            if [
                victory_shader::NARROW64_PATH,
                victory_shader::LEAN_PATH,
                victory_shader::FAST_BOUNDS_PATH,
                victory_shader::BOUNDS_V2_PATH,
                victory_shader::BOUNDS_V3_PATH,
                victory_shader::TEX_READ_PATH,
                victory_shader::BOOL_FOLD_PATH,
                victory_shader::AGX_UNIFORM_PATH,
                victory_shader::AGX_VEC_BALLOT_PATH,
            ]
            .contains(&path)
            {
                assert_eq!(printer, unedited.1, "{path} keeps the printer version");
            } else {
                assert_ne!(printer, unedited.1, "{path} changed the printer version");
            }
        }
        for &(path, _) in DXIL_SOURCES {
            let (dxil, printer) = keys(Some(path));
            assert_ne!(dxil, unedited.0, "{path} changed the DXIL key");
            assert_ne!(printer, unedited.1, "{path} changed the printer version");
        }
    }

    fn layout() -> Vec<Location> {
        vec![
            Location { binding: Binding::UserData, offset: 0 },
            Location { binding: Binding::RootCbv(1), offset: 8 },
            Location { binding: Binding::TableUav(2), offset: 16 },
        ]
    }

    const DXIL: &[u8] = b"DXBC translated compute program";
    const VERSION: [u8; 32] = [7; 32];

    #[test]
    fn air_path_shares_the_compute_source_key() {
        let dir = Path::new("metal");
        let key = blake3::Hash::from_bytes([0xab; 32]);
        assert_eq!(air_path(dir, &key), dir.join("abababababababababababababababab.dmsl.metallib"));
        assert_eq!(air_path(dir, &key), path(dir, &key).with_extension("dmsl.metallib"));
    }

    #[test]
    fn air_header_requires_magic_complete_header_and_matching_size() {
        let mut library = [0u8; 96];
        library[..4].copy_from_slice(b"MTLB");
        library[0x10..0x18].copy_from_slice(&96u64.to_le_bytes());
        assert!(has_air_header(&library));
        assert!(!has_air_header(b"MTLB"));
        assert!(!has_air_header(&library[..95]));
        library[0x10..0x18].copy_from_slice(&87u64.to_le_bytes());
        assert!(!has_air_header(&library[..87]));
        library[0x10..0x18].copy_from_slice(&88u64.to_le_bytes());
        assert!(has_air_header(&library[..88]));
        assert!(!has_air_header(&library));
        library[0] = b'V';
        assert!(!has_air_header(&library[..88]));
    }

    #[test]
    fn emit_only_is_opt_in() {
        assert!(!emit_only_for(None));
        for off in ["", "0", "true", "on", "2", " 1", "1\n"] {
            assert!(!emit_only_for(Some(off)), "{off:?}");
        }
        assert!(emit_only_for(Some("1")));
    }

    #[test]
    fn entries_round_trip_through_disk() {
        let dir = tempfile::tempdir().unwrap();
        let k = key(&VERSION, DXIL, &layout(), [64, 1, 1], MathMode::Safe);
        let at = path(dir.path(), &k);
        assert_eq!(at.extension().unwrap(), SUFFIX);
        assert_eq!(at.file_name().unwrap().to_str(), Some(name(&k).as_str()), "logs name the entry read");
        assert!(load(&at).is_none(), "a cold cache has no entry");

        let source = Entry::Source("kernel void vm_main() {}\n".into());
        store(&at, &source).unwrap();
        assert_eq!(load(&at), Some(source));

        let refused = Entry::Refused("direct MSL: sampling".into());
        store(&at, &refused).unwrap();
        assert_eq!(load(&at), Some(refused), "a newer entry replaces the old one");
        let temps = std::fs::read_dir(dir.path()).unwrap().count();
        assert_eq!(temps, 1, "no temporary file is left behind");
    }

    #[test]
    fn damaged_entries_are_misses_and_are_removed() {
        let dir = tempfile::tempdir().unwrap();
        let at = path(dir.path(), &key(&VERSION, DXIL, &layout(), [64, 1, 1], MathMode::Safe));
        let whole = encode(&Entry::Source("kernel void vm_main() {}".into()));
        let mut wrong_format = whole.clone();
        wrong_format[4] = FORMAT + 1;
        let mut wrong_kind = whole.clone();
        wrong_kind[5] = 9;
        let mut not_utf8 = whole.clone();
        *not_utf8.last_mut().unwrap() = 0xff;
        let trailing = [whole.clone(), b"x".to_vec()].concat();
        let empty_source = encode(&Entry::Source(String::new()));
        let cases: [&[u8]; 9] = [
            &whole[..whole.len() - 1],
            &whole[..6],
            &[],
            b"VMSC",
            &wrong_format,
            &wrong_kind,
            &not_utf8,
            &trailing,
            &empty_source,
        ];
        for damaged in cases {
            std::fs::write(&at, damaged).unwrap();
            assert_eq!(load(&at), None, "{damaged:?}");
            assert!(!at.exists(), "a damaged entry is removed");
        }
        assert_eq!(decode(&encode(&Entry::Refused(String::new()))), Some(Entry::Refused(String::new())));
    }

    #[test]
    fn the_key_covers_printer_dxil_layout_and_threadgroup() {
        let base = key(&VERSION, DXIL, &layout(), [64, 1, 1], MathMode::Safe);
        assert_eq!(base, key(&VERSION, DXIL, &layout(), [64, 1, 1], MathMode::Safe));
        assert_ne!(base, key(&[8; 32], DXIL, &layout(), [64, 1, 1], MathMode::Safe), "printer version");
        assert_ne!(base, key(&VERSION, b"DXBC another program", &layout(), [64, 1, 1], MathMode::Safe), "DXIL");
        assert_ne!(base, key(&VERSION, DXIL, &layout(), [32, 2, 1], MathMode::Safe), "threadgroup");
        assert_ne!(base, key(&VERSION, DXIL, &layout()[..2], [64, 1, 1], MathMode::Safe), "one root fewer");
        let mut moved = layout();
        moved[2].offset = 24;
        assert_ne!(base, key(&VERSION, DXIL, &moved, [64, 1, 1], MathMode::Safe), "root offset");
        let mut retyped = layout();
        retyped[2].binding = Binding::TableSrv(2);
        assert_ne!(base, key(&VERSION, DXIL, &retyped, [64, 1, 1], MathMode::Safe), "root kind");
        let mut reslotted = layout();
        reslotted[1].binding = Binding::RootCbv(3);
        assert_ne!(base, key(&VERSION, DXIL, &reslotted, [64, 1, 1], MathMode::Safe), "root slot");
        assert_ne!(base, key(&VERSION, DXIL, &layout(), [64, 1, 1], MathMode::Fast), "math mode");
        assert_eq!(printer_version(), printer_version());
    }

    /// The printer version hashes no `msl/narrow.rs`: an edit of the narrowing keeps every
    /// `.vmsl` key of a run with `VICTORY_SHADER_DIRECT_MSL_CS` off; only the narrowed form's
    /// keys hash it (`narrow64_version`). The version is the sources' and this file's.
    #[test]
    fn printer_version_leaves_the_narrowing_to_its_own_form() {
        assert!(!victory_shader::sources().any(|s| s == victory_shader::msl::NARROW64_SOURCE));
        let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL printer version");
        for source in victory_shader::sources().chain([include_str!("metal_direct_msl_cache.rs")]) {
            hash.update(&(source.len() as u64).to_le_bytes());
            hash.update(source.as_bytes());
        }
        hash.update(victory_shader::DEPENDENCY_HASH.as_bytes());
        hash.update(&[FORMAT]);
        assert_eq!(printer_version(), hash.finalize().as_bytes());
        let narrow = blake3::Hasher::new_derive_key("victory-gpu direct MSL narrow64 version")
            .update(victory_shader::msl::NARROW64_SOURCE.as_bytes())
            .finalize();
        assert_eq!(narrow64_version(), narrow.as_bytes());
        assert_ne!(narrow64_version(), printer_version());
    }

    #[test]
    fn direct_pipelines_never_share_an_archive_key_with_msc() {
        for seed in 0u8..=255 {
            let msc = *blake3::hash(&[seed]).as_bytes();
            let safe = pso_key(msc, MathMode::Safe);
            let fast = pso_key(msc, MathMode::Fast);
            for (direct, math) in [(safe, MathMode::Safe), (fast, MathMode::Fast)] {
                assert_ne!(direct, msc);
                assert_eq!(direct[0], msc[0], "same archive shard as the job's slot");
                assert_eq!(direct, pso_key(msc, math), "stable across runs");
                // A direct key is no other program's MSC key either, nor a direct key of a direct key.
                assert_ne!(pso_key(direct, math), direct);
            }
            assert_ne!(safe, fast, "safe and fast math pipelines are kept apart");
        }
        let a = pso_key([1; 32], MathMode::Safe);
        let b = pso_key([2; 32], MathMode::Safe);
        assert_ne!(a, b);
    }

    #[test]
    fn the_safe_archive_key_is_the_one_before_fast_math() {
        let msc = [3; 32];
        let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL compute PSO v2");
        hash.update(&msc);
        let mut before = *hash.finalize().as_bytes();
        before[0] = msc[0];
        assert_eq!(pso_key(msc, MathMode::Safe), before);
    }

    #[test]
    fn direct_fragment_pipelines_have_archive_keys_of_their_own() {
        for seed in 0u8..=255 {
            let msc = *blake3::hash(&[seed]).as_bytes();
            let keys = [
                pso_key(msc, MathMode::Safe),
                pso_key(msc, MathMode::Fast),
                fragment_pso_key(msc, MathMode::Safe),
                fragment_pso_key(msc, MathMode::Fast),
            ];
            for (i, a) in keys.iter().enumerate() {
                assert_ne!(*a, msc);
                assert_eq!(a[0], msc[0], "same archive shard as the MSC pair");
                for b in &keys[i + 1..] {
                    assert_ne!(a, b, "compute/fragment x safe/fast keys are pairwise distinct");
                }
            }
            for math in [MathMode::Safe, MathMode::Fast] {
                assert_eq!(fragment_pso_key(msc, math), fragment_pso_key(msc, math), "stable across runs");
            }
        }
    }

    #[test]
    fn the_safe_fragment_archive_key_is_the_one_before_fast_math() {
        let msc = [3; 32];
        let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL fragment PSO v2");
        hash.update(&msc);
        let mut before = *hash.finalize().as_bytes();
        before[0] = msc[0];
        assert_eq!(fragment_pso_key(msc, MathMode::Safe), before);
    }

    #[test]
    fn fallbacks_and_hits_are_counted_apart() {
        let stats = Stats::new();
        assert!(stats.note(Event::HitDisk));
        assert!(stats.note(Event::HitDisk));
        assert!(stats.note(Event::FallbackUnsupported));
        assert!(stats.note(Event::Compiled));
        assert!(stats.note(Event::ArchiveHit));
        assert!(stats.note(Event::ArchiveHit));
        assert!(stats.note(Event::ArchiveHit));
        assert!(stats.note(Event::FallbackMetalErr));
        assert!(!stats.note(Event::AirHit));
        assert_eq!(stats.get(Event::HitDisk), 2);
        assert_eq!(stats.get(Event::Compiled), 1);
        assert_eq!(stats.get(Event::ArchiveHit), 3);
        assert_eq!(stats.get(Event::AirHit), 1);
        assert_eq!(stats.get(Event::FallbackUnsupported), 1);
        assert_eq!(stats.get(Event::FallbackMetalErr), 1);
        assert_eq!(
            stats.line(),
            "[vm-direct-msl] hits_disk=2 compiled=1 archive_hits=3 air_hits=1 fallback_unsupported=1 fallback_metal_err=1"
        );
        // After the first eight, a line every 64 events.
        let due: Vec<u64> = (10..=200).filter(|_| stats.note(Event::Compiled)).map(|_| stats.total()).collect();
        assert_eq!(due, [64, 128, 192]);
    }
}
