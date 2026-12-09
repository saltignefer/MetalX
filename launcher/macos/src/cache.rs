//! Cache readiness: the stamp a finished Warm leaves in its profile's cache, how the
//! launcher reads it back, and what the Warm & Play button does with the answer.

use crate::jobs::{State, read_json, write_json};
use crate::profile::{Profile, ProfileId};
use crate::runtime::Paths;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};

pub const STAMP: &str = "launcher-warm-stamp.json";

/// Keeps a profile cache's `shaders` and `metal` folders non-empty, so run-worker.sh never
/// seeds them from `metalvi-runtime/cache`, whose files another bridge made. Neither
/// readiness nor the stamp counts it; the runtime opens Metal archives by name only.
pub const NO_SEED: &str = ".launcher-no-seed";

/// A file in `<cache>/shaders`: a translated shader, whatever its name.
fn shader_file(name: &OsStr) -> bool {
    name != NO_SEED
}

/// A file in `<cache>/metal` that plays: a pipeline archive (`*.metallib`, but not a
/// `*.tmp.metallib` still being staged) or a converted shader (`*.vmsc`, `*.vmsg`), as
/// `victory-gpu`'s Metal backend names them (`metal.rs`, `metal_archive_files.rs`). Its
/// bookkeeping beside them (`used-pipelines.manifest`, `used-graphics-recipes.v1`,
/// `pso-failed.txt`, `image-bindings-*.bin`) and `NO_SEED` compile nothing.
fn compiled_metal(name: &OsStr) -> bool {
    let name = name.as_encoded_bytes().to_ascii_lowercase();
    (name.ends_with(b".metallib") && !name.ends_with(b".tmp.metallib"))
        || name.ends_with(b".vmsc")
        || name.ends_with(b".vmsg")
}

/// The cache folders a bridge fills, which run-worker.sh would otherwise seed, and what
/// each must hold for the cache to count: a non-empty file its filter accepts.
type Keep = fn(&OsStr) -> bool;

const CONTENT: [(&str, Keep); 2] = [("shaders", shader_file), ("metal", compiled_metal)];

/// A file as a Warm saw it: a rebuilt `victory.exe` or bridge has a new size or mtime.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FileStamp {
    pub size: u64,
    pub mtime: i64,
    pub mtime_nsec: i64,
}

impl FileStamp {
    pub fn of(path: &Path) -> io::Result<Self> {
        let meta = fs::metadata(path)?;
        Ok(Self {
            size: meta.size(),
            mtime: meta.mtime(),
            mtime_nsec: meta.mtime_nsec(),
        })
    }
}

/// The bridge stage's three files (`runtime::BRIDGE_FILES`), `None` where one is absent.
pub type BridgeFiles = [Option<FileStamp>; 3];

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a 64 (`profile::fnv1a`) carried on over more bytes.
fn fnv_extend(hash: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(hash, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// FNV-1a 64 over the bytes of the three bridge files, in order, then of the split
/// daemon the bridge starts (`Paths::bridge_daemon`: `VICTORY_METAL_SPLIT_DAEMON`, else
/// `runtime::BRIDGE_DAEMON` next to `victorymetal.so`) when that file exists: names the
/// cache a bridge fills, because the runtime reuses translated Metal libraries it finds
/// there and the daemon decides which levers the bridge carries. A rebuild with the same
/// size and a restored mtime still gets a fresh cache. Without a daemon file the
/// fingerprint is the three files' alone.
pub fn bridge_fingerprint(files: &[PathBuf; 3], daemon: &Path) -> String {
    let hash = files
        .iter()
        .fold(FNV_OFFSET, |hash, file| match file_hash(file) {
            Some(content) => fnv_extend(fnv_extend(hash, &[1]), &content.to_le_bytes()),
            None => fnv_extend(hash, &[0]),
        });
    let hash = match file_hash(daemon) {
        Some(content) => fnv_extend(fnv_extend(hash, &[2]), &content.to_le_bytes()),
        None => hash,
    };
    format!("{hash:016x}")
}

/// What a file's content hash stays valid for. Writing in place moves ctime, which no tool
/// sets back, and a replaced file has another inode.
#[derive(Clone, Copy, Eq, PartialEq)]
struct Identity([i64; 7]);

impl Identity {
    fn of(path: &Path) -> Option<Self> {
        let m = fs::metadata(path).ok()?;
        Some(Self([
            m.dev() as i64,
            m.ino() as i64,
            m.size() as i64,
            m.mtime(),
            m.mtime_nsec(),
            m.ctime(),
            m.ctime_nsec(),
        ]))
    }
}

/// `content_hash`, read again only when the file's identity moves: the bridge's converter
/// is tens of MB and every refresh names the cache.
fn file_hash(path: &Path) -> Option<u64> {
    static SEEN: OnceLock<Mutex<HashMap<PathBuf, (Identity, u64)>>> = OnceLock::new();
    let seen = SEEN.get_or_init(Mutex::default);
    let identity = Identity::of(path)?;
    if let Some(&(known, hash)) = seen
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(path)
        && known == identity
    {
        return Some(hash);
    }
    let hash = content_hash(path)?;
    // a file that changed while it was read is read again next time
    if Identity::of(path) == Some(identity) {
        seen.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(path.to_path_buf(), (identity, hash));
    }
    Some(hash)
}

/// FNV-1a 64 of a file's bytes, `None` when it can't be read.
fn content_hash(path: &Path) -> Option<u64> {
    let mut file = File::open(path).ok()?;
    let mut buffer = vec![0u8; 1 << 20];
    let mut hash = FNV_OFFSET;
    loop {
        match file.read(&mut buffer) {
            Ok(0) => return Some(hash),
            Ok(read) => hash = fnv_extend(hash, &buffer[..read]),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => return None,
        }
    }
}

/// Puts `NO_SEED` in the cache's `shaders` and `metal`, creating them, before a Play: an
/// empty or absent one is what run-worker.sh fills from the global cache.
pub fn keep_unseeded(cache: &Path) -> io::Result<()> {
    for (sub, _) in CONTENT {
        let dir = cache.join(sub);
        fs::create_dir_all(&dir)?;
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(dir.join(NO_SEED))
        {
            Ok(mut marker) => marker.write_all(
                b"MetalVI Launcher: keeps run-worker.sh from seeding this folder from metalvi-runtime/cache.\n",
            )?,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// Every file a Warm's cache depends on, taken before the Warm starts.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Inputs {
    pub victory: FileStamp,
    /// `runtime::BRIDGE_FILES` of the bridge stage Warm and Play both load.
    pub bridge: [FileStamp; 3],
    /// `bridge_fingerprint` of those files and the split daemon: their bytes, which name the cache.
    pub bridge_hash: String,
    /// The title executable Warm translated and Play runs.
    pub game_exe: PathBuf,
    pub game: FileStamp,
    /// `runtime::cache_overrides`: the caller levers the Warm ran with that its
    /// profile does not pin. Absent from the stamp when the caller set none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub levers: Vec<(String, String)>,
}

impl Inputs {
    /// Refuses an absent file: a Warm without one of them fills no usable cache.
    pub fn snapshot(paths: &Paths) -> Result<Self, String> {
        fn stamp(path: &Path) -> Result<FileStamp, String> {
            FileStamp::of(path)
                .map_err(|error| format!("Couldn't read {}: {error}", path.display()))
        }
        let bridge = paths.bridge_files();
        let game_exe = paths.game_exe();
        Ok(Self {
            victory: stamp(&paths.victory)?,
            bridge: [stamp(&bridge[0])?, stamp(&bridge[1])?, stamp(&bridge[2])?],
            bridge_hash: paths.bridge_fingerprint(),
            game: stamp(&game_exe)?,
            game_exe,
            levers: crate::runtime::cache_overrides(paths.profile()),
        })
    }

    pub fn bridge_files(&self) -> BridgeFiles {
        self.bridge.map(Some)
    }
}

/// What a Direct MSL Warm (`runtime::DirectMsl`) left in the Metal cache folder, as
/// [`direct_msl_air`] found it before the stamp was written.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct AirCensus {
    /// `.vmsl` entries holding a source (`VMSL` compute or `VMSF` fragment), each with a
    /// whole `.dmsl.metallib` beside it.
    pub sources: u64,
    /// `.vmsl` entries holding a printer refusal, which need no library.
    pub refused: u64,
    /// Non-empty Direct MSL AIR archive shards ([`air_archive`]), each newer than the newest
    /// library of its kind. A shard filled from source is never counted.
    pub archives: u64,
    /// Of `sources`, the compute (`VMSL`) ones and the fragment (`VMSF`) ones.
    #[serde(default)]
    pub compute_sources: u64,
    #[serde(default)]
    pub fragment_sources: u64,
    /// Of `archives`, the compute shards (`compute-pso-dmsl*-air`) and the graphics ones
    /// (`*-dps*-air`).
    #[serde(default)]
    pub compute_archives: u64,
    #[serde(default)]
    pub fragment_archives: u64,
}

/// The folders under `<cache>/metal` that hold pipeline archives: 64 lowercase hex digits,
/// the converter fingerprint (`victory-gpu`'s `PipelineArchive::directory`).
fn archive_folder(name: &OsStr) -> bool {
    let name = name.as_encoded_bytes();
    name.len() == 64 && name.iter().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b))
}

/// The kind of library a Direct MSL archive shard holds pipelines of.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AirKind {
    /// `VMSL` entries and the `compute-pso-dmsl*` shards.
    Compute,
    /// `VMSF` entries and the render and mesh shards that hold direct fragments.
    Fragment,
}

/// The render and mesh stem tags of shards that hold direct fragments (`victory-gpu`'s
/// `metal.rs` `archive_stem` and `metal_direct_msl::fragment_archive_suffix`): `-dps` on every
/// shard of a process with `VICTORY_SHADER_DIRECT_MSL_PS=1`, and the tags of its levers.
const FRAGMENT_TAGS: [&str; 5] = ["dps", "dret", "pswf", "pscmp", "nfcmp"];

/// Which Direct MSL pipeline archive shard (or generation) `name` is, as
/// `scripts/macos/compile_dmsl_air.py` names them, ignoring ASCII case as `victory-gpu`'s
/// `metal_archive_files.rs` `RenderArchiveFiles::scan` (and a case-insensitive volume) does:
/// `compute-pso-dmsl*` holds compute pipelines, a render or mesh stem with a [`FRAGMENT_TAGS`]
/// tag direct fragments. `None` for any other file, a staged save (`*.tmp.metallib`) or a
/// library (`*.dmsl.metallib`).
fn direct_archive(name: &OsStr) -> Option<AirKind> {
    let name = name.to_str()?.to_ascii_lowercase();
    if name.ends_with(".tmp.metallib") || name.ends_with(".dmsl.metallib") {
        return None;
    }
    let stem = name.strip_suffix(".metallib")?;
    if stem.starts_with("compute-pso-dmsl") {
        return Some(AirKind::Compute);
    }
    let graphics = stem.starts_with("render-pso") || stem.starts_with("mesh-pso");
    (graphics && stem.split(['-', '.']).any(|tag| FRAGMENT_TAGS.contains(&tag))).then_some(AirKind::Fragment)
}

/// Whether the Direct MSL shard `name` of `kind` ([`direct_archive`]) is an AIR shard a run
/// opens, holding pipelines built from `.dmsl.metallib` libraries (`victory-gpu`'s `metal.rs`
/// `PipelineArchive::open`, of `ARCHIVE_SHARDS` (8) slots):
/// - compute (`ArchiveKind::DirectComputeAir`):
///   `compute-pso-dmsl-v2[-flags][-rtopt2][-nfcmp][-n64]-air-<0..7>.metallib`, opened by that
///   exact name (`archive_file_name(prefix, shard, true)`), never a generation;
/// - render and mesh (`ArchiveKind::RenderAir`, `MeshAir`): `render-pso[-hints][-nfcmp][-dret]`
///   or `mesh-pso[-hints][-mtcap][-nfcmp][-dret]`, then `-dps[-pswf][-pscmp]-air`, shard 0
///   without its index and 1..7 with it, a base file or a `.g<u64>` generation of it, matched
///   ignoring ASCII case (`metal_archive_files.rs` `RenderArchiveFiles::scan`).
///
/// Each lever tag at most once and in the runtime's order ([`crate::air_shards`]): an unknown,
/// repeated or reordered tag names a shard no run opens.
///
/// Any other Direct MSL shard was filled from source or is one no run opens: stale, it is still
/// purged, but it never makes a cache ready. `compile_dmsl_air.py` `usable_air_archive`.
fn air_archive(name: &OsStr, kind: AirKind) -> bool {
    name.to_str().is_some_and(|name| match kind {
        AirKind::Compute => crate::air_shards::compute_air_shard(name),
        AirKind::Fragment => crate::air_shards::graphics_air_shard(name),
    })
}

/// What a `.vmsl` entry holds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Entry {
    Source(AirKind),
    Refused,
}

/// A u32 little-endian length and that many UTF-8 bytes at `at` in `data`; the offset after
/// them. `compile_dmsl_air.py` `take_text`.
fn take_text(data: &[u8], at: usize) -> Option<usize> {
    let size = u32::from_le_bytes(data.get(at..at.checked_add(4)?)?.try_into().ok()?) as usize;
    let end = at.checked_add(4)?.checked_add(size)?;
    std::str::from_utf8(data.get(at + 4..end)?).ok()?;
    Some(end)
}

/// What the `.vmsl` entry `data` holds, read whole as `compile_dmsl_air.py` `entry_source`
/// reads it (format 1). A compute (`VMSL`) entry is its kind byte and a u32 length, then that
/// many bytes and nothing after: a source (kind 0, not empty) or a refusal (kind 1). A fragment
/// (`VMSF`) refusal is a reason text (u32 length and UTF-8) and nothing after; its source the
/// varyings' count (u32), each varying's name and type, then the source, each such a text,
/// and nothing after. `None` for anything else: damage, which no run reads.
fn vmsl_entry(data: &[u8]) -> Option<Entry> {
    if data.get(4) != Some(&1) {
        return None;
    }
    match (&data[..4], data.get(5)?) {
        (b"VMSL", kind @ (0 | 1)) => {
            let size = u32::from_le_bytes(data.get(6..10)?.try_into().ok()?) as usize;
            (data.len() == 10 + size).then_some(())?;
            match kind {
                1 => Some(Entry::Refused),
                _ => (size > 0).then_some(Entry::Source(AirKind::Compute)),
            }
        }
        (b"VMSF", 1) => (take_text(data, 6)? == data.len()).then_some(Entry::Refused),
        (b"VMSF", 0) => {
            let count = u32::from_le_bytes(data.get(6..10)?.try_into().ok()?) as usize;
            if count > (data.len() - 10) / 8 {
                return None;
            }
            let mut at = 10;
            for _ in 0..2 * count {
                at = take_text(data, at)?;
            }
            let source = at;
            at = take_text(data, at)?;
            (at == data.len() && at > source + 4).then_some(Entry::Source(AirKind::Fragment))
        }
        _ => None,
    }
}

/// Whether `data` begins a whole Metal library of `size` bytes: an `MTLB` header whose size
/// field (offset 0x10) is `size`, with something after the header's 88 bytes (a header alone
/// holds no function). As `compile_dmsl_air.py` and `victory-gpu`'s `metal_direct_msl::whole_air`
/// check it.
fn whole_library_header(data: &[u8], size: u64) -> bool {
    size > 88
        && data.starts_with(b"MTLB")
        && data.get(0x10..0x18).is_some_and(|field| u64::from_le_bytes(field.try_into().unwrap_or_default()) == size)
}

/// `read` of the file at `path`, read again only when its [`Identity`] moved (`SEEN` keeps the
/// answers): a readiness check stats every file, and reads only the ones that changed.
fn remembered<T: Copy>(
    seen: &OnceLock<Mutex<HashMap<PathBuf, (Identity, T)>>>,
    path: &Path,
    read: impl FnOnce(&Path) -> T,
) -> Option<T> {
    let seen = seen.get_or_init(Mutex::default);
    let identity = Identity::of(path)?;
    if let Some(&(known, answer)) = seen.lock().unwrap_or_else(PoisonError::into_inner).get(path)
        && known == identity
    {
        return Some(answer);
    }
    let answer = read(path);
    // a file that changed while it was read is read again next time
    if Identity::of(path) == Some(identity) {
        seen.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(path.to_path_buf(), (identity, answer));
    }
    Some(answer)
}

/// [`vmsl_entry`] of the file at `path`; `None` when it is damaged or cannot be read.
fn vmsl_source(path: &Path) -> Option<Entry> {
    static SEEN: OnceLock<Mutex<HashMap<PathBuf, (Identity, Option<Entry>)>>> = OnceLock::new();
    remembered(&SEEN, path, |path| vmsl_entry(&fs::read(path).ok()?)).flatten()
}

/// Whether `path` is a whole Metal library ([`whole_library_header`]).
fn whole_library(path: &Path) -> bool {
    static SEEN: OnceLock<Mutex<HashMap<PathBuf, (Identity, bool)>>> = OnceLock::new();
    remembered(&SEEN, path, |path| {
        let read = || -> io::Result<bool> {
            let mut file = File::open(path)?;
            let size = file.metadata()?.len();
            let mut header = [0u8; 0x18];
            file.read_exact(&mut header)?;
            Ok(whole_library_header(&header, size))
        };
        read().unwrap_or(false)
    })
    .unwrap_or(false)
}

/// How many paths a readiness reason names.
const SAMPLES: usize = 3;

/// Whether the Metal cache folder `metal` is wholly AIR-warmed for the Direct MSL `direct`
/// runs: every `.vmsl` entry reads whole, every source entry has a whole `.dmsl.metallib`, no
/// Direct MSL archive shard is as old as or older than the newest library of its kind (it
/// would hold pipelines of source libraries, which a run that loads the libraries never hits),
/// and each kind `direct` runs that has a source has at least one non-empty AIR shard
/// ([`air_archive`]) newer than its newest library (a Warm that compiled the libraries and then
/// wrote no AIR archive left nothing to play from; a fresh shard filled from source does not
/// count). Else why not.
///
/// Read anew on every call, as the files are now: every `.vmsl`, library and shard is
/// stat'ed (a few thousand calls, a few milliseconds), and a file whose size, mtime or ctime
/// moved is read again ([`remembered`]), so a library cut short or a shard set back in place
/// reads stale at once.
pub fn direct_msl_air(metal: &Path, direct: crate::runtime::DirectMsl) -> Result<AirCensus, String> {
    let entries = fs::read_dir(metal).map_err(|error| format!("{} unreadable: {error}", metal.display()))?;
    let mut census = AirCensus::default();
    let (mut missing, mut unreadable, mut stale) = (Vec::new(), Vec::new(), Vec::new());
    let (mut newest_compute, mut newest_fragment) = (None, None);
    let mut archive_folders = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_dir() && archive_folder(&name) {
            archive_folders.push(entry.path());
            continue;
        }
        if !(meta.is_file() && name.as_encoded_bytes().ends_with(b".vmsl")) {
            continue;
        }
        let path = entry.path();
        let kind = match vmsl_source(&path) {
            Some(Entry::Refused) => {
                census.refused += 1;
                continue;
            }
            Some(Entry::Source(kind)) => kind,
            None => {
                unreadable.push(name.to_string_lossy().into_owned());
                continue;
            }
        };
        let library = path.with_extension("dmsl.metallib");
        if !whole_library(&library) {
            missing.push(name.to_string_lossy().into_owned());
            continue;
        }
        census.sources += 1;
        let made = fs::metadata(&library).and_then(|meta| meta.modified()).ok();
        let (count, newest) = match kind {
            AirKind::Compute => (&mut census.compute_sources, &mut newest_compute),
            AirKind::Fragment => (&mut census.fragment_sources, &mut newest_fragment),
        };
        *count += 1;
        *newest = (*newest).max(made);
    }
    archive_folders.sort();
    for folder in &archive_folders {
        for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
            let Ok(meta) = entry.metadata() else { continue };
            let Some(kind) = direct_archive(&entry.file_name()).filter(|_| meta.is_file()) else {
                continue;
            };
            let newest = match kind {
                AirKind::Compute => newest_compute,
                AirKind::Fragment => newest_fragment,
            };
            let made = meta.modified().ok();
            // a tie is stale: a shard written in the same tick as a library may predate it
            if newest.is_some() && made.is_none_or(|made| Some(made) <= newest) {
                stale.push(entry.file_name().to_string_lossy().into_owned());
            } else if meta.len() > 0 && air_archive(&entry.file_name(), kind) {
                census.archives += 1;
                match kind {
                    AirKind::Compute => census.compute_archives += 1,
                    AirKind::Fragment => census.fragment_archives += 1,
                }
            }
        }
    }
    let mut reasons = Vec::new();
    let mut name = |what: String, mut names: Vec<String>| {
        if !names.is_empty() {
            names.sort();
            let count = names.len();
            names.truncate(SAMPLES);
            reasons.push(format!("{count} {what} ({}{})", names.join(", "), if count > SAMPLES { ", …" } else { "" }));
        }
    };
    name("Direct MSL sources without a whole .dmsl.metallib".into(), missing);
    name(".vmsl entries that do not read".into(), unreadable);
    name("Direct MSL archive shards not newer than the newest .dmsl.metallib of their kind".into(), stale);
    for (on, sources, archives, kind) in [
        (direct.compute, census.compute_sources, census.compute_archives, "compute"),
        (direct.fragment, census.fragment_sources, census.fragment_archives, "fragment"),
    ] {
        if on && sources > 0 && archives == 0 {
            reasons.push(format!(
                "no Direct MSL {kind} AIR archive shard is newer than the {sources} {kind} .dmsl.metallib libraries"
            ));
        }
    }
    if reasons.is_empty() {
        Ok(census)
    } else {
        Err(reasons.join("; "))
    }
}

/// Removes the stamp of `cache` before a Direct MSL Warm rewrites it, so that a Warm that
/// fails, is cancelled or is killed between its stages leaves no stamp a Play would trust.
pub fn invalidate_stamp(cache: &Path) -> io::Result<()> {
    match fs::remove_file(cache.join(STAMP)) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

/// What the Warm that filled this cache ran with, and what it left there.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Stamp {
    pub profile: ProfileId,
    pub switch_hash: String,
    pub switches: Vec<(String, String)>,
    pub inputs: Inputs,
    /// Files under `<cache>/shaders`: translated shaders.
    pub shaders: u64,
    /// Files and bytes under `<cache>/metal` that `compiled_metal` accepts: Metal
    /// libraries, binary archives and converted shaders.
    pub metal_files: u64,
    pub metal_bytes: u64,
    pub finished_unix: u64,
    /// A Direct MSL Warm's three stages finished and left the cache AIR-warmed
    /// ([`direct_msl_air`]). Absent from any other Warm's stamp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direct_msl_air: Option<AirCensus>,
}

/// What the current settings expect a ready cache's stamp to say.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Expected {
    pub profile: ProfileId,
    pub switch_hash: String,
    pub victory: Option<FileStamp>,
    pub bridge: BridgeFiles,
    pub bridge_hash: String,
    pub game_exe: PathBuf,
    pub game: Option<FileStamp>,
    /// `runtime::cache_overrides` a Play started now would launch with.
    pub levers: Vec<(String, String)>,
    /// The Direct MSL a Play started now runs (`runtime::Paths::direct_msl`): with any, only a
    /// cache its Warm left AIR-warmed is ready.
    pub direct_msl: crate::runtime::DirectMsl,
}

impl Expected {
    pub fn of(paths: &Paths) -> Self {
        let profile = paths.profile();
        let game_exe = paths.game_exe();
        Self {
            profile: profile.id,
            switch_hash: profile.switch_hash_hex(),
            victory: FileStamp::of(&paths.victory).ok(),
            bridge: paths.bridge_stamps(),
            bridge_hash: paths.bridge_fingerprint(),
            game: FileStamp::of(&game_exe).ok(),
            game_exe,
            levers: crate::runtime::cache_overrides(profile),
            direct_msl: paths.direct_msl(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Readiness {
    /// No finished Warm for this profile's cache, or its shaders or Metal files are gone.
    Cold,
    WarmReady {
        shaders: u64,
        metal_bytes: u64,
    },
    /// A finished Warm, but under another executable, bridge, game, switches or levers.
    Stale {
        reason: String,
    },
}

/// Whether `a` and `b` set the same levers that may change a cache key. A
/// runtime-only lever (`runtime::runtime_only`) is left out of both sides, so
/// one an older launcher stamped never makes a warm cache stale.
fn same_keyed_levers(a: &[(String, String)], b: &[(String, String)]) -> bool {
    let keyed = |levers: &[(String, String)]| {
        levers
            .iter()
            .filter(|(name, _)| !crate::runtime::runtime_only(name))
            .cloned()
            .collect::<Vec<_>>()
    };
    keyed(a) == keyed(b)
}

impl Readiness {
    pub fn ready(&self) -> bool {
        matches!(self, Self::WarmReady { .. })
    }

    /// `cache_present`: the cache still holds both translated shaders and Metal files.
    pub fn evaluate(stamp: Option<&Stamp>, expected: &Expected, cache_present: bool) -> Self {
        let Some(stamp) = stamp.filter(|_| cache_present) else {
            return Self::Cold;
        };
        let inputs = &stamp.inputs;
        let reason = if stamp.profile != expected.profile {
            Some("warmed under another profile")
        } else if stamp.switch_hash != expected.switch_hash {
            Some("profile switches changed")
        } else if !same_keyed_levers(&expected.levers, &inputs.levers) {
            Some("caller levers changed")
        } else if expected.victory != Some(inputs.victory) {
            Some("victory.exe changed")
        } else if expected.bridge != inputs.bridge_files()
            || expected.bridge_hash != inputs.bridge_hash
        {
            Some("Metal bridge changed")
        } else if expected.game_exe != inputs.game_exe || expected.game != Some(inputs.game) {
            Some("game executable changed")
        } else if stamp.shaders == 0 || stamp.metal_files == 0 {
            Some("the warm-up left no usable shaders")
        } else if expected.direct_msl.any() && stamp.direct_msl_air.is_none() {
            Some("warmed without the Direct MSL library stages")
        } else {
            None
        };
        match reason {
            Some(reason) => Self::Stale {
                reason: reason.into(),
            },
            None => Self::WarmReady {
                shaders: stamp.shaders,
                metal_bytes: stamp.metal_bytes,
            },
        }
    }

    /// Reads the stamp in `paths`' cache: a few metadata calls, cheap enough for each refresh.
    pub fn inspect(paths: &Paths) -> Self {
        let cache = paths.cache();
        let stamp = read_json::<Stamp>(&cache.join(STAMP)).ok();
        let present = CONTENT
            .iter()
            .all(|&(sub, keep)| has_content(&cache.join(sub), keep));
        let expected = Expected::of(paths);
        Self::evaluate(stamp.as_ref(), &expected, present).air_checked(expected.direct_msl, &cache)
    }

    /// A ready Direct MSL cache that is no longer AIR-warmed ([`direct_msl_air`]: a run since
    /// printed a source without its library, a library or shard was damaged or set back, or a
    /// library is newer than an archive) is stale.
    fn air_checked(self, direct_msl: crate::runtime::DirectMsl, cache: &Path) -> Self {
        if !(direct_msl.any() && self.ready()) {
            return self;
        }
        match direct_msl_air(&cache.join("metal"), direct_msl) {
            Ok(_) => self,
            Err(issue) => Self::Stale {
                reason: format!("the Direct MSL cache is not fully compiled: {issue}"),
            },
        }
    }
}

/// Whether `dir` holds a non-empty regular file `keep` accepts at any depth, links not
/// followed. Depth first, stopping at the first one: a truncated archive, a tree of empty
/// shard folders or bookkeeping alone is no cache, and a real one answers within a few
/// entries.
fn has_content(dir: &Path, keep: fn(&OsStr) -> bool) -> bool {
    let Ok(top) = fs::read_dir(dir) else {
        return false;
    };
    let mut open = vec![top];
    while let Some(entries) = open.last_mut() {
        let Some(entry) = entries.next() else {
            open.pop();
            continue;
        };
        let Ok(entry) = entry else { continue };
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_file() && meta.len() > 0 && keep(&entry.file_name()) {
            return true;
        }
        if meta.is_dir()
            && let Ok(inner) = fs::read_dir(entry.path())
        {
            open.push(inner);
        }
    }
    false
}

/// Written by the warm worker once its Warm finished into `cache` with the `inputs` it
/// started from. Refuses a Warm that left no non-empty shader or no non-empty compiled
/// Metal file: nothing to play, whatever bookkeeping it wrote. A Direct MSL Warm
/// (`direct_msl`, all three `runtime::WarmStage`s run) is refused too unless it left the
/// cache AIR-warmed ([`direct_msl_air`]: also at least one fresh shard of each kind it runs
/// that has sources), whose census the stamp then records.
pub fn write_stamp(
    cache: &Path,
    profile: &Profile,
    inputs: Inputs,
    finished_unix: u64,
    direct_msl: crate::runtime::DirectMsl,
) -> io::Result<Stamp> {
    let (shaders, _) = tree(&cache.join("shaders"), shader_file)?;
    let (metal_files, metal_bytes) = tree(&cache.join("metal"), compiled_metal)?;
    if !has_content(&cache.join("shaders"), shader_file) {
        return Err(io::Error::other("the warm-up left no translated shaders"));
    }
    if !has_content(&cache.join("metal"), compiled_metal) {
        return Err(io::Error::other(
            "the warm-up left no Metal libraries or archives",
        ));
    }
    let direct_msl_air = if direct_msl.any() {
        let census = direct_msl_air(&cache.join("metal"), direct_msl).map_err(|issue| {
            io::Error::other(format!("the Direct MSL warm-up is incomplete: {issue}"))
        })?;
        Some(census)
    } else {
        None
    };
    let stamp = Stamp {
        profile: profile.id,
        switch_hash: profile.switch_hash_hex(),
        switches: profile
            .switches()
            .into_iter()
            .map(|(name, value)| (name.into(), value.into()))
            .collect(),
        inputs,
        shaders,
        metal_files,
        metal_bytes,
        finished_unix,
        direct_msl_air,
    };
    write_json(&cache.join(STAMP), &stamp)?;
    Ok(stamp)
}

/// Non-empty regular files `keep` accepts under `dir` and their bytes, without following
/// links: what `has_content` counts as content, so an empty archive counts for nothing.
fn tree(dir: &Path, keep: fn(&OsStr) -> bool) -> io::Result<(u64, u64)> {
    let mut totals = (0, 0);
    let mut pending = vec![dir.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let meta = entry.metadata()?;
            if meta.is_dir() {
                pending.push(entry.path());
            } else if meta.is_file() && meta.len() > 0 && keep(&entry.file_name()) {
                totals.0 += 1;
                totals.1 += meta.len();
            }
        }
    }
    Ok(totals)
}

/// What the Warm & Play button starts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Begin {
    Play,
    WarmThenPlay,
}

pub fn begin(readiness: &Readiness) -> Begin {
    if readiness.ready() {
        Begin::Play
    } else {
        Begin::WarmThenPlay
    }
}

/// What a pending Warm & Play does once its Warm has moved on.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Next {
    Wait,
    Play,
    Stop(String),
}

/// `state` is the Warm's (None once it left the history); `cancelled` is whether anyone
/// asked to cancel it; `readiness` reads its cache now.
pub fn after_warm(state: Option<&State>, cancelled: bool, readiness: &Readiness) -> Next {
    match state {
        _ if cancelled => Next::Stop("Warm-up cancelled. The game was not started.".into()),
        Some(state) if state.active() => Next::Wait,
        Some(State::Finished) if readiness.ready() => Next::Play,
        Some(State::Finished) => Next::Stop(match readiness {
            Readiness::Stale { reason } => {
                format!("Warm-up finished, but the cache is stale: {reason}.")
            }
            _ => "Warm-up finished without a cache stamp. See the runner log.".into(),
        }),
        Some(State::Cancelled) => Next::Stop("Warm-up cancelled. The game was not started.".into()),
        Some(State::Failed(message)) => Next::Stop(format!(
            "Warm-up failed, so the game was not started. {message}"
        )),
        Some(_) | None => Next::Stop("Warm-up run is no longer in history.".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{BRIDGE_FILES, DirectMsl, Field, Settings};

    const OFF: DirectMsl = DirectMsl { compute: false, fragment: false };
    const BOTH: DirectMsl = DirectMsl { compute: true, fragment: true };

    fn file(size: u64) -> FileStamp {
        FileStamp {
            size,
            mtime: 1_764_000_000,
            mtime_nsec: 5,
        }
    }

    fn inputs(victory: FileStamp) -> Inputs {
        Inputs {
            victory,
            bridge: [file(7), file(8), file(9)],
            bridge_hash: "0123456789abcdef".into(),
            game_exe: PathBuf::from("/games/gta/game_scarlett_master.exe"),
            game: file(10),
            levers: Vec::new(),
        }
    }

    fn stamp_for(id: ProfileId, victory: FileStamp) -> Stamp {
        let profile = id.profile();
        Stamp {
            profile: id,
            switch_hash: profile.switch_hash_hex(),
            switches: Vec::new(),
            inputs: inputs(victory),
            shaders: 41_000,
            metal_files: 12,
            metal_bytes: 3 << 30,
            finished_unix: 1,
            direct_msl_air: None,
        }
    }

    fn expect(id: ProfileId, victory: FileStamp) -> Expected {
        let inputs = inputs(victory);
        Expected {
            profile: id,
            switch_hash: id.profile().switch_hash_hex(),
            victory: Some(victory),
            bridge: inputs.bridge_files(),
            bridge_hash: inputs.bridge_hash,
            game_exe: inputs.game_exe,
            game: Some(inputs.game),
            levers: inputs.levers,
            direct_msl: OFF,
        }
    }

    fn stale(reason: &str) -> Readiness {
        Readiness::Stale {
            reason: reason.into(),
        }
    }

    #[test]
    fn readiness_moves_from_cold_to_ready_to_stale() {
        let id = ProfileId::SeriesSWave7;
        let exe = file(28_566_528);
        let expected = expect(id, exe);
        assert_eq!(Readiness::evaluate(None, &expected, true), Readiness::Cold);

        let stamp = stamp_for(id, exe);
        let ready = Readiness::evaluate(Some(&stamp), &expected, true);
        assert_eq!(
            ready,
            Readiness::WarmReady {
                shaders: 41_000,
                metal_bytes: 3 << 30
            }
        );
        assert_eq!(begin(&ready), Begin::Play);
        // a deleted cache is cold again, whatever its stamp says
        assert_eq!(
            Readiness::evaluate(Some(&stamp), &expected, false),
            Readiness::Cold
        );

        let rebuilt = Expected {
            victory: Some(FileStamp {
                mtime: exe.mtime + 60,
                ..exe
            }),
            ..expected.clone()
        };
        let stale_exe = Readiness::evaluate(Some(&stamp), &rebuilt, true);
        assert_eq!(stale_exe, stale("victory.exe changed"));
        assert_eq!(begin(&stale_exe), Begin::WarmThenPlay);
        let missing_exe = Expected {
            victory: None,
            ..expected.clone()
        };
        assert!(matches!(
            Readiness::evaluate(Some(&stamp), &missing_exe, true),
            Readiness::Stale { .. }
        ));

        let mut flags = stamp.clone();
        flags.switch_hash = ProfileId::SeriesSWave6.profile().switch_hash_hex();
        assert_eq!(
            Readiness::evaluate(Some(&flags), &expected, true),
            stale("profile switches changed")
        );
        let other = stamp_for(ProfileId::SeriesXRt, exe);
        assert_eq!(
            Readiness::evaluate(Some(&other), &expected, true),
            stale("warmed under another profile")
        );
        // each of the three bridge files counts, and so does an absent one
        for index in 0..3 {
            for changed in [Some(file(99)), None] {
                let mut bridge = expected.clone();
                bridge.bridge[index] = changed;
                assert_eq!(
                    Readiness::evaluate(Some(&stamp), &bridge, true),
                    stale("Metal bridge changed"),
                    "{index} {changed:?}"
                );
            }
        }
        // the bridge's bytes count even where its sizes and mtimes do not move
        let rebuilt_bridge = Expected {
            bridge_hash: "fedcba9876543210".into(),
            ..expected.clone()
        };
        assert_eq!(
            Readiness::evaluate(Some(&stamp), &rebuilt_bridge, true),
            stale("Metal bridge changed")
        );
        let other_title = Expected {
            game_exe: PathBuf::from("/games/other/game_scarlett_master.exe"),
            ..expected.clone()
        };
        let patched = Expected {
            game: Some(file(11)),
            ..expected.clone()
        };
        for game in [other_title, patched] {
            assert_eq!(
                Readiness::evaluate(Some(&stamp), &game, true),
                stale("game executable changed")
            );
        }
        // a caller lever set, changed or dropped between the Warm and now
        let lever = |value: &str| -> Vec<(String, String)> {
            vec![("VICTORY_SHADER_NATIVE_FCMP".into(), value.into())]
        };
        let levered = Expected {
            levers: lever("1"),
            ..expected.clone()
        };
        assert_eq!(
            Readiness::evaluate(Some(&stamp), &levered, true),
            stale("caller levers changed")
        );
        let mut warmed_with = stamp.clone();
        warmed_with.inputs.levers = lever("1");
        assert!(Readiness::evaluate(Some(&warmed_with), &levered, true).ready());
        let changed = Expected {
            levers: lever("0"),
            ..expected.clone()
        };
        for now in [expected.clone(), changed.clone()] {
            assert_eq!(
                Readiness::evaluate(Some(&warmed_with), &now, true),
                stale("caller levers changed")
            );
        }
        // a runtime-only lever an older launcher stamped, on either side
        let mut old_stamp = warmed_with.clone();
        old_stamp.inputs.levers = vec![
            ("VICTORY_METAL_CLOCK_DIET".into(), "1".into()),
            ("VICTORY_SHADER_NATIVE_FCMP".into(), "1".into()),
            ("VICTORY_METAL_HEAPS_LOCK_DIET".into(), "shadow".into()),
        ];
        assert!(Readiness::evaluate(Some(&old_stamp), &levered, true).ready());
        let runtime_now = Expected {
            levers: vec![
                ("VICTORY_SHADER_NATIVE_FCMP".into(), "1".into()),
                ("VICTORY_METAL_CB_COALESCE_V2".into(), "1".into()),
            ],
            ..expected.clone()
        };
        assert!(Readiness::evaluate(Some(&warmed_with), &runtime_now, true).ready());
        assert_eq!(
            Readiness::evaluate(Some(&old_stamp), &changed, true),
            stale("caller levers changed")
        );
        let mut empty = stamp.clone();
        empty.metal_files = 0;
        assert!(!Readiness::evaluate(Some(&empty), &expected, true).ready());
        assert_eq!(begin(&Readiness::Cold), Begin::WarmThenPlay);
    }

    #[test]
    fn bridge_fingerprint_follows_each_bridge_files_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let files = BRIDGE_FILES.map(|part| dir.path().join(part));
        let sibling = files[1].with_file_name(crate::runtime::BRIDGE_DAEMON);
        let bridge_fingerprint = |files: &[PathBuf; 3]| bridge_fingerprint(files, &sibling);
        for (index, file) in files.iter().enumerate() {
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, [b'a' + index as u8; 64]).unwrap();
        }
        let base = bridge_fingerprint(&files);
        assert_eq!(base, bridge_fingerprint(&files));
        assert_eq!(base.len(), 16);
        for (index, file) in files.iter().enumerate() {
            // a same-size rebuild with its mtime set back: the stamp can't see it
            let before = FileStamp::of(file).unwrap();
            let mtime = fs::metadata(file).unwrap().modified().unwrap();
            let rebuilt = dir.path().join("rebuilt");
            fs::write(&rebuilt, [b'z'; 64]).unwrap();
            File::options()
                .write(true)
                .open(&rebuilt)
                .unwrap()
                .set_modified(mtime)
                .unwrap();
            let original = fs::read(file).unwrap();
            fs::rename(&rebuilt, file).unwrap();
            assert_eq!(FileStamp::of(file).unwrap(), before, "{index}");
            assert_ne!(bridge_fingerprint(&files), base, "{index}");
            fs::write(file, &original).unwrap();
            assert_eq!(bridge_fingerprint(&files), base, "{index}");
            fs::remove_file(file).unwrap();
            assert_ne!(bridge_fingerprint(&files), base, "{index}");
            fs::write(file, &original).unwrap();
        }
        // the split daemon next to victorymetal.so: absent, the three files alone; present,
        // its bytes too, so a daemon-only upgrade or downgrade names another cache
        let daemon = &sibling;
        fs::write(daemon, [b'd'; 64]).unwrap();
        let with_daemon = bridge_fingerprint(&files);
        assert_ne!(with_daemon, base);
        fs::write(daemon, [b'e'; 64]).unwrap();
        let upgraded = bridge_fingerprint(&files);
        assert_ne!(upgraded, with_daemon);
        assert_ne!(upgraded, base);
        fs::write(daemon, [b'd'; 64]).unwrap();
        assert_eq!(bridge_fingerprint(&files), with_daemon);
        fs::remove_file(daemon).unwrap();
        assert_eq!(bridge_fingerprint(&files), base, "no daemon keeps the fingerprint of before");
        // the order of the files counts
        let mut swapped = files.clone();
        swapped.swap(0, 1);
        assert_ne!(bridge_fingerprint(&swapped), base);
        assert_eq!(
            content_hash(&files[0]),
            Some(crate::profile::fnv1a([b'a'; 64]))
        );
    }

    /// A home with victory.exe, the three bridge files and the game executable.
    fn installed(home: &Path) -> (Settings, Paths) {
        let mut settings = Settings::default();
        let exe = home.join("victory.exe");
        fs::write(&exe, b"exe").unwrap();
        settings.set(Field::Victory, exe);
        settings.set(Field::WarmBridge, home.join("bridge"));
        settings.set(Field::Game, home.join("game"));
        let paths = settings.resolve(home);
        for part in paths.bridge_files() {
            fs::create_dir_all(part.parent().unwrap()).unwrap();
            fs::write(part, b"bridge").unwrap();
        }
        fs::create_dir_all(&paths.game).unwrap();
        fs::write(paths.game_exe(), b"game").unwrap();
        (settings, paths)
    }

    fn fill(cache: &Path) {
        fs::create_dir_all(cache.join("shaders/ab")).unwrap();
        fs::create_dir_all(cache.join("metal")).unwrap();
        fs::write(cache.join("shaders/ab/one.dxil"), b"1").unwrap();
        fs::write(cache.join("shaders/two.dxil"), b"22").unwrap();
        fs::write(cache.join("metal/render-pso.metallib"), [0u8; 100]).unwrap();
    }

    #[test]
    fn written_stamp_reads_back_ready_until_an_input_changes() {
        let home = tempfile::tempdir().unwrap();
        let (settings, paths) = installed(home.path());
        assert_eq!(Readiness::inspect(&paths), Readiness::Cold);
        assert!(Inputs::snapshot(&paths).is_ok());

        let cache = paths.cache();
        fill(&cache);
        let snapshot = Inputs::snapshot(&paths).unwrap();
        let written = write_stamp(&cache, paths.profile(), snapshot.clone(), 9, OFF).unwrap();
        assert_eq!((written.shaders, written.metal_files), (2, 1));
        assert_eq!(written.metal_bytes, 100);
        assert_eq!(written.inputs, snapshot);
        assert_eq!(written.inputs.game_exe, paths.game_exe());
        assert_eq!(read_json::<Stamp>(&cache.join(STAMP)).unwrap(), written);
        let ready = Readiness::WarmReady {
            shaders: 2,
            metal_bytes: 100,
        };
        assert_eq!(Readiness::inspect(&paths), ready);

        fs::write(paths.game_exe(), b"patched game").unwrap();
        assert_eq!(Readiness::inspect(&paths), stale("game executable changed"));
        fs::write(paths.game_exe(), b"game").unwrap();
        fs::write(&paths.victory, b"rebuilt exe").unwrap();
        assert_eq!(Readiness::inspect(&paths), stale("victory.exe changed"));

        // another profile reads its own cache directory, which this Warm never filled
        let mut other = settings.clone();
        other.profile = ProfileId::SeriesXRt;
        let other = other.resolve(home.path());
        assert_ne!(other.cache(), paths.cache());
        assert_eq!(Readiness::inspect(&other), Readiness::Cold);
    }

    #[test]
    fn a_new_bridge_opens_a_fresh_cold_cache() {
        let home = tempfile::tempdir().unwrap();
        let (_, paths) = installed(home.path());
        let cache = paths.cache();
        fill(&cache);
        write_stamp(
            &cache,
            paths.profile(),
            Inputs::snapshot(&paths).unwrap(),
            1, OFF
        )
        .unwrap();
        assert!(Readiness::inspect(&paths).ready());
        for part in BRIDGE_FILES {
            let path = paths.warm_bridge.join(part);
            fs::write(&path, b"rebuilt bridge").unwrap();
            assert_ne!(paths.cache(), cache, "{part}");
            assert_eq!(Readiness::inspect(&paths), Readiness::Cold, "{part}");
            fs::write(&path, b"bridge").unwrap();
        }
        // the old cache keeps its Metal files for the bridge that made them
        assert!(cache.join("metal/render-pso.metallib").is_file());
    }

    /// The split daemon decides which levers the bridge carries (`VICTORY_METAL_MESH_TG_CAP`
    /// with a daemon that lacks selector 179 runs uncapped under a stamp of `1`), so a
    /// daemon added, upgraded or downgraded alone opens a fresh cache, and the stamp of
    /// the cache the other daemon warmed reads stale.
    #[test]
    fn a_daemon_only_upgrade_opens_a_fresh_cold_cache() {
        let home = tempfile::tempdir().unwrap();
        let (_, paths) = installed(home.path());
        let daemon = paths.bridge_files()[1].with_file_name(crate::runtime::BRIDGE_DAEMON);
        let without = paths.cache();
        fs::write(&daemon, b"daemon 4b9edcc0").unwrap();
        let cache = paths.cache();
        assert_ne!(cache, without, "a stage that gains a daemon");
        fill(&cache);
        write_stamp(&cache, paths.profile(), Inputs::snapshot(&paths).unwrap(), 1, OFF).unwrap();
        assert!(Readiness::inspect(&paths).ready());
        let warmed = read_json::<Stamp>(&cache.join(STAMP)).unwrap();
        for other in [&b"daemon bf57bfe3"[..], b"daemon 880369ca"] {
            fs::write(&daemon, other).unwrap();
            assert_ne!(paths.cache(), cache);
            assert_eq!(Readiness::inspect(&paths), Readiness::Cold);
            assert_eq!(
                Readiness::evaluate(Some(&warmed), &Expected::of(&paths), true),
                stale("Metal bridge changed")
            );
        }
        fs::write(&daemon, b"daemon 4b9edcc0").unwrap();
        assert_eq!(paths.cache(), cache, "the same daemon finds its cache again");
        assert!(Readiness::inspect(&paths).ready());
        fs::remove_file(&daemon).unwrap();
        assert_eq!(paths.cache(), without);
    }

    /// With `VICTORY_METAL_SPLIT_DAEMON` among the extra variables, the proxy starts that
    /// file instead of the stage's sibling, so its bytes name the cache: a daemon replaced
    /// at the overridden path opens a fresh cache and reads the warmed one stale, and the
    /// sibling the proxy no longer starts stops counting. An empty override names no file.
    #[test]
    fn a_daemon_replaced_at_its_overridden_path_opens_a_fresh_cold_cache() {
        use crate::runtime::{BRIDGE_DAEMON, SPLIT_DAEMON_VAR};
        let home = tempfile::tempdir().unwrap();
        let (_, mut paths) = installed(home.path());
        let sibling = paths.bridge_files()[1].with_file_name(BRIDGE_DAEMON);
        fs::write(&sibling, b"daemon sibling").unwrap();
        let overridden = home.path().join("elsewhere").join(BRIDGE_DAEMON);
        fs::create_dir_all(overridden.parent().unwrap()).unwrap();
        fs::write(&overridden, b"daemon 4b9edcc0").unwrap();
        paths.extra_env = vec![(SPLIT_DAEMON_VAR.to_owned(), overridden.to_str().unwrap().to_owned())];
        assert_eq!(paths.bridge_daemon(), overridden);
        let cache = paths.cache();
        fill(&cache);
        write_stamp(&cache, paths.profile(), Inputs::snapshot(&paths).unwrap(), 1, OFF).unwrap();
        assert!(Readiness::inspect(&paths).ready());
        let warmed = read_json::<Stamp>(&cache.join(STAMP)).unwrap();
        fs::write(&sibling, b"daemon other").unwrap();
        assert_eq!(paths.cache(), cache, "the sibling the proxy does not start never counts");
        assert!(Readiness::inspect(&paths).ready());
        for other in [&b"daemon bf57bfe3"[..], b"daemon 880369ca"] {
            fs::write(&overridden, other).unwrap();
            assert_ne!(paths.cache(), cache);
            assert_eq!(Readiness::inspect(&paths), Readiness::Cold);
            assert_eq!(
                Readiness::evaluate(Some(&warmed), &Expected::of(&paths), true),
                stale("Metal bridge changed")
            );
        }
        fs::write(&overridden, b"daemon 4b9edcc0").unwrap();
        assert_eq!(paths.cache(), cache, "the same daemon finds its cache again");
        assert!(Readiness::inspect(&paths).ready());
        // absent at the overridden path: the three files alone, as a stage without a daemon
        fs::remove_file(&overridden).unwrap();
        let none = bridge_fingerprint(&paths.bridge_files(), &home.path().join("no daemon"));
        assert_eq!(paths.bridge_fingerprint(), none);
        paths.extra_env = vec![(SPLIT_DAEMON_VAR.to_owned(), String::new())];
        assert_eq!(paths.bridge_fingerprint(), none, "an empty override names no file");
        paths.extra_env.clear();
        assert_eq!(paths.bridge_daemon(), sibling, "no override: the stage's sibling");
        assert_ne!(paths.bridge_fingerprint(), none);
    }

    #[test]
    fn missing_metal_or_shaders_is_cold_and_an_empty_warm_is_not_stamped() {
        let home = tempfile::tempdir().unwrap();
        let (_, paths) = installed(home.path());
        let cache = paths.cache();
        fill(&cache);
        let snapshot = Inputs::snapshot(&paths).unwrap();
        write_stamp(&cache, paths.profile(), snapshot.clone(), 1, OFF).unwrap();
        assert!(Readiness::inspect(&paths).ready());

        fs::remove_dir_all(cache.join("metal")).unwrap();
        assert_eq!(Readiness::inspect(&paths), Readiness::Cold);
        fs::create_dir_all(cache.join("metal")).unwrap();
        assert_eq!(Readiness::inspect(&paths), Readiness::Cold);
        fs::write(cache.join("metal/render-pso.metallib"), [0u8; 100]).unwrap();
        assert!(Readiness::inspect(&paths).ready());
        fs::remove_dir_all(cache.join("shaders")).unwrap();
        assert_eq!(Readiness::inspect(&paths), Readiness::Cold);

        // a Warm that refused every pipeline leaves no Metal files and no stamp
        fs::remove_file(cache.join(STAMP)).unwrap();
        fill(&cache);
        fs::remove_file(cache.join("metal/render-pso.metallib")).unwrap();
        assert!(write_stamp(&cache, paths.profile(), snapshot.clone(), 2, OFF).is_err());
        fs::write(cache.join("metal/empty.metallib"), b"").unwrap();
        assert!(write_stamp(&cache, paths.profile(), snapshot.clone(), 2, OFF).is_err());
        fs::remove_dir_all(cache.join("shaders")).unwrap();
        fs::create_dir_all(cache.join("shaders")).unwrap();
        fs::write(cache.join("metal/render-pso.metallib"), [0u8; 100]).unwrap();
        assert!(write_stamp(&cache, paths.profile(), snapshot, 2, OFF).is_err());
        assert!(!cache.join(STAMP).exists());
        assert_eq!(Readiness::inspect(&paths), Readiness::Cold);
    }

    #[test]
    fn a_truncated_archive_or_empty_shard_folders_is_no_cache() {
        let home = tempfile::tempdir().unwrap();
        let (_, paths) = installed(home.path());
        let cache = paths.cache();
        fill(&cache);
        write_stamp(
            &cache,
            paths.profile(),
            Inputs::snapshot(&paths).unwrap(),
            1, OFF
        )
        .unwrap();
        assert!(Readiness::inspect(&paths).ready());

        // a 0-byte Metal archive left by an interrupted copy
        fs::write(cache.join("metal/render-pso.metallib"), b"").unwrap();
        assert_eq!(Readiness::inspect(&paths), Readiness::Cold);
        fs::write(cache.join("metal/render-pso.metallib"), [0u8; 100]).unwrap();
        assert!(Readiness::inspect(&paths).ready());

        // shard folders with no shaders in them
        fs::remove_dir_all(cache.join("shaders")).unwrap();
        for shard in ["ab", "cd/ef"] {
            fs::create_dir_all(cache.join("shaders").join(shard)).unwrap();
        }
        fs::write(cache.join("shaders/cd/empty.dxil"), b"").unwrap();
        assert_eq!(Readiness::inspect(&paths), Readiness::Cold);
        // a shader deep in a shard is found
        fs::write(cache.join("shaders/cd/ef/one.dxil"), b"1").unwrap();
        assert!(Readiness::inspect(&paths).ready());

        // the no-seed markers alone are no cache either, and no stamp counts them
        fs::remove_dir_all(&cache).unwrap();
        keep_unseeded(&cache).unwrap();
        keep_unseeded(&cache).unwrap();
        for (sub, keep) in CONTENT {
            assert!(cache.join(sub).join(NO_SEED).is_file(), "{sub}");
            assert!(!has_content(&cache.join(sub), keep), "{sub}");
        }
        assert!(
            write_stamp(
                &cache,
                paths.profile(),
                Inputs::snapshot(&paths).unwrap(),
                2, OFF
            )
            .is_err()
        );
        fill(&cache);
        let stamp = write_stamp(
            &cache,
            paths.profile(),
            Inputs::snapshot(&paths).unwrap(),
            3, OFF
        )
        .unwrap();
        assert_eq!((stamp.shaders, stamp.metal_files), (2, 1));
        assert!(Readiness::inspect(&paths).ready());
    }

    #[test]
    fn metal_bookkeeping_without_compiled_metal_is_cold_and_unstamped() {
        let home = tempfile::tempdir().unwrap();
        let (_, paths) = installed(home.path());
        let cache = paths.cache();
        fill(&cache);
        let snapshot = Inputs::snapshot(&paths).unwrap();
        write_stamp(&cache, paths.profile(), snapshot.clone(), 1, OFF).unwrap();
        assert!(Readiness::inspect(&paths).ready());

        // the run's manifests and tables survive, every compiled archive is gone or empty
        let metal = cache.join("metal");
        fs::remove_file(metal.join("render-pso.metallib")).unwrap();
        for name in [
            "used-pipelines.manifest",
            "used-graphics-recipes.v1",
            "pso-failed.txt",
            "image-bindings-0123.bin",
            "render-pso-1-42-0.tmp.metallib",
        ] {
            fs::write(metal.join(name), b"bookkeeping").unwrap();
        }
        for name in [
            "render-pso-2.metallib",
            "0123.Fragment.vmsc",
            "rect-object-ab.vmsg",
        ] {
            fs::write(metal.join(name), b"").unwrap();
        }
        assert_eq!(Readiness::inspect(&paths), Readiness::Cold);
        fs::remove_file(cache.join(STAMP)).unwrap();
        assert!(write_stamp(&cache, paths.profile(), snapshot.clone(), 2, OFF).is_err());
        assert!(!cache.join(STAMP).exists());

        // one non-empty converted shader is a compiled artifact, counted alone
        fs::write(metal.join("0123.Fragment.vmsc"), [7u8; 40]).unwrap();
        let stamp = write_stamp(&cache, paths.profile(), snapshot.clone(), 3, OFF).unwrap();
        assert_eq!((stamp.metal_files, stamp.metal_bytes), (1, 40));
        assert!(Readiness::inspect(&paths).ready());

        // and translated shaders that are all empty are no shaders
        fs::remove_dir_all(cache.join("shaders")).unwrap();
        fs::create_dir_all(cache.join("shaders/ab")).unwrap();
        fs::write(cache.join("shaders/ab/one.dxil"), b"").unwrap();
        assert!(write_stamp(&cache, paths.profile(), snapshot, 4, OFF).is_err());
        assert_eq!(Readiness::inspect(&paths), Readiness::Cold);
    }

    #[test]
    fn the_stamp_records_the_inputs_the_warm_started_from() {
        let home = tempfile::tempdir().unwrap();
        let (_, paths) = installed(home.path());
        let cache = paths.cache();
        let before = Inputs::snapshot(&paths).unwrap();
        // victory.exe is rebuilt while the Warm runs
        fill(&cache);
        fs::write(&paths.victory, b"rebuilt during the warm-up").unwrap();
        assert_ne!(Inputs::snapshot(&paths).unwrap(), before);
        write_stamp(&cache, paths.profile(), before, 3, OFF).unwrap();
        assert_eq!(Readiness::inspect(&paths), stale("victory.exe changed"));

        // an absent input refuses the snapshot instead of warming without it
        fs::remove_file(paths.bridge_files()[1].clone()).unwrap();
        let error = Inputs::snapshot(&paths).unwrap_err();
        assert!(error.contains("victorymetal.so"), "{error}");
    }

    #[test]
    fn a_stamp_without_levers_reads_and_writes_as_before() {
        let stamp = stamp_for(ProfileId::SeriesSWave7, file(1));
        let json = serde_json::to_value(&stamp).unwrap();
        assert!(json["inputs"].get("levers").is_none());
        let old: Stamp = serde_json::from_value(json).unwrap();
        assert_eq!(old, stamp);

        let mut levered = stamp.clone();
        levered.inputs.levers = vec![("VICTORY_SHADER_NATIVE_FCMP".into(), "1".into())];
        let json = serde_json::to_value(&levered).unwrap();
        assert_eq!(json["inputs"]["levers"][0][1], "1");
        assert_eq!(serde_json::from_value::<Stamp>(json).unwrap(), levered);
    }

    /// A whole Metal library of `size` bytes (`MTLB`, its size at 0x10).
    fn library(size: u64) -> Vec<u8> {
        let mut bytes = vec![0u8; size as usize];
        bytes[..4].copy_from_slice(b"MTLB");
        bytes[0x10..0x18].copy_from_slice(&size.to_le_bytes());
        bytes
    }

    fn text(bytes: &[u8]) -> Vec<u8> {
        let mut out = (bytes.len() as u32).to_le_bytes().to_vec();
        out.extend(bytes);
        out
    }

    /// A whole `.vmsl` entry, as `victory-gpu` writes it: a compute (`VMSL`) or fragment
    /// (`VMSF`) source, or a printer refusal of either.
    fn vmsl(magic: &[u8; 4], refused: bool) -> Vec<u8> {
        let mut bytes = magic.to_vec();
        bytes.extend([1, u8::from(refused)]);
        match (magic, refused) {
            (b"VMSF", true) => bytes.extend(text(b"refused")),
            (b"VMSF", false) => {
                bytes.extend(1u32.to_le_bytes());
                for part in [&b"v0"[..], b"float4", b"fragment float4 f() { return 0; }"] {
                    bytes.extend(text(part));
                }
            }
            _ => bytes.extend(text(b"kernel void k() {}")),
        }
        bytes
    }

    fn set_mtime(path: &Path, unix: u64) {
        File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(unix))
            .unwrap();
    }

    const COMPUTE_SHARD: &str = "compute-pso-dmsl-v2-flags-nfcmp-n64-air-3.metallib";
    const FRAGMENT_SHARD: &str = "render-pso-hints-dps-air-1.metallib";

    /// A Metal cache folder a Direct MSL Warm finished: a compute and a fragment source with
    /// their libraries, two refusals, and a compute and a fragment archive shard newer than the
    /// libraries. The compute and the fragment shard.
    fn air_warmed(metal: &Path) -> (PathBuf, PathBuf) {
        let archives = metal.join("ab".repeat(32));
        fs::create_dir_all(&archives).unwrap();
        fs::write(metal.join("a.vmsl"), vmsl(b"VMSL", false)).unwrap();
        fs::write(metal.join("b.vmsl"), vmsl(b"VMSF", false)).unwrap();
        fs::write(metal.join("c.vmsl"), vmsl(b"VMSL", true)).unwrap();
        fs::write(metal.join("d.vmsl"), vmsl(b"VMSF", true)).unwrap();
        for key in ["a", "b"] {
            let path = metal.join(format!("{key}.dmsl.metallib"));
            fs::write(&path, library(120)).unwrap();
            set_mtime(&path, 1_000);
        }
        let shards = (archives.join(COMPUTE_SHARD), archives.join(FRAGMENT_SHARD));
        for shard in [&shards.0, &shards.1] {
            fs::write(shard, [1u8; 64]).unwrap();
            set_mtime(shard, 2_000);
        }
        shards
    }

    const READY: AirCensus = AirCensus {
        sources: 2,
        refused: 2,
        archives: 2,
        compute_sources: 1,
        fragment_sources: 1,
        compute_archives: 1,
        fragment_archives: 1,
    };

    #[test]
    fn direct_archives_are_the_compute_shards_and_the_tagged_graphics_ones() {
        for (name, kind) in [
            ("compute-pso-dmsl-v2-0.metallib", AirKind::Compute),
            ("compute-pso-dmsl-v2-flags-nfcmp-n64-7.metallib", AirKind::Compute),
            ("compute-pso-dmsl-v2-rtopt2-1.g3.metallib", AirKind::Compute),
            ("compute-pso-dmsl-v2-air-1.metallib", AirKind::Compute),
            ("render-pso-hints-nfcmp-0.metallib", AirKind::Fragment),
            ("render-pso-dret-2.metallib", AirKind::Fragment),
            ("mesh-pso-hints-mtcap-pswf-4.metallib", AirKind::Fragment),
            ("mesh-pso-pscmp-5.metallib", AirKind::Fragment),
            // W12-222b: plain VICTORY_SHADER_DIRECT_MSL_PS=1 shards
            ("render-pso-dps-0.metallib", AirKind::Fragment),
            ("mesh-pso-hints-dps-3.g2.metallib", AirKind::Fragment),
            ("render-pso-hints-nfcmp-dret-dps-pswf-pscmp-6.metallib", AirKind::Fragment),
        ] {
            assert_eq!(direct_archive(OsStr::new(name)), Some(kind), "{name}");
        }
        for name in [
            "compute-pso-flags-0.metallib",
            "render-pso-hints-0.metallib",
            "render-pso-0.g4.metallib",
            "mesh-pso-hints-mtcap-1.metallib",
            "compute-pso-dmsl-v2-0.tmp.metallib",
            "render-pso-dps-0.tmp.metallib",
            "0123.dmsl.metallib",
            "compute-pso-dmsl-v2-0.manifest",
            // a tag is a whole stem part, not any substring
            "render-pso-dpsx-0.metallib",
            "mesh-pso-xdret-1.metallib",
        ] {
            assert_eq!(direct_archive(OsStr::new(name)), None, "{name}");
        }
        assert!(archive_folder(OsStr::new(&"0f".repeat(32))));
        assert!(!archive_folder(OsStr::new(&"0F".repeat(32))));
        assert!(!archive_folder(OsStr::new(&"0f".repeat(31))));
    }

    /// W12-222b: entries read whole, as `compile_dmsl_air.py` reads them; a header that only
    /// looks right is damage.
    #[test]
    fn vmsl_entries_read_whole_or_not_at_all() {
        assert_eq!(vmsl_entry(&vmsl(b"VMSL", false)), Some(Entry::Source(AirKind::Compute)));
        assert_eq!(vmsl_entry(&vmsl(b"VMSF", false)), Some(Entry::Source(AirKind::Fragment)));
        assert_eq!(vmsl_entry(&vmsl(b"VMSL", true)), Some(Entry::Refused));
        assert_eq!(vmsl_entry(&vmsl(b"VMSF", true)), Some(Entry::Refused));
        let damaged: Vec<Vec<u8>> = vec![
            // a refusal cut after its header: no reason length (P1 #3)
            b"VMSF\x01\x01".to_vec(),
            // a reason shorter or longer than its length says, or not UTF-8
            vmsl(b"VMSF", true)[..12].to_vec(),
            [vmsl(b"VMSF", true), b"x".to_vec()].concat(),
            [b"VMSF\x01\x01".to_vec(), text(&[0xff, 0xfe])].concat(),
            b"VMSL\x01\x01".to_vec(),
            b"VMSL\x01\x00\x09\x00\x00\x00x".to_vec(),
            b"VMSL\x01\x00\x00\x00\x00\x00".to_vec(),
            vmsl(b"VMSF", false)[..vmsl(b"VMSF", false).len() - 1].to_vec(),
            b"VMSF\x01\x00\xff\xff\xff\xff".to_vec(),
            [b"VMSF\x01\x00".to_vec(), 0u32.to_le_bytes().to_vec(), text(b"")].concat(),
            b"VMSX\x01\x00".to_vec(),
            b"VMSL\x02\x00".to_vec(),
            b"VMS".to_vec(),
            Vec::new(),
        ];
        for bytes in damaged {
            assert_eq!(vmsl_entry(&bytes), None, "{bytes:?}");
        }
    }

    /// W12-222b: an 88-byte `MTLB` header with nothing after it is no library (P1 #3).
    #[test]
    fn a_header_only_library_is_not_whole() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.dmsl.metallib");
        for (bytes, whole) in [(library(88), false), (library(89), true), (library(120), true), (library(120)[..100].to_vec(), false), (Vec::new(), false)] {
            fs::write(&path, &bytes).unwrap();
            assert_eq!(whole_library(&path), whole, "{} bytes", bytes.len());
        }
    }

    /// W12-222: AIR-warmed means every source entry, compute and fragment, has a whole
    /// library, and no direct archive shard predates the newest library of its kind.
    #[test]
    fn direct_msl_air_needs_every_library_and_no_older_archive() {
        let dir = tempfile::tempdir().unwrap();
        let metal = dir.path();
        let (compute_shard, fragment_shard) = air_warmed(metal);
        assert_eq!(direct_msl_air(metal, BOTH), Ok(READY));

        // a source the last run printed without a library (compute, then fragment)
        for key in ["a", "b"] {
            let library_path = metal.join(format!("{key}.dmsl.metallib"));
            fs::remove_file(&library_path).unwrap();
            let issue = direct_msl_air(metal, BOTH).unwrap_err();
            assert!(issue.contains("1 Direct MSL sources without a whole .dmsl.metallib"), "{issue}");
            assert!(issue.contains(&format!("{key}.vmsl")), "{issue}");
            // a truncated one is no library either, nor an empty-bodied header
            fs::write(&library_path, &library(120)[..100]).unwrap();
            assert!(direct_msl_air(metal, BOTH).is_err());
            fs::write(&library_path, library(88)).unwrap();
            assert!(direct_msl_air(metal, BOTH).is_err());
            fs::write(&library_path, library(120)).unwrap();
            set_mtime(&library_path, 1_000);
            assert_eq!(direct_msl_air(metal, BOTH), Ok(READY));
        }

        // the incident: a library compiled after the archive was filled from source
        for shard in [&compute_shard, &fragment_shard] {
            set_mtime(shard, 999);
            let issue = direct_msl_air(metal, BOTH).unwrap_err();
            assert!(issue.contains("1 Direct MSL archive shards not newer than the newest .dmsl.metallib"), "{issue}");
            assert!(issue.contains(shard.file_name().unwrap().to_str().unwrap()), "{issue}");
            // P2 #1: a tie is stale
            set_mtime(shard, 1_000);
            assert!(direct_msl_air(metal, BOTH).is_err(), "a shard as old as the newest library");
            set_mtime(shard, 1_001);
            assert_eq!(direct_msl_air(metal, BOTH), Ok(READY));
        }
        // only direct shards count: an older MSC shard, or one outside an archive folder, does not
        for other in [metal.join("ab".repeat(32)).join("render-pso-hints-0.metallib"), metal.join("compute-pso-dmsl-v2-0.metallib")] {
            fs::write(&other, [1u8; 8]).unwrap();
            set_mtime(&other, 10);
        }
        assert_eq!(direct_msl_air(metal, BOTH), Ok(READY));

        // an entry that does not read: a damaged header, or a refusal cut short
        for damaged in [&b"VMSL\x02\x00"[..], b"VMSF\x01\x01"] {
            fs::write(metal.join("e.vmsl"), damaged).unwrap();
            assert!(direct_msl_air(metal, BOTH).unwrap_err().contains(".vmsl entries that do not read"));
        }
        fs::remove_file(metal.join("e.vmsl")).unwrap();
        // no Direct MSL at all is (trivially) warmed
        let empty = tempfile::tempdir().unwrap();
        assert_eq!(direct_msl_air(empty.path(), BOTH), Ok(AirCensus::default()));
        assert!(direct_msl_air(&empty.path().join("absent"), BOTH).is_err());
    }

    /// W12-222b P1 #4: compute and fragment libraries date only their own shards. A fragment
    /// compiled after the compute shard leaves it fresh, and the other way round.
    #[test]
    fn each_kind_of_library_dates_its_own_shards() {
        let dir = tempfile::tempdir().unwrap();
        let metal = dir.path();
        let (compute_shard, fragment_shard) = air_warmed(metal);
        set_mtime(&compute_shard, 1_500);
        set_mtime(&fragment_shard, 1_500);
        assert_eq!(direct_msl_air(metal, BOTH), Ok(READY));
        // a fragment library newer than both shards: only the fragment shard is stale
        let fragment_library = metal.join("b.dmsl.metallib");
        set_mtime(&fragment_library, 1_800);
        let issue = direct_msl_air(metal, BOTH).unwrap_err();
        assert!(issue.contains(FRAGMENT_SHARD) && !issue.contains(COMPUTE_SHARD), "{issue}");
        set_mtime(&fragment_shard, 1_900);
        assert_eq!(direct_msl_air(metal, BOTH), Ok(READY), "the compute shard stays fresh under a newer fragment library");
        // a compute library newer than both shards: only the compute shard is stale
        set_mtime(&fragment_library, 1_000);
        set_mtime(&fragment_shard, 1_500);
        set_mtime(&metal.join("a.dmsl.metallib"), 1_600);
        let issue = direct_msl_air(metal, BOTH).unwrap_err();
        assert!(issue.contains(COMPUTE_SHARD) && !issue.contains(FRAGMENT_SHARD), "{issue}");
    }

    /// W12-222b P1 #1: a kind that runs and has sources needs at least one non-empty shard
    /// newer than its libraries; a kind that does not run needs none.
    #[test]
    fn a_running_kind_with_sources_needs_a_fresh_shard() {
        let compute = DirectMsl { compute: true, fragment: false };
        let fragment = DirectMsl { compute: false, fragment: true };
        let dir = tempfile::tempdir().unwrap();
        let metal = dir.path();
        let (compute_shard, fragment_shard) = air_warmed(metal);
        fs::remove_file(&compute_shard).unwrap();
        let issue = direct_msl_air(metal, BOTH).unwrap_err();
        assert!(issue.contains("no Direct MSL compute AIR archive shard"), "{issue}");
        assert!(direct_msl_air(metal, compute).is_err());
        assert!(direct_msl_air(metal, fragment).is_ok(), "compute off: no compute shard wanted");
        // an empty shard is no archive
        fs::write(&compute_shard, b"").unwrap();
        set_mtime(&compute_shard, 2_000);
        assert!(direct_msl_air(metal, compute).is_err());
        fs::write(&compute_shard, [1u8; 64]).unwrap();
        set_mtime(&compute_shard, 2_000);
        assert!(direct_msl_air(metal, BOTH).is_ok());
        fs::remove_file(&fragment_shard).unwrap();
        let issue = direct_msl_air(metal, BOTH).unwrap_err();
        assert!(issue.contains("no Direct MSL fragment AIR archive shard"), "{issue}");
        assert!(direct_msl_air(metal, compute).is_ok());
        // no sources of a kind: no shard of it wanted
        fs::remove_file(metal.join("b.vmsl")).unwrap();
        assert!(direct_msl_air(metal, BOTH).is_ok());
    }

    /// W12-222c: only `-air` shards (after `-dps` for fragments) make a kind ready; a fresh
    /// shard filled from source (`compute-pso-dmsl-v2-0`, `render-pso-hints-nfcmp`,
    /// `render-pso-dps-0`) is no AIR shard, and stale it is still listed for the purge.
    #[test]
    fn only_air_shards_make_a_kind_ready() {
        for (name, kind, usable) in [
            ("compute-pso-dmsl-v2-air-1.metallib", AirKind::Compute, true),
            ("compute-pso-dmsl-v2-n64-air-0.metallib", AirKind::Compute, true),
            ("compute-pso-dmsl-v2-flags-rtopt2-nfcmp-n64-air-7.metallib", AirKind::Compute, true),
            // W12-222d: names no run opens (compute has no generations and slots 0..7 only;
            // render and mesh shard 0 has no `-0`, and slots stop at 7)
            ("compute-pso-dmsl-v2-n64-air.g3.metallib", AirKind::Compute, false),
            ("compute-pso-dmsl-v2-air-8.metallib", AirKind::Compute, false),
            ("compute-pso-dmsl-v2-air.metallib", AirKind::Compute, false),
            ("compute-pso-dmsl-v2-air-1.g1.metallib", AirKind::Compute, false),
            ("compute-pso-dmsl-air-0.metallib", AirKind::Compute, false),
            ("compute-pso-dmsl-v2-air-01.metallib", AirKind::Compute, false),
            ("compute-pso-dmsl-v2-0.metallib", AirKind::Compute, false),
            ("compute-pso-dmsl-v2-flags-nfcmp-n64-2.metallib", AirKind::Compute, false),
            ("render-pso-dps-air.metallib", AirKind::Fragment, true),
            ("render-pso-dps-air.g1.metallib", AirKind::Fragment, true),
            ("render-pso-dps-air-1.g1.metallib", AirKind::Fragment, true),
            ("mesh-pso-hints-dps-pswf-air-7.g2.metallib", AirKind::Fragment, true),
            ("render-pso-hints-dps-air.metallib", AirKind::Fragment, true),
            ("mesh-pso-dps-pswf-pscmp-air-3.g2.metallib", AirKind::Fragment, true),
            ("RENDER-PSO-DPS-AIR-2.G1.METALLIB", AirKind::Fragment, true),
            ("render-pso-dps-air-0.metallib", AirKind::Fragment, false),
            ("render-pso-dps-air-0.g1.metallib", AirKind::Fragment, false),
            ("render-pso-dps-air-8.metallib", AirKind::Fragment, false),
            ("mesh-pso-dps-air-0.g1.metallib", AirKind::Fragment, false),
            ("render-pso-dps-air.g.metallib", AirKind::Fragment, false),
            ("render-pso-dps-air-12.metallib", AirKind::Fragment, false),
            ("render-pso-dps-air.g18446744073709551616.metallib", AirKind::Fragment, false),
            ("render-pso-hints-nfcmp.metallib", AirKind::Fragment, false),
            ("render-pso-dps-0.metallib", AirKind::Fragment, false),
            ("render-pso-nfcmp-air-1.metallib", AirKind::Fragment, false),
            ("render-pso-dps-pswf-1.metallib", AirKind::Fragment, false),
            // W12-222e: the runtime's tags only, each once and in its order (Astra Max's
            // `-rtopt` for `-rtopt2`, and `-hints` after `-dps`)
            ("compute-pso-dmsl-v2-rtopt-air-0.metallib", AirKind::Compute, false),
            ("render-pso-dps-hints-air.g1.metallib", AirKind::Fragment, false),
            ("compute-pso-dmsl-v2-n64-flags-air-0.metallib", AirKind::Compute, false),
            ("compute-pso-dmsl-v2-flags-flags-air-0.metallib", AirKind::Compute, false),
            ("compute-pso-dmsl-v2-tgcap-air-0.metallib", AirKind::Compute, false),
            ("COMPUTE-PSO-DMSL-V2-AIR-0.METALLIB", AirKind::Compute, false),
            ("mesh-pso-mtcap-hints-dps-air.metallib", AirKind::Fragment, false),
            ("render-pso-mtcap-dps-air.metallib", AirKind::Fragment, false),
            ("render-pso-dret-nfcmp-dps-air.metallib", AirKind::Fragment, false),
            ("render-pso-dps-pscmp-pswf-air.metallib", AirKind::Fragment, false),
            ("render-pso-dps-dps-air.metallib", AirKind::Fragment, false),
            ("render-pso-dps-air-air.metallib", AirKind::Fragment, false),
            ("render-pso-hintsx-dps-air.metallib", AirKind::Fragment, false),
            ("render-pso-dps-air.g1.g2.metallib", AirKind::Fragment, false),
            ("mesh-pso-hints-mtcap-nfcmp-dret-dps-pswf-pscmp-air-7.g18446744073709551615.metallib", AirKind::Fragment, true),
            ("compute-pso-dmsl-v2-flags-rtopt2-air-6.metallib", AirKind::Compute, true),
            // W12-227 lean shards: `-lean` last of the tags, before `-air`
            ("compute-pso-dmsl-v2-n64-lean-air-2.metallib", AirKind::Compute, true),
            ("render-pso-dps-pswf-lean-air-1.g4.metallib", AirKind::Fragment, true),
            ("compute-pso-dmsl-v2-lean-n64-air-0.metallib", AirKind::Compute, false),
            ("render-pso-dps-air-lean.metallib", AirKind::Fragment, false),
            ("render-pso-dps-lean-pscmp-air.metallib", AirKind::Fragment, false),
            // W12-264 barrier-diet shards: `-bd` last of the tags, before `-air`
            ("compute-pso-dmsl-v2-n64-lean-fb-bd-air-2.metallib", AirKind::Compute, true),
            ("render-pso-dps-pswf-lean-fb-bd-air-1.g4.metallib", AirKind::Fragment, true),
            ("compute-pso-dmsl-v2-bd-fb-air-0.metallib", AirKind::Compute, false),
            ("render-pso-dps-air-bd.metallib", AirKind::Fragment, false),
        ] {
            assert_eq!(direct_archive(OsStr::new(name)), Some(kind), "{name}");
            assert_eq!(air_archive(OsStr::new(name), kind), usable, "{name}");
        }
        let dir = tempfile::tempdir().unwrap();
        let metal = dir.path();
        let (compute_shard, fragment_shard) = air_warmed(metal);
        fs::remove_file(&compute_shard).unwrap();
        fs::remove_file(&fragment_shard).unwrap();
        let archives = metal.join("ab".repeat(32));
        let source_shards = ["compute-pso-dmsl-v2-0.metallib", "render-pso-hints-nfcmp.metallib", "render-pso-dps-0.metallib"]
            .map(|name| archives.join(name));
        for shard in &source_shards {
            fs::write(shard, [1u8; 64]).unwrap();
            set_mtime(shard, 2_000);
        }
        let issue = direct_msl_air(metal, BOTH).unwrap_err();
        assert!(issue.contains("no Direct MSL compute AIR archive shard"), "{issue}");
        assert!(issue.contains("no Direct MSL fragment AIR archive shard"), "{issue}");
        // each one alone, too
        for (kind, shard) in [(DirectMsl { compute: true, fragment: false }, 0), (DirectMsl { compute: false, fragment: true }, 1)] {
            assert!(direct_msl_air(metal, kind).is_err(), "{}", source_shards[shard].display());
        }
        // stale, they are named for the purge
        for shard in &source_shards {
            set_mtime(shard, 1_000);
        }
        let issue = direct_msl_air(metal, BOTH).unwrap_err();
        assert!(issue.contains("3 Direct MSL archive shards not newer"), "{issue}");
        // the AIR shards make it ready again once the source shards are gone
        for shard in &source_shards {
            fs::remove_file(shard).unwrap();
        }
        for shard in [&compute_shard, &fragment_shard] {
            fs::write(shard, [1u8; 64]).unwrap();
            set_mtime(shard, 2_000);
        }
        assert_eq!(direct_msl_air(metal, BOTH), Ok(READY));
    }

    /// W12-222b P1 #2: damage in place moves no folder's mtime, and readiness sees it at once,
    /// also long after the last change to any folder (W12-222 kept an answer once its folders
    /// had settled for 2 s).
    #[test]
    fn damage_in_place_reads_stale_at_once() {
        let home = tempfile::tempdir().unwrap();
        let (_, paths) = installed(home.path());
        let cache = paths.cache();
        fill(&cache);
        let metal = cache.join("metal");
        let (compute_shard, _) = air_warmed(&metal);
        write_stamp(&cache, paths.profile(), Inputs::snapshot(&paths).unwrap(), 1, BOTH).unwrap();
        let mut expected = Expected::of(&paths);
        expected.direct_msl = BOTH;
        let stamp = read_json::<Stamp>(&cache.join(STAMP)).unwrap();
        let ready = Readiness::evaluate(Some(&stamp), &expected, true);
        assert!(ready.clone().air_checked(BOTH, &cache).ready());
        std::thread::sleep(std::time::Duration::from_millis(2_100));
        assert!(ready.clone().air_checked(BOTH, &cache).ready(), "settled and still ready");
        let folders = |metal: &Path| {
            [metal.to_path_buf(), metal.join("ab".repeat(32))].map(|folder| fs::metadata(folder).unwrap().modified().unwrap())
        };
        let before = folders(&metal);

        // a library truncated in place
        let library_path = metal.join("b.dmsl.metallib");
        let whole = fs::read(&library_path).unwrap();
        File::options().write(true).open(&library_path).unwrap().set_len(100).unwrap();
        assert_eq!(folders(&metal), before, "no folder moved");
        let checked = ready.clone().air_checked(BOTH, &cache);
        assert!(matches!(&checked, Readiness::Stale { reason } if reason.contains("b.vmsl")), "{checked:?}");
        fs::write(&library_path, &whole).unwrap();
        set_mtime(&library_path, 1_000);
        assert!(ready.clone().air_checked(BOTH, &cache).ready());

        // a shard set back in place, after another 2.1 s
        std::thread::sleep(std::time::Duration::from_millis(2_100));
        assert!(ready.clone().air_checked(BOTH, &cache).ready());
        set_mtime(&compute_shard, 900);
        assert_eq!(folders(&metal), before, "no folder moved");
        let checked = ready.clone().air_checked(BOTH, &cache);
        assert!(matches!(&checked, Readiness::Stale { reason } if reason.contains(COMPUTE_SHARD)), "{checked:?}");
        set_mtime(&compute_shard, 2_000);
        assert!(ready.clone().air_checked(BOTH, &cache).ready());

        // an entry damaged in place
        let entry = metal.join("a.vmsl");
        File::options().write(true).open(&entry).unwrap().set_len(8).unwrap();
        assert!(!ready.clone().air_checked(BOTH, &cache).ready());
    }

    /// W12-222b P1 #1: a Direct MSL Warm removes the old stamp before its first stage, so a
    /// stage that fails or is cancelled leaves a cache no Play trusts.
    #[test]
    fn a_direct_msl_warm_removes_the_old_stamp_first() {
        let home = tempfile::tempdir().unwrap();
        let (_, paths) = installed(home.path());
        let cache = paths.cache();
        fill(&cache);
        air_warmed(&cache.join("metal"));
        write_stamp(&cache, paths.profile(), Inputs::snapshot(&paths).unwrap(), 1, BOTH).unwrap();
        assert!(cache.join(STAMP).is_file());
        invalidate_stamp(&cache).unwrap();
        assert!(!cache.join(STAMP).exists());
        invalidate_stamp(&cache).unwrap();
        assert!(Readiness::evaluate(None, &Expected::of(&paths), true) == Readiness::Cold);
    }

    /// W12-222: a Direct MSL Warm writes a stamp only into an AIR-warmed cache and records its
    /// census; readiness then wants that census, and a cache that stops being AIR-warmed
    /// (a source without a library, an archive older than a library) reads stale.
    #[test]
    fn a_direct_msl_warm_is_stamped_and_ready_only_when_air_warmed() {
        let home = tempfile::tempdir().unwrap();
        let (_, paths) = installed(home.path());
        let cache = paths.cache();
        fill(&cache);
        let metal = cache.join("metal");
        let snapshot = Inputs::snapshot(&paths).unwrap();
        // a source without its library: no stamp
        fs::write(metal.join("a.vmsl"), vmsl(b"VMSL", false)).unwrap();
        let error = write_stamp(&cache, paths.profile(), snapshot.clone(), 1, BOTH).unwrap_err();
        assert!(error.to_string().contains("Direct MSL warm-up is incomplete"), "{error}");
        assert!(!cache.join(STAMP).exists());
        // a stale shard: no stamp
        let (shard, _) = air_warmed(&metal);
        set_mtime(&shard, 999);
        assert!(write_stamp(&cache, paths.profile(), snapshot.clone(), 1, BOTH).is_err());
        assert!(!cache.join(STAMP).exists());
        // P1 #1: no compute shard at all (the libraries compiled, the last pass wrote none): no stamp
        fs::remove_file(&shard).unwrap();
        let error = write_stamp(&cache, paths.profile(), snapshot.clone(), 1, BOTH).unwrap_err();
        assert!(error.to_string().contains("no Direct MSL compute AIR archive shard"), "{error}");
        assert!(!cache.join(STAMP).exists());
        fs::write(&shard, [1u8; 64]).unwrap();
        set_mtime(&shard, 2_000);
        let stamp = write_stamp(&cache, paths.profile(), snapshot.clone(), 1, BOTH).unwrap();
        assert_eq!(stamp.direct_msl_air, Some(READY));
        assert_eq!(read_json::<Stamp>(&cache.join(STAMP)).unwrap(), stamp);

        let mut expected = Expected::of(&paths);
        expected.direct_msl = BOTH;
        let ready = Readiness::evaluate(Some(&stamp), &expected, true);
        assert!(ready.ready());
        assert!(ready.clone().air_checked(BOTH, &cache).ready());
        // a one-pass Warm's stamp never satisfies a Direct MSL Play
        let mut one_pass = stamp.clone();
        one_pass.direct_msl_air = None;
        assert_eq!(
            Readiness::evaluate(Some(&one_pass), &expected, true),
            stale("warmed without the Direct MSL library stages")
        );
        expected.direct_msl = OFF;
        assert!(Readiness::evaluate(Some(&one_pass), &expected, true).ready(), "Direct MSL off: as before");

        // a Play since printed a source without a library
        fs::write(metal.join("f.vmsl"), vmsl(b"VMSF", false)).unwrap();
        let checked = ready.clone().air_checked(BOTH, &cache);
        assert!(
            matches!(&checked, Readiness::Stale { reason } if reason.contains("not fully compiled") && reason.contains("f.vmsl")),
            "{checked:?}"
        );
        assert!(ready.clone().air_checked(OFF, &cache).ready(), "Direct MSL off: not looked at");
        fs::remove_file(metal.join("f.vmsl")).unwrap();
        assert!(ready.clone().air_checked(BOTH, &cache).ready());
        // a library compiled after the archive
        set_mtime(&shard, 999);
        assert!(!ready.clone().air_checked(BOTH, &cache).ready());
        assert!(!Readiness::Cold.air_checked(BOTH, &cache).ready());
    }

    #[test]
    fn a_stamp_without_a_direct_msl_census_reads_and_writes_as_before() {
        let stamp = stamp_for(ProfileId::SeriesSWave7, file(1));
        let json = serde_json::to_value(&stamp).unwrap();
        assert!(json.get("direct_msl_air").is_none());
        assert_eq!(serde_json::from_value::<Stamp>(json).unwrap(), stamp);
        let mut air = stamp.clone();
        air.direct_msl_air = Some(AirCensus { sources: 895, refused: 12, archives: 8, ..AirCensus::default() });
        // W12-222's census, without the kinds: reads with them at 0
        let old: AirCensus = serde_json::from_value(serde_json::json!({"sources": 5, "refused": 1, "archives": 2})).unwrap();
        assert_eq!(old, AirCensus { sources: 5, refused: 1, archives: 2, ..AirCensus::default() });
        let json = serde_json::to_value(&air).unwrap();
        assert_eq!(json["direct_msl_air"]["sources"], 895);
        assert_eq!(serde_json::from_value::<Stamp>(json).unwrap(), air);
    }

    #[test]
    fn warm_and_play_launches_only_after_a_ready_warm() {
        let ready = Readiness::WarmReady {
            shaders: 1,
            metal_bytes: 1,
        };
        for active in [State::Starting, State::Running, State::Stopping] {
            assert_eq!(
                after_warm(Some(&active), false, &Readiness::Cold),
                Next::Wait
            );
            // a cancel request stops the plan before the Warm has even stopped
            assert!(matches!(
                after_warm(Some(&active), true, &ready),
                Next::Stop(_)
            ));
        }
        assert_eq!(
            after_warm(Some(&State::Finished), false, &ready),
            Next::Play
        );
        // the Warm finished just as Cancel was clicked: still no game
        assert!(matches!(
            after_warm(Some(&State::Finished), true, &ready),
            Next::Stop(_)
        ));
        assert!(matches!(
            after_warm(Some(&State::Finished), false, &Readiness::Cold),
            Next::Stop(_)
        ));
        assert!(matches!(
            after_warm(Some(&State::Finished), false, &stale("x")),
            Next::Stop(_)
        ));
        // a failed or cancelled Warm never plays, even into an older ready cache
        assert!(matches!(
            after_warm(Some(&State::Cancelled), false, &ready),
            Next::Stop(_)
        ));
        assert!(matches!(
            after_warm(Some(&State::Failed("GPU lock".into())), false, &ready),
            Next::Stop(_)
        ));
        assert!(matches!(after_warm(None, false, &ready), Next::Stop(_)));
    }
}
