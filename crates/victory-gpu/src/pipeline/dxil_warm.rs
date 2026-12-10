//! Offline DXIL warming on any host (`examples/warm_dxil.rs`): a title's shader
//! containers go through the runtime's own translated-shader cache
//! ([`host_shader`](crate::legacy_shader_cache::host_shader), the same keys, entries and
//! atomic writes) for the native Metal target, so a many-core Linux box fills
//! `<cache_dir>/shaders` and a Mac run then finds every translation there.
//!
//! The corpus is files or folders. Every container stored as is (found by its
//! `DXBC` magic, as `victory warm` finds them) is warmed once at its declared size; a
//! file that is one container and zero padding (a `VICTORY_SHADER_SAVE` dump) is also
//! warmed whole, as the title may have passed it.
//! SGD5-packed records are not unpacked here (no `victory-game` off Windows): dump
//! them first with `VICTORY_SHADER_SAVE=<dir> victory shader-info <game>` and pass `<dir>`.
//!
//! Pixel programs are warmed in their default form and in every form a Metal run
//! recorded for them (`<cache_dir>/metal/used-graphics-recipes.v1`, or `--used-graphics`):
//! integer render targets, and with `--quad-mask-twins` the sample-masked twins a run
//! makes on first use. Rectangle forms live in a cache of their own and are not warmed.
//!
//! Every `VICTORY_*` translation switch reads as in a run: the entries' keys hash
//! them (`shader_cache::TRANSLATION_SWITCHES`), so warm with the run's environment.
//!
//! The exit code is 1 when an entry did not reach the disk, a shader timed out or
//! was never run (the cache is then incomplete); shaders the translator refuses are
//! refused in a run too, and only listed.

use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use victory_shader::{Container, HwStage, native_programs};

use crate::legacy_shader_cache::{self as shader_cache, PixelVariant};

pub const USAGE: &str = "\
usage: warm_dxil --corpus <path> [--corpus <path>...] --out <cache_dir> [--jobs N] [--timeout-secs N]
                 [--used-graphics <file>] [--quad-mask-twins]

  --corpus <path>         title files or folders holding shader containers (repeatable)
  --out <cache_dir>       the runtime's cache folder; entries go to <cache_dir>/shaders
  --jobs <N>              translation threads (default: every logical core)
  --timeout-secs <N>      a shader slower than this is logged; once every working thread
                          is on a shader past it, those are given up and the queue
                          left (default: 60)
  --used-graphics <file>  a Metal run's recorded pipelines, for the pixel forms to warm
                          (default: <cache_dir>/metal/used-graphics-recipes.v1, if present)
  --quad-mask-twins       also warm the sample-masked form of every recorded vertex+pixel form

Prints one JSON summary line on stdout; progress and slow shaders on stderr. Exits 1
when an entry was not written, a shader timed out or was not run.";

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);
/// Files above this size are skipped (read whole), as `victory warm` does.
const MAX_FILE: u64 = 2 << 30;
/// Deeply nested programs recurse in the translator.
const WORKER_STACK: usize = 64 << 20;
/// How often the coordinator looks at the running shaders.
const POLL: Duration = Duration::from_millis(250);

#[derive(Debug, PartialEq, Eq)]
pub struct Options {
    pub corpus: Vec<PathBuf>,
    pub out: PathBuf,
    pub jobs: NonZeroUsize,
    pub timeout: Duration,
    pub used_graphics: Option<PathBuf>,
    pub quad_mask_twins: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Command {
    Warm(Options),
    Help,
}

/// Parses the arguments after the program name (`--flag value` or `--flag=value`).
pub fn parse_args(args: impl IntoIterator<Item = OsString>) -> Result<Command, String> {
    let mut args = args.into_iter();
    let mut corpus = Vec::new();
    let (mut out, mut jobs, mut timeout, mut used_graphics) = (None, None, None, None);
    let mut quad_mask_twins = false;
    while let Some(arg) = args.next() {
        let text = arg.to_str().ok_or_else(|| format!("unknown argument {}", arg.to_string_lossy()))?;
        let (flag, inline) = match text.split_once('=') {
            Some((flag, value)) if flag.starts_with("--") => (flag, Some(OsString::from(value))),
            _ => (text, None),
        };
        let mut value = || {
            inline.clone().or_else(|| args.next()).ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag {
            "-h" | "--help" => return Ok(Command::Help),
            "--corpus" => corpus.push(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--jobs" => jobs = Some(number::<NonZeroUsize>(flag, value()?)?),
            "--timeout-secs" => {
                let secs = number::<NonZeroUsize>(flag, value()?)?;
                timeout = Some(Duration::from_secs(secs.get() as u64));
            }
            "--used-graphics" => used_graphics = Some(PathBuf::from(value()?)),
            "--quad-mask-twins" if inline.is_none() => quad_mask_twins = true,
            _ => return Err(format!("unknown argument {text}")),
        }
    }
    if corpus.is_empty() {
        return Err("--corpus is required".into());
    }
    let out = out.ok_or("--out is required")?;
    let jobs = jobs.unwrap_or_else(|| {
        std::thread::available_parallelism().unwrap_or(NonZeroUsize::new(4).expect("4 > 0"))
    });
    Ok(Command::Warm(Options {
        corpus,
        out,
        jobs,
        timeout: timeout.unwrap_or(DEFAULT_TIMEOUT),
        used_graphics,
        quad_mask_twins,
    }))
}

fn number<T: std::str::FromStr>(flag: &str, value: OsString) -> Result<T, String> {
    value
        .to_str()
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| format!("{flag} takes a positive number, not {}", value.to_string_lossy()))
}

/// The example's whole run; returns the process exit code.
pub fn main(args: impl IntoIterator<Item = OsString>) -> i32 {
    let options = match parse_args(args) {
        Ok(Command::Warm(options)) => options,
        Ok(Command::Help) => {
            println!("{USAGE}");
            return 0;
        }
        Err(error) => {
            eprintln!("warm_dxil: {error}\n\n{USAGE}");
            return 2;
        }
    };
    // On Windows the runtime takes its backend from this once, at first use: any other
    // than native Metal probes D3D12 for the settings the entries' keys hash
    // (`host::create`, `descriptor::host::probe_view_limit`). Set before it is read.
    #[cfg(windows)]
    {
        // SAFETY: no other thread runs yet; the warmer starts its workers later.
        unsafe { std::env::set_var("VICTORY_METAL", "render") };
    }
    match run(&options, &mut |line| eprintln!("{line}")) {
        Ok(summary) => {
            println!("{}", summary.to_json());
            summary.exit_code()
        }
        Err(error) => {
            eprintln!("warm_dxil: {error}");
            1
        }
    }
}

/// The emitter's host settings of the native Metal backend: translations made offline
/// carry them in their keys as a run's do (`metal_render::configure_shader_target`).
pub(crate) fn set_metal_shader_target() {
    victory_shader::emit::set_host_max_wave(32);
    victory_shader::emit::set_host_f64(false);
    // Metal Shader Converter takes native 16-bit types on every Apple GPU.
    victory_shader::emit::set_host_native_f16(true);
    // Metal Shader Converter drops the sampler's bias from SampleGrad.
    victory_shader::emit::set_host_sampler_bias(true);
    // Root CBVs filled from heap slots at bind time (`metal_const_window`):
    // only translations under `VICTORY_SHADER_CONST_WINDOW` have them.
    victory_shader::emit::set_host_const_window(true);
    // Metal Shader Converter takes one size query serving another (D3D12 on RDNA4 does not).
    victory_shader::emit::set_host_shared_size_queries(true);
    // The six-instruction `v_cvt_u32_f32` (off by default), read here through the registry (the
    // translator does not depend on it); `shader_cache::build` hashes it when on.
    victory_shader::emit::set_cvt_lean(victory_shader::emit::cvt_lean_for(
        victory_flags::flag_var!("VICTORY_SHADER_CVT_LEAN").as_deref(),
    ));
    // Lane bounds for EXEC-SSA's poison analysis (off by default), read here through the registry
    // (the translator does not depend on it); `shader_opt()` carries its pass bit when on.
    victory_shader::emit::set_poison_bounds(victory_shader::emit::poison_bounds_for(
        victory_flags::flag_var!("VICTORY_SHADER_POISON_BOUNDS").as_deref(),
    ));
    // Proven float minimum and maximum zero fixups left out (off by default), read here through
    // the registry (the translator does not depend on it); `shader_opt()` carries its pass bit
    // when on.
    victory_shader::emit::set_zero_sign(victory_shader::emit::zero_sign_for(
        victory_flags::flag_var!("VICTORY_SHADER_ZERO_SIGN").as_deref(),
    ));
    // Register-index waterfalls as each lane's own index (off by default), read here through the
    // registry (the translator does not depend on it); `shader_cache::build` and the Metal PSO
    // identity hash `own_index_waterfall::key()` when on.
    victory_shader::emit::own_index_waterfall::set_on(victory_shader::emit::own_index_waterfall::on_for(
        victory_flags::flag_var!("VICTORY_SHADER_OWN_INDEX_WATERFALL").as_deref(),
    ));
    // The RT M2 levers, read here through the registry (the translator does not depend on it)
    // as the shader cache hashes them (`shader_cache::effective_value`).
    let force = victory_flags::flag_var!("VICTORY_SHADER_RT_M2_FORCE");
    if force.as_deref() == Some("opaque") {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!("VICTORY_SHADER_RT_M2_FORCE=opaque: every ray query takes the opaque path (diagnostic, not a correct build)");
        });
    }
    victory_shader::emit::set_rt_m2(victory_flags::flag_var!("VICTORY_SHADER_RT_M2_PROVE_V2").as_deref(), force.as_deref());
    victory_shader::emit::set_rt_first_hit(victory_flags::flag_var!("VICTORY_SHADER_RT_FIRST_HIT").as_deref());
}

/// Proof that the native Metal target's translation settings are in place
/// ([`metal_target`]): the cache, whose keys hash them, opens only after.
pub(crate) struct MetalTarget(());

/// Sets the translation settings of a native Metal run (`VICTORY_METAL=render`),
/// before anything makes a key: no D3D12 device is asked, so the view heaps
/// keep no clamp (`view_heap_limit` 0), as in a Metal run.
pub(crate) fn metal_target() -> Result<MetalTarget, String> {
    #[cfg(windows)]
    {
        if !crate::backend::metal::mode().renders() {
            return Err("the backend is not native Metal: run with VICTORY_METAL=render".into());
        }
        crate::backend::metal_render::configure_shader_target();
    }
    #[cfg(not(windows))]
    set_metal_shader_target();
    Ok(MetalTarget(()))
}

/// Warms the corpus into `<out>/shaders` for the Metal target.
pub fn run(options: &Options, log: &mut dyn FnMut(String)) -> Result<Summary, String> {
    let target = metal_target()?;
    open_cache(&options.out, &target)?;
    warm_corpus(options, warm_shader, log)
}

/// Points the runtime's cache at `<out>/shaders`, where a run opens it.
fn open_cache(out: &Path, _target: &MetalTarget) -> Result<(), String> {
    let dir = out.join("shaders");
    // (`use_shader_cache` only logs a cache that does not open)
    victory_pipeline::Cache::open(&dir).map_err(|e| format!("shader cache {}: {e:#}", dir.display()))?;
    shader_cache::use_shader_cache(dir);
    Ok(())
}

/// One form of a shader through the runtime's lookup, as a Metal run translates it,
/// and whether a valid entry is on disk before and after (a damaged entry the cache
/// could not replace is no hit).
fn warm_shader(container: &[u8], variant: PixelVariant) -> Result<Warmed, String> {
    let path = shader_cache::entry_path(container, variant).ok_or("the shader cache is not open")?;
    let cached = shader_cache::has_valid_disk_entry(container, variant);
    // (a translation the cache could not write is still handed back: only the disk tells)
    let host = super::in_container_context(container, || shader_cache::host_shader_container(container, variant))?;
    // (a run pairs compute programs only, `backend::metal::ab_shader`: no side of another stage
    // is ever read)
    if host.stage == HwStage::Cs && variant == PixelVariant::default() {
        warm_ab_sides(container);
    }
    Ok(match (cached, shader_cache::has_valid_disk_entry(container, variant)) {
        (_, false) => Warmed::NotWritten(path),
        (true, true) => Warmed::Hit,
        (false, true) => Warmed::Translated,
    })
}

/// `VICTORY_AB` with a translator lever: the seed holds each side's translation too, under
/// its own keys (`shader_cache` keys a translation by its overrides). `top:N` names
/// programs by the run's dispatch order, which a corpus does not have: it warms none.
fn warm_ab_sides(container: &[u8]) {
    use crate::ab::{Hashes, ShaderLever};
    let (Some(config), Some(values)) = (crate::ab::shader_config(), crate::ab::values()) else { return };
    if !matches!(config.lever, ShaderLever::Translator(_)) || matches!(config.hashes, Hashes::Top(_)) {
        return;
    }
    let hash = blake3::hash(container).to_hex();
    if !config.hashes.admits(&hash[..16], &std::sync::atomic::AtomicU64::new(0)) {
        return;
    }
    for side in 0..2u8 {
        victory_shader::emit::overrides::with_overrides(&config.overrides(values, side), || {
            // (a side that does not translate is a miss at run time too: excluded there)
            let _ = super::in_container_context(container, || {
                shader_cache::host_shader_container(container, PixelVariant::default())
            });
        });
    }
}

type WarmFn = fn(&[u8], PixelVariant) -> Result<Warmed, String>;

fn warm_corpus(options: &Options, warm: WarmFn, log: &mut dyn FnMut(String)) -> Result<Summary, String> {
    let started = Instant::now();
    let (mut shaders, scan) = collect(&options.corpus)?;
    let unique = shaders.len();
    let variants = match recipes_file(options) {
        Some(path) => {
            let contents = std::fs::read(&path).map_err(|e| format!("used graphics {}: {e}", path.display()))?;
            let variants = add_pixel_variants(&mut shaders, &recorded_pixels(&contents), options.quad_mask_twins);
            log(format!(
                "warm_dxil: {} extra pixel forms from {} ({} recorded pixel forms, {} quad-masked, \
                 {} rectangle forms not warmed, {} pixel shaders not in the corpus)",
                variants.extra, path.display(), variants.recorded, variants.quad_mask,
                variants.rectangle_skipped, variants.missing_pixel
            ));
            if variants.extra == 0 {
                log("warm_dxil: note: only default pixel forms warmed (no other form recorded for the corpus)".into());
            }
            variants
        }
        None => {
            log(format!(
                "warm_dxil: note: no used-graphics recipes at {}: only default pixel forms warmed",
                default_recipes(&options.out).display()
            ));
            Variants::default()
        }
    };
    log(format!(
        "warm_dxil: {unique} unique shaders, {} forms, from {} files ({} skipped, {} duplicates, {} other stages, {} unreadable); {} jobs",
        shaders.len(), scan.files, scan.skipped, scan.duplicates, scan.other_stages, scan.errors, options.jobs
    ));
    let shaders = Arc::new(shaders);
    let done = run_jobs(&shaders, options.jobs.get(), options.timeout, warm, log);
    Ok(Summary::new(&shaders, &done, scan, variants, options, started.elapsed()))
}

pub(crate) struct Shader {
    hash: blake3::Hash,
    stage: HwStage,
    bytes: Arc<[u8]>,
    variant: PixelVariant,
}

impl Shader {
    /// The hash a run names the shader by, and the form if not the default.
    fn name(&self) -> String {
        let mut name = self.hash.to_hex()[..16].to_owned();
        let v = self.variant;
        if v.integer_targets != 0 {
            name.push_str(&format!("+int{:02x}", v.integer_targets));
        }
        if v.rectangle {
            name.push_str("+rect");
        }
        if v.quad_mask {
            name.push_str("+mask");
        }
        name
    }

    /// The number `used-graphics-recipes.v1` names the shader by (`graphics_shader_pair`).
    fn recipe_hash(&self) -> u64 {
        u64::from_str_radix(&self.hash.to_hex()[..16], 16).expect("16 hex digits")
    }
}

fn stage_name(stage: HwStage) -> &'static str {
    match stage {
        HwStage::Cs => "compute",
        HwStage::Vs => "vertex",
        HwStage::Ps => "pixel",
        HwStage::Ms => "mesh",
        _ => "other",
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Scan {
    pub files: usize,
    /// By extension or size, as `victory warm` skips them.
    pub skipped: usize,
    pub duplicates: usize,
    /// Containers with no compute, vertex, pixel or mesh program (not warmed in a run either).
    pub other_stages: usize,
    pub errors: usize,
}

/// Every unique warmable container under `roots`, in path order, in its default form.
fn collect(roots: &[PathBuf]) -> Result<(Vec<Shader>, Scan), String> {
    let mut scan = Scan::default();
    let mut files = Vec::new();
    for root in roots {
        let meta = std::fs::metadata(root).map_err(|e| format!("corpus {}: {e}", root.display()))?;
        if meta.is_dir() {
            walk(root, &mut files, &mut scan);
        } else {
            files.push(root.clone());
        }
    }
    files.sort();
    let mut seen = HashSet::new();
    let mut shaders = Vec::new();
    for path in files {
        let size = std::fs::metadata(&path).map(|m| m.len());
        if !may_hold_shaders(&path) || size.as_ref().is_ok_and(|&n| n > MAX_FILE) {
            scan.skipped += 1;
            continue;
        }
        let Ok(data) = std::fs::read(&path) else {
            scan.errors += 1;
            continue;
        };
        scan.files += 1;
        for bytes in containers_in(&data) {
            let hash = blake3::hash(bytes);
            if !seen.insert(hash) {
                scan.duplicates += 1;
                continue;
            }
            match native_stage(bytes) {
                Some(stage) => shaders.push(Shader { hash, stage, bytes: bytes.into(), variant: PixelVariant::default() }),
                None => scan.other_stages += 1,
            }
        }
    }
    Ok((shaders, scan))
}

fn walk(dir: &Path, files: &mut Vec<PathBuf>, scan: &mut Scan) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        scan.errors += 1;
        return;
    };
    for entry in entries {
        let Ok(entry) = entry else {
            scan.errors += 1;
            continue;
        };
        // (links are not followed: no loops)
        match entry.file_type() {
            Ok(kind) if kind.is_dir() => walk(&entry.path(), files, scan),
            Ok(kind) if kind.is_file() => files.push(entry.path()),
            Ok(_) => {}
            Err(_) => scan.errors += 1,
        }
    }
}

/// `victory warm`'s filter (`translate::may_hold_shaders`).
fn may_hold_shaders(path: &Path) -> bool {
    const SKIP: [&str; 13] = [
        "ttpf", "dds", "bik", "bk2", "wem", "bnk", "png", "jpg", "jpeg", "xml", "pri", "config",
        "alignmentchunk",
    ];
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_none_or(|ext| !SKIP.iter().any(|skip| ext.eq_ignore_ascii_case(skip)))
}

/// Containers stored as is in `data`, each cut to its declared size as `victory warm`
/// cuts them (`translate::warm`, `Source::container_bytes`). A file that is one
/// container followed by zeros only (a shader dump) is also taken whole: the runtime
/// hashes the length the title passed, padding included. Other trailing bytes are not
/// the shader's.
fn containers_in(data: &[u8]) -> Vec<&[u8]> {
    let mut found: Vec<(usize, &[u8])> = data
        .windows(4)
        .enumerate()
        .filter(|(_, magic)| *magic == b"DXBC")
        .filter_map(|(offset, _)| {
            let rest = &data[offset..];
            Container::parse(rest).ok()?;
            let size = u32::from_le_bytes(rest.get(0x18..0x1c)?.try_into().ok()?) as usize;
            Some((offset, rest.get(..size)?))
        })
        .collect();
    if let Some(&(0, first)) = found.first()
        && first.len() < data.len()
        && data[first.len()..].iter().all(|&byte| byte == 0)
    {
        found.push((0, data));
    }
    found.into_iter().map(|(_, bytes)| bytes).collect()
}

/// The stage a run translates the container for (`shader::native_stage`): from its
/// `DXIL` part, or the part of a program made from loose pieces (`VPCS`).
fn native_stage(bytes: &[u8]) -> Option<HwStage> {
    let container = Container::parse(bytes).ok()?;
    native_programs(container.native_part()?.data)
        .ok()?
        .iter()
        .map(|program| program.stage)
        .find(|stage| matches!(stage, HwStage::Cs | HwStage::Vs | HwStage::Ps | HwStage::Ms))
}

// `used-graphics-recipes.v1` (`backend::metal_graphics_recipes`, whose tests read files
// of its writer through `recorded_pixels`): a header, then fixed records of flags,
// two little-endian shader hashes, the static state hash, 42 little-endian words
// (depth, stencil, 8 colors, 32 strides) and a four-byte checksum.
const RECIPES_HEADER: &[u8] = b"VGRCP\x01\r\n";
const RECIPE_SIZE: usize = 1 + 8 + 8 + 32 + 42 * 4 + 4;
const RECIPE_PIXEL: u8 = 0b001;
const RECIPE_RECTS: u8 = 0b010;
const RECIPE_DEPTHLESS: u8 = 0b100;
/// Metal's unsigned integer color formats (`metal_render::unsigned_color`; the
/// `victory_metal::sys::WMTPixelFormat` numbers of R8, R16, RG8, R32, RG16, RGBA8,
/// RGB10A2, RG32, RGBA16 and RGBA32 `Uint`).
const UNSIGNED_COLORS: [u32; 10] = [13, 23, 33, 53, 63, 73, 91, 103, 113, 123];

/// A recorded draw form of a pixel shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RecordedPixel {
    pub(crate) primary: u64,
    pub(crate) pixel: u64,
    pub(crate) colors: [u32; 8],
    pub(crate) rects: bool,
}

/// The pixel forms of a `used-graphics-recipes.v1` file, in file order; records
/// with no pixel shader, a bad checksum or unknown flags are left out.
pub(crate) fn recorded_pixels(contents: &[u8]) -> Vec<RecordedPixel> {
    let Some(records) = contents.strip_prefix(RECIPES_HEADER) else {
        return Vec::new();
    };
    let word = |data: &[u8], at: usize| u32::from_le_bytes(data[at..at + 4].try_into().expect("4 bytes"));
    let long = |data: &[u8], at: usize| u64::from_le_bytes(data[at..at + 8].try_into().expect("8 bytes"));
    records
        .chunks_exact(RECIPE_SIZE)
        .filter_map(|record| {
            let (data, checksum) = record.split_at(RECIPE_SIZE - 4);
            let flags = data[0];
            let valid = &blake3::hash(data).as_bytes()[..4] == checksum
                && flags & !(RECIPE_PIXEL | RECIPE_RECTS | RECIPE_DEPTHLESS) == 0;
            // (words from 1 + 8 + 8 + 32: depth, stencil, then the colors)
            let colors_at = 1 + 8 + 8 + 32 + 2 * 4;
            (valid && flags & RECIPE_PIXEL != 0).then(|| RecordedPixel {
                primary: long(data, 1),
                pixel: long(data, 9),
                colors: std::array::from_fn(|slot| word(data, colors_at + 4 * slot)),
                rects: flags & RECIPE_RECTS != 0,
            })
        })
        .collect()
}

/// The pixel form a Metal run asks for under these color formats (`metal_render::pixel_variant`).
fn pixel_variant(colors: &[u32; 8], rects: bool, quad_mask: bool) -> PixelVariant {
    let integer_targets = colors.iter().enumerate().fold(0, |mask, (slot, format)| {
        mask | (u8::from(UNSIGNED_COLORS.contains(format)) << slot)
    });
    PixelVariant { integer_targets, rectangle: rects, quad_mask }
}

/// What the recipes added to the forms warmed.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Variants {
    /// Distinct pixel forms recorded for shaders of the corpus.
    pub recorded: usize,
    /// Forms other than the default, warmed besides it.
    pub extra: usize,
    /// Of `extra`, sample-masked twins (`--quad-mask-twins`).
    pub quad_mask: usize,
    /// Rectangle forms: their own cache (`rectangle_pixel`), not warmed here.
    pub rectangle_skipped: usize,
    /// Recorded pixel shaders the corpus does not hold.
    pub missing_pixel: usize,
}

/// Adds a [`Shader`] for each recorded non-default form of a pixel shader in `shaders`.
fn add_pixel_variants(shaders: &mut Vec<Shader>, records: &[RecordedPixel], quad_mask_twins: bool) -> Variants {
    let mut counts = Variants::default();
    let index: HashMap<u64, usize> = shaders.iter().enumerate().map(|(at, s)| (s.recipe_hash(), at)).collect();
    let mut forms = HashSet::new();
    let mut missing = HashSet::new();
    let mut extra = Vec::new();
    for record in records {
        let Some(&at) = index.get(&record.pixel).filter(|&&at| shaders[at].stage == HwStage::Ps) else {
            missing.insert(record.pixel);
            continue;
        };
        let variant = pixel_variant(&record.colors, record.rects, false);
        // Each form once, the base and its twin apart: a mesh draw recorded first does
        // not hide the twin of a vertex draw of the same form.
        let mut forms_to_add = Vec::new();
        if forms.insert((at, variant)) {
            counts.recorded += 1;
            if record.rects {
                counts.rectangle_skipped += 1;
            } else if variant != PixelVariant::default() {
                forms_to_add.push(variant);
            }
        }
        // The masked twin is a vertex and pixel pipeline's (`make_graphics`).
        let vertex = index.get(&record.primary).is_some_and(|&p| shaders[p].stage == HwStage::Vs);
        let twin = PixelVariant { quad_mask: true, ..variant };
        if quad_mask_twins && !record.rects && vertex && forms.insert((at, twin)) {
            forms_to_add.push(twin);
        }
        for variant in forms_to_add {
            let shader = &shaders[at];
            extra.push(Shader { hash: shader.hash, stage: shader.stage, bytes: shader.bytes.clone(), variant });
            counts.extra += 1;
            counts.quad_mask += usize::from(variant.quad_mask);
        }
    }
    counts.missing_pixel = missing.len();
    shaders.extend(extra);
    counts
}

fn default_recipes(out: &Path) -> PathBuf {
    out.join("metal").join("used-graphics-recipes.v1")
}

/// `--used-graphics`, else the one the run keeps beside the shader cache if there.
fn recipes_file(options: &Options) -> Option<PathBuf> {
    options.used_graphics.clone().or_else(|| Some(default_recipes(&options.out)).filter(|path| path.is_file()))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Warmed {
    Hit,
    Translated,
    /// Translated, but no valid entry at its path after (a full disk, a refused rename,
    /// a damaged entry that could not be replaced).
    NotWritten(PathBuf),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Outcome {
    Warmed(Warmed),
    Failed(String),
    /// Given up while running: every working thread was past the timeout.
    TimedOut,
    /// Still queued when the run was given up, or no thread to run it.
    NotRun,
}

#[derive(Debug, Clone)]
pub(crate) struct Done {
    ms: f64,
    outcome: Outcome,
}

/// Counts a worker thread out when it ends, however it ends.
struct Live(Arc<AtomicUsize>);

impl Drop for Live {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Warms `shaders` on `jobs` threads; one [`Done`] per shader. When every live thread
/// is on a shader running past `timeout` (no shader can finish), those are given up,
/// queued ones are not run, and the threads left behind (the process exits after the
/// summary).
fn run_jobs(
    shaders: &Arc<Vec<Shader>>,
    jobs: usize,
    timeout: Duration,
    warm: WarmFn,
    log: &mut dyn FnMut(String),
) -> Vec<Done> {
    struct QueueState {
        next: usize,
        running: Vec<Option<(usize, Instant)>>,
    }
    let total = shaders.len();
    let live = Arc::new(AtomicUsize::new(0));
    let state = Arc::new(Mutex::new(QueueState {
        next: 0,
        running: vec![None; jobs],
    }));
    let (send, recv) = mpsc::channel::<(usize, Done)>();
    for worker in 0..jobs.min(total) {
        let (shaders, state, send) = (shaders.clone(), state.clone(), send.clone());
        live.fetch_add(1, Ordering::AcqRel);
        let alive = Live(live.clone());
        let spawned = std::thread::Builder::new()
            .name(format!("warm-dxil-{worker}"))
            .stack_size(WORKER_STACK)
            .spawn(move || {
                let _alive = alive;
                loop {
                    let (index, started) = {
                        let mut guard = lock(&state);
                        if guard.next >= shaders.len() {
                            break;
                        }
                        let index = guard.next;
                        guard.next += 1;
                        let started = Instant::now();
                        guard.running[worker] = Some((index, started));
                        (index, started)
                    };
                    let shader = &shaders[index];
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        warm(&shader.bytes, shader.variant)
                    }))
                    .unwrap_or_else(|panic| Err(panic_message(&*panic)));
                    let ms = started.elapsed().as_secs_f64() * 1e3;
                    lock(&state).running[worker] = None;
                    let outcome = result.map_or_else(Outcome::Failed, Outcome::Warmed);
                    if send.send((index, Done { ms, outcome })).is_err() {
                        break;
                    }
                }
            });
        // (a thread that did not start dropped its `Live` with the closure)
        if let Err(error) = spawned {
            log(format!("warm_dxil: starting worker {worker}: {error}"));
        }
    }
    drop(send);

    let mut done: Vec<Option<Done>> = vec![None; total];
    let (mut finished, mut warned) = (0, HashSet::new());
    let mut last_report = Instant::now();
    let slow = |shader: &Shader, ms: f64, state: &str| {
        format!(
            "warm_dxil: slow hash={} stage={} ms={ms:.0} {state} (timeout {} s)",
            shader.name(),
            stage_name(shader.stage),
            timeout.as_secs_f64()
        )
    };
    let finished_slow = |index: usize, result: &Done| {
        (result.ms >= timeout.as_secs_f64() * 1e3).then(|| slow(&shaders[index], result.ms, "finished"))
    };
    while finished < total {
        match recv.recv_timeout(POLL) {
            Ok((index, result)) => {
                if let Some(line) = finished_slow(index, &result) {
                    log(line);
                }
                if done[index].replace(result).is_none() {
                    finished += 1;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        let now = Instant::now();
        // Snapshot in-flight work and cut off the queue under the same lock so
        // no worker can finish an overdue shader and start another in between.
        let (in_flight, timed_out_cutoff) = {
            let mut guard = lock(&state);
            let in_flight: Vec<(usize, Duration)> = guard
                .running
                .iter()
                .flatten()
                .map(|&(index, started)| (index, now.saturating_duration_since(started)))
                .collect();
            let live_now = live.load(Ordering::Acquire);
            let cutoff = if !in_flight.is_empty()
                && in_flight.len() >= live_now
                && in_flight.iter().all(|&(_, age)| age >= timeout)
            {
                let first_queued = guard.next.min(total);
                guard.next = total;
                Some(first_queued)
            } else {
                None
            };
            (in_flight, cutoff)
        };
        for &(index, age) in &in_flight {
            if age >= timeout && warned.insert(index) {
                log(slow(&shaders[index], age.as_secs_f64() * 1e3, "still running"));
            }
        }
        if let Some(first_queued) = timed_out_cutoff {
            // Shaders finished since the last look are done, not given up or not run.
            while let Ok((index, result)) = recv.try_recv() {
                if let Some(line) = finished_slow(index, &result) {
                    log(line);
                }
                done[index] = Some(result);
            }
            for (index, age) in in_flight {
                if done[index].is_some() {
                    continue;
                }
                let ms = age.as_secs_f64() * 1e3;
                log(format!("warm_dxil: giving up hash={} after {ms:.0} ms", shaders[index].name()));
                done[index] = Some(Done { ms, outcome: Outcome::TimedOut });
            }
            if first_queued < total {
                log(format!(
                    "warm_dxil: every worker is stuck past the timeout; {} queued shaders not run",
                    total - first_queued
                ));
            }
            break;
        }
        if last_report.elapsed() >= Duration::from_secs(2) {
            last_report = Instant::now();
            log(format!("warm_dxil: [{finished}/{total}] running={}", in_flight.len()));
        }
    }
    done.into_iter().map(|done| done.unwrap_or(Done { ms: 0.0, outcome: Outcome::NotRun })).collect()
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    let text = panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string payload");
    format!("translator panicked: {text}")
}

#[derive(Debug, Clone, PartialEq)]
pub struct Slow {
    pub hash: String,
    pub stage: &'static str,
    pub ms: f64,
    pub outcome: &'static str,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    /// Forms warmed: every shader's default form and the recorded pixel forms.
    pub total: usize,
    pub hits: usize,
    pub translated: usize,
    /// Refused by the translator (as in a run).
    pub failed: usize,
    /// Translated, but the entry did not reach the disk.
    pub write_failed: usize,
    pub timed_out: usize,
    pub not_run: usize,
    /// Finished, but slower than the timeout.
    pub slow: usize,
    pub elapsed_secs: f64,
    pub jobs: usize,
    pub scan: Scan,
    pub variants: Variants,
    /// The ten slowest, slowest first.
    pub slowest: Vec<Slow>,
    /// The first ten failures (refused or not written): hash and error.
    pub failures: Vec<(String, String)>,
}

impl Summary {
    fn new(
        shaders: &[Shader],
        done: &[Done],
        scan: Scan,
        variants: Variants,
        options: &Options,
        elapsed: Duration,
    ) -> Self {
        let timeout_ms = options.timeout.as_secs_f64() * 1e3;
        let mut summary = Summary {
            total: shaders.len(),
            hits: 0,
            translated: 0,
            failed: 0,
            write_failed: 0,
            timed_out: 0,
            not_run: 0,
            slow: 0,
            elapsed_secs: elapsed.as_secs_f64(),
            jobs: options.jobs.get(),
            scan,
            variants,
            slowest: Vec::new(),
            failures: Vec::new(),
        };
        let mut order: Vec<usize> = (0..done.len()).collect();
        for (shader, done) in shaders.iter().zip(done) {
            let failure = match &done.outcome {
                Outcome::Warmed(Warmed::Hit) => {
                    summary.hits += 1;
                    None
                }
                Outcome::Warmed(Warmed::Translated) => {
                    summary.translated += 1;
                    None
                }
                Outcome::Warmed(Warmed::NotWritten(path)) => {
                    summary.write_failed += 1;
                    Some(format!("translated, but no cache entry at {}", path.display()))
                }
                Outcome::Failed(error) => {
                    summary.failed += 1;
                    Some(error.clone())
                }
                Outcome::TimedOut => {
                    summary.timed_out += 1;
                    None
                }
                Outcome::NotRun => {
                    summary.not_run += 1;
                    None
                }
            };
            if let Some(error) = failure
                && summary.failures.len() < 10
            {
                summary.failures.push((shader.name(), error));
            }
            if matches!(done.outcome, Outcome::Warmed(_) | Outcome::Failed(_)) && done.ms >= timeout_ms {
                summary.slow += 1;
            }
        }
        order.sort_by(|&a, &b| done[b].ms.total_cmp(&done[a].ms));
        summary.slowest = order
            .into_iter()
            .filter(|&index| done[index].outcome != Outcome::NotRun)
            .take(10)
            .map(|index| Slow {
                hash: shaders[index].name(),
                stage: stage_name(shaders[index].stage),
                ms: done[index].ms,
                outcome: match &done[index].outcome {
                    Outcome::Warmed(Warmed::Hit) => "hit",
                    Outcome::Warmed(Warmed::Translated) => "translated",
                    Outcome::Warmed(Warmed::NotWritten(_)) => "not_written",
                    Outcome::Failed(_) => "failed",
                    Outcome::TimedOut => "timed_out",
                    Outcome::NotRun => "not_run",
                },
            })
            .collect();
        summary
    }

    /// 0 when every form is on disk or refused by the translator; 1 when the cache
    /// is short of what was asked (an entry not written, a timeout, a form not run).
    pub fn exit_code(&self) -> i32 {
        i32::from(self.write_failed + self.timed_out + self.not_run > 0)
    }

    /// One line of JSON.
    pub fn to_json(&self) -> String {
        let slowest: Vec<String> = self
            .slowest
            .iter()
            .map(|s| {
                format!(
                    r#"{{"hash":{},"stage":{},"ms":{:.1},"outcome":{}}}"#,
                    json_string(&s.hash),
                    json_string(s.stage),
                    s.ms,
                    json_string(s.outcome)
                )
            })
            .collect();
        let failures: Vec<String> = self
            .failures
            .iter()
            .map(|(hash, error)| format!(r#"{{"hash":{},"error":{}}}"#, json_string(hash), json_string(error)))
            .collect();
        let (s, v) = (&self.scan, &self.variants);
        format!(
            concat!(
                r#"{{"total":{},"hits":{},"translated":{},"failed":{},"write_failed":{},"timed_out":{},"#,
                r#""not_run":{},"slow":{},"elapsed_secs":{:.3},"jobs":{},"#,
                r#""scan":{{"files":{},"skipped":{},"duplicates":{},"other_stages":{},"errors":{}}},"#,
                r#""variants":{{"recorded":{},"extra":{},"quad_mask":{},"rectangle_skipped":{},"missing_pixel":{}}},"#,
                r#""slowest":[{}],"failures":[{}]}}"#
            ),
            self.total,
            self.hits,
            self.translated,
            self.failed,
            self.write_failed,
            self.timed_out,
            self.not_run,
            self.slow,
            self.elapsed_secs,
            self.jobs,
            s.files,
            s.skipped,
            s.duplicates,
            s.other_stages,
            s.errors,
            v.recorded,
            v.extra,
            v.quad_mask,
            v.rectangle_skipped,
            v.missing_pixel,
            slowest.join(","),
            failures.join(","),
        )
    }
}

fn json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests;
