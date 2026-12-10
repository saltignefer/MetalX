//! One lever switched inside one run: `VICTORY_AB` (K/operator/AB.md).
//!
//! `VICTORY_AB=KEY:A:B[:every=N|rand:<from>..<to>[:seed=<n>]][:warmup=W][:start=S][:phase=P]`
//! makes the switch `KEY` take the value `A` or `B` in blocks of `N` 3D frames
//! (default 4) or randomized inclusive lengths `from..=to` drawn from a
//! deterministic SplitMix64 PRNG, from 3D frame `S` on (default 12; before it
//! the value is the one of phase `P`). The first `W` frames of every block
//! (default 1) are warm-up: they run with the block's value but the analysis
//! leaves them out. `phase=1` starts with `B`, so two arms with opposite phases
//! see each frame of the cutscene under both values.
//!
//! `KEY:x:x` (equal A and B values) is accepted as a first-class baseline-vs-
//! baseline control (`a_vs_a=true` in startup and present logs, no warning).
//!
//! The side changes only at a 3D present, on the thread that presents, so
//! the command stream of one frame runs under one value. Each 3D present
//! logs a `Metal AB present` line with the side of the frame just shown and
//! of the next one, its GPU busy union (`gpu_union_us`), and per-frame work
//! deltas (`draws`, `meshes`, `dispatches`, `indirect_dispatches`).
//! `gpu_union_us` is the union of the spans of the command buffers the
//! completion worker finished since the previous 3D present (the flights
//! only: MetalFX and other directly committed buffers are not in it). The
//! shown frame's own buffers mostly finish after its present, so the value
//! lags the shown frame by up to the GPU's queue depth; it is attributed to
//! the right side only while that lag stays within the block's `warmup`.
//!
//! With a bridge that has `VM_ThreadCounts`, the line also carries the
//! `metal-submit` thread's counters, cumulative since it started and read
//! at that present: `sub_ins`, `sub_cyc` (all levels) and `sub_p_ins`,
//! `sub_p_cyc` (the performance cluster), and its CPU time in microseconds,
//! `sub_user_us` and `sub_sys_us`. Differences between presents are exact
//! per frame, so a block of a few frames has its own instructions, cycles,
//! CPI and time off the CPU (tools/ab_pairs.py).
//!
//! Only the switches listed in [`Lever`] read the current side; any other
//! `KEY` is refused with a warning and the run goes on without switching.
//! Without `VICTORY_AB` nothing here reads the clock or logs, and every
//! lever reads its environment variable as before.
//!
//! A shader lever ([`ShaderLever`]: `VICTORY_MSC_COMPAT_FLAGS` and the
//! translator switches of `victory_shader::emit::overrides::Switch`) changes how a program is
//! translated or converted, so it cannot change at a present. Instead each
//! compute program that `VICTORY_AB_SHADER_HASHES` admits ([`Hashes`]: a list
//! of logged 16-hex hashes, `top:N` for the first N programs dispatched, or
//! `all`, the default) gets two pipelines, one per side, each under its own
//! cache keys; a dispatch takes the pipeline of the side current when it is
//! recorded ([`record_side`]), and the pipeline rides in the recorded command
//! to the encoder, so a present between recording and submission changes
//! nothing. A program whose two translations bind or lay out their root
//! differently from the run's own is excluded ([`Pairing`]) and runs its
//! ordinary pipeline. Each `Metal AB present` line then carries
//! `paired`, `differ` and `excluded`, and `a_vs_a` while no pair differs.
#![cfg_attr(not(windows), allow(dead_code))]

use std::fmt;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};

use victory_shader::emit::overrides::Switch;

/// The switches that can change at a 3D present (AB.md, "which levers").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lever {
    /// `VICTORY_METAL_DEPTH_DIRTY_PLAN`: read at every depth synchronization.
    DepthDirtyPlan,
    /// `VICTORY_METAL_HS_STAGE_UNLOCKED`: read at every submission boundary;
    /// the slots it writes are made under the heaps lock either way.
    HsStageUnlocked,
    /// `VICTORY_METAL_REMAP_KEEP`: read at every remap boundary (keep or
    /// evict). A texture kept on side B is checked at its next staging and
    /// expires on either side; uploads record their hashes on both.
    RemapKeep,
    /// `VICTORY_METAL_RECORD_PREP2`: read at every list Close and every
    /// boundary pure pass; an answer prepared under one side is checked
    /// before use under the other, so a flip changes only who resolves.
    RecordPrep2,
    /// `VICTORY_METAL_CHEAP_JOIN`: read by every pass's depth batch and every
    /// submission's depth resolver; both values give the same passes.
    CheapJoin,
    /// `VICTORY_METAL_PURE_TEXTURE` (`0`/`1`): read at every pure slot pass;
    /// both values write the same cached texture entries.
    PureTexture,
    /// `VICTORY_XMEM_RANGE_WALK` (`victory_hle` xmem): read at every
    /// page-mapping call, through [`xmem_range_walk`].
    XmemRangeWalk,
    /// `VICTORY_METAL_DEPTH_SPARSE` (`0`/`1`): read by every new pass's depth
    /// batch. A pass keeps the form it was built in and every reader takes
    /// either, so a flip needs no flush; both sides keep the dirty texture
    /// index the sparse copy plan reads.
    DepthSparse,
    /// `VICTORY_METAL_FOLD_CLEAR_PASS` (`0`/`shadow`/`1`): read at the first
    /// clear of each run of standalone clears; the run is planned whole under one value.
    FoldClearPass,
    /// `VICTORY_METAL_INDIRECT_ACCESS_HOIST` (`0`/`shadow`/`1`): read at every compute
    /// encoder's access-hoist planning; barrier tracking stays on across both
    /// sides so switching `0 -> 1` takes effect on the first frame with
    /// symmetric CPU recording cost.
    IndirectAccessHoist,
}

/// The converter switches `VICTORY_AB` can pair (given to Metal Shader Converter per conversion).
const CONVERTER_LEVERS: [&str; 1] = ["VICTORY_MSC_COMPAT_FLAGS"];

/// A switch read when a program is translated or converted ([`ShaderConfig`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShaderLever {
    /// `VICTORY_MSC_COMPAT_FLAGS`: given to Metal Shader Converter per conversion.
    MscCompatFlags,
    /// A translator switch each getter reads through `victory_shader::emit::overrides`, so
    /// a translation under `with_overrides` sees the side's value on its own thread.
    Translator(Switch),
}

impl ShaderLever {
    pub(crate) fn from_key(key: &str) -> Option<Self> {
        if CONVERTER_LEVERS.contains(&key) {
            return Some(Self::MscCompatFlags);
        }
        Switch::from_name(key).map(Self::Translator)
    }
}

/// Which compute programs get a pipeline per side (`VICTORY_AB_SHADER_HASHES`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Hashes {
    All,
    /// The first N programs a dispatch asks for.
    Top(usize),
    /// Logged hashes (16 hex digits, lower case).
    List(Vec<String>),
}

impl Hashes {
    pub(crate) fn parse(text: Option<&str>) -> Result<Self, String> {
        let text = text.map(str::trim).unwrap_or_default();
        if text.is_empty() || text == "all" {
            return Ok(Self::All);
        }
        if let Some(n) = text.strip_prefix("top:") {
            return n.trim().parse().ok().filter(|n| *n > 0).map(Self::Top).ok_or_else(|| format!("top:{n} is not a count"));
        }
        let mut list = Vec::new();
        for hash in text.split([',', ' ']).map(str::trim).filter(|h| !h.is_empty()) {
            if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!("{hash} is not a 16-hex shader hash"));
            }
            list.push(hash.to_ascii_lowercase());
        }
        Ok(Self::List(list))
    }

    /// Whether program `hash` gets a pipeline per side; `taken` counts the
    /// programs `top:N` admitted so far. Asked once per program.
    pub(crate) fn admits(&self, hash: &str, taken: &AtomicU64) -> bool {
        match self {
            Self::All => true,
            Self::Top(n) => taken.fetch_add(1, Ordering::Relaxed) < *n as u64,
            Self::List(list) => list.iter().any(|h| h.eq_ignore_ascii_case(hash)),
        }
    }
}

/// A `VICTORY_AB` whose key is a [`ShaderLever`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ShaderConfig {
    pub lever: ShaderLever,
    /// `VICTORY_MSC_COMPAT_FLAGS` of each side, as the converter reads them.
    pub compat: Option<[u32; 2]>,
    pub hashes: Hashes,
}

impl ShaderConfig {
    /// The translator switches side `side` (0 = `A`) translates under: the
    /// lever's value (empty: unset). None for `VICTORY_MSC_COMPAT_FLAGS`.
    pub(crate) fn overrides<'a>(&self, values: &'a [String; 2], side: u8) -> Vec<(Switch, Option<&'a str>)> {
        match self.lever {
            ShaderLever::MscCompatFlags => Vec::new(),
            ShaderLever::Translator(switch) => {
                let value = values[usize::from(side)].as_str();
                vec![(switch, (!value.is_empty()).then_some(value))]
            }
        }
    }

    /// The compatibility flags side `side` converts with (`None`: the run's).
    pub(crate) fn compat(&self, side: u8) -> Option<u32> {
        self.compat.map(|flags| flags[usize::from(side)])
    }
}

/// `IRCompatibilityFlagDisableNanInfOptimization`: `VICTORY_SHADER_NATIVE_FCMP`'s
/// translation depends on it, so two sides must agree on it.
const MSC_COMPAT_NAN_INF: u32 = 0x200;
/// `IRCompatibilityFlagBoundsCheck`: the hazard probes read it per pipeline
/// (`backend::metal::ab_bounds_checked`).
pub(crate) const MSC_COMPAT_BOUNDS: u32 = 0x1;

/// Why sides converted with `flags` cannot run the run's translation: with native float
/// compares in effect (`victory_shader::emit::native_fcmp`, the run's own
/// `VICTORY_MSC_COMPAT_FLAGS` holds `0x200`) its NaN guards need `0x200` on every side, or the
/// converter may fold them. Two sides that agree with each other can still both lack it.
fn native_fcmp_issue(flags: [u32; 2], native_fcmp: bool) -> Option<&'static str> {
    (native_fcmp && flags.iter().any(|flags| flags & MSC_COMPAT_NAN_INF == 0))
        .then_some("a side lacks 0x200, which the run's translation needs (VICTORY_SHADER_NATIVE_FCMP)")
}

/// A `VICTORY_MSC_COMPAT_FLAGS` value as the converter reads it
/// (`victory_metal::msc::compat_flags_of`, which exists on Windows only).
#[cfg(windows)]
fn compat_flags_of(value: &str) -> Option<u32> {
    victory_metal::msc::compat_flags_of(value)
}

/// Off Windows: the converter's spellings (`bounds`, `none`, `0x` and a mask
/// within `0x7ff`), for host tests.
#[cfg(not(windows))]
fn compat_flags_of(value: &str) -> Option<u32> {
    match value {
        "bounds" => Some(1),
        "none" => Some(0),
        _ => {
            let digits = value.strip_prefix("0x").or_else(|| value.strip_prefix("0X"))?;
            if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_hexdigit()) {
                return None;
            }
            u64::from_str_radix(digits, 16).ok().filter(|mask| mask & !0x7ff == 0).map(|mask| mask as u32)
        }
    }
}

/// How one admitted program pairs ([`pairing`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pairing {
    /// Both sides bind and lay out their root as the run's own translation;
    /// `differ`: their code differs.
    Paired { differ: bool },
    /// It runs its ordinary pipeline on both sides.
    Excluded(&'static str),
}

/// [`Pairing`] of a program from its run's own binding signature `own` and,
/// per side, the signature and the code the side made.
pub(crate) fn pairing<S: PartialEq, C: PartialEq>(own: &S, a: (&S, &C), b: (&S, &C)) -> Pairing {
    if a.0 != own || b.0 != own {
        return Pairing::Excluded("bindings or root layout differ");
    }
    Pairing::Paired { differ: a.1 != b.1 }
}

static PAIRED: AtomicU64 = AtomicU64::new(0);
static DIFFER: AtomicU64 = AtomicU64::new(0);
static EXCLUDED: AtomicU64 = AtomicU64::new(0);
/// Dispatches recorded without their side's pipeline (it failed or timed out), per side.
static SIDE_DROPS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// Programs `top:N` admitted ([`Hashes::admits`]).
static TAKEN: AtomicU64 = AtomicU64::new(0);

/// Counts `pairing` of program `hash` once, for the present lines.
pub(crate) fn note_pairing(hash: &str, pairing: Pairing) {
    match pairing {
        Pairing::Paired { differ } => {
            PAIRED.fetch_add(1, Ordering::Relaxed);
            if differ {
                DIFFER.fetch_add(1, Ordering::Relaxed);
            }
            // (which programs, so two runs of a pair can be told to hold the same set)
            tracing::info!(hash, differ, "Metal AB: shader paired");
        }
        Pairing::Excluded(why) => {
            EXCLUDED.fetch_add(1, Ordering::Relaxed);
            tracing::info!(hash, why, "Metal AB: shader excluded from pairing");
        }
    }
}

/// The paired, differing and excluded programs so far.
fn pair_counts() -> [u64; 3] {
    [PAIRED.load(Ordering::Relaxed), DIFFER.load(Ordering::Relaxed), EXCLUDED.load(Ordering::Relaxed)]
}

/// A dispatch of side `side` was recorded without its pipeline: the two sides no longer do
/// the same work, which the present lines must show (`drops_a`, `drops_b`).
pub(crate) fn note_side_drop(side: u8) {
    SIDE_DROPS[usize::from(side & 1)].fetch_add(1, Ordering::Relaxed);
}

/// [`note_side_drop`]s so far, per side.
fn side_drops() -> [u64; 2] {
    [SIDE_DROPS[0].load(Ordering::Relaxed), SIDE_DROPS[1].load(Ordering::Relaxed)]
}

/// Paired dispatches encoded since the last 3D present, per side.
static ENCODED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// A dispatch goes into an encoder with the pipeline of `side` (`MetalCompute::ab_side`;
/// `None`: the ordinary one, not counted). A frame's lists are encoded before its present,
/// so each present line's `enc_a` and `enc_b` are the paired dispatches of the frame shown:
/// a frame recorded across a switch holds both, and the share of a frame's dispatches that
/// ran paired is theirs against its `dispatches`.
pub(crate) fn note_encoded(side: Option<u8>) {
    if let Some(side) = side {
        ENCODED[usize::from(side & 1)].fetch_add(1, Ordering::Relaxed);
    }
}

/// The shader lever of this run, if `VICTORY_AB` names one.
pub(crate) fn shader_config() -> Option<&'static ShaderConfig> {
    config()?.shader.as_ref()
}

/// The values of the run's `VICTORY_AB`.
pub(crate) fn values() -> Option<&'static [String; 2]> {
    config().map(|config| &config.values)
}

/// Whether compute program `hash` gets a pipeline per side; asked once per
/// program (`top:N` counts the asks).
pub(crate) fn admits(hash: &str) -> bool {
    shader_config().is_some_and(|config| config.hashes.admits(hash, &TAKEN))
}

/// The side a command recorded now runs under: read where the command is
/// recorded and carried with it (its pipeline), never on the submit thread.
pub(crate) fn record_side() -> u8 {
    config().map_or(0, current_side)
}

/// Runtime levers registered in `victory-flags` (not in `.ast-grep/baseline.txt`).
const FLAG_RUNTIME_LEVERS: [(&str, Lever); 1] = [
    ("VICTORY_METAL_INDIRECT_ACCESS_HOIST", Lever::IndirectAccessHoist),
];

impl Lever {
    pub(crate) fn from_key(key: &str) -> Option<Self> {
        if let Some(lever) = FLAG_RUNTIME_LEVERS.iter().find_map(|&(name, lever)| (name == key).then_some(lever)) {
            return Some(lever);
        }
        Some(match key {
            "VICTORY_METAL_DEPTH_DIRTY_PLAN" => Self::DepthDirtyPlan,
            "VICTORY_METAL_HS_STAGE_UNLOCKED" => Self::HsStageUnlocked,
            "VICTORY_METAL_REMAP_KEEP" => Self::RemapKeep,
            "VICTORY_METAL_RECORD_PREP2" => Self::RecordPrep2,
            "VICTORY_METAL_CHEAP_JOIN" => Self::CheapJoin,
            "VICTORY_METAL_PURE_TEXTURE" => Self::PureTexture,
            "VICTORY_XMEM_RANGE_WALK" => Self::XmemRangeWalk,
            "VICTORY_METAL_DEPTH_SPARSE" => Self::DepthSparse,
            "VICTORY_METAL_FOLD_CLEAR_PASS" => Self::FoldClearPass,
            _ => return None,
        })
    }
}

/// `VICTORY_XMEM_RANGE_WALK`'s value now when `VICTORY_AB` switches it,
/// else `None` (xmem reads its environment variable as before).
pub fn xmem_range_walk() -> Option<&'static str> {
    value(Lever::XmemRangeWalk)
}

/// Default deterministic seed for `every=rand:<from>..<to>` when `:seed=<n>` is omitted.
pub(crate) const DEFAULT_RAND_SEED: u64 = 0x517c_c1b7_2722_0a95;

/// Deterministic SplitMix64 mixer (zero external crates).
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Block length schedule for `every=`: fixed count or deterministic random inclusive range `[from, to]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockLength {
    Fixed(u64),
    /// Inclusive range `from..=to`, drawn per block via deterministic SplitMix64 with `seed`.
    Rand { from: u64, to: u64, seed: u64 },
}

impl BlockLength {
    pub(crate) fn min_len(self) -> u64 {
        match self {
            Self::Fixed(n) => n,
            Self::Rand { from, .. } => from,
        }
    }

    /// The frame length of `block` (0-indexed).
    pub(crate) fn len_of(self, block: u64) -> u64 {
        match self {
            Self::Fixed(n) => n,
            Self::Rand { from, to, seed } => {
                if from == to {
                    return from;
                }
                let r = splitmix64(seed.wrapping_add(block.wrapping_mul(0x9e37_79b9_7f4a_7c15)));
                match (to - from).checked_add(1) {
                    Some(span) => from + (r % span),
                    None => r,
                }
            }
        }
    }
}

impl fmt::Display for BlockLength {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Fixed(n) => write!(f, "{n}"),
            Self::Rand { from, to, seed } => write!(f, "rand:{from}..={to}:seed={seed}"),
        }
    }
}

/// When each 3D frame runs under `A` or `B`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Schedule {
    pub every: BlockLength,
    pub warmup: u64,
    pub start: u64,
    pub phase: u8,
}

/// The side of one 3D frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slot {
    /// 0 = `A`, 1 = `B`.
    pub side: u8,
    /// The block from `start` on; `None` before it.
    pub block: Option<u64>,
    /// Left out of the comparison: before `start`, or a block's warm-up.
    pub warm: bool,
}

impl Schedule {
    /// The slot of 3D frame `frame` (1 = the first 3D frame recorded).
    pub(crate) fn slot(&self, frame: u64) -> Slot {
        if frame < self.start {
            return Slot { side: self.phase, block: None, warm: true };
        }
        let offset = frame - self.start;
        match self.every {
            BlockLength::Fixed(every) => {
                let block = offset / every;
                Slot { side: ((block + u64::from(self.phase)) % 2) as u8, block: Some(block), warm: offset % every < self.warmup }
            }
            BlockLength::Rand { .. } => {
                let mut rem = offset;
                let mut block = 0u64;
                loop {
                    let len = self.every.len_of(block);
                    if rem < len {
                        return Slot {
                            side: ((block + u64::from(self.phase)) % 2) as u8,
                            block: Some(block),
                            warm: rem < self.warmup,
                        };
                    }
                    rem -= len;
                    block += 1;
                }
            }
        }
    }
}

/// A parsed `VICTORY_AB`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    pub key: String,
    /// A lever read on the frame; `None` for a shader lever.
    pub lever: Option<Lever>,
    /// A lever read at translation or conversion.
    pub shader: Option<ShaderConfig>,
    pub values: [String; 2],
    /// True when side A and side B carry the same value (`KEY:x:x`, baseline-vs-baseline control).
    pub a_vs_a: bool,
    pub schedule: Schedule,
}

impl Config {
    /// `hashes`: `VICTORY_AB_SHADER_HASHES`, read for a shader lever only.
    pub(crate) fn parse(text: &str, hashes: Option<&str>) -> Result<Self, String> {
        let mut parts = text.split(':');
        let key = parts.next().unwrap_or_default().trim().to_string();
        let lever = Lever::from_key(&key);
        let shader_lever = ShaderLever::from_key(&key);
        if lever.is_none() && shader_lever.is_none() {
            return Err(format!("{key} cannot switch inside a run"));
        }
        let a = parts.next().ok_or("no A value")?.to_string();
        let b = parts.next().ok_or("no B value")?.to_string();
        let shader = match shader_lever {
            None => None,
            Some(lever) => {
                let compat = match lever {
                    ShaderLever::MscCompatFlags => {
                        let flags = |v: &str| {
                            compat_flags_of(v.trim()).ok_or_else(|| format!("{v} is no VICTORY_MSC_COMPAT_FLAGS value"))
                        };
                        let flags = [flags(&a)?, flags(&b)?];
                        if (flags[0] ^ flags[1]) & MSC_COMPAT_NAN_INF != 0 {
                            return Err("A and B differ in 0x200, which the translation reads (VICTORY_SHADER_NATIVE_FCMP)".into());
                        }
                        Some(flags)
                    }
                    ShaderLever::Translator(_) => None,
                };
                Some(ShaderConfig { lever, compat, hashes: Hashes::parse(hashes)? })
            }
        };
        let a_vs_a = a == b || shader.as_ref().and_then(|s| s.compat).is_some_and(|[c0, c1]| c0 == c1);
        let mut schedule = Schedule { every: BlockLength::Fixed(4), warmup: 1, start: 12, phase: 0 };
        let mut seed_opt: Option<u64> = None;
        while let Some(option) = parts.next() {
            let (name, value) = option.split_once('=').ok_or_else(|| format!("option {option} is not name=value"))?;
            let (name, value) = (name.trim(), value.trim());
            match name {
                "every" => {
                    if value == "rand" {
                        let range_tok = parts.next().ok_or("every=rand requires <from>..<to>")?.trim();
                        let (from_s, to_s) = range_tok
                            .split_once("..=")
                            .or_else(|| range_tok.split_once(".."))
                            .ok_or_else(|| format!("every=rand:{range_tok} is not <from>..<to>"))?;
                        let from: u64 = from_s.trim().parse().map_err(|_| format!("every=rand range start {from_s} is not a number"))?;
                        let to: u64 = to_s.trim().parse().map_err(|_| format!("every=rand range end {to_s} is not a number"))?;
                        if from < 1 {
                            return Err("every=rand range start must be >= 1".into());
                        }
                        if to < from {
                            return Err(format!("every=rand range end {to} must be >= start {from}"));
                        }
                        schedule.every = BlockLength::Rand { from, to, seed: DEFAULT_RAND_SEED };
                    } else {
                        let number: u64 = value.parse().map_err(|_| format!("option {name}={value} is not a number"))?;
                        schedule.every = BlockLength::Fixed(number);
                    }
                }
                "seed" => {
                    let number: u64 = value.parse().map_err(|_| format!("option {name}={value} is not a number"))?;
                    seed_opt = Some(number);
                }
                "warmup" => {
                    schedule.warmup = value.parse().map_err(|_| format!("option {name}={value} is not a number"))?;
                }
                "start" => {
                    schedule.start = value.parse().map_err(|_| format!("option {name}={value} is not a number"))?;
                }
                "phase" => {
                    let number: u64 = value.parse().map_err(|_| format!("option {name}={value} is not a number"))?;
                    schedule.phase = u8::try_from(number).ok().filter(|p| *p <= 1).ok_or("phase is 0 or 1")?;
                }
                other => return Err(format!("unknown option {other}")),
            }
        }
        if let Some(seed) = seed_opt {
            match &mut schedule.every {
                BlockLength::Rand { seed: s, .. } => *s = seed,
                BlockLength::Fixed(_) => return Err("seed= is only valid with every=rand:<from>..<to>".into()),
            }
        }
        let min_every = schedule.every.min_len();
        if min_every == 0 || schedule.warmup >= min_every {
            return Err("every must be above warmup".into());
        }
        Ok(Self { key, lever, shader, values: [a, b], a_vs_a, schedule })
    }
}

/// Single-line diagnostic when a non-`a_vs_a` shader lever produces `differ=0`.
pub(crate) fn differ_zero_diagnostic(lever: ShaderLever, paired: u64, excluded: u64) -> String {
    let hint = match lever {
        ShaderLever::Translator(Switch::PoisonBounds) => " (POISON_BOUNDS requires EXEC_SSA=1 and shared size queries)",
        ShaderLever::Translator(Switch::RtFirstHit) => " (RT_FIRST_HIT requires RT_M2_PROVE_V2=1)",
        _ => "",
    };
    format!("Metal AB: differ=0 (paired={paired} excluded={excluded}): 0 programs differ -- check dependent switches{hint}")
}

/// Whether `VICTORY_AB` is active in this run.
pub(crate) fn active() -> bool {
    config().is_some()
}

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let text = std::env::var("VICTORY_AB").ok().filter(|text| !text.trim().is_empty())?;
        match Config::parse(&text, victory_flags::flag_var!("VICTORY_AB_SHADER_HASHES").as_deref()) {
            Ok(config) => {
                let compat = config.shader.as_ref().and_then(|shader| shader.compat);
                if let Some(error) = compat.and_then(|flags| native_fcmp_issue(flags, victory_shader::emit::native_fcmp())) {
                    tracing::warn!(value = %text, error, "VICTORY_AB not understood: nothing is switched");
                    return None;
                }
                tracing::info!(key = %config.key, a = %config.values[0], b = %config.values[1],
                    a_vs_a = config.a_vs_a, every = %config.schedule.every, warmup = config.schedule.warmup,
                    start = config.schedule.start, phase = config.schedule.phase,
                    "Metal AB: one lever switched inside the run (VICTORY_AB)");
                if let Some(shader) = &config.shader {
                    tracing::info!(hashes = ?shader.hashes, compat = ?shader.compat,
                        "Metal AB: shader lever, a compute pipeline per side for the admitted programs (VICTORY_AB_SHADER_HASHES)");
                }
                Some(config)
            }
            Err(error) => {
                tracing::warn!(value = %text, %error, "VICTORY_AB not understood: nothing is switched");
                None
            }
        }
    }).as_ref()
}

/// The side of the frame being recorded now; set at each 3D present.
static SIDE: AtomicU8 = AtomicU8::new(u8::MAX);

fn current_side(config: &Config) -> u8 {
    match SIDE.load(Ordering::Acquire) {
        u8::MAX => config.schedule.slot(1).side,
        side => side,
    }
}

/// The `metal-submit` thread's macOS id, whose counters each present
/// reads; 0 while unknown (no `VICTORY_AB`, or no `VM_ThreadCounts`).
static SUBMIT_TID: AtomicU64 = AtomicU64::new(0);

/// A thread's counters, cumulative; see [`thread_counts`].
#[derive(Clone, Copy)]
struct Counts {
    tid: u64,
    ins: u64,
    cyc: u64,
    p_ins: u64,
    p_cyc: u64,
    user_us: u64,
    sys_us: u64,
}

/// Thread `tid`'s counters (0: the calling thread). `None` without a
/// bridge call (off Windows, or an older victorymetal).
#[cfg(windows)]
fn thread_counts(tid: u64) -> Option<Counts> {
    victory_metal::thread_counts::read(tid).map(|c| Counts {
        tid: c.tid, ins: c.instructions, cyc: c.cycles, p_ins: c.p_instructions, p_cyc: c.p_cycles,
        user_us: c.user_ns / 1_000, sys_us: c.system_ns / 1_000,
    })
}

#[cfg(not(windows))]
fn thread_counts(_tid: u64) -> Option<Counts> {
    None
}

/// On the `metal-submit` thread as it starts: with `VICTORY_AB` set,
/// remembers its id so each 3D present reads its counters.
pub(crate) fn note_submit_thread() {
    if config().is_none() {
        return;
    }
    match thread_counts(0) {
        Some(counts) => {
            SUBMIT_TID.store(counts.tid, Ordering::Relaxed);
            tracing::info!(tid = counts.tid, "Metal AB: submit thread counters read at every 3D present");
        }
        None => tracing::warn!("Metal AB: no submit thread counters (victorymetal without VM_ThreadCounts); presents carry no sub_* fields"),
    }
}

/// The value `lever` has now when `VICTORY_AB` switches it, else `None` (the
/// caller reads its environment variable as before).
pub(crate) fn value(lever: Lever) -> Option<&'static str> {
    let config = config().filter(|config| config.lever == Some(lever))?;
    Some(config.values[usize::from(current_side(config))].as_str())
}

/// Whether `VICTORY_AB` switches `lever` in this run.
pub(crate) fn switches(lever: Lever) -> bool {
    config().is_some_and(|config| config.lever == Some(lever))
}

/// Cumulative frame work totals at a 3D present, for per-frame deltas on `Metal AB present`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FrameWork {
    pub draws: u64,
    pub meshes: u64,
    pub dispatches: u64,
    pub indirect_dispatches: u64,
}

static PREV_WORK: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static WARNED_DIFFER_ZERO: AtomicBool = AtomicBool::new(false);

fn gpu_spans() -> &'static Mutex<Vec<(u64, u64)>> {
    static SPANS: OnceLock<Mutex<Vec<(u64, u64)>>> = OnceLock::new();
    SPANS.get_or_init(Mutex::default)
}

/// Records one completed command buffer's `[start_ns, end_ns)` GPU span for the next
/// `Metal AB present`'s `gpu_union_us`. No-op when `VICTORY_AB` is inactive.
pub(crate) fn note_gpu_span(start_ns: u64, end_ns: u64) {
    if !active() || start_ns == 0 || end_ns <= start_ns {
        return;
    }
    gpu_spans().lock().unwrap_or_else(|e| e.into_inner()).push((start_ns, end_ns));
}

/// Union length in nanoseconds of `[start, end)` intervals.
fn union_ns(spans: &mut [(u64, u64)]) -> u64 {
    if spans.is_empty() {
        return 0;
    }
    spans.sort_unstable();
    let mut total = 0u64;
    let (mut cur_start, mut cur_end) = spans[0];
    for &(start, end) in &spans[1..] {
        if end <= start {
            continue;
        }
        if start <= cur_end {
            cur_end = cur_end.max(end);
        } else {
            total = total.saturating_add(cur_end.saturating_sub(cur_start));
            cur_start = start;
            cur_end = end;
        }
    }
    total.saturating_add(cur_end.saturating_sub(cur_start))
}

fn take_gpu_union_us() -> u64 {
    let mut spans = std::mem::take(&mut *gpu_spans().lock().unwrap_or_else(|e| e.into_inner()));
    union_ns(&mut spans) / 1_000
}

fn warn_differ_zero_once(config: &Config, lever: ShaderLever, paired: u64, differ: u64, excluded: u64) {
    if !config.a_vs_a && differ == 0 && !WARNED_DIFFER_ZERO.swap(true, Ordering::Relaxed) {
        tracing::warn!("{}", differ_zero_diagnostic(lever, paired, excluded));
    }
}

/// End-of-run hook: emits the `differ=0` diagnostic if a non-`a_vs_a` shader run ended
/// before `start` with zero differing programs.
pub(crate) fn flush() {
    let Some(config) = config() else { return };
    if let Some(shader) = &config.shader {
        let [paired, differ, excluded] = pair_counts();
        if paired > 0 || excluded > 0 {
            warn_differ_zero_once(config, shader.lever, paired, differ, excluded);
        }
    }
}

/// After the `frames_3d`-th 3D present: logs the side of that frame and sets
/// the side of the next.
pub(crate) fn presented_3d(frames_3d: u64, work: FrameWork) {
    let Some(config) = config() else { return };
    let shown = config.schedule.slot(frames_3d);
    let next = config.schedule.slot(frames_3d + 1);
    SIDE.store(next.side, Ordering::Release);
    let name = |side: u8| if side == 0 { "A" } else { "B" };
    let (side, value) = (name(shown.side), &config.values[usize::from(shown.side)]);
    let block = shown.block.map_or(-1, |block| block as i64);
    let gpu_union_us = take_gpu_union_us();
    let draws = work.draws.saturating_sub(PREV_WORK[0].swap(work.draws, Ordering::Relaxed));
    let meshes = work.meshes.saturating_sub(PREV_WORK[1].swap(work.meshes, Ordering::Relaxed));
    let dispatches = work.dispatches.saturating_sub(PREV_WORK[2].swap(work.dispatches, Ordering::Relaxed));
    let indirect_dispatches = work.indirect_dispatches.saturating_sub(PREV_WORK[3].swap(work.indirect_dispatches, Ordering::Relaxed));
    let counts = match SUBMIT_TID.load(Ordering::Relaxed) {
        0 => None,
        tid => thread_counts(tid),
    };
    let pairs = config.shader.as_ref().map(|shader| {
        let [paired, differ, excluded] = pair_counts();
        // (nothing paired yet is no verdict: the run-end `flush` checks again)
        if frames_3d >= config.schedule.start && (paired > 0 || excluded > 0) {
            warn_differ_zero_once(config, shader.lever, paired, differ, excluded);
        }
        // (no pair differs: the two sides run the same code, A against A)
        (paired, differ, excluded, config.a_vs_a || differ == 0)
    });
    let [drops_a, drops_b] = side_drops();
    let [enc_a, enc_b] = [ENCODED[0].swap(0, Ordering::Relaxed), ENCODED[1].swap(0, Ordering::Relaxed)];
    match (counts, pairs) {
        (Some(c), None) => tracing::info!(frames_3d, side, value = %value, block, warm = shown.warm, next = name(next.side),
            a_vs_a = config.a_vs_a, gpu_union_us, draws, meshes, dispatches, indirect_dispatches,
            sub_ins = c.ins, sub_cyc = c.cyc, sub_p_ins = c.p_ins, sub_p_cyc = c.p_cyc, sub_user_us = c.user_us,
            sub_sys_us = c.sys_us, "Metal AB present"),
        (None, None) => tracing::info!(frames_3d, side, value = %value, block, warm = shown.warm, next = name(next.side),
            a_vs_a = config.a_vs_a, gpu_union_us, draws, meshes, dispatches, indirect_dispatches,
            "Metal AB present"),
        (Some(c), Some((paired, differ, excluded, a_vs_a))) => tracing::info!(frames_3d, side, value = %value, block,
            warm = shown.warm, next = name(next.side), gpu_union_us, draws, meshes, dispatches, indirect_dispatches,
            sub_ins = c.ins, sub_cyc = c.cyc, sub_p_ins = c.p_ins, sub_p_cyc = c.p_cyc, sub_user_us = c.user_us,
            sub_sys_us = c.sys_us, paired, differ, excluded, a_vs_a, drops_a, drops_b, enc_a, enc_b, "Metal AB present"),
        (None, Some((paired, differ, excluded, a_vs_a))) => tracing::info!(frames_3d, side, value = %value, block,
            warm = shown.warm, next = name(next.side), gpu_union_us, draws, meshes, dispatches, indirect_dispatches,
            paired, differ, excluded, a_vs_a, drops_a, drops_b, enc_a, enc_b, "Metal AB present"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_alternates_blocks_after_the_start_and_marks_warm_up() {
        let s = Schedule { every: BlockLength::Fixed(4), warmup: 1, start: 12, phase: 0 };
        assert_eq!(s.slot(1), Slot { side: 0, block: None, warm: true });
        assert_eq!(s.slot(11), Slot { side: 0, block: None, warm: true });
        assert_eq!(s.slot(12), Slot { side: 0, block: Some(0), warm: true });
        assert_eq!(s.slot(13), Slot { side: 0, block: Some(0), warm: false });
        assert_eq!(s.slot(15), Slot { side: 0, block: Some(0), warm: false });
        assert_eq!(s.slot(16), Slot { side: 1, block: Some(1), warm: true });
        assert_eq!(s.slot(19), Slot { side: 1, block: Some(1), warm: false });
        assert_eq!(s.slot(20), Slot { side: 0, block: Some(2), warm: true });
        let flipped = Schedule { phase: 1, ..s };
        for frame in 1..200 {
            let (a, b) = (s.slot(frame), flipped.slot(frame));
            assert_eq!(a.block, b.block);
            assert_eq!(a.warm, b.warm);
            assert_ne!(a.side, b.side, "frame {frame}: opposite phases cover each frame with both values");
        }
        let cold = Schedule { warmup: 0, ..s };
        assert!(!cold.slot(12).warm);
    }

    #[test]
    fn config_reads_key_values_and_options() {
        let c = Config::parse("VICTORY_METAL_DEPTH_DIRTY_PLAN:0:1:every=6:warmup=2:start=20:phase=1", None).unwrap();
        assert_eq!(c.lever, Some(Lever::DepthDirtyPlan));
        assert_eq!(c.values, ["0".to_string(), "1".to_string()]);
        assert!(!c.a_vs_a);
        assert_eq!(c.schedule, Schedule { every: BlockLength::Fixed(6), warmup: 2, start: 20, phase: 1 });
        let d = Config::parse("VICTORY_METAL_DEPTH_DIRTY_PLAN:1:0", None).unwrap();
        assert_eq!(d.schedule, Schedule { every: BlockLength::Fixed(4), warmup: 1, start: 12, phase: 0 });
        assert_eq!(Config::parse("VICTORY_METAL_DEPTH_DIRTY_PLAN:0:1", None).unwrap().lever, Some(Lever::DepthDirtyPlan));
        let hsu = Config::parse("VICTORY_METAL_HS_STAGE_UNLOCKED:0:1:every=16:warmup=3:phase=1", None).unwrap();
        assert_eq!(hsu.lever, Some(Lever::HsStageUnlocked));
        assert_eq!(hsu.schedule, Schedule { every: BlockLength::Fixed(16), warmup: 3, start: 12, phase: 1 });
        let keep = Config::parse("VICTORY_METAL_REMAP_KEEP:0:1:every=16:warmup=3:phase=1", None).unwrap();
        assert_eq!(keep.lever, Some(Lever::RemapKeep));
        assert_eq!(keep.schedule, Schedule { every: BlockLength::Fixed(16), warmup: 3, start: 12, phase: 1 });
        let prep = Config::parse("VICTORY_METAL_RECORD_PREP2:0:1:every=16:warmup=3:phase=1", None).unwrap();
        assert_eq!(prep.lever, Some(Lever::RecordPrep2));
        assert_eq!(prep.schedule, Schedule { every: BlockLength::Fixed(16), warmup: 3, start: 12, phase: 1 });
        let join = Config::parse("VICTORY_METAL_CHEAP_JOIN:0:1:every=16:warmup=3:phase=1", None).unwrap();
        assert_eq!(join.lever, Some(Lever::CheapJoin));
        assert_eq!(join.schedule, Schedule { every: BlockLength::Fixed(16), warmup: 3, start: 12, phase: 1 });
        let pure = Config::parse("VICTORY_METAL_PURE_TEXTURE:0:1:every=16:warmup=3:phase=1", None).unwrap();
        assert_eq!(pure.lever, Some(Lever::PureTexture));
        assert_eq!(pure.schedule, Schedule { every: BlockLength::Fixed(16), warmup: 3, start: 12, phase: 1 });
        assert_eq!(Config::parse("VICTORY_XMEM_RANGE_WALK:0:1", None).unwrap().lever, Some(Lever::XmemRangeWalk));
        let sparse = Config::parse("VICTORY_METAL_DEPTH_SPARSE:0:1:every=16:warmup=3:start=12", None).unwrap();
        assert_eq!(sparse.lever, Some(Lever::DepthSparse));
        assert_eq!(sparse.values, ["0".to_string(), "1".to_string()]);
        assert_eq!(sparse.schedule, Schedule { every: BlockLength::Fixed(16), warmup: 3, start: 12, phase: 0 });
        assert_eq!(Config::parse("VICTORY_METAL_FOLD_CLEAR_PASS:0:1", None).unwrap().lever, Some(Lever::FoldClearPass));
        let hoist = Config::parse(
            "VICTORY_METAL_INDIRECT_ACCESS_HOIST:0:1:every=rand:4..8:seed=7:warmup=2:start=60:phase=0",
            None,
        ).unwrap();
        assert_eq!(hoist.lever, Some(Lever::IndirectAccessHoist));
        assert!(hoist.shader.is_none());
        assert!(!hoist.a_vs_a);
        assert_eq!(hoist.values, ["0".to_string(), "1".to_string()]);
        assert_eq!(
            hoist.schedule,
            Schedule { every: BlockLength::Rand { from: 4, to: 8, seed: 7 }, warmup: 2, start: 60, phase: 0 }
        );
        let hoist_ctrl = Config::parse(
            "VICTORY_METAL_INDIRECT_ACCESS_HOIST:0:0:every=rand:4..8:seed=7:warmup=2:start=60:phase=0",
            None,
        ).unwrap();
        assert_eq!(hoist_ctrl.lever, Some(Lever::IndirectAccessHoist));
        assert!(hoist_ctrl.shader.is_none());
        assert!(hoist_ctrl.a_vs_a);
        assert_eq!(hoist_ctrl.values, ["0".to_string(), "0".to_string()]);
        for bad in ["VICTORY_METAL_PURE_SLOTS:0:1", "VICTORY_METAL_ORDER_GPU_EVENT:0:1", "VICTORY_METAL_SUBMIT_PRIORITY:normal:highest",
                    "VICTORY_METAL_DEPTH_DIRTY_PLAN:0",
                    "VICTORY_METAL_DEPTH_DIRTY_PLAN:0:1:every=1:warmup=1", "VICTORY_METAL_DEPTH_DIRTY_PLAN:0:1:phase=2",
                    "VICTORY_METAL_DEPTH_DIRTY_PLAN:0:1:every=x", "VICTORY_METAL_DEPTH_DIRTY_PLAN:0:1:speed=2",
                    "VICTORY_METAL_DEPTH_DIRTY_PLAN:0:1:every=4:seed=7"] {
            assert!(Config::parse(bad, None).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_vs_a_control_is_first_class_for_all_levers() {
        let frame_ctrl = Config::parse("VICTORY_METAL_DEPTH_DIRTY_PLAN:1:1", None).unwrap();
        assert!(frame_ctrl.a_vs_a);
        assert_eq!(frame_ctrl.lever, Some(Lever::DepthDirtyPlan));
        assert_eq!(frame_ctrl.values, ["1".to_string(), "1".to_string()]);

        let msc_ctrl = Config::parse("VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20d", None).unwrap();
        assert!(msc_ctrl.a_vs_a);
        assert_eq!(msc_ctrl.shader.as_ref().unwrap().hashes, Hashes::All);

        let tr_ctrl = Config::parse("VICTORY_SHADER_REMAT_V3:remat:remat", None).unwrap();
        assert!(tr_ctrl.a_vs_a);
    }

    #[test]
    fn randomized_block_schedule_parses_stays_within_inclusive_bounds_and_is_deterministic() {
        let c = Config::parse("VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20c:every=rand:3..7:seed=42:warmup=1:start=10", None).unwrap();
        assert_eq!(c.schedule.every, BlockLength::Rand { from: 3, to: 7, seed: 42 });
        assert_eq!(c.schedule.every.to_string(), "rand:3..=7:seed=42");

        let default_seed = Config::parse("VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20c:every=rand:3..7", None).unwrap();
        assert_eq!(default_seed.schedule.every, BlockLength::Rand { from: 3, to: 7, seed: DEFAULT_RAND_SEED });

        let degenerate = Config::parse("VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20c:every=rand:4..4:warmup=1", None).unwrap();
        for b in 0..20 {
            assert_eq!(degenerate.schedule.every.len_of(b), 4);
        }

        // Verify deterministic lengths within inclusive [3, 7] and that all values in 3..=7 appear.
        let mut seen = [false; 8];
        let mut lengths = Vec::new();
        for b in 0..100 {
            let len = c.schedule.every.len_of(b);
            assert!((3..=7).contains(&len), "block {b} len {len} out of 3..=7");
            seen[len as usize] = true;
            lengths.push(len);
        }
        assert!(seen[3..=7].iter().all(|&x| x), "expected every length in 3..=7 to appear");
        let c2 = Config::parse("VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20c:every=rand:3..7:seed=42:warmup=1:start=10", None).unwrap();
        for (b, &expected) in lengths.iter().enumerate() {
            assert_eq!(c2.schedule.every.len_of(b as u64), expected);
        }

        // Verify slot progression and opposite-phase symmetry.
        let flipped = Schedule { phase: 1, ..c.schedule };
        let mut frame = c.schedule.start;
        for (b, &len) in lengths.iter().take(20).enumerate() {
            let expected_side = (b % 2) as u8;
            for offset in 0..len {
                let s0 = c.schedule.slot(frame);
                let s1 = flipped.slot(frame);
                assert_eq!(s0, Slot { side: expected_side, block: Some(b as u64), warm: offset < 1 });
                assert_eq!(s1.block, s0.block);
                assert_eq!(s1.warm, s0.warm);
                assert_ne!(s1.side, s0.side);
                frame += 1;
            }
        }

        // Error handling for invalid rand ranges and warmup >= from.
        for bad in [
            "VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20c:every=rand",
            "VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20c:every=rand:3",
            "VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20c:every=rand:0..5",
            "VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20c:every=rand:7..3",
            "VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20c:every=rand:a..7",
            "VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20c:every=rand:3..7:warmup=3",
            "VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20c:every=rand:3..7:seed=nope",
        ] {
            assert!(Config::parse(bad, None).is_err(), "{bad}");
        }
    }

    #[test]
    fn differ_zero_diagnostic_formats_general_and_known_switch_hints() {
        let generic = differ_zero_diagnostic(ShaderLever::Translator(Switch::RematV3), 12, 1);
        assert!(generic.contains("differ=0"));
        assert!(generic.contains("paired=12 excluded=1"));
        assert!(generic.contains("0 programs differ -- check dependent switches"));

        let poison = differ_zero_diagnostic(ShaderLever::Translator(Switch::PoisonBounds), 5, 0);
        assert!(poison.contains("EXEC_SSA=1"));

        let rt = differ_zero_diagnostic(ShaderLever::Translator(Switch::RtFirstHit), 8, 2);
        assert!(rt.contains("RT_M2_PROVE_V2=1"));
    }

    #[test]
    fn gpu_span_union_merges_overlapping_intervals() {
        assert_eq!(union_ns(&mut []), 0);
        assert_eq!(union_ns(&mut [(100, 300), (200, 500), (700, 900)]), 400 + 200);
        assert_eq!(union_ns(&mut [(500, 800), (100, 400), (300, 600)]), 700);
    }

    #[test]
    fn config_reads_shader_levers_and_their_hashes() {
        let c = Config::parse("VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20c:every=8", Some("0a4e9523aa001122, 11EEB27C00000000")).unwrap();
        assert_eq!(c.lever, None);
        assert!(!c.a_vs_a);
        let shader = c.shader.as_ref().unwrap();
        assert_eq!(shader.lever, ShaderLever::MscCompatFlags);
        assert_eq!(shader.compat, Some([0x20d, 0x20c]));
        assert_eq!((shader.compat(0), shader.compat(1)), (Some(0x20d), Some(0x20c)));
        assert!(shader.overrides(&c.values, 1).is_empty(), "the converter's flags are no translator switch");
        assert_eq!(shader.hashes, Hashes::List(vec!["0a4e9523aa001122".into(), "11eeb27c00000000".into()]));
        assert_eq!(c.schedule.every, BlockLength::Fixed(8));
        // A against A: allowed as first-class control
        let same = Config::parse("VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20d", None).unwrap();
        assert!(same.a_vs_a);
        assert_eq!(same.shader.unwrap().hashes, Hashes::All);
        let v3 = Config::parse("VICTORY_SHADER_REMAT_V3::remat", Some("top:20")).unwrap();
        let shader = v3.shader.as_ref().unwrap();
        assert_eq!(shader.lever, ShaderLever::Translator(Switch::RematV3));
        assert_eq!(shader.compat, None);
        assert_eq!(shader.hashes, Hashes::Top(20));
        assert_eq!(shader.overrides(&v3.values, 0), vec![(Switch::RematV3, None)]);
        assert_eq!(shader.overrides(&v3.values, 1), vec![(Switch::RematV3, Some("remat"))]);
        assert!(Config::parse("VICTORY_SHADER_PS_OPT_V1:0:1", Some("all")).is_ok());
        for (bad, hashes) in [
            ("VICTORY_MSC_COMPAT_FLAGS:0x20d:bogus", None),
            ("VICTORY_MSC_COMPAT_FLAGS:0x20d:0xd", None),
            ("VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20c", Some("top:0")),
            ("VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20c", Some("0a4e95")),
            ("VICTORY_SHADER_NOT_PAIRED:0:1", None),
        ] {
            assert!(Config::parse(bad, hashes).is_err(), "{bad} {hashes:?}");
        }
    }

    #[test]
    fn hashes_admit_listed_first_n_or_all() {
        let taken = AtomicU64::new(0);
        let top = Hashes::parse(Some(" top:2 ")).unwrap();
        assert_eq!([top.admits("a", &taken), top.admits("b", &taken), top.admits("c", &taken)], [true, true, false]);
        let list = Hashes::parse(Some("00112233445566aa")).unwrap();
        assert!(list.admits("00112233445566AA", &taken));
        assert!(!list.admits("00112233445566ab", &taken));
        assert!(Hashes::parse(None).unwrap().admits("x", &taken));
    }

    /// A program pairs only when both sides bind as the run's own translation.
    #[test]
    fn pairing_excludes_other_bindings_and_tells_differing_code() {
        let own = ("root", 3);
        assert_eq!(pairing(&own, (&own, &"x"), (&own, &"x")), Pairing::Paired { differ: false });
        assert_eq!(pairing(&own, (&own, &"x"), (&own, &"y")), Pairing::Paired { differ: true });
        let other = ("root", 4);
        assert!(matches!(pairing(&own, (&other, &"x"), (&own, &"x")), Pairing::Excluded(_)));
        assert!(matches!(pairing(&own, (&own, &"x"), (&other, &"y")), Pairing::Excluded(_)));
    }

    /// The side is read where a dispatch is recorded and kept with it: a present
    /// between recording and submission switches the next recordings only.
    /// Counters: paired, differing and excluded programs.
    #[test]
    fn side_is_fixed_at_record_and_pairs_are_counted() {
        const CHILD: &str = "VICTORY_AB_SHADER_SIDE_TEST";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "ab::tests::side_is_fixed_at_record_and_pairs_are_counted"])
                .env(CHILD, "1")
                .env("VICTORY_AB", "VICTORY_MSC_COMPAT_FLAGS:0x20d:0x20c:every=1:warmup=0:start=1")
                .env("VICTORY_AB_SHADER_HASHES", "top:2")
                .status().unwrap();
            assert!(status.success());
            return;
        }
        let pipelines = ["pso 0x20d", "pso 0x20c"];
        // recorded in frame 1 (side A), submitted after its present
        let recorded = record_side();
        let command = pipelines[usize::from(recorded)];
        presented_3d(1, FrameWork::default());
        assert_eq!(record_side(), 1, "the next frame records under B");
        assert_eq!(command, "pso 0x20d", "the recorded dispatch keeps A's pipeline");
        assert_eq!(pipelines[usize::from(record_side())], "pso 0x20c");
        assert!(value(Lever::DepthDirtyPlan).is_none(), "a shader lever switches no frame lever");
        assert_eq!(shader_config().unwrap().compat(record_side()), Some(0x20c));
        assert!(admits("aaaa") && admits("bbbb") && !admits("cccc"), "top:2");
        note_pairing("aaaa", Pairing::Paired { differ: true });
        note_pairing("bbbb", Pairing::Excluded("bindings or root layout differ"));
        assert_eq!(pair_counts(), [1, 1, 1]);
        note_side_drop(1);
        assert_eq!(side_drops(), [0, 1], "a side without its pipeline is told apart");
        for side in [None, Some(0), Some(1), Some(1)] {
            note_encoded(side);
        }
        presented_3d(2, FrameWork::default());
        assert_eq!([ENCODED[0].load(Ordering::Relaxed), ENCODED[1].load(Ordering::Relaxed)], [0, 0], "counted per frame");
    }

    /// With native float compares the run's translation needs `0x200` on both sides: two
    /// sides that agree with each other (`0xd:0xc`) can both lack it.
    #[test]
    fn sides_keep_the_nan_flag_the_translation_was_made_under() {
        assert!(native_fcmp_issue([0xd, 0xc], true).is_some());
        assert!(native_fcmp_issue([0x20d, 0xc], true).is_some());
        assert!(native_fcmp_issue([0x20d, 0x20c], true).is_none());
        assert!(native_fcmp_issue([0xd, 0xc], false).is_none(), "integer NaN tests hold under any flags");
        assert_eq!(MSC_COMPAT_BOUNDS, 1);
    }

    #[test]
    fn null_present_advances_ab_phase() {
        const CHILD: &str = "VICTORY_AB_NULL_PRESENT_TEST";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "ab::tests::null_present_advances_ab_phase"])
                .env(CHILD, "1")
                .env("VICTORY_AB", "VICTORY_METAL_DEPTH_DIRTY_PLAN:0:1:every=2:warmup=0:start=1")
                .status().unwrap();
            assert!(status.success());
            return;
        }
        use crate::backend::metal_null_present::null_present;
        assert_eq!(value(Lever::DepthDirtyPlan), Some("0"));
        assert!(null_present(1));
        assert_eq!(value(Lever::DepthDirtyPlan), Some("0"));
        assert!(null_present(2));
        assert_eq!(value(Lever::DepthDirtyPlan), Some("1"));
    }
}
