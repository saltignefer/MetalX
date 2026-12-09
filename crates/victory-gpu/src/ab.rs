//! One lever switched inside one run: `VICTORY_AB` (K/operator/AB.md).
//!
//! `VICTORY_AB=KEY:A:B[:every=N][:warmup=W][:start=S][:phase=P]` makes the
//! switch `KEY` take the value `A` or `B` in blocks of `N` 3D frames
//! (default 4), from 3D frame `S` on (default 12; before it the value is the
//! one of phase `P`). The first `W` frames of every block (default 1) are
//! warm-up: they run with the block's value but the analysis leaves them out.
//! `phase=1` starts with `B`, so two arms with opposite phases see each
//! frame of the cutscene under both values.
//!
//! The side changes only at a 3D present, on the thread that presents, so
//! the command stream of one frame runs under one value. Each 3D present
//! logs a `Metal AB present` line with the side of the frame just shown and
//! of the next one.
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
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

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
}

impl Lever {
    pub(crate) fn from_key(key: &str) -> Option<Self> {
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

/// When each 3D frame runs under `A` or `B`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Schedule {
    pub every: u64,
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
        let block = offset / self.every;
        Slot { side: ((block + u64::from(self.phase)) % 2) as u8, block: Some(block), warm: offset % self.every < self.warmup }
    }
}

/// A parsed `VICTORY_AB`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    pub key: String,
    pub lever: Lever,
    pub values: [String; 2],
    pub schedule: Schedule,
}

impl Config {
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        let mut parts = text.split(':');
        let key = parts.next().unwrap_or_default().trim().to_string();
        let lever = Lever::from_key(&key).ok_or_else(|| format!("{key} cannot switch inside a run"))?;
        let a = parts.next().ok_or("no A value")?.to_string();
        let b = parts.next().ok_or("no B value")?.to_string();
        if a == b {
            return Err("A and B are the same value".into());
        }
        let mut schedule = Schedule { every: 4, warmup: 1, start: 12, phase: 0 };
        for option in parts {
            let (name, value) = option.split_once('=').ok_or_else(|| format!("option {option} is not name=value"))?;
            let number: u64 = value.trim().parse().map_err(|_| format!("option {name}={value} is not a number"))?;
            match name.trim() {
                "every" => schedule.every = number,
                "warmup" => schedule.warmup = number,
                "start" => schedule.start = number,
                "phase" => schedule.phase = u8::try_from(number).ok().filter(|p| *p <= 1).ok_or("phase is 0 or 1")?,
                other => return Err(format!("unknown option {other}")),
            }
        }
        if schedule.every == 0 || schedule.warmup >= schedule.every {
            return Err("every must be above warmup".into());
        }
        Ok(Self { key, lever, values: [a, b], schedule })
    }
}

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let text = std::env::var("VICTORY_AB").ok().filter(|text| !text.trim().is_empty())?;
        match Config::parse(&text) {
            Ok(config) => {
                tracing::info!(key = %config.key, a = %config.values[0], b = %config.values[1],
                    every = config.schedule.every, warmup = config.schedule.warmup, start = config.schedule.start,
                    phase = config.schedule.phase, "Metal AB: one lever switched inside the run (VICTORY_AB)");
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
    let config = config().filter(|config| config.lever == lever)?;
    Some(config.values[usize::from(current_side(config))].as_str())
}

/// Whether `VICTORY_AB` switches `lever` in this run.
pub(crate) fn switches(lever: Lever) -> bool {
    config().is_some_and(|config| config.lever == lever)
}

/// After the `frames_3d`-th 3D present: logs the side of that frame and sets
/// the side of the next.
pub(crate) fn presented_3d(frames_3d: u64) {
    let Some(config) = config() else { return };
    let shown = config.schedule.slot(frames_3d);
    let next = config.schedule.slot(frames_3d + 1);
    SIDE.store(next.side, Ordering::Release);
    let name = |side: u8| if side == 0 { "A" } else { "B" };
    let (side, value) = (name(shown.side), &config.values[usize::from(shown.side)]);
    let block = shown.block.map_or(-1, |block| block as i64);
    let counts = match SUBMIT_TID.load(Ordering::Relaxed) {
        0 => None,
        tid => thread_counts(tid),
    };
    match counts {
        Some(c) => tracing::info!(frames_3d, side, value = %value, block, warm = shown.warm, next = name(next.side),
            sub_ins = c.ins, sub_cyc = c.cyc, sub_p_ins = c.p_ins, sub_p_cyc = c.p_cyc, sub_user_us = c.user_us,
            sub_sys_us = c.sys_us, "Metal AB present"),
        None => tracing::info!(frames_3d, side, value = %value, block, warm = shown.warm, next = name(next.side),
            "Metal AB present"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_alternates_blocks_after_the_start_and_marks_warm_up() {
        let s = Schedule { every: 4, warmup: 1, start: 12, phase: 0 };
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
        let c = Config::parse("VICTORY_METAL_DEPTH_DIRTY_PLAN:0:1:every=6:warmup=2:start=20:phase=1").unwrap();
        assert_eq!(c.lever, Lever::DepthDirtyPlan);
        assert_eq!(c.values, ["0".to_string(), "1".to_string()]);
        assert_eq!(c.schedule, Schedule { every: 6, warmup: 2, start: 20, phase: 1 });
        let d = Config::parse("VICTORY_METAL_DEPTH_DIRTY_PLAN:1:0").unwrap();
        assert_eq!(d.schedule, Schedule { every: 4, warmup: 1, start: 12, phase: 0 });
        assert_eq!(Config::parse("VICTORY_METAL_DEPTH_DIRTY_PLAN:0:1").unwrap().lever, Lever::DepthDirtyPlan);
        let hsu = Config::parse("VICTORY_METAL_HS_STAGE_UNLOCKED:0:1:every=16:warmup=3:phase=1").unwrap();
        assert_eq!(hsu.lever, Lever::HsStageUnlocked);
        assert_eq!(hsu.schedule, Schedule { every: 16, warmup: 3, start: 12, phase: 1 });
        let keep = Config::parse("VICTORY_METAL_REMAP_KEEP:0:1:every=16:warmup=3:phase=1").unwrap();
        assert_eq!(keep.lever, Lever::RemapKeep);
        assert_eq!(keep.schedule, Schedule { every: 16, warmup: 3, start: 12, phase: 1 });
        let prep = Config::parse("VICTORY_METAL_RECORD_PREP2:0:1:every=16:warmup=3:phase=1").unwrap();
        assert_eq!(prep.lever, Lever::RecordPrep2);
        assert_eq!(prep.schedule, Schedule { every: 16, warmup: 3, start: 12, phase: 1 });
        let join = Config::parse("VICTORY_METAL_CHEAP_JOIN:0:1:every=16:warmup=3:phase=1").unwrap();
        assert_eq!(join.lever, Lever::CheapJoin);
        assert_eq!(join.schedule, Schedule { every: 16, warmup: 3, start: 12, phase: 1 });
        let pure = Config::parse("VICTORY_METAL_PURE_TEXTURE:0:1:every=16:warmup=3:phase=1").unwrap();
        assert_eq!(pure.lever, Lever::PureTexture);
        assert_eq!(pure.schedule, Schedule { every: 16, warmup: 3, start: 12, phase: 1 });
        assert_eq!(Config::parse("VICTORY_XMEM_RANGE_WALK:0:1").unwrap().lever, Lever::XmemRangeWalk);
        let sparse = Config::parse("VICTORY_METAL_DEPTH_SPARSE:0:1:every=16:warmup=3:start=12").unwrap();
        assert_eq!(sparse.lever, Lever::DepthSparse);
        assert_eq!(sparse.values, ["0".to_string(), "1".to_string()]);
        assert_eq!(sparse.schedule, Schedule { every: 16, warmup: 3, start: 12, phase: 0 });
        assert_eq!(Config::parse("VICTORY_METAL_FOLD_CLEAR_PASS:0:1").unwrap().lever, Lever::FoldClearPass);
        for bad in ["VICTORY_METAL_PURE_SLOTS:0:1", "VICTORY_METAL_ORDER_GPU_EVENT:0:1", "VICTORY_METAL_SUBMIT_PRIORITY:normal:highest",
                    "VICTORY_METAL_DEPTH_DIRTY_PLAN:0", "VICTORY_METAL_DEPTH_DIRTY_PLAN:1:1",
                    "VICTORY_METAL_DEPTH_DIRTY_PLAN:0:1:every=1:warmup=1", "VICTORY_METAL_DEPTH_DIRTY_PLAN:0:1:phase=2",
                    "VICTORY_METAL_DEPTH_DIRTY_PLAN:0:1:every=x", "VICTORY_METAL_DEPTH_DIRTY_PLAN:0:1:speed=2"] {
            assert!(Config::parse(bad).is_err(), "{bad}");
        }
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
