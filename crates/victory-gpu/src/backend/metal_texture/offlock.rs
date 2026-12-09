//! `VICTORY_METAL_TEX_OFFLOCK_ALLOC` (W12-95, L2): before the submit
//! boundary takes the descriptor `heaps` lock, the read-only title textures
//! its pending and planned slots name that are not made yet are made there,
//! off that lock (`VM_HeapNewTextureFit` under `texture_heaps` only). Under
//! `heaps` the boundary then finds them in the cache and only stages their
//! upload, as for any texture made earlier. W12-77: `hs_pending_us` ≈
//! 0.95 µs × slot + 71 µs × new texture, bursts of 100–680 per frame.
//!
//! The pre-pass is what a title thread's `texture_for` does without the
//! heaps lock, with a stricter publish (TLA+ `TexOfflockAlloc.tla`):
//! - the made texture goes in the cache only if the entry is still vacant
//!   (a title thread that made one first wins: `dup` race) and the resource
//!   was not released while the window was open (`forget` race; its
//!   address may name a new resource by then);
//! - a texture that is not published is dropped outside every lock: its
//!   heap reference goes through texture retirement like any other;
//! - a failed make records no denial: the locked path decides as before.
//!
//! `forget_texture` notes released resources here while it holds the
//! `textures` lock, and the publish checks under that lock, so a release
//! is either seen by the vacancy check or by the publish. Lock order of the
//! pre-pass: none held while making; `textures -> forget log` to publish.
//!
//! Unset or `0`: off, nothing changes. `1`: on. Telemetry `[vm-tex-offlock]`.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

/// Textures made off-lock per boundary at most.
pub(crate) const PER_BOUNDARY: usize = 1024;
/// Pending slots of one heap read by the pre-pass at most.
pub(crate) const SLOTS_PER_HEAP: usize = 8192;

pub(crate) fn parse(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("VICTORY_METAL_TEX_OFFLOCK_ALLOC").ok().as_deref());
        if on {
            tracing::info!("Metal: new read-only textures made before the boundary's heaps lock (VICTORY_METAL_TEX_OFFLOCK_ALLOC=1)");
        }
        on
    })
}

/// The resources released while a pre-pass window is open.
#[derive(Default)]
pub(crate) struct ForgetLog {
    open: u32,
    keys: HashSet<usize>,
}

impl ForgetLog {
    pub(crate) fn open(&mut self) {
        self.open += 1;
    }

    pub(crate) fn close(&mut self) {
        self.open = self.open.saturating_sub(1);
        if self.open == 0 {
            self.keys.clear();
        }
    }

    pub(crate) fn note(&mut self, key: usize) {
        if self.open != 0 {
            self.keys.insert(key);
        }
    }

    pub(crate) fn forgotten(&self, key: usize) -> bool {
        self.keys.contains(&key)
    }
}

/// What the publish of a texture made off-lock does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Publish {
    Insert,
    /// Another thread made the texture (or its failure) first.
    Dup,
    /// The resource was released in the window.
    Forgotten,
}

/// `vacant`: the cache has no entry for the key (made or failed);
/// `forgotten`: the resource was released since the window opened.
pub(crate) fn publish(vacant: bool, forgotten: bool) -> Publish {
    if !vacant {
        Publish::Dup
    } else if forgotten {
        Publish::Forgotten
    } else {
        Publish::Insert
    }
}

static OPEN: AtomicBool = AtomicBool::new(false);
static LOG: LazyLock<Mutex<ForgetLog>> = LazyLock::new(Mutex::default);

fn log() -> std::sync::MutexGuard<'static, ForgetLog> {
    LOG.lock().unwrap_or_else(|e| e.into_inner())
}

/// Opens the window, before the pre-pass checks any entry.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct Window(());

#[cfg_attr(not(windows), allow(dead_code))]
impl Window {
    pub(crate) fn open() -> Self {
        log().open();
        OPEN.store(true, Ordering::Release);
        Self(())
    }

    /// Under the `textures` lock: whether `key` was released since [`Window::open`].
    pub(crate) fn forgotten(&self, key: usize) -> bool {
        log().forgotten(key)
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        let mut log = log();
        log.close();
        if log.open == 0 {
            OPEN.store(false, Ordering::Release);
        }
    }
}

/// `forget_texture`, under the `textures` lock: one load when no window is open.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn note_forgotten(key: usize) {
    if OPEN.load(Ordering::Acquire) {
        log().note(key);
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Count {
    Boundaries,
    Candidates,
    Published,
    Dup,
    Forgotten,
    Failed,
    MadeUs,
    DiscardedUs,
    PrepassUs,
}

const COUNTS: usize = 9;
static TOTALS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn count(what: Count, n: u64) {
    if n != 0 {
        TOTALS[what as usize].fetch_add(n, Ordering::Relaxed);
    }
}

pub(crate) fn line(t: &[u64; COUNTS]) -> String {
    format!(
        "boundaries={} candidates={} offlock_allocs={} races_dup={} races_forget={} failed={} \
         saved_lock_us={} discarded_us={} prepass_us={}",
        t[Count::Boundaries as usize], t[Count::Candidates as usize], t[Count::Published as usize],
        t[Count::Dup as usize], t[Count::Forgotten as usize], t[Count::Failed as usize],
        t[Count::MadeUs as usize], t[Count::DiscardedUs as usize], t[Count::PrepassUs as usize],
    )
}

/// After a boundary's pre-pass: logs the totals every 256 boundaries.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn boundary_done() {
    let boundaries = TOTALS[Count::Boundaries as usize].fetch_add(1, Ordering::Relaxed) + 1;
    if boundaries.is_multiple_of(256) {
        let t = std::array::from_fn(|i| TOTALS[i].load(Ordering::Relaxed));
        tracing::info!("[vm-tex-offlock] {}", line(&t));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        assert!(!parse(None));
        assert!(!parse(Some("0")));
        assert!(parse(Some(" 1 ")));
        assert!(parse(Some("on")));
        assert!(!parse(Some("shadow")));
    }

    #[test]
    fn closed_log_notes_nothing() {
        let mut log = ForgetLog::default();
        log.note(7);
        log.open();
        assert!(!log.forgotten(7));
        log.note(8);
        assert!(log.forgotten(8));
        log.close();
        assert!(!log.forgotten(8));
    }

    /// One step of a TLC trace (`TexOfflockAlloc.tla`) on the code's split
    /// functions: the cache entry and the forget log.
    #[derive(Clone, Copy)]
    enum Step {
        Open,
        Check,
        /// Title thread: insert with replace (`insert_with_alias`).
        TitleInsert(u32),
        /// `forget_texture`: entry removed, release noted.
        Forget,
        Publish(u32),
        Close,
    }

    /// Replays `steps`; returns the publish outcome and the final entry.
    fn replay(steps: &[Step]) -> (Option<Publish>, Option<u32>, bool) {
        let mut entry: Option<u32> = None;
        let mut log = ForgetLog::default();
        let mut vacant_at_check = false;
        let mut outcome = None;
        let mut retired_orphan = false;
        for &step in steps {
            match step {
                Step::Open => log.open(),
                Step::Check => vacant_at_check = entry.is_none(),
                Step::TitleInsert(t) => entry = Some(t),
                Step::Forget => {
                    log.note(0);
                    entry = None;
                }
                Step::Publish(t) => {
                    assert!(vacant_at_check, "the pre-pass makes only for a vacant entry");
                    let decided = publish(entry.is_none(), log.forgotten(0));
                    if decided == Publish::Insert {
                        entry = Some(t);
                    } else {
                        retired_orphan = true;
                    }
                    outcome = Some(decided);
                }
                Step::Close => log.close(),
            }
        }
        (outcome, entry, retired_orphan)
    }

    /// `out/toa_m1_no_forget_check.log`: SOpen, SCheck, SPick, SPlace,
    /// RForget, SPublish. Without the forget check the off-lock texture of
    /// the released incarnation went in the cache (I3_NoResurrect).
    #[test]
    fn tlc_toa_m1_forget_in_window_discards() {
        let (outcome, entry, retired) = replay(&[Step::Open, Step::Check, Step::Forget, Step::Publish(1), Step::Close]);
        assert_eq!(outcome, Some(Publish::Forgotten));
        assert_eq!(entry, None);
        assert!(retired);
    }

    /// `out/toa_m5_blind_publish.log`: the title thread inserted between the
    /// check and the publish; overwriting it left two live textures
    /// (I2_UniqueLive). The off-lock one is the orphan.
    #[test]
    fn tlc_toa_m5_title_first_keeps_its_texture() {
        let (outcome, entry, retired) = replay(&[Step::Open, Step::Check, Step::TitleInsert(2), Step::Publish(1), Step::Close]);
        assert_eq!(outcome, Some(Publish::Dup));
        assert_eq!(entry, Some(2));
        assert!(retired);
    }

    /// A release before the window opens is seen by the vacancy check of the
    /// next incarnation, not by the log: the publish inserts.
    #[test]
    fn forget_before_window_publishes() {
        let (outcome, entry, retired) = replay(&[Step::Forget, Step::Open, Step::Check, Step::Publish(1), Step::Close]);
        assert_eq!(outcome, Some(Publish::Insert));
        assert_eq!(entry, Some(1));
        assert!(!retired);
    }

    #[test]
    fn telemetry_line() {
        let mut t = [0; COUNTS];
        t[Count::Published as usize] = 3;
        t[Count::MadeUs as usize] = 210;
        let line = line(&t);
        assert!(line.contains("offlock_allocs=3"), "{line}");
        assert!(line.contains("saved_lock_us=210"), "{line}");
    }
}
