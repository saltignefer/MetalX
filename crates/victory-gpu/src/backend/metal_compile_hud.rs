use super::metal_compile_stats::CompileProgressSnapshot;
use std::sync::atomic::{AtomicU64, Ordering};

const SETTLE_MS: u64 = 2_000;
const RESHOW_MS: u64 = 350;
const RESHOW_PENDING: u64 = 8;

#[derive(Debug, Default, PartialEq)]
struct HudDisplay {
    text: String,
    progress: f32,
    visible: bool,
}

#[derive(Default)]
struct HudState {
    phase: HudPhase,
    burst_base: u64,
    visible: Option<HudDisplay>,
    /// The compile splash (`VICTORY_METAL_COMPILE_SPLASH_GATE`) is on
    /// screen, or its last frame may still be: set by the poll thread from
    /// [`SplashCover`] each tick, and at once by [`Self::cover_for_splash`]
    /// when the hold shows its first frame. The splash draws its own status
    /// line over the bar.
    splash: bool,
}

const UNCOVERED: u64 = 0;
const COVERED: u64 = u64::MAX;

/// Keeps the compile HUD card off while the splash may be on screen.
///
/// Uncovered until the splash gate actually holds: during the title's 2D
/// boot (before the first 3D frame) the card shows compile progress as
/// usual, gate armed or not. The hold covers it right before its first
/// splash frame (`cover_for_splash`), which also enqueues the card's hide
/// then, ahead of that frame, instead of on the poll thread's next tick. A
/// gate that never tries a splash frame (opened or cancelled first) never
/// covers; a hold that covered but presented no frame uncovers as it opens
/// (`uncover_unused`).
///
/// Once the gate can no longer hold, the first title present records its
/// submission, and the card returns only when that submission has
/// completed: every splash drawable went out on the same queue before it.
/// The poll thread reads the completed serial on its own tick, so a title
/// that stops after that one frame still gets its card back.
#[derive(Debug)]
pub(in crate::backend) struct SplashCover(AtomicU64);

impl SplashCover {
    pub(in crate::backend) const fn new() -> Self {
        Self(AtomicU64::new(UNCOVERED))
    }

    /// The splash is about to show: no card until a title present after
    /// the gate completes. On the static, so a cover before the HUD starts
    /// still holds once it does.
    pub(in crate::backend) fn cover(&self) {
        self.0.store(COVERED, Ordering::Release);
    }

    /// The hold covered but presented no splash frame, and the gate opens:
    /// no splash drawable can be on screen, so the card comes back now
    /// rather than after a title present that may never come. Returns
    /// whether it was covered; a cover already waiting on a title present
    /// is left alone.
    pub(in crate::backend) fn uncover_unused(&self) -> bool {
        self.0.compare_exchange(COVERED, UNCOVERED, Ordering::AcqRel, Ordering::Relaxed).is_ok()
    }

    /// A title present went out as submission `serial`. The first one with
    /// the gate done (`gate_armed` false: opened or cancelled for good) is
    /// the one the card waits for; one atomic load when nothing is covered.
    pub(in crate::backend) fn title_presented(&self, serial: u64, gate_armed: impl FnOnce() -> bool) {
        if self.0.load(Ordering::Relaxed) != COVERED || gate_armed() {
            return;
        }
        let awaited = serial.clamp(1, COVERED - 1);
        let _ = self.0.compare_exchange(COVERED, awaited, Ordering::AcqRel, Ordering::Relaxed);
    }

    /// Whether the card stays off with submissions through `completed`
    /// finished on the GPU; uncovers for good once the awaited title
    /// present has completed.
    pub(in crate::backend) fn covers(&self, completed: u64) -> bool {
        match self.0.load(Ordering::Acquire) {
            UNCOVERED => false,
            COVERED => true,
            awaited if completed >= awaited => {
                let _ = self.0.compare_exchange(awaited, UNCOVERED, Ordering::AcqRel, Ordering::Relaxed);
                false
            }
            _ => true,
        }
    }
}

#[derive(Default)]
enum HudPhase {
    #[default]
    Startup,
    Hidden {
        active_since_ms: Option<u64>,
    },
    Compiling,
    Settling {
        idle_since_ms: u64,
    },
}

impl HudState {
    fn update(&mut self, snapshot: CompileProgressSnapshot, now_ms: u64) -> Option<&HudDisplay> {
        let lifetime_done = snapshot.completed.saturating_add(snapshot.failed);
        let pending = snapshot.queued.saturating_add(snapshot.in_flight);
        let done = lifetime_done.saturating_sub(self.burst_base);
        let total = done.saturating_add(pending);
        if self.splash {
            // No card over the splash; the burst state is kept for after it.
            return self.visible.take().map(|_| &HIDDEN);
        }
        let display = if pending != 0 {
            if let HudPhase::Hidden { active_since_ms } = &mut self.phase {
                let since_ms = *active_since_ms.get_or_insert(now_ms);
                if pending < RESHOW_PENDING && now_ms.saturating_sub(since_ms) < RESHOW_MS {
                    return None;
                }
            }
            let progress = (done as f32 / total as f32).clamp(0.0, 0.99);
            let percent = ((u128::from(done) * 100 / u128::from(total)) as u64).min(99);
            self.phase = HudPhase::Compiling;
            HudDisplay {
                text: format!(
                    "Queue {done}/{total} ({percent}%)  S:{} PSO:{}",
                    snapshot.active_shader_workers, snapshot.active_pso_workers,
                ),
                progress,
                visible: true,
            }
        } else {
            let idle_since_ms = match self.phase {
                HudPhase::Startup if done == 0 => return None,
                HudPhase::Startup => snapshot.last_activity_ms,
                HudPhase::Hidden { .. } => return self.hide(lifetime_done),
                HudPhase::Compiling => now_ms,
                HudPhase::Settling { idle_since_ms } => idle_since_ms,
            };
            if now_ms.saturating_sub(idle_since_ms) >= SETTLE_MS {
                return self.hide(lifetime_done);
            }
            self.phase = HudPhase::Settling { idle_since_ms };
            HudDisplay {
                text: format!("Queue drained {done}/{total} (100%)"),
                progress: 1.0,
                visible: true,
            }
        };
        if self.visible.as_ref() == Some(&display) {
            return None;
        }
        Some(self.visible.insert(display))
    }

    /// The splash is about to show its first frame: no card from now on
    /// until [`SplashCover`] uncovers. Returns the hide to send when a card
    /// is up; the burst state is kept for after the splash.
    fn cover_for_splash(&mut self) -> Option<&HudDisplay> {
        self.splash = true;
        self.visible.take().map(|_| &HIDDEN)
    }

    /// The splash cover is gone without a splash frame shown: the next
    /// update shows the card again, counted from before the cover.
    fn uncover(&mut self) {
        self.splash = false;
    }

    fn hide(&mut self, lifetime_done: u64) -> Option<&HudDisplay> {
        self.phase = HudPhase::Hidden {
            active_since_ms: None,
        };
        self.burst_base = lifetime_done;
        self.visible.take().map(|_| &HIDDEN)
    }
}

static HIDDEN: HudDisplay = HudDisplay {
    text: String::new(),
    progress: 0.0,
    visible: false,
};

#[cfg(windows)]
mod native {
    use super::super::metal_compile_stats::{STATS, compile_progress};
    use super::super::metal_render::completed_submission;
    use super::super::{metal_shutdown, metal_splash_gate};
    use super::HudDisplay;
    use super::{HudState, SplashCover};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;
    use victory_metal::set_shader_hud;

    static HUD: OnceLock<Option<MetalCompileHud>> = OnceLock::new();
    static COVER: SplashCover = SplashCover::new();

    #[derive(Default)]
    struct State {
        hud: HudState,
        closed: bool,
    }

    #[derive(Default)]
    struct Shared {
        layer: AtomicU64,
        state: Mutex<State>,
        changed: Condvar,
    }

    struct MetalCompileHud {
        shared: Arc<Shared>,
        worker: Mutex<Option<JoinHandle<()>>>,
    }

    impl MetalCompileHud {
        fn start() -> Option<Self> {
            if std::env::var_os("VICTORY_SHADER_HUD").is_some_and(|v| v == "0") {
                return None;
            }
            let shared = Arc::new(Shared::default());
            let poll = shared.clone();
            let worker = thread::Builder::new()
                .name("metal-compile-hud".into())
                .spawn(move || { victory_metal::thread_qos::own_thread_start(); poll.run() })
                .inspect_err(|error| tracing::warn!(%error, "Metal shader HUD could not start"))
                .ok()?;
            Some(Self {
                shared,
                worker: Mutex::new(Some(worker)),
            })
        }

        fn close(&self) {
            {
                let mut state = self.shared.state.lock().unwrap();
                state.closed = true;
                self.shared.changed.notify_one();
            }
            if let Some(worker) = self.worker.lock().unwrap().take() {
                let _ = worker.join();
            }
        }
    }

    impl Shared {
        fn run(&self) {
            let mut state = self.state.lock().unwrap();
            while !state.closed && !metal_shutdown::requested() {
                let layer = self.layer.load(Relaxed);
                state.hud.splash = COVER.covers(completed_submission());
                if layer != 0
                    && let Some(display) = state.hud.update(compile_progress(), STATS.now_ms())
                {
                    set_shader_hud(layer, &display.text, display.progress, display.visible);
                }
                (state, _) = self
                    .changed
                    .wait_timeout(state, Duration::from_millis(150))
                    .unwrap();
            }
            state.closed = true;
            self.replace_layer(&mut state, 0);
        }

        // The state lock protects the borrowed handle through the native call.
        fn replace_layer(&self, state: &mut State, layer: u64) {
            let previous = self.layer.swap(layer, Relaxed);
            if previous != layer && state.hud.visible.take().is_some() {
                set_shader_hud(previous, "", 0.0, false);
            }
        }
    }

    pub(in crate::backend) struct LayerRegistration(u64);

    impl Drop for LayerRegistration {
        fn drop(&mut self) {
            if let Some(Some(hud)) = HUD.get() {
                let mut state = hud.shared.state.lock().unwrap();
                if hud.shared.layer.load(Relaxed) == self.0 {
                    hud.shared.replace_layer(&mut state, 0);
                }
            }
        }
    }

    pub(in crate::backend) fn register(layer: u64) -> Option<LayerRegistration> {
        let hud = HUD.get_or_init(MetalCompileHud::start).as_ref()?;
        let mut state = hud.shared.state.lock().unwrap();
        if state.closed || metal_shutdown::requested() {
            return None;
        }
        hud.shared.replace_layer(&mut state, layer);
        hud.shared.changed.notify_one();
        Some(LayerRegistration(layer))
    }

    /// The splash gate holds and is about to present its first splash
    /// frame (present thread, no native state held). Covers the card and
    /// enqueues its hide now, before that frame, rather than on the poll
    /// thread's next tick up to 150 ms later. Before the HUD has started,
    /// only the static [`SplashCover`] is set, which the poll thread reads
    /// from its first tick.
    ///
    /// Lock order: only `shared.state`, the poll thread's own lock. The
    /// poll thread holds it across the atomic completed serial, the brief
    /// `STATS` snapshot lock and `set_shader_hud` (a `dispatch_async`),
    /// none of which waits on the present or submit thread, so this never
    /// deadlocks.
    ///
    /// The hide is ordered, not synchronous: `set_shader_hud`
    /// (`VM_SetShaderHud`) applies it by `dispatch_async` on the macOS main
    /// queue, while the splash frame goes out through Metal after a
    /// drawable wait and a command buffer submission. Under an extreme
    /// main-queue stall at most one splash frame may briefly show with the
    /// card over it. That is the trade-off for keeping compile progress up
    /// through the 2D boot without blocking the present thread on the main
    /// queue.
    pub(in crate::backend) fn cover_for_splash() {
        COVER.cover();
        let Some(Some(hud)) = HUD.get() else { return };
        let mut state = hud.shared.state.lock().unwrap();
        let layer = hud.shared.layer.load(Relaxed);
        if let Some(HudDisplay { text, progress, visible }) = state.hud.cover_for_splash()
            && layer != 0
        {
            set_shader_hud(layer, text, *progress, *visible);
        }
        hud.shared.changed.notify_one();
    }

    /// The hold opens without having presented a splash frame after
    /// [`cover_for_splash`] (no drawable, or a cancel, shutdown or device
    /// loss first): nothing hides the card, so it shows compile progress
    /// again at once instead of waiting on a title present. A no-op when
    /// nothing was covered or a splash frame went out.
    pub(in crate::backend) fn uncover_if_unused() {
        if !COVER.uncover_unused() {
            return;
        }
        let Some(Some(hud)) = HUD.get() else { return };
        let mut state = hud.shared.state.lock().unwrap();
        state.hud.uncover();
        hud.shared.changed.notify_one();
    }

    /// A title drawable went out as submission `serial`. The first one
    /// after the splash gate is done is the one whose completion brings the
    /// card back ([`SplashCover`]); one atomic load otherwise. Without a
    /// title present (gate cancelled on backend close, shutdown, device
    /// loss) the card stays off: the layer registration or the poll thread
    /// ends with the backend.
    pub(in crate::backend) fn guest_presented(serial: u64) {
        COVER.title_presented(serial, metal_splash_gate::armed);
    }

    pub(in crate::backend) fn close() {
        if let Some(Some(hud)) = HUD.get() {
            hud.close();
        }
    }
}

#[cfg(windows)]
pub(super) use native::{LayerRegistration, close, cover_for_splash, guest_presented, register, uncover_if_unused};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_hud_sends_no_updates() {
        let mut hud = HudState::default();
        assert_eq!(hud.update(CompileProgressSnapshot::default(), 0), None);
        assert_eq!(hud.update(CompileProgressSnapshot::default(), 60_000), None);
    }

    #[test]
    fn active_hud_reports_progress_and_worker_counts() {
        let mut hud = HudState::default();
        let mut snapshot = CompileProgressSnapshot {
            queued: 337,
            in_flight: 8,
            completed: 310,
            failed: 2,
            active_shader_workers: 4,
            active_pso_workers: 4,
            compute_queued: 12,
            compute_done: 50,
            ..Default::default()
        };
        let active = hud.update(snapshot, 60_000).unwrap();
        assert_eq!(active.text, "Queue 312/657 (47%)  S:4 PSO:4");
        assert_eq!(active.progress, 312.0 / 657.0);
        assert!(active.visible);
        snapshot.cache_hits = 1;
        assert_eq!(hud.update(snapshot, 60_150), None);
        snapshot.active_pso_workers = 3;
        assert!(
            hud.update(snapshot, 60_300)
                .unwrap()
                .text
                .ends_with("S:4 PSO:3")
        );
    }

    #[test]
    fn startup_shows_immediately_and_hides_after_two_seconds_idle() {
        let mut hud = HudState::default();
        let mut snapshot = CompileProgressSnapshot {
            queued: 1,
            ..Default::default()
        };
        let display = hud.update(snapshot, 1_000).unwrap();
        assert!(display.visible);
        assert_eq!(display.text, "Queue 0/1 (0%)  S:0 PSO:0");
        assert_eq!(display.progress, 0.0);

        snapshot.queued = 0;
        snapshot.completed = 1;
        snapshot.last_activity_ms = 1_100;
        let display = hud.update(snapshot, 1_100).unwrap();
        assert!(display.visible);
        assert_eq!(display.text, "Queue drained 1/1 (100%)");
        assert_eq!(display.progress, 1.0);

        snapshot.cache_hits = 1;
        snapshot.last_activity_ms = 3_099;
        assert_eq!(hud.update(snapshot, 3_099), None);
        assert_eq!(hud.update(snapshot, 3_100), Some(&HIDDEN));
        assert_eq!(hud.update(snapshot, 3_101), None);
    }

    fn hud_after_startup() -> (HudState, CompileProgressSnapshot) {
        let mut hud = HudState::default();
        let ready = CompileProgressSnapshot {
            completed: 2_999,
            failed: 1,
            last_activity_ms: 3_000,
            ..Default::default()
        };
        let display = hud.update(ready, 3_000).unwrap();
        assert!(display.visible);
        assert_eq!(display.text, "Queue drained 3000/3000 (100%)");
        assert_eq!(hud.update(ready, 5_000), Some(&HIDDEN));
        (hud, ready)
    }

    #[test]
    fn short_lazy_blips_stay_hidden_and_do_not_count_toward_the_next_burst() {
        let (mut hud, mut snapshot) = hud_after_startup();
        for jobs in 1..=3 {
            let start_ms = 6_000 + (jobs - 1) * 350;
            snapshot.in_flight = jobs;
            assert_eq!(hud.update(snapshot, start_ms), None);
            assert_eq!(hud.update(snapshot, start_ms + 299), None);

            snapshot.in_flight = 0;
            snapshot.completed += jobs;
            snapshot.last_activity_ms = start_ms + 300;
            assert_eq!(hud.update(snapshot, start_ms + 300), None);
        }

        snapshot.queued = 8;
        let display = hud.update(snapshot, 7_050).unwrap();
        assert!(display.visible);
        assert_eq!(display.text, "Queue 0/8 (0%)  S:0 PSO:0");
        assert_eq!(display.progress, 0.0);
    }

    #[test]
    fn sustained_work_reshows_at_350_ms_with_burst_relative_progress() {
        let (mut hud, mut snapshot) = hud_after_startup();
        snapshot.in_flight = 3;
        assert_eq!(hud.update(snapshot, 6_000), None);

        snapshot.in_flight = 2;
        snapshot.completed += 1;
        assert_eq!(hud.update(snapshot, 6_349), None);
        let display = hud.update(snapshot, 6_350).unwrap();
        assert!(display.visible);
        assert_eq!(display.text, "Queue 1/3 (33%)  S:0 PSO:0");
        assert_eq!(display.progress, 1.0 / 3.0);

        snapshot.in_flight = 0;
        snapshot.completed += 1;
        snapshot.failed += 1;
        let display = hud.update(snapshot, 6_500).unwrap();
        assert_eq!(display.text, "Queue drained 3/3 (100%)");
        assert_eq!(display.progress, 1.0);
        assert_eq!(hud.update(snapshot, 8_500), Some(&HIDDEN));

        snapshot.in_flight = 8;
        let display = hud.update(snapshot, 9_000).unwrap();
        assert_eq!(display.text, "Queue 0/8 (0%)  S:0 PSO:0");
    }

    #[test]
    fn eight_queued_and_in_flight_jobs_reshow_immediately() {
        let (mut hud, mut snapshot) = hud_after_startup();
        snapshot.queued = 4;
        snapshot.in_flight = 3;
        assert_eq!(hud.update(snapshot, 6_000), None);

        snapshot.queued += 1;
        let display = hud.update(snapshot, 6_001).unwrap();
        assert!(display.visible);
        assert_eq!(display.text, "Queue 0/8 (0%)  S:0 PSO:0");
        assert_eq!(display.progress, 0.0);
    }

    #[test]
    fn splash_hold_hides_the_card() {
        let (mut hud, mut snapshot) = hud_after_startup();
        snapshot.queued = 3_000;
        snapshot.in_flight = 43;
        snapshot.active_shader_workers = 2;
        snapshot.active_pso_workers = 1;
        let display = hud.update(snapshot, 6_000).unwrap();
        assert_eq!(display.text, "Queue 0/3043 (0%)  S:2 PSO:1");
        // Held behind the splash: the shown card is hidden once ...
        hud.splash = true;
        assert_eq!(hud.update(snapshot, 6_150), Some(&HIDDEN));
        // ... and stays hidden however the queue moves.
        snapshot.queued = 0;
        snapshot.in_flight = 1;
        snapshot.completed += 3_042;
        assert_eq!(hud.update(snapshot, 6_300), None);
        snapshot.in_flight = 0;
        snapshot.completed += 1;
        assert_eq!(hud.update(snapshot, 6_450), None);
        assert_eq!(hud.update(snapshot, 60_000), None);

        // Released: the burst-relative line again, counted from before the hold.
        hud.splash = false;
        assert_eq!(hud.update(snapshot, 60_150).unwrap().text, "Queue drained 3043/3043 (100%)");
        assert_eq!(hud.update(snapshot, 62_150), Some(&HIDDEN));
    }

    /// One poll-thread tick (`native::Shared::run`) without the native HUD.
    fn poll<'a>(
        cover: &SplashCover,
        hud: &'a mut HudState,
        snapshot: CompileProgressSnapshot,
        now_ms: u64,
        completed: u64,
    ) -> Option<&'a HudDisplay> {
        hud.splash = cover.covers(completed);
        hud.update(snapshot, now_ms)
    }

    #[test]
    fn cover_waits_for_the_first_title_present_after_the_gate_to_complete() {
        let cover = SplashCover::new();
        // No splash shown (gate off, or not holding yet): never covered,
        // title presents change nothing.
        assert!(!cover.covers(0));
        cover.title_presented(5, || false);
        assert!(!cover.covers(0));

        // The hold's first splash frame: covered whatever completes.
        cover.cover();
        assert!(cover.covers(0));
        assert!(cover.covers(COVERED - 1));
        // Presents while the gate may still hold record nothing.
        cover.title_presented(10, || true);
        assert!(cover.covers(10));
        assert!(cover.covers(COVERED - 1));

        // The gate is done: the next title present is the one awaited ...
        cover.title_presented(42, || false);
        // ... and later ones do not move it.
        cover.title_presented(43, || false);
        cover.title_presented(44, || panic!("the gate is not asked again"));
        // Recorded, not completed: the last splash drawable may still be up.
        assert!(cover.covers(0));
        assert!(cover.covers(41));
        // Completed: uncovered, for good.
        assert!(!cover.covers(42));
        assert!(!cover.covers(0));
        cover.title_presented(45, || false);
        assert!(!cover.covers(0));
    }

    #[test]
    fn a_serial_never_reads_as_uncovered_or_still_waiting() {
        let cover = SplashCover::new();
        cover.cover();
        cover.title_presented(UNCOVERED, || false);
        assert!(cover.covers(0));
        assert!(!cover.covers(1));
        cover.cover();
        cover.title_presented(COVERED, || false);
        assert!(cover.covers(COVERED - 2));
        assert!(!cover.covers(COVERED - 1));
    }

    fn boot_burst() -> CompileProgressSnapshot {
        CompileProgressSnapshot {
            queued: 3_000,
            in_flight: 43,
            active_shader_workers: 2,
            active_pso_workers: 1,
            ..Default::default()
        }
    }

    #[test]
    fn card_shows_through_the_2d_boot_while_the_gate_is_armed_but_not_holding() {
        // The gate is on, but no 3D frame has reached it: nothing covers.
        let cover = SplashCover::new();
        let mut hud = HudState::default();
        let snapshot = boot_burst();
        assert_eq!(poll(&cover, &mut hud, snapshot, 0, 0).unwrap().text, "Queue 0/3043 (0%)  S:2 PSO:1");
        // 2D boot screens present while the gate may still hold: no change.
        cover.title_presented(4, || true);
        let mut later = snapshot;
        later.completed = 1_000;
        later.queued = 2_000;
        assert_eq!(poll(&cover, &mut hud, later, 20_000, 4).unwrap().text, "Queue 1000/3043 (32%)  S:2 PSO:1");
        assert!(hud.visible.is_some());
    }

    #[test]
    fn covering_for_the_splash_hides_the_card_at_once_and_until_the_title_present_completes() {
        let cover = SplashCover::new();
        let mut hud = HudState::default();
        let mut snapshot = boot_burst();
        assert!(poll(&cover, &mut hud, snapshot, 6_000, 3).unwrap().visible);

        // The hold is about to show its first frame (`native::cover_for_splash`):
        // the hide goes out now, not on the next tick.
        cover.cover();
        assert_eq!(hud.cover_for_splash(), Some(&HIDDEN));
        assert_eq!(hud.visible, None);
        // A second cover has nothing left to hide.
        assert_eq!(hud.cover_for_splash(), None);

        // Covered: no update however the queue moves or splash frames complete.
        snapshot.queued = 10;
        snapshot.completed = 3_033;
        assert_eq!(poll(&cover, &mut hud, snapshot, 6_150, 8), None);
        cover.title_presented(9, || true);
        assert_eq!(poll(&cover, &mut hud, snapshot, 6_300, 9), None);

        // The gate opens on a drained queue; the next title frame is
        // submitted as 12 but the GPU has only finished the splash's 11.
        snapshot.queued = 0;
        snapshot.in_flight = 0;
        snapshot.completed = 3_043;
        snapshot.last_activity_ms = 9_000;
        cover.title_presented(12, || false);
        assert_eq!(poll(&cover, &mut hud, snapshot, 9_000, 11), None);
        assert_eq!(hud.visible, None);

        // The title stops after that frame: its completion alone brings the
        // card back on the next tick, counted from before the hold.
        assert_eq!(poll(&cover, &mut hud, snapshot, 9_150, 12).unwrap().text, "Queue drained 3043/3043 (100%)");
        assert_eq!(poll(&cover, &mut hud, snapshot, 11_150, 12), Some(&HIDDEN));
    }

    #[test]
    fn a_cover_before_the_hud_starts_holds_from_its_first_tick() {
        // `native::cover_for_splash` with no HUD yet sets the static cover only.
        let cover = SplashCover::new();
        cover.cover();
        // The HUD starts later, mid-burst: no card on any tick.
        let mut hud = HudState::default();
        assert_eq!(poll(&cover, &mut hud, boot_burst(), 0, 0), None);
        assert_eq!(poll(&cover, &mut hud, boot_burst(), 150, 5), None);
        assert_eq!(hud.visible, None);
        cover.title_presented(6, || false);
        assert_eq!(poll(&cover, &mut hud, boot_burst(), 300, 6).unwrap().text, "Queue 0/3043 (0%)  S:2 PSO:1");
    }

    #[test]
    fn a_gate_that_never_holds_never_covers_the_card() {
        // Opened (or cancelled) before any splash frame: no cover, so the
        // first title presents after it are no-ops.
        let cover = SplashCover::new();
        let mut hud = HudState::default();
        let snapshot = boot_burst();
        assert!(poll(&cover, &mut hud, snapshot, 0, 0).unwrap().visible);
        cover.title_presented(7, || false);
        cover.title_presented(8, || panic!("nothing covered: the gate is not asked"));
        assert!(!cover.covers(0));
        let mut drained = snapshot;
        drained.queued = 0;
        drained.in_flight = 0;
        drained.completed = 3_043;
        assert_eq!(poll(&cover, &mut hud, drained, 150, 0).unwrap().text, "Queue drained 3043/3043 (100%)");
    }

    #[test]
    fn a_cover_with_no_splash_frame_presented_shows_progress_again_at_once() {
        // The hold covered (`native::cover_for_splash`), but no splash frame
        // went out before the gate opened by cancel, shutdown, device loss
        // or a drained queue (`native::uncover_if_unused`).
        let cover = SplashCover::new();
        let mut hud = HudState::default();
        let mut snapshot = boot_burst();
        assert!(poll(&cover, &mut hud, snapshot, 6_000, 3).unwrap().visible);
        cover.cover();
        assert_eq!(hud.cover_for_splash(), Some(&HIDDEN));
        snapshot.completed = 1_000;
        snapshot.queued = 2_000;
        assert_eq!(poll(&cover, &mut hud, snapshot, 6_150, 3), None);

        assert!(cover.uncover_unused());
        hud.uncover();
        // Shown again before any tick or title present.
        assert!(!hud.splash);
        assert_eq!(hud.update(snapshot, 6_200).unwrap().text, "Queue 1000/3043 (32%)  S:2 PSO:1");
        // And on the poll thread's next tick, for good.
        assert_eq!(poll(&cover, &mut hud, snapshot, 6_300, 3), None);
        assert!(hud.visible.is_some());
        cover.title_presented(4, || panic!("nothing covered: the gate is not asked"));
        assert!(!cover.uncover_unused(), "uncovered once");
    }

    #[test]
    fn uncovering_an_unused_cover_leaves_a_used_one_alone() {
        // Never covered: nothing to uncover.
        let cover = SplashCover::new();
        assert!(!cover.uncover_unused());
        assert!(!cover.covers(0));
        // A splash frame went out and the gate opened: the cover waits for
        // the title present, which `uncover_unused` never cuts short.
        cover.cover();
        cover.title_presented(12, || false);
        assert!(!cover.uncover_unused());
        assert!(cover.covers(11));
        assert!(!cover.covers(12));
    }

    #[test]
    fn without_the_gate_the_card_shows_at_once() {
        let cover = SplashCover::new();
        let mut hud = HudState::default();
        let snapshot = CompileProgressSnapshot { queued: 9, ..Default::default() };
        assert_eq!(poll(&cover, &mut hud, snapshot, 0, 0).unwrap().text, "Queue 0/9 (0%)  S:0 PSO:0");
    }

    #[test]
    fn splash_hold_never_shows_a_card() {
        // From startup, nothing compiled yet.
        let mut fresh = HudState { splash: true, ..HudState::default() };
        assert_eq!(fresh.update(CompileProgressSnapshot::default(), 0), None);
        let busy = CompileProgressSnapshot { queued: 9_000, in_flight: 8, active_shader_workers: 4, ..Default::default() };
        assert_eq!(fresh.update(busy, 150), None);
        assert_eq!(fresh.visible, None);

        // A one-job blip after startup stays hidden too.
        let (mut hud, mut snapshot) = hud_after_startup();
        hud.splash = true;
        snapshot.in_flight = 1;
        assert_eq!(hud.update(snapshot, 6_001), None);
        assert_eq!(hud.visible, None);
    }

    #[test]
    fn progress_tracks_new_work_mid_burst_and_during_settling() {
        let (mut hud, mut snapshot) = hud_after_startup();
        snapshot.queued = 2_375;
        assert_eq!(hud.update(snapshot, 6_000).unwrap().progress, 0.0);

        snapshot.completed += 2_373;
        snapshot.queued = 2;
        let display = hud.update(snapshot, 6_150).unwrap();
        assert_eq!(display.text, "Queue 2373/2375 (99%)  S:0 PSO:0");
        assert_eq!(display.progress, 0.99);

        snapshot.queued += 125;
        let display = hud.update(snapshot, 6_300).unwrap();
        assert_eq!(display.text, "Queue 2373/2500 (94%)  S:0 PSO:0");
        assert_eq!(display.progress, 2373.0 / 2500.0);

        snapshot.completed += 126;
        snapshot.queued = 0;
        snapshot.in_flight = 1;
        let display = hud.update(snapshot, 6_450).unwrap();
        assert_eq!(display.text, "Queue 2499/2500 (99%)  S:0 PSO:0");
        assert_eq!(display.progress, 0.99);

        snapshot.in_flight = 0;
        snapshot.completed += 1;
        assert_eq!(hud.update(snapshot, 6_600).unwrap().progress, 1.0);

        snapshot.queued = 2_500;
        let display = hud.update(snapshot, 6_750).unwrap();
        assert_eq!(display.text, "Queue 2500/5000 (50%)  S:0 PSO:0");
        assert_eq!(display.progress, 0.5);

        snapshot.queued = 0;
        snapshot.completed += 2_500;
        let display = hud.update(snapshot, 6_900).unwrap();
        assert_eq!(display.text, "Queue drained 5000/5000 (100%)");
        assert_eq!(display.progress, 1.0);
        assert_eq!(hud.update(snapshot, 8_899), None);
        assert_eq!(hud.update(snapshot, 8_900), Some(&HIDDEN));
    }
}
