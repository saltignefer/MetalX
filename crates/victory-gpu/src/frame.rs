//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
//!
//! `VICTORY_FRAME_INTERVAL_MS=<ms>` ticks at that interval whatever the
//! title sets (16.667: 60 a second; 33.333: 30; 0: no wait at all), and the
//! loader gives the title the matching frame rate too
//! (`victory_loader::frame_rate`), as it would otherwise keep to its own 30
//! with a limiter of its own. `VICTORY_FRAME_INTERVAL_US` changes our clock
//! alone. Unset, the title's interval as before.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);
const FAST_BOOT_FRAMES: u64 = 6_000;

/// `16.667` → 16,667 us; 0 → zero (no wait); negative, more than a
/// second or not a number → `None`.
pub fn parse_interval_ms(spec: &str) -> Option<Duration> {
    let ms = spec.trim().parse::<f64>().ok().filter(|ms| (0.0..=1000.0).contains(ms))?;
    Some(Duration::from_nanos((ms * 1e6).round() as u64))
}

struct Settings {
    fast_boot_frames: u64,
    /// `VICTORY_FRAME_INTERVAL_MS`: our clock and the title's own rate.
    interval_ms: Option<Duration>,
    /// `VICTORY_FRAME_INTERVAL_US`: our clock alone.
    interval_us: Option<Duration>,
    sleep_on_late: bool,
}

impl Settings {
    fn parse(
        fast_boot: Option<&str>,
        frames: Option<&str>,
        interval_ms: Option<&str>,
        interval_us: Option<&str>,
    ) -> Self {
        Self {
            fast_boot_frames: frames
                .and_then(|value| value.trim().parse().ok())
                .unwrap_or(if fast_boot == Some("1") { FAST_BOOT_FRAMES } else { 0 }),
            interval_ms: interval_ms.and_then(parse_interval_ms),
            interval_us: interval_us
                .and_then(|value| value.trim().parse().ok())
                .map(Duration::from_micros),
            sleep_on_late: false,
        }
    }

    fn interval(&self, title_length: u32) -> Duration {
        self.interval_ms.or(self.interval_us).unwrap_or(match title_length {
            0 => SIXTIETH,
            us => Duration::from_micros(u64::from(us)),
        })
    }
}

fn settings() -> &'static Settings {
    static SETTINGS: OnceLock<Settings> = OnceLock::new();
    SETTINGS.get_or_init(|| {
        let ms = std::env::var("VICTORY_FRAME_INTERVAL_MS").ok();
        let settings = Settings {
            sleep_on_late: std::env::var_os("VICTORY_LATE_WAITS").is_some_and(|v| v == "1"),
            ..Settings::parse(
                std::env::var("VICTORY_FAST_BOOT").ok().as_deref(),
                std::env::var("VICTORY_FAST_BOOT_FRAMES").ok().as_deref(),
                ms.as_deref(),
                std::env::var("VICTORY_FRAME_INTERVAL_US").ok().as_deref(),
            )
        };
        match (ms, settings.interval_ms) {
            (Some(_), Some(interval)) => tracing::info!(?interval, "frame interval of ours in place of the title's (VICTORY_FRAME_INTERVAL_MS)"),
            (Some(spec), None) => tracing::warn!(spec, "VICTORY_FRAME_INTERVAL_MS: expected milliseconds from 0 to 1000; ignored"),
            (None, _) => {}
        }
        settings
    })
}

/// `VICTORY_FRAME_INTERVAL_MS` as our clock reads it: the interval the
/// title's own frame rate is set to match (`None` if unset or malformed).
pub fn asked_interval() -> Option<Duration> {
    settings().interval_ms
}

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

impl Clock {
    fn next_tick(&self, now: Instant, last: u64) -> (u64, Duration) {
        let elapsed = now.duration_since(self.start).as_nanos();
        let interval = self.interval.as_nanos();
        let tick = (self.first + (elapsed / interval + 1) as u64).max(last + 1);
        let remaining = (u128::from(tick - self.first) * interval).saturating_sub(elapsed);
        let delay = Duration::new(
            (remaining / 1_000_000_000) as u64,
            (remaining % 1_000_000_000) as u32,
        );
        (tick, delay)
    }
}

struct Pacer {
    clock: Mutex<Option<Clock>>,
    frame: AtomicU64,
    /// Last tick handed out for each event kind: origin, vblank and flip.
    last: [AtomicU64; 3],
}

struct Wait {
    #[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
    tick: u64,
    #[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
    delay: Duration,
    hr: HRESULT,
    frame: Option<u64>,
}

impl Pacer {
    const fn new() -> Self {
        Self {
            clock: Mutex::new(None),
            frame: AtomicU64::new(0),
            last: [const { AtomicU64::new(0) }; 3],
        }
    }

    fn current(&self) -> u64 {
        self.frame.load(Ordering::Relaxed)
    }

    fn start_frame(&self, start: bool) -> Option<u64> {
        start.then(|| self.frame.fetch_add(1, Ordering::Relaxed) + 1)
    }

    fn clock(&self) -> std::sync::MutexGuard<'_, Option<Clock>> {
        self.clock.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn latest_tick(&self) -> u64 {
        self.last
            .iter()
            .map(|tick| tick.load(Ordering::Relaxed))
            .max()
            .unwrap_or(0)
    }

    fn last(&self, kind: u32) -> &AtomicU64 {
        &self.last[(kind as usize).min(self.last.len() - 1)]
    }

    fn set_interval(&self, interval: Duration) {
        let mut clock = self.clock();
        *clock = Some(Clock {
            start: Instant::now(),
            interval,
            first: self.latest_tick(),
        });
    }

    fn wait(&self, kind: u32, limit: Duration, flags: u32, settings: &Settings) -> Wait {
        let origin = kind == ORIGIN;
        let last = self.last(kind);
        let (mut tick, mut delay) = {
            let mut clock = self.clock();
            let now = Instant::now();
            let clock = clock.get_or_insert_with(|| Clock {
                start: now,
                interval: settings.interval(0),
                first: 0,
            });

            let booting = self.current() < settings.fast_boot_frames;
            if booting || clock.interval.is_zero() {
                let tick = clock.first.max(last.load(Ordering::Relaxed)) + 1;
                last.store(tick, Ordering::Relaxed);
                let frame = self.start_frame(origin);
                if booting && frame == Some(settings.fast_boot_frames) {
                    // Start the real-time clock at the last synthetic tick. Every
                    // event's first paced tick is after this new starting point.
                    clock.start = now;
                    clock.first = self.latest_tick();
                    for last in &self.last {
                        last.store(clock.first, Ordering::Relaxed);
                    }
                }
                return Wait {
                    tick,
                    delay: Duration::ZERO,
                    hr: S_OK,
                    frame,
                };
            }

            clock.next_tick(now, last.load(Ordering::Relaxed))
        };

        // Blocking waits can consume an elapsed tick when the title runs late.
        // Polls keep their timeout behavior. VICTORY_LATE_WAITS=1 disables this.
        if !settings.sleep_on_late && limit >= delay && tick > last.load(Ordering::Relaxed) + 1 {
            tick -= 1;
            delay = Duration::ZERO;
        }

        let hr = if delay > limit {
            if !limit.is_zero() {
                std::thread::sleep(limit);
            }
            TIMEOUT
        } else {
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
            last.fetch_max(tick, Ordering::Relaxed);
            S_OK
        };
        // A frame started by an origin timeout advances the token only.
        let frame = self.start_frame(origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0));
        Wait {
            tick,
            delay,
            hr,
            frame,
        }
    }
}

static PACER: Pacer = Pacer::new();

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let interval = settings().interval(length);
    tracing::info!(?interval, fast_boot_frames = settings().fast_boot_frames, "frame interval");
    PACER.set_interval(interval);
    S_OK
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    kind: u32,
    offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    use crate::zero_census::ZeroCensus;
    static OFFSETS: ZeroCensus = ZeroCensus::new();
    if offset != 0
        && let Some(total) = OFFSETS.note()
    {
        tracing::info!(site = "frame.schedule_offset_ignored", total, kind, offset, "zero census");
    }
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub(crate) fn current() -> u64 {
    PACER.current()
}

/// Whether the title is still within its unpaced startup frames.
pub(crate) fn is_fast_booting() -> bool {
    current() < settings().fast_boot_frames
}

/// Visible Metal presents can be thinned out while startup runs unpaced.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn fast_boot_present_stride() -> u64 {
    if is_fast_booting() { 8 } else { 1 }
}

/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    let limit = Duration::from_millis(u64::from(timeout_ms));
    let settings = settings();
    let result = {
        let _blocked = crate::free_run::Waiting::new(crate::free_run::Wait::FrameEvent);
        PACER.wait(kind, limit, flags, settings)
    };
    if result.frame == Some(settings.fast_boot_frames) && settings.fast_boot_frames != 0 {
        tracing::info!(frame = settings.fast_boot_frames, "fast boot frame pacing restored");
    }
    if let Some(frame) = result.frame.filter(|_| !token.is_null()) {
        // SAFETY: checked non-null; the title passes its token.
        unsafe { token.write(frame) };
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, result.delay.min(limit).as_micros() as u64);
    }
    #[cfg(feature = "diagnostics")]
    tracing::debug!(
        kind,
        timeout_ms,
        flags,
        hr = result.hr,
        tick = result.tick,
        wait_us = result.delay.as_micros() as u64,
        frame = current(),
        "frame wait"
    );
    result.hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    token: u64,
    kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    use crate::zero_census::ZeroCensus;
    static EMPTY: ZeroCensus = ZeroCensus::new();
    if let Some(total) = EMPTY.note() {
        tracing::info!(site = "frame.statistics_empty", total, token, kinds, "zero census");
    }
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLIP: u32 = 2;
    const LIMIT: Duration = Duration::from_secs(1);

    #[test]
    fn waits_end_on_ticks_and_count_frames() {
        let pacer = Pacer::new();
        let settings = Settings::parse(None, None, None, None);
        pacer.set_interval(Duration::from_millis(100));

        let early = pacer.wait(ORIGIN, Duration::ZERO, 0, &settings);
        assert_eq!(early.hr, TIMEOUT);
        assert_eq!(early.frame, None);
        let early = pacer.wait(ORIGIN, Duration::ZERO, TOKEN_ON_TIMEOUT, &settings);
        assert_eq!(early.hr, TIMEOUT);
        assert_eq!(early.frame, Some(1));
        assert_eq!(pacer.last(ORIGIN).load(Ordering::Relaxed), 0);

        pacer.set_interval(Duration::from_millis(5));
        let next = pacer.wait(ORIGIN, LIMIT, 0, &settings);
        assert_eq!(next.hr, S_OK);
        assert_eq!(next.frame, Some(2));
        let flips: Vec<_> = (0..4)
            .map(|_| {
                let _ = pacer.wait(ORIGIN, Duration::ZERO, TOKEN_ON_TIMEOUT, &settings);
                let flip = pacer.wait(FLIP, LIMIT, 0, &settings);
                assert_eq!(flip.hr, S_OK);
                assert_eq!(flip.frame, None);
                flip.tick
            })
            .collect();
        assert!(flips.windows(2).all(|w| w[0] < w[1]), "{flips:?}");
    }

    #[test]
    fn fast_boot_returns_ticks_and_tokens_without_waiting() {
        let pacer = Pacer::new();
        let settings = Settings::parse(None, Some("4"), None, None);
        pacer.set_interval(Duration::from_millis(33));

        for tick in 1..=3 {
            let origin = pacer.wait(ORIGIN, Duration::ZERO, 0, &settings);
            let flip = pacer.wait(FLIP, LIMIT, 0, &settings);
            assert_eq!((origin.hr, flip.hr), (S_OK, S_OK));
            assert_eq!((origin.delay, flip.delay), (Duration::ZERO, Duration::ZERO));
            assert_eq!((origin.tick, flip.tick), (tick, tick));
            assert_eq!((origin.frame, flip.frame), (Some(tick), None));
        }
        assert_eq!(pacer.current(), 3);
    }

    #[test]
    fn fast_boot_rebases_on_the_last_unpaced_tick() {
        let pacer = Pacer::new();
        let settings = Settings::parse(None, Some("2"), None, None);
        let interval = Duration::from_micros(33_333);
        pacer.set_interval(interval);
        pacer.clock().as_mut().unwrap().start = Instant::now() - Duration::from_secs(10);

        assert_eq!(pacer.wait(ORIGIN, LIMIT, 0, &settings).tick, 1);
        for tick in 1..=3 {
            assert_eq!(pacer.wait(FLIP, LIMIT, 0, &settings).tick, tick);
        }
        let before = Instant::now();
        assert_eq!(pacer.wait(ORIGIN, LIMIT, 0, &settings).frame, Some(2));
        {
            let clock = pacer.clock();
            let clock = clock.as_ref().unwrap();
            assert!(clock.start >= before);
            assert_eq!(clock.first, 3);
            for kind in [ORIGIN, 1, FLIP] {
                let last = pacer.last(kind).load(Ordering::Relaxed);
                assert_eq!(clock.next_tick(clock.start, last), (4, interval));
            }
        }

        let flip = pacer.wait(FLIP, LIMIT, 0, &settings);
        assert_eq!(flip.hr, S_OK);
        assert!(flip.tick >= 4);
    }

    #[test]
    fn interval_override_applies_before_and_after_the_title_sets_its_rate() {
        let pacer = Pacer::new();
        let settings = Settings::parse(None, None, None, Some("125000"));
        let interval = Duration::from_millis(125);
        assert_eq!(settings.interval(33_333), interval);

        assert_eq!(pacer.wait(FLIP, Duration::ZERO, 0, &settings).hr, TIMEOUT);
        assert_eq!(pacer.clock().as_ref().unwrap().interval, interval);
        pacer.set_interval(settings.interval(16_667));
        assert_eq!(pacer.clock().as_ref().unwrap().interval, interval);

        let unlocked = Settings::parse(None, None, None, Some("0"));
        pacer.set_interval(unlocked.interval(33_333));
        for tick in 1..=3 {
            let origin = pacer.wait(ORIGIN, Duration::ZERO, 0, &unlocked);
            assert_eq!(
                (origin.hr, origin.tick, origin.delay, origin.frame),
                (S_OK, tick, Duration::ZERO, Some(tick))
            );
        }
    }

    #[test]
    fn explicit_boot_length_takes_precedence_over_the_shorthand() {
        assert_eq!(
            Settings::parse(Some("1"), None, None, None).fast_boot_frames,
            6_000
        );
        assert_eq!(
            Settings::parse(Some("1"), Some("0"), None, None).fast_boot_frames,
            0
        );
        assert_eq!(Settings::parse(None, Some("42"), None, None).fast_boot_frames, 42);
        let fallback = Settings::parse(Some("0"), Some("-1"), None, Some("invalid"));
        assert_eq!(fallback.fast_boot_frames, 0);
        assert_eq!(fallback.interval(0), SIXTIETH);
        assert_eq!(fallback.interval(33_333), Duration::from_micros(33_333));
    }

    #[test]
    fn frame_interval_ms_reads_milliseconds() {
        assert_eq!(parse_interval_ms("16.667"), Some(Duration::from_micros(16_667)));
        assert_eq!(parse_interval_ms(" 33.333 "), Some(Duration::from_micros(33_333)));
        assert_eq!(parse_interval_ms("8.333"), Some(Duration::from_micros(8_333)));
        assert_eq!(parse_interval_ms("0"), Some(Duration::ZERO));
        assert_eq!(parse_interval_ms("1000"), Some(Duration::from_secs(1)));
        for bad in ["-1", "1001", "NaN", "inf", "fast", ""] {
            assert_eq!(parse_interval_ms(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn frame_interval_ms_comes_before_the_microsecond_switch_and_the_title() {
        let both = Settings::parse(None, None, Some("16.667"), Some("125000"));
        assert_eq!(both.interval(33_333), Duration::from_micros(16_667));
        assert_eq!(both.interval(0), Duration::from_micros(16_667));
        // malformed: as if unset, the microsecond switch then the title's own
        let malformed = Settings::parse(None, None, Some("sixty"), Some("125000"));
        assert_eq!(malformed.interval_ms, None);
        assert_eq!(malformed.interval(33_333), Duration::from_millis(125));
        let title = Settings::parse(None, None, Some("2000"), None);
        assert_eq!(title.interval(33_333), Duration::from_micros(33_333));
        // 0: no wait, every frame wait ends at once on a tick of its own
        let pacer = Pacer::new();
        let unlocked = Settings::parse(None, None, Some("0"), None);
        pacer.set_interval(unlocked.interval(33_333));
        for tick in 1..=3 {
            let origin = pacer.wait(ORIGIN, LIMIT, 0, &unlocked);
            assert_eq!((origin.hr, origin.tick, origin.delay), (S_OK, tick, Duration::ZERO));
        }
    }
}
