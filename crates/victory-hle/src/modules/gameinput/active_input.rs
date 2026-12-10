//! Active input device family tracking and lock-free prompt query (E8 Stage 1).
//!
//! Pure Rust, zero OS/native calls. Tracks which input family (`Xbox`,
//! `PlayStation`, or `KeyboardMouse`) the player intentionally used last so
//! graphics/UI code can read the active prompt family without taking any mutex.
//!
//! Controlled by `VICTORY_INPUT_PROMPTS`:
//! - unset / `0` / `off` (default): disabled; zero behavior change, no logs.
//! - `auto`: tracks active family live from `gameinput` polling, logging once
//!   per transition.
//! - `xbox` | `playstation` | `keyboard`: forces the reported prompt family
//!   regardless of live input.

use std::sync::LazyLock;

pub use victory_core::{InputFamily, PromptSlot, active_prompt_family};

use super::{KeyState, MouseState, PADS, PadState};

/// Trigger pull must rise strictly above this threshold to count as intentional.
pub const TRIGGER_THRESHOLD: f32 = 0.3;

/// Stick radial deflection (`hypot(x, y)`) must rise strictly above this radius
/// to count as intentional.
pub const STICK_RADIUS_THRESHOLD: f32 = 0.35;

/// Minimum time between consecutive active-family switches, in microseconds (300 ms).
pub const HYSTERESIS_US: u64 = 300_000;

/// Minimum windowed cursor displacement on either axis (in counts) to count as
/// intentional motion; rejects 1–2 counts of sensor jitter while allowing slow
/// intentional movement.
pub const MOUSE_MOTION_THRESHOLD: u64 = 3;

/// Time window over which cursor displacement from the anchor is measured
/// before re-anchoring, in microseconds (100 ms).
pub const MOUSE_MOTION_WINDOW_US: u64 = 100_000;

/// Configured mode of `VICTORY_INPUT_PROMPTS`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PromptMode {
    #[default]
    Off,
    Auto,
    Forced(InputFamily),
}

impl PromptMode {
    /// Parses a `VICTORY_INPUT_PROMPTS` value. Returns `Err(trimmed)` on an
    /// unrecognized non-empty value.
    pub fn parse(value: Option<&str>) -> Result<Self, &str> {
        let Some(raw) = value else {
            return Ok(Self::Off);
        };
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("off")
            || trimmed == "0"
        {
            Ok(Self::Off)
        } else if trimmed.eq_ignore_ascii_case("auto") {
            Ok(Self::Auto)
        } else if trimmed.eq_ignore_ascii_case("xbox") {
            Ok(Self::Forced(InputFamily::Xbox))
        } else if trimmed.eq_ignore_ascii_case("playstation") {
            Ok(Self::Forced(InputFamily::PlayStation))
        } else if trimmed.eq_ignore_ascii_case("keyboard") {
            Ok(Self::Forced(InputFamily::KeyboardMouse))
        } else {
            Err(trimmed)
        }
    }

    /// Initial prompt family exposed before any live transition occurs.
    pub const fn initial_family(self) -> Option<InputFamily> {
        match self {
            Self::Off => None,
            Self::Auto => Some(InputFamily::Xbox),
            Self::Forced(family) => Some(family),
        }
    }
}

/// What intentional input edge caused a family transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputTrigger {
    Button,
    Trigger,
    Stick,
    Key,
    MouseButton,
    MouseMotion,
    MouseWheel,
}

impl InputTrigger {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Button => "button",
            Self::Trigger => "trigger",
            Self::Stick => "stick",
            Self::Key => "key",
            Self::MouseButton => "mouse_button",
            Self::MouseMotion => "mouse_motion",
            Self::MouseWheel => "mouse_wheel",
        }
    }
}

/// A recorded transition between two distinct input families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition {
    pub from: InputFamily,
    pub to: InputFamily,
    pub trigger: InputTrigger,
}

static CONFIGURED_MODE: LazyLock<PromptMode> = LazyLock::new(|| {
    let raw = victory_flags::flag_var!("VICTORY_INPUT_PROMPTS");
    match PromptMode::parse(raw.as_deref()) {
        Ok(mode) => mode,
        Err(bad) => {
            tracing::warn!(
                value = bad,
                "unrecognized VICTORY_INPUT_PROMPTS value; expected auto|xbox|playstation|keyboard"
            );
            PromptMode::Off
        }
    }
});

/// Configured `VICTORY_INPUT_PROMPTS` mode for this process.
pub fn configured_mode() -> PromptMode {
    *CONFIGURED_MODE
}

#[derive(Clone, Copy)]
struct MouseBaseline {
    prev: MouseState,
    anchor_x: i64,
    anchor_y: i64,
    anchor_us: u64,
}

/// Pure-Rust active input family tracker.
///
/// Rules:
/// - The first reading observed for a newly connected device establishes its
///   baseline and never triggers a switch.
/// - Only rising edges above the named thresholds count as intentional input.
/// - Consecutive family switches require at least [`HYSTERESIS_US`] (300 ms).
///   While hysteresis holds a switch back, the device's baseline takes only
///   releases, so input still held when the window ends switches then.
/// - Input from a device of the already-active family changes nothing.
pub struct ActiveInputTracker {
    tracked: InputFamily,
    active_pad_slot: Option<usize>,
    last_switch_us: Option<u64>,
    pads: [Option<PadState>; PADS],
    keys: Option<Vec<(u32, u8)>>,
    mouse: Option<MouseBaseline>,
}

impl ActiveInputTracker {
    pub fn new(initial: InputFamily) -> Self {
        Self {
            tracked: initial,
            active_pad_slot: None,
            last_switch_us: None,
            pads: [None; PADS],
            keys: None,
            mouse: None,
        }
    }

    pub fn active(&self) -> InputFamily {
        self.tracked
    }

    pub fn active_pad_slot(&self) -> Option<usize> {
        self.active_pad_slot
    }

    /// Observes a gamepad reading for `slot` (`0..PADS`).
    pub(super) fn observe_pad(
        &mut self,
        slot: usize,
        family: InputFamily,
        state: PadState,
        now_us: u64,
    ) -> Option<Transition> {
        let Some(prev) = *self.pads.get(slot)? else {
            self.pads[slot] = Some(state);
            return None;
        };
        let trigger = pad_edge(prev, state);
        if trigger.is_some() && self.switch_held_back(family, now_us) {
            self.pads[slot] = Some(releases_only(prev, state));
            return None;
        }
        self.pads[slot] = Some(state);
        let t = trigger?;
        if family == self.tracked {
            self.active_pad_slot = Some(slot);
            return None;
        }
        let transition = self.try_switch(family, t, now_us);
        if transition.is_some() {
            self.active_pad_slot = Some(slot);
        }
        transition
    }

    /// Clears the baseline for a disconnected gamepad slot so its next reading
    /// on reconnect establishes a fresh baseline.
    pub(super) fn forget_pad(&mut self, slot: usize) {
        if let Some(entry) = self.pads.get_mut(slot) {
            *entry = None;
        }
        if self.active_pad_slot == Some(slot) {
            self.active_pad_slot = None;
        }
    }

    /// Observes the currently held physical keyboard keys, excluding any
    /// `scripted_keys` injected by automation (`VICTORY_KEYS`/`VICTORY_AUTO_ACCEPT_SECS`).
    pub(super) fn observe_keys(
        &mut self,
        keys: &[KeyState],
        scripted_keys: &[u8],
        now_us: u64,
    ) -> Option<Transition> {
        let current: Vec<(u32, u8)> = keys
            .iter()
            .filter(|k| !scripted_keys.contains(&k.virtual_key))
            .map(|k| (k.scan_code, k.virtual_key))
            .collect();
        let Some(prev) = self.keys.as_ref() else {
            self.keys = Some(current);
            return None;
        };
        let has_new_key = current.iter().any(|k| !prev.contains(k));
        if has_new_key && self.switch_held_back(InputFamily::KeyboardMouse, now_us) {
            if let Some(prev) = self.keys.as_mut() {
                prev.retain(|k| current.contains(k));
            }
            return None;
        }
        self.keys = Some(current);
        if has_new_key {
            self.try_switch(InputFamily::KeyboardMouse, InputTrigger::Key, now_us)
        } else {
            None
        }
    }

    /// Clears the keyboard baseline on window focus loss so regaining focus
    /// with held keys (e.g. Cmd-Tab) establishes a fresh baseline without
    /// falsely switching to keyboard/mouse.
    pub(super) fn forget_keys(&mut self) {
        self.keys = None;
    }

    /// Observes a cumulative mouse state sample using windowed cursor
    /// displacement from the anchor.
    pub(super) fn observe_mouse(
        &mut self,
        state: MouseState,
        now_us: u64,
    ) -> Option<Transition> {
        let Some(baseline) = self.mouse.as_mut() else {
            self.mouse = Some(MouseBaseline {
                prev: state,
                anchor_x: state.position_x,
                anchor_y: state.position_y,
                anchor_us: now_us,
            });
            return None;
        };
        if now_us.saturating_sub(baseline.anchor_us) >= MOUSE_MOTION_WINDOW_US {
            baseline.anchor_x = baseline.prev.position_x;
            baseline.anchor_y = baseline.prev.position_y;
            baseline.anchor_us = now_us;
        }
        let trigger = mouse_edge(baseline.prev, baseline.anchor_x, baseline.anchor_y, state);
        let held_buttons = baseline.prev.buttons;
        baseline.prev = state;
        if trigger == Some(InputTrigger::MouseButton)
            && self.switch_held_back(InputFamily::KeyboardMouse, now_us)
            && let Some(baseline) = self.mouse.as_mut()
        {
            baseline.prev.buttons &= held_buttons;
        }
        trigger.and_then(|t| self.try_switch(InputFamily::KeyboardMouse, t, now_us))
    }

    /// Clears the mouse baseline on disconnect so reconnecting establishes a
    /// fresh baseline.
    pub(super) fn forget_mouse(&mut self) {
        self.mouse = None;
    }

    /// A switch to `family` that hysteresis holds back right now.
    fn switch_held_back(&self, family: InputFamily, now_us: u64) -> bool {
        family != self.tracked
            && self
                .last_switch_us
                .is_some_and(|last| now_us.saturating_sub(last) < HYSTERESIS_US)
    }

    fn try_switch(
        &mut self,
        family: InputFamily,
        trigger: InputTrigger,
        now_us: u64,
    ) -> Option<Transition> {
        if family == self.tracked {
            return None;
        }
        if let Some(last) = self.last_switch_us
            && now_us.saturating_sub(last) < HYSTERESIS_US
        {
            return None;
        }
        let from = self.tracked;
        self.tracked = family;
        self.last_switch_us = Some(now_us);
        if let Some(mouse) = self.mouse.as_mut() {
            mouse.anchor_x = mouse.prev.position_x;
            mouse.anchor_y = mouse.prev.position_y;
            mouse.anchor_us = now_us;
        }
        Some(Transition {
            from,
            to: family,
            trigger,
        })
    }
}

fn stick_outside(x: f32, y: f32) -> bool {
    x.hypot(y) > STICK_RADIUS_THRESHOLD
}

fn pad_edge(prev: PadState, now: PadState) -> Option<InputTrigger> {
    if (now.buttons & !prev.buttons) != 0 {
        return Some(InputTrigger::Button);
    }
    if (prev.left_trigger <= TRIGGER_THRESHOLD && now.left_trigger > TRIGGER_THRESHOLD)
        || (prev.right_trigger <= TRIGGER_THRESHOLD && now.right_trigger > TRIGGER_THRESHOLD)
    {
        return Some(InputTrigger::Trigger);
    }
    if (!stick_outside(prev.left_x, prev.left_y) && stick_outside(now.left_x, now.left_y))
        || (!stick_outside(prev.right_x, prev.right_y) && stick_outside(now.right_x, now.right_y))
    {
        return Some(InputTrigger::Stick);
    }
    None
}

/// The baseline a held-back pad edge leaves: releases land, presses stay new.
fn releases_only(prev: PadState, now: PadState) -> PadState {
    let stick = |prev: (f32, f32), now: (f32, f32)| {
        if stick_outside(now.0, now.1) { prev } else { now }
    };
    let (left_x, left_y) = stick((prev.left_x, prev.left_y), (now.left_x, now.left_y));
    let (right_x, right_y) = stick((prev.right_x, prev.right_y), (now.right_x, now.right_y));
    PadState {
        buttons: prev.buttons & now.buttons,
        left_trigger: prev.left_trigger.min(now.left_trigger),
        right_trigger: prev.right_trigger.min(now.right_trigger),
        left_x,
        left_y,
        right_x,
        right_y,
    }
}

fn mouse_edge(
    prev: MouseState,
    anchor_x: i64,
    anchor_y: i64,
    now: MouseState,
) -> Option<InputTrigger> {
    if (now.buttons & !prev.buttons) != 0 {
        return Some(InputTrigger::MouseButton);
    }
    if now.wheel_x != prev.wheel_x || now.wheel_y != prev.wheel_y {
        return Some(InputTrigger::MouseWheel);
    }
    let dx = now.position_x.saturating_sub(anchor_x).unsigned_abs();
    let dy = now.position_y.saturating_sub(anchor_y).unsigned_abs();
    if dx.max(dy) >= MOUSE_MOTION_THRESHOLD {
        return Some(InputTrigger::MouseMotion);
    }
    None
}

/// Hub-owned active-input tracking state, bridging polling and the lock-free
/// [`PromptSlot`].
pub(super) struct ActiveInputState {
    mode: PromptMode,
    dual_input: bool,
    tracker: ActiveInputTracker,
    transition_count: u64,
}

impl ActiveInputState {
    pub(super) fn new(mode: PromptMode, dual_input: bool) -> Self {
        let initial = mode.initial_family();
        Self {
            mode,
            dual_input,
            tracker: ActiveInputTracker::new(initial.unwrap_or(InputFamily::Xbox)),
            transition_count: 0,
        }
    }

    pub(super) fn active_family(&self) -> InputFamily {
        self.tracker.active()
    }

    pub(super) fn active_pad_slot(&self) -> Option<usize> {
        self.tracker.active_pad_slot()
    }

    #[cfg(test)]
    pub(super) fn transition_count(&self) -> u64 {
        self.transition_count
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn observe_sample(
        &mut self,
        slot: &PromptSlot,
        pads: &[Option<PadState>; PADS],
        pad_connected: &[bool; PADS],
        pad_families: &[InputFamily; PADS],
        keys: &[KeyState],
        scripted_keys: &[u8],
        focused: bool,
        mouse: Option<MouseState>,
        now_us: u64,
    ) -> Option<Transition> {
        if self.mode != PromptMode::Auto && !self.dual_input {
            return None;
        }
        let mut transition = None;
        for (index, pad) in pads.iter().enumerate() {
            let observed = pad.or_else(|| pad_connected[index].then(PadState::default));
            match observed {
                Some(state) => {
                    if let Some(t) =
                        self.tracker
                            .observe_pad(index, pad_families[index], state, now_us)
                    {
                        transition = Some(t);
                    }
                }
                None => self.tracker.forget_pad(index),
            }
        }
        if focused {
            if let Some(t) = self.tracker.observe_keys(keys, scripted_keys, now_us) {
                transition = Some(t);
            }
        } else {
            self.tracker.forget_keys();
        }
        match mouse {
            Some(state) => {
                if let Some(t) = self.tracker.observe_mouse(state, now_us) {
                    transition = Some(t);
                }
            }
            None => self.tracker.forget_mouse(),
        }
        if let Some(t) = transition {
            self.transition_count += 1;
            if self.mode == PromptMode::Auto {
                slot.store(Some(t.to));
            }
            tracing::info!(
                from = t.from.as_str(),
                to = t.to.as_str(),
                trigger = t.trigger.as_str(),
                "active input device changed"
            );
        }
        transition
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::gameinput::{A, B, MOUSE_LEFT};

    fn key(vk: u8) -> KeyState {
        KeyState {
            scan_code: u32::from(vk),
            virtual_key: vk,
            ..Default::default()
        }
    }

    #[test]
    fn prompt_mode_parses_all_documented_values() {
        assert_eq!(PromptMode::parse(None), Ok(PromptMode::Off));
        assert_eq!(PromptMode::parse(Some("")), Ok(PromptMode::Off));
        assert_eq!(PromptMode::parse(Some("0")), Ok(PromptMode::Off));
        assert_eq!(PromptMode::parse(Some("off")), Ok(PromptMode::Off));
        assert_eq!(PromptMode::parse(Some("OFF")), Ok(PromptMode::Off));
        assert_eq!(PromptMode::parse(Some("auto")), Ok(PromptMode::Auto));
        assert_eq!(PromptMode::parse(Some("  Auto ")), Ok(PromptMode::Auto));
        assert_eq!(
            PromptMode::parse(Some("xbox")),
            Ok(PromptMode::Forced(InputFamily::Xbox))
        );
        assert_eq!(
            PromptMode::parse(Some("playstation")),
            Ok(PromptMode::Forced(InputFamily::PlayStation))
        );
        assert_eq!(
            PromptMode::parse(Some("keyboard")),
            Ok(PromptMode::Forced(InputFamily::KeyboardMouse))
        );
        assert_eq!(PromptMode::parse(Some("bogus")), Err("bogus"));
    }

    #[test]
    fn connect_with_held_button_or_drift_establishes_baseline_without_switching() {
        let mut tracker = ActiveInputTracker::new(InputFamily::Xbox);
        let held = PadState {
            buttons: A,
            left_trigger: 0.9,
            left_x: 0.8,
            ..Default::default()
        };
        // First reading on PlayStation pad connects with held button, trigger, and stick.
        assert_eq!(
            tracker.observe_pad(0, InputFamily::PlayStation, held, 0),
            None
        );
        assert_eq!(tracker.active(), InputFamily::Xbox);

        // Continuing to hold the same state does not switch.
        assert_eq!(
            tracker.observe_pad(0, InputFamily::PlayStation, held, 100_000),
            None
        );
        assert_eq!(tracker.active(), InputFamily::Xbox);

        // Releasing does not switch.
        assert_eq!(
            tracker.observe_pad(0, InputFamily::PlayStation, PadState::default(), 200_000),
            None
        );
        assert_eq!(tracker.active(), InputFamily::Xbox);

        // A new button press switches.
        let pressed = PadState {
            buttons: B,
            ..Default::default()
        };
        assert_eq!(
            tracker.observe_pad(0, InputFamily::PlayStation, pressed, 300_000),
            Some(Transition {
                from: InputFamily::Xbox,
                to: InputFamily::PlayStation,
                trigger: InputTrigger::Button,
            })
        );
        assert_eq!(tracker.active(), InputFamily::PlayStation);

        // Disconnect and reconnect with a held button again establishes a fresh baseline
        // (without `forget_pad`, going from rest to `held` would switch to PlayStation).
        let mut tracker = ActiveInputTracker::new(InputFamily::Xbox);
        assert_eq!(
            tracker.observe_pad(0, InputFamily::PlayStation, PadState::default(), 0),
            None
        );
        tracker.forget_pad(0);
        assert_eq!(
            tracker.observe_pad(0, InputFamily::PlayStation, held, 500_000),
            None
        );
        assert_eq!(tracker.active(), InputFamily::Xbox);
    }

    #[test]
    fn stick_drift_below_threshold_is_ignored_and_above_threshold_switches() {
        let mut tracker = ActiveInputTracker::new(InputFamily::Xbox);
        // Baseline at rest.
        assert_eq!(
            tracker.observe_pad(0, InputFamily::PlayStation, PadState::default(), 0),
            None
        );
        // Drift strictly below and right at 0.35 radius (axis and diagonal).
        for (lx, ly) in [(0.34, 0.0), (0.35, 0.0), (0.24, 0.24), (0.0, -0.35)] {
            let drift = PadState {
                left_x: lx,
                left_y: ly,
                ..Default::default()
            };
            assert_eq!(
                tracker.observe_pad(0, InputFamily::PlayStation, drift, 10_000),
                None,
                "drift ({lx}, {ly}) must not switch"
            );
        }
        assert_eq!(tracker.active(), InputFamily::Xbox);

        // Diagonal deflection above 0.35 (hypot(0.25, 0.25) ~= 0.3536 > 0.35) switches.
        let intentional = PadState {
            left_x: 0.25,
            left_y: 0.25,
            ..Default::default()
        };
        assert_eq!(
            tracker.observe_pad(0, InputFamily::PlayStation, intentional, 20_000),
            Some(Transition {
                from: InputFamily::Xbox,
                to: InputFamily::PlayStation,
                trigger: InputTrigger::Stick,
            })
        );
        assert_eq!(tracker.active(), InputFamily::PlayStation);
    }

    #[test]
    fn trigger_below_threshold_is_ignored_and_above_threshold_switches() {
        let mut tracker = ActiveInputTracker::new(InputFamily::Xbox);
        assert_eq!(
            tracker.observe_pad(0, InputFamily::PlayStation, PadState::default(), 0),
            None
        );
        for level in [0.1, 0.29, TRIGGER_THRESHOLD] {
            let low = PadState {
                right_trigger: level,
                ..Default::default()
            };
            assert_eq!(
                tracker.observe_pad(0, InputFamily::PlayStation, low, 10_000),
                None
            );
        }
        assert_eq!(tracker.active(), InputFamily::Xbox);

        let pulled = PadState {
            right_trigger: 0.31,
            ..Default::default()
        };
        assert_eq!(
            tracker.observe_pad(0, InputFamily::PlayStation, pulled, 20_000),
            Some(Transition {
                from: InputFamily::Xbox,
                to: InputFamily::PlayStation,
                trigger: InputTrigger::Trigger,
            })
        );
        assert_eq!(tracker.active(), InputFamily::PlayStation);
    }

    #[test]
    fn mouse_jitter_is_ignored_and_intentional_motion_switches() {
        let mut tracker = ActiveInputTracker::new(InputFamily::Xbox);
        let base = MouseState {
            position_x: 100,
            position_y: 200,
            ..Default::default()
        };
        // First sample establishes baseline.
        assert_eq!(tracker.observe_mouse(base, 0), None);

        // 1–2 counts of jitter around the anchor (100, 200) must not switch.
        for (i, (x, y)) in [(101, 200), (102, 200), (100, 201), (98, 202), (102, 198)]
            .into_iter()
            .enumerate()
        {
            let jitter = MouseState {
                position_x: x,
                position_y: y,
                ..base
            };
            assert_eq!(
                tracker.observe_mouse(jitter, (i as u64 + 1) * 10_000),
                None,
                "jitter to ({x}, {y}) must not switch"
            );
        }
        assert_eq!(tracker.active(), InputFamily::Xbox);

        // Intentional motion (>= 3 counts from anchor) switches to KeyboardMouse.
        let moved = MouseState {
            position_x: 103,
            position_y: 200,
            ..base
        };
        assert_eq!(
            tracker.observe_mouse(moved, 60_000),
            Some(Transition {
                from: InputFamily::Xbox,
                to: InputFamily::KeyboardMouse,
                trigger: InputTrigger::MouseMotion,
            })
        );
        assert_eq!(tracker.active(), InputFamily::KeyboardMouse);
    }

    #[test]
    fn slow_intentional_mouse_motion_accumulates_across_polls_within_window() {
        let mut tracker = ActiveInputTracker::new(InputFamily::Xbox);
        let at = |x, y| MouseState {
            position_x: x,
            position_y: y,
            ..Default::default()
        };
        assert_eq!(tracker.observe_mouse(at(100, 100), 0), None);
        // 1 count every 20 ms: below per-poll threshold, but reaches 3 counts
        // within the 100 ms displacement window.
        assert_eq!(tracker.observe_mouse(at(101, 100), 20_000), None);
        assert_eq!(tracker.observe_mouse(at(102, 100), 40_000), None);
        assert_eq!(
            tracker.observe_mouse(at(103, 100), 60_000),
            Some(Transition {
                from: InputFamily::Xbox,
                to: InputFamily::KeyboardMouse,
                trigger: InputTrigger::MouseMotion,
            })
        );
        assert_eq!(tracker.active(), InputFamily::KeyboardMouse);
    }

    #[test]
    fn ultra_slow_mouse_drift_reanchors_every_window_without_switching() {
        let mut tracker = ActiveInputTracker::new(InputFamily::Xbox);
        let at = |x| MouseState {
            position_x: x,
            ..Default::default()
        };
        assert_eq!(tracker.observe_mouse(at(0), 0), None);
        // 1 count every 120 ms (> 100 ms window) re-anchors each time and never switches.
        for step in 1..=10 {
            assert_eq!(
                tracker.observe_mouse(at(step), step as u64 * 120_000),
                None
            );
        }
        assert_eq!(tracker.active(), InputFamily::Xbox);
    }

    #[test]
    fn scripted_keys_are_excluded_and_focus_regain_baselines_held_keys() {
        let mut tracker = ActiveInputTracker::new(InputFamily::PlayStation);
        assert_eq!(tracker.observe_keys(&[], &[], 0), None);

        // Scripted ENTER (VICTORY_KEYS / VICTORY_AUTO_ACCEPT_SECS) must not switch.
        assert_eq!(tracker.observe_keys(&[key(0x0D)], &[0x0D], 50_000), None);
        assert_eq!(tracker.active(), InputFamily::PlayStation);

        // Window loses focus -> keyboard baseline cleared.
        tracker.forget_keys();

        // Focus regained while W is held (e.g. Cmd-Tab): establishes baseline, no switch.
        assert_eq!(tracker.observe_keys(&[key(b'W')], &[], 100_000), None);
        assert_eq!(tracker.active(), InputFamily::PlayStation);

        // Still holding W: no switch.
        assert_eq!(tracker.observe_keys(&[key(b'W')], &[], 120_000), None);
        assert_eq!(tracker.active(), InputFamily::PlayStation);

        // New key D pressed after focus regain switches to KeyboardMouse.
        assert_eq!(
            tracker.observe_keys(&[key(b'W'), key(b'D')], &[], 140_000),
            Some(Transition {
                from: InputFamily::PlayStation,
                to: InputFamily::KeyboardMouse,
                trigger: InputTrigger::Key,
            })
        );
    }

    #[test]
    fn second_device_of_same_family_changes_nothing() {
        let mut tracker = ActiveInputTracker::new(InputFamily::Xbox);
        // Baseline two Xbox pads.
        assert_eq!(
            tracker.observe_pad(0, InputFamily::Xbox, PadState::default(), 0),
            None
        );
        assert_eq!(
            tracker.observe_pad(1, InputFamily::Xbox, PadState::default(), 0),
            None
        );
        let press_a = PadState {
            buttons: A,
            ..Default::default()
        };
        // Pressing on pad 1 while Xbox is already active produces no transition.
        assert_eq!(
            tracker.observe_pad(1, InputFamily::Xbox, press_a, 10_000),
            None
        );
        assert_eq!(tracker.active(), InputFamily::Xbox);

        // Because no transition occurred, hysteresis was NOT armed: an immediate
        // PlayStation press at t=20_000 succeeds without waiting 300 ms.
        assert_eq!(
            tracker.observe_pad(2, InputFamily::PlayStation, PadState::default(), 10_000),
            None
        );
        assert_eq!(
            tracker.observe_pad(2, InputFamily::PlayStation, press_a, 20_000),
            Some(Transition {
                from: InputFamily::Xbox,
                to: InputFamily::PlayStation,
                trigger: InputTrigger::Button,
            })
        );
    }

    #[test]
    fn hysteresis_blocks_rapid_flapping_and_allows_switch_at_300ms() {
        let mut tracker = ActiveInputTracker::new(InputFamily::Xbox);
        // Baseline pad 0 (PlayStation) and keyboard.
        assert_eq!(
            tracker.observe_pad(0, InputFamily::PlayStation, PadState::default(), 0),
            None
        );
        assert_eq!(tracker.observe_keys(&[], &[], 0), None);

        // Switch Xbox -> PlayStation at t = 100_000 µs.
        let press_a = PadState {
            buttons: A,
            ..Default::default()
        };
        assert_eq!(
            tracker.observe_pad(0, InputFamily::PlayStation, press_a, 100_000),
            Some(Transition {
                from: InputFamily::Xbox,
                to: InputFamily::PlayStation,
                trigger: InputTrigger::Button,
            })
        );

        // Keyboard key press 299 ms later (399_000 µs) is blocked by hysteresis.
        assert_eq!(tracker.observe_keys(&[key(b'W')], &[], 399_000), None);
        assert_eq!(tracker.active(), InputFamily::PlayStation);

        // Keyboard key press at exactly +300 ms (400_000 µs) is allowed.
        assert_eq!(
            tracker.observe_keys(&[key(b'W'), key(b'D')], &[], 400_000),
            Some(Transition {
                from: InputFamily::PlayStation,
                to: InputFamily::KeyboardMouse,
                trigger: InputTrigger::Key,
            })
        );
        assert_eq!(tracker.active(), InputFamily::KeyboardMouse);

        // Immediate switch back to PlayStation 100 ms later (500_000 µs) is blocked.
        let press_b = PadState {
            buttons: B,
            ..Default::default()
        };
        assert_eq!(
            tracker.observe_pad(0, InputFamily::PlayStation, press_b, 500_000),
            None
        );
        assert_eq!(tracker.active(), InputFamily::KeyboardMouse);

        // Switch back at +300 ms (700_000 µs) succeeds.
        assert_eq!(
            tracker.observe_pad(0, InputFamily::PlayStation, press_a, 700_000),
            Some(Transition {
                from: InputFamily::KeyboardMouse,
                to: InputFamily::PlayStation,
                trigger: InputTrigger::Button,
            })
        );
        assert_eq!(tracker.active(), InputFamily::PlayStation);
    }

    #[test]
    fn forced_and_off_modes_control_prompt_slot_without_live_switches() {
        let press_a = PadState {
            buttons: A,
            ..Default::default()
        };
        let click = MouseState {
            buttons: MOUSE_LEFT,
            ..Default::default()
        };
        let families = [
            InputFamily::PlayStation,
            InputFamily::Xbox,
            InputFamily::Xbox,
            InputFamily::Xbox,
        ];

        for (mode, expected) in [
            (PromptMode::Off, None),
            (PromptMode::Forced(InputFamily::Xbox), Some(InputFamily::Xbox)),
            (
                PromptMode::Forced(InputFamily::PlayStation),
                Some(InputFamily::PlayStation),
            ),
            (
                PromptMode::Forced(InputFamily::KeyboardMouse),
                Some(InputFamily::KeyboardMouse),
            ),
        ] {
            let slot = PromptSlot::new(mode.initial_family());
            let mut state = ActiveInputState::new(mode, false);
            assert_eq!(slot.load(), expected);
            assert_eq!(
                state.observe_sample(
                    &slot,
                    &[Some(PadState::default()), None, None, None],
                    &[true, false, false, false],
                    &families,
                    &[],
                    &[],
                    true,
                    Some(MouseState::default()),
                    0,
                ),
                None
            );
            assert_eq!(
                state.observe_sample(
                    &slot,
                    &[Some(press_a), None, None, None],
                    &[true, false, false, false],
                    &families,
                    &[key(b'W')],
                    &[],
                    true,
                    Some(click),
                    500_000,
                ),
                None
            );
            assert_eq!(slot.load(), expected);
            assert_eq!(state.transition_count(), 0);
        }
    }
}
