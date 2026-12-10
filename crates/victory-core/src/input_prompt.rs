//! Lock-free active input device family for button prompts (E8).
//!
//! Lives in `victory-core` so `victory-hle` (`gameinput`) can update the active
//! prompt family and `victory-gpu` / UI code can read [`active_prompt_family`]
//! without taking any lock or introducing a crate dependency cycle.

use std::sync::atomic::{AtomicU8, Ordering};

/// Input device family used to select button prompt glyphs.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InputFamily {
    #[default]
    Xbox = 1,
    PlayStation = 2,
    KeyboardMouse = 3,
}

impl InputFamily {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Xbox => "xbox",
            Self::PlayStation => "playstation",
            Self::KeyboardMouse => "keyboard",
        }
    }

    const fn from_encoded(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Xbox),
            2 => Some(Self::PlayStation),
            3 => Some(Self::KeyboardMouse),
            _ => None,
        }
    }

    const fn encode(family: Option<Self>) -> u8 {
        match family {
            None => 0,
            Some(f) => f as u8,
        }
    }
}

/// Lock-free atomic cell holding the current prompt family (`Option<InputFamily>`).
pub struct PromptSlot(AtomicU8);

impl PromptSlot {
    pub const fn new(initial: Option<InputFamily>) -> Self {
        Self(AtomicU8::new(InputFamily::encode(initial)))
    }

    #[inline]
    pub fn load(&self) -> Option<InputFamily> {
        InputFamily::from_encoded(self.0.load(Ordering::Acquire))
    }

    #[inline]
    pub fn store(&self, family: Option<InputFamily>) {
        self.0.store(InputFamily::encode(family), Ordering::Release);
    }
}

static GLOBAL_ACTIVE_PROMPT: PromptSlot = PromptSlot::new(None);

/// Lock-free read of the current active input prompt family for graphics/UI code.
///
/// Returns `None` when `VICTORY_INPUT_PROMPTS` is off/unset, or `Some(family)`
/// when `auto` or a forced mode (`xbox`, `playstation`, `keyboard`) is active.
/// Never acquires a mutex.
#[inline]
pub fn active_prompt_family() -> Option<InputFamily> {
    GLOBAL_ACTIVE_PROMPT.load()
}

/// The process-wide lock-free prompt slot updated by `victory-hle`.
#[inline]
pub fn global_prompt_slot() -> &'static PromptSlot {
    &GLOBAL_ACTIVE_PROMPT
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_slot_round_trips_all_families_and_none() {
        let slot = PromptSlot::new(None);
        assert_eq!(slot.load(), None);
        for family in [
            InputFamily::Xbox,
            InputFamily::PlayStation,
            InputFamily::KeyboardMouse,
        ] {
            slot.store(Some(family));
            assert_eq!(slot.load(), Some(family));
        }
        slot.store(None);
        assert_eq!(slot.load(), None);
    }

    #[test]
    fn input_family_names_match_flag_values() {
        assert_eq!(InputFamily::Xbox.as_str(), "xbox");
        assert_eq!(InputFamily::PlayStation.as_str(), "playstation");
        assert_eq!(InputFamily::KeyboardMouse.as_str(), "keyboard");
    }
}
