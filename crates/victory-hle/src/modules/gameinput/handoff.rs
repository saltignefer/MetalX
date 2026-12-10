#[cfg(any(windows, test))]
use std::path::PathBuf;

use super::{A, PadState};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(super) enum Signal {
    #[default]
    Startup,
    Gameplay,
    SkipVerified,
}

#[cfg(any(windows, test))]
pub(super) struct Files {
    dir: PathBuf,
    signal: Signal,
}

#[cfg(any(windows, test))]
impl Files {
    pub(super) fn new(dir: PathBuf) -> Self {
        tracing::info!(dir = %dir.display(), "GameInput handoff enabled");
        Self {
            dir,
            signal: Signal::Startup,
        }
    }

    pub(super) fn poll(&mut self, gameplay_started: bool) -> Signal {
        if self.signal == Signal::Startup && gameplay_started {
            self.signal = Signal::Gameplay;
        }
        if self.signal == Signal::Gameplay && self.dir.join("skip-verified").is_file() {
            self.signal = Signal::SkipVerified;
        }
        self.signal
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Phase {
    #[default]
    Startup,
    Neutral,
    AwaitPrompt,
    Press,
    Release,
    Done,
}

impl Phase {
    pub(super) fn signal(&mut self, signal: Signal) {
        match (*self, signal) {
            (Self::Startup, Signal::Gameplay | Signal::SkipVerified) => {
                *self = Self::Neutral;
                tracing::info!("GameInput handoff stopped auto-accept");
            }
            (Self::AwaitPrompt, Signal::SkipVerified) => {
                *self = Self::Press;
                tracing::info!("GameInput handoff received verified Skip");
            }
            _ => {}
        }
    }

    pub(super) fn apply(self, pad: &mut PadState) -> Option<Self> {
        match self {
            Self::Startup | Self::Done => return None,
            Self::Press => pad.buttons |= A,
            _ => pad.buttons &= !A,
        }
        (self != Self::AwaitPrompt).then_some(self)
    }

    pub(super) fn observed(&mut self, snapshot: Self) {
        if *self != snapshot {
            return;
        }
        *self = match snapshot {
            Self::Neutral => {
                tracing::info!("GameInput handoff guest read neutral A");
                Self::AwaitPrompt
            }
            Self::Press => {
                tracing::info!("GameInput handoff guest read A down");
                Self::Release
            }
            Self::Release => {
                tracing::info!("GameInput handoff guest read A up");
                Self::Done
            }
            _ => return,
        };
    }
}
