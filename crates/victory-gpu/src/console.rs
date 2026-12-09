//! Which console the title runs on. Titles pick settings (resolution,
//! memory budgets) by it, so the user chooses; Series X unless told.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

const GIB: usize = 1 << 30;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Console {
    #[default]
    SeriesX,
    SeriesS,
}

impl Console {
    pub const fn pipe_config(self) -> victory_formats::texture::PipeConfig {
        use victory_formats::texture::PipeConfig;
        match self {
            Self::SeriesX => PipeConfig::SeriesX,
            Self::SeriesS => PipeConfig::SeriesS,
        }
    }

    /// Title memory in bytes: (GPU-optimal, standard). Series X in the
    /// advanced configuration; Series S has one range, counted as standard
    /// (7,776 MiB, the published console-mode figure).
    // shortcut: later system updates gave Series S titles more (amount not
    // published here); the title sizes nothing from this figure
    // (it goes by the device type), so update it if a title does.
    pub const fn title_memory(self) -> (usize, usize) {
        match self {
            Console::SeriesX => (10 * GIB, 7 * GIB / 2),
            Console::SeriesS => (0, 7_776 << 20),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Console::SeriesX => "Xbox Series X",
            Console::SeriesS => "Xbox Series S",
        }
    }
}

static SERIES_S: AtomicBool = AtomicBool::new(false);

/// Set before the title starts.
pub fn set(console: Console) {
    SERIES_S.store(console == Console::SeriesS, Ordering::Relaxed);
}

pub fn current() -> Console {
    if SERIES_S.load(Ordering::Relaxed) {
        Console::SeriesS
    } else {
        Console::SeriesX
    }
}

/// What became of `VICTORY_SCENE_SCALE` (the loader's patch): a note for the
/// log and the scene's fraction of the output (2/3 when stock).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneScale {
    pub note: &'static str,
    pub value: f32,
}

static SCENE_SCALE: OnceLock<SceneScale> = OnceLock::new();

/// Set before the title starts, for the first 3D frame's log line.
pub fn note_scene_scale(note: &'static str, value: f32) {
    let _ = SCENE_SCALE.set(SceneScale { note, value });
}

/// The note from [`note_scene_scale`]; stock 2/3 without one.
pub fn scene_scale() -> SceneScale {
    SCENE_SCALE.get().copied().unwrap_or(SceneScale { note: "unset", value: 2.0 / 3.0 })
}
