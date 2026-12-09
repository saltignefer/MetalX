//! The pages, and what several of them show the same way.

pub mod game;
pub mod library;
pub mod runners;
pub mod saves;
pub mod settings;
pub mod warmup;

use crate::app::{GameStatus, Launcher};
use crate::cache::Readiness;
use crate::jobs::{Kind, Run, State};
use crate::model::Route;
use crate::theme::{Palette, Tone};
use crate::widgets::pill;
use gpui::{AnyElement, Context, Div, Window};

pub fn render(
    this: &mut Launcher,
    t: &'static Palette,
    window: &mut Window,
    cx: &mut Context<Launcher>,
) -> AnyElement {
    match this.route.clone() {
        Route::Library => library::render(this, t, window, cx),
        Route::Game(id) => game::render(this, t, &id, window, cx),
        Route::Saves => saves::render(this, t, cx),
        Route::Warmup => warmup::render(this, t, cx),
        Route::Runners => runners::render(this, t, cx),
        Route::Settings(section) => settings::render(this, t, section, window, cx),
    }
}

/// A Warm run's fill: over the last full run's total while scanning, else over its own.
pub fn warm_percent(this: &Launcher, run: &Run) -> Option<u64> {
    let progress = run.progress()?;
    run.state()
        .active()
        .then(|| this.meter.prior_total(progress))
        .flatten()
        .map(|n| progress.done.saturating_mul(100) / n.max(1))
        .or_else(|| progress.percent())
        .map(|p| p.min(100))
}

/// What a running Play is doing, for the sidebar and the details page.
pub fn play_status(run: &Run) -> String {
    match run.state() {
        State::Starting => "Starting".into(),
        State::Stopping => "Stopping".into(),
        _ => format!(
            "Running · own window · {}",
            crate::format::clock(run.elapsed())
        ),
    }
}

/// Where a game's shaders stand, as a tone and a word.
pub fn shader_state(status: Option<&GameStatus>, warming: bool) -> (Tone, &'static str) {
    if warming {
        return (Tone::Accent, "Warming up…");
    }
    match status.map(|s| &s.readiness) {
        Some(Readiness::WarmReady { .. }) => (Tone::Success, "Shaders ready"),
        Some(Readiness::Stale { .. }) => (Tone::Warning, "Warm-up needed"),
        _ => (Tone::Neutral, "Never warmed up"),
    }
}

pub fn shader_pill(t: &Palette, status: Option<&GameStatus>, warming: bool) -> Div {
    let (tone, label) = shader_state(status, warming);
    pill(t, tone, label)
}

/// Whether `run` is a Warm of the game `id`.
pub fn warming(this: &Launcher, id: &str) -> bool {
    this.active_for(id)
        .is_some_and(|run| run.kind() == Kind::Warm)
        || this.pending.as_ref().is_some_and(|p| p.game == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_states_read_as_xsemu_words() {
        assert_eq!(
            shader_state(None, false),
            (Tone::Neutral, "Never warmed up")
        );
        assert_eq!(shader_state(None, true), (Tone::Accent, "Warming up…"));
    }
}
