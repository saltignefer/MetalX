//! One tracing setup for every binary.
//!
//! Filter with `VICTORY_LOG` (falls back to `RUST_LOG`), e.g.
//! `VICTORY_LOG=victory_loader=trace,info`. Debug and trace output exist
//! only in builds with the `diagnostics` feature; a plain release build
//! logs info and above whatever the filter asks for.

use std::ffi::OsStr;
use std::io::IsTerminal;

use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

fn ansi_enabled(no_color: Option<&OsStr>, is_tty: bool) -> bool {
    is_tty && no_color.is_none_or(OsStr::is_empty)
}

pub fn init(default_level: &str) {
    let filter = std::env::var("VICTORY_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(default_level));
    let _ = tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_ansi(ansi_enabled(
                    std::env::var_os("NO_COLOR").as_deref(),
                    std::io::stderr().is_terminal(),
                ))
                .with_target(true)
                .with_writer(std::io::stderr),
        )
        .try_init();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ansi_requires_a_terminal_and_no_color_opt_out() {
        assert!(ansi_enabled(None, true));
        assert!(ansi_enabled(Some(OsStr::new("")), true));
        assert!(!ansi_enabled(Some(OsStr::new("1")), true));
        assert!(!ansi_enabled(Some(OsStr::new("0")), true));
        assert!(!ansi_enabled(None, false));
    }
}
