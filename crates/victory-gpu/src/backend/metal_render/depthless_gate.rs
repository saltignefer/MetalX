//! `VICTORY_METAL_ENCODE_REST_FAST=1` (opt-in, W12-143): a pipeline whose
//! depthless twin can never stand in stops asking for it.
//!
//! A draw that leaves its bound depth-stencil untouched asks for its
//! pipeline's depthless twin (`request_depthless`) until the twin is set
//! (`MetalGraphics::wants_depthless`). A twin that was built but does not
//! encode as its pipeline does (`depthless_twin_fits`), or whose build was
//! refused, is never set, so before this gate every later draw of that
//! pipeline asked again: two mutexes, a `HashMap` probe and a fresh variant
//! per draw, forever.
//!
//! Both outcomes are final. The PSO cache never evicts an entry and hands
//! back a completed `Ok` or `Refused` as is (only `QueueFull` and a
//! retryable `CompilerService` build again), and the fit compares fields
//! fixed when the two pipelines were made. One pipeline has one twin: the
//! twin's variant is the pipeline's own with depth and stencil formats
//! cleared. So a settled gate skips only calls that would have changed
//! nothing. A pending or retryable build never settles it.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// `VICTORY_METAL_ENCODE_REST_FAST=1`.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("VICTORY_METAL_ENCODE_REST_FAST").ok().as_deref());
        if on {
            tracing::info!("Metal depthless twin requests stop once final (VICTORY_METAL_ENCODE_REST_FAST)");
        }
        on
    })
}

pub(crate) fn parse(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim() == "1")
}

/// What one depthless request saw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TwinOutcome {
    /// Built and fits: it was set, so `wants_depthless` stops the requests.
    Accepted,
    /// Built and does not fit: final.
    Rejected,
    /// The build was refused: final.
    Refused,
    /// Pending, queue full, a retryable compiler service failure, or no
    /// guest pipeline entry: ask again.
    Retry,
}

/// Whether `outcome` ends the requests of its pipeline.
pub(crate) fn settles(outcome: TwinOutcome) -> bool {
    matches!(outcome, TwinOutcome::Rejected | TwinOutcome::Refused)
}

/// One pipeline's gate: settled once its twin request reached a final
/// outcome that sets no twin.
#[derive(Debug, Default)]
pub(crate) struct DepthlessGate {
    settled: AtomicBool,
}

static SKIPPED: AtomicU64 = AtomicU64::new(0);
static SETTLED: AtomicU64 = AtomicU64::new(0);

impl DepthlessGate {
    /// Whether this request may be skipped (`fast` the switch).
    pub(crate) fn skip(&self, fast: bool) -> bool {
        let skip = fast && self.settled.load(Relaxed);
        if skip {
            SKIPPED.fetch_add(1, Relaxed);
        }
        skip
    }

    /// Notes a request's outcome.
    pub(crate) fn note(&self, fast: bool, outcome: TwinOutcome) {
        if fast && settles(outcome) && !self.settled.swap(true, Relaxed) {
            let settled = SETTLED.fetch_add(1, Relaxed) + 1;
            if settled.is_power_of_two() {
                tracing::info!(settled, skipped = SKIPPED.load(Relaxed), ?outcome, "Metal depthless twin requests settled (VICTORY_METAL_ENCODE_REST_FAST)");
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn is_settled(&self) -> bool {
        self.settled.load(Relaxed)
    }
}

#[cfg(test)]
#[path = "depthless_gate_tests.rs"]
mod tests;
