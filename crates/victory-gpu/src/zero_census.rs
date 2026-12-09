//! Counts answers that hand the title a zero, an empty result or a refusal
//! without an error anyone would see. Each site logs its first event, then
//! its running total at most once every ten seconds (about 100 frames on
//! the route), as `zero census` lines with a `site` field.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

const EVERY_MS: u64 = 10_000;

pub struct ZeroCensus {
    count: AtomicU64,
    /// Milliseconds since [`clock`]'s start at the last logged event, plus
    /// one (0: never logged).
    logged_ms: AtomicU64,
}

impl ZeroCensus {
    pub const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            logged_ms: AtomicU64::new(0),
        }
    }

    /// Counts one event. `Some(total)` when this one is to be logged.
    pub fn note(&self) -> Option<u64> {
        self.note_at(clock())
    }

    fn note_at(&self, now_ms: u64) -> Option<u64> {
        let total = self.count.fetch_add(1, Ordering::Relaxed) + 1;
        let last = self.logged_ms.load(Ordering::Relaxed);
        let due = last == 0 || now_ms + 1 >= last + EVERY_MS;
        (due && self
            .logged_ms
            .compare_exchange(last, now_ms + 1, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok())
        .then_some(total)
    }
}

impl Default for ZeroCensus {
    fn default() -> Self {
        Self::new()
    }
}

fn clock() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_event_then_one_line_per_interval() {
        let c = ZeroCensus::new();
        assert_eq!(c.note_at(0), Some(1));
        assert_eq!(c.note_at(5), None);
        assert_eq!(c.note_at(EVERY_MS - 1), None);
        assert_eq!(c.note_at(EVERY_MS), Some(4));
        assert_eq!(c.note_at(EVERY_MS + 1), None);
        assert_eq!(c.note_at(3 * EVERY_MS), Some(6));
    }
}
