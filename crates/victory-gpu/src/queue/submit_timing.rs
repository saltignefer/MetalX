//! Short, opt-in timelines for locating gaps between native presents.
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub(super) struct Timeline {
    start: Instant,
    unix_ns: u64,
    rows: Vec<[u64; 7]>,
    last_flush: Instant,
}

impl Timeline {
    pub(super) fn new() -> Self {
        let start = Instant::now();
        Self {
            start,
            unix_ns: SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos() as u64,
            rows: Vec::with_capacity(128),
            last_flush: start,
        }
    }

    pub(super) fn record(&mut self, points: [Instant; 5], empty: bool, kind: u8) {
        let [start, locked, received, handled, end] = points;
        self.rows.push([
            (start - self.start).as_nanos() as u64,
            (locked - start).as_nanos() as u64,
            (received - locked).as_nanos() as u64,
            (handled - received).as_nanos() as u64,
            (end - handled).as_nanos() as u64,
            u64::from(empty),
            u64::from(kind),
        ]);
        if self.rows.len() >= 128 || end - self.last_flush >= Duration::from_millis(100) {
            self.flush();
            self.last_flush = end;
        }
    }

    pub(super) fn flush(&mut self) {
        if !self.rows.is_empty() {
            tracing::info!(origin_ns = self.unix_ns, rows = ?self.rows, "Metal submit timeline");
            self.rows.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_receive_lock_wait_handling_and_housekeeping_without_overlap() {
        let mut trace = Timeline::new();
        let points = [3, 10, 2030, 2110, 2150].map(|us| trace.start + Duration::from_micros(us));
        trace.record(points, true, 1);
        assert_eq!(trace.rows, [[3000, 7000, 2020000, 80000, 40000, 1, 1]]);
    }
}
