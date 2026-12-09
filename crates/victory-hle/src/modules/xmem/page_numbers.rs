//! Opaque page numbers stored by titles in 21 bits after shifting right four.
use std::collections::BTreeMap;

const FIRST: usize = 0x10_0000;
const LIMIT: usize = 1 << 25;
pub(super) const FRAMES: usize = 16;
pub(super) const MAX_PAGES: usize = (LIMIT - FIRST) / FRAMES;

pub(crate) struct PageNumbers {
    next: usize,
    // Disjoint half-open ranges, coalesced on release.
    free: BTreeMap<usize, usize>,
}

impl Default for PageNumbers {
    fn default() -> Self {
        Self {
            next: FIRST,
            free: BTreeMap::new(),
        }
    }
}

impl PageNumbers {
    pub(crate) fn take(&mut self, pages: usize) -> Option<usize> {
        if !(1..=MAX_PAGES).contains(&pages) {
            return None;
        }
        let len = pages * FRAMES;
        if len <= LIMIT - self.next {
            let start = self.next;
            self.next += len;
            return Some(start);
        }
        if self.next != LIMIT {
            self.release_run(self.next, LIMIT);
            self.next = LIMIT;
        }
        let (&start, &end) = self
            .free
            .iter()
            .find(|(start, end)| **end - **start >= len)?;
        self.free.remove(&start);
        if start + len < end {
            self.free.insert(start + len, end);
        }
        Some(start)
    }

    pub(crate) fn release(&mut self, page: usize) {
        self.release_run(page, page + FRAMES);
    }

    fn release_run(&mut self, mut start: usize, mut end: usize) {
        if let Some((&prev, &stop)) = self.free.range(..start).next_back()
            && stop == start
        {
            self.free.remove(&prev);
            start = prev;
        }
        if let Some(next) = self.free.remove(&end) {
            end = next;
        }
        self.free.insert(start, end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhausted_numbers_coalesce_and_split_without_overwriting_live_pages() {
        let mut numbers = PageNumbers::default();
        assert_eq!(numbers.take((LIMIT - FIRST) / FRAMES - 1), Some(FIRST));
        let last = LIMIT - FRAMES;
        numbers.release(last - FRAMES);
        // Two pages fit only by joining the freed page to the unused tail.
        assert_eq!(numbers.take(2), Some(last - FRAMES));
        assert_eq!(numbers.take(1), None);
        assert_eq!((last >> 4 & 0x1f_ffff) << 4, last);
        for i in [0, 2, 4, 3, 1] {
            numbers.release(FIRST + i * FRAMES);
        }
        assert_eq!(numbers.take(3), Some(FIRST));
        assert_eq!(numbers.take(3), None);
        assert_eq!(numbers.take(2), Some(FIRST + 3 * FRAMES));
        assert_eq!(numbers.take(1), None);
    }

    #[test]
    fn fragmented_reuse_matches_a_page_by_page_allocator() {
        const N: usize = 256;
        let mut numbers = PageNumbers::default();
        numbers.take(MAX_PAGES).unwrap();
        let mut live = [true; N];
        let mut seed = 12345u32;
        for _ in 0..4000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if seed & 3 != 0 {
                let i = ((seed >> 8) as usize) % N;
                if live[i] {
                    numbers.release(FIRST + i * FRAMES);
                    live[i] = false;
                }
            } else {
                let count = (seed >> 15) as usize % 7 + 1;
                let free = live
                    .windows(count)
                    .position(|run| run.iter().all(|&used| !used));
                assert_eq!(numbers.take(count), free.map(|i| FIRST + i * FRAMES));
                if let Some(i) = free {
                    live[i..i + count].fill(true);
                }
            }
        }
    }

    #[test]
    fn normal_numbers_stay_monotonic_and_invalid_requests_consume_nothing() {
        let mut numbers = PageNumbers::default();
        assert_eq!(numbers.take(2), Some(FIRST));
        numbers.release(FIRST);
        assert_eq!(numbers.take(0), None);
        assert_eq!(numbers.take(usize::MAX), None);
        assert_eq!(numbers.take((LIMIT - FIRST) / FRAMES + 1), None);
        assert_eq!(numbers.take(1), Some(FIRST + 2 * FRAMES));
    }
}
