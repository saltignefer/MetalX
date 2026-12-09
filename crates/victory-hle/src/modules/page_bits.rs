//! One bit per 64 KiB physical page of a section, for `xmem`'s lean page
//! mappings (`VICTORY_REMAP_LEAN=1`): set once a view of ours has committed
//! the page. A section page committed through any view stays committed for
//! all of them, and the bits live and die with the section, so a page
//! number used again in a new section starts clear. Kept apart from `xmem`
//! (Windows only) so its tests run everywhere.

#[cfg(all(test, not(windows)))]
#[path = "xmem/page_numbers.rs"]
mod page_numbers;

use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) struct PageBits(Box<[AtomicU64]>);

impl PageBits {
    pub(crate) fn new(pages: usize) -> Self {
        Self((0..pages.div_ceil(64)).map(|_| AtomicU64::new(0)).collect())
    }

    /// Whether page `first` and the `n - 1` after it are all set; a page
    /// past the end never is.
    pub(crate) fn all(&self, first: usize, n: usize) -> bool {
        (first..first + n).all(|i| {
            self.0
                .get(i / 64)
                .is_some_and(|w| w.load(Ordering::Relaxed) & 1 << (i % 64) != 0)
        })
    }

    /// Sets page `first` and the `n - 1` after it (those inside).
    pub(crate) fn set(&self, first: usize, n: usize) {
        for i in first..first + n {
            if let Some(w) = self.0.get(i / 64) {
                w.fetch_or(1 << (i % 64), Ordering::Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PageBits;

    #[test]
    fn a_section_notes_the_pages_committed_through_it() {
        // 130 pages: three words of bits, the last one partly used
        let bits = PageBits::new(130);
        assert!(!bits.all(0, 1));
        bits.set(62, 4); // 62..66, across the first word's end
        assert!(bits.all(62, 4));
        assert!(bits.all(63, 3));
        assert!(!bits.all(61, 2), "61 was not");
        assert!(!bits.all(62, 5), "66 was not");
        bits.set(127, 3); // the last three
        assert!(bits.all(127, 3));
        assert!(!bits.all(127, 4), "past the end is never committed");
        // past the last word is ignored and never set
        bits.set(190, 4);
        assert!(bits.all(190, 2));
        assert!(!bits.all(190, 3));
        // a new section of the same pages starts clear
        assert!(!PageBits::new(130).all(62, 1));
    }
}
