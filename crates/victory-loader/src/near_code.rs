//! Executable memory of ours within reach of a `jmp rel32` from title code, for the
//! trampolines that replace console-only instructions (`console_patch`).
//!
//! A `jmp rel32` reaches 2 GiB, and the title's DLLs can lie further than that from its exe
//! and from each other. One area made near the first site left every site out of its reach
//! to a fresh area, which then took the first one's place: sites in two modules far apart
//! made a new area each time they took turns. Here every area made is kept, a site takes
//! room from any area in its reach, and a new one is made near it only when none is.

/// Bytes per area.
pub(crate) const AREA: usize = 1 << 20;
/// Areas made at most (never freed): 16 MiB of executable memory.
pub(crate) const MAX_AREAS: usize = 16;
/// How far from a site an area's room may start: the 2 GiB of a `rel32`, less an area's length
/// so the room's far end is in reach too.
const REACH: u64 = (1 << 31) - AREA as u64;

/// Whether code at `at` and a site at `site` are within a `jmp rel32` of each other, with
/// room to spare for an area's length.
pub(crate) fn reaches(at: usize, site: usize) -> bool {
    (at as u64).abs_diff(site as u64) < REACH
}

/// The areas made so far: where each one's free room starts and where it ends.
pub(crate) struct Areas {
    areas: Vec<(usize, usize)>,
}

impl Areas {
    pub(crate) const fn new() -> Self {
        Self { areas: Vec::new() }
    }

    /// `n` bytes (rounded up to 16) for code near `site`: from the first area in reach that
    /// has the room, or else from a new area of [`AREA`] bytes that `make(site)` allocates
    /// (its base, or `None`). `None` when no area fits and none can be made (refused, out of
    /// reach, or [`MAX_AREAS`] made already).
    pub(crate) fn take(&mut self, site: usize, n: usize, make: impl FnOnce(usize) -> Option<usize>) -> Option<usize> {
        let n = n.checked_add(15)? & !15;
        if n > AREA {
            return None;
        }
        let fits = |&(next, end): &(usize, usize)| next + n <= end && reaches(next, site);
        let i = match self.areas.iter().position(fits) {
            Some(i) => i,
            None if self.areas.len() < MAX_AREAS => {
                let base = make(site).filter(|&base| reaches(base, site))?;
                self.areas.push((base, base + AREA));
                self.areas.len() - 1
            }
            None => return None,
        };
        let (next, _) = &mut self.areas[i];
        let at = *next;
        *next += n;
        Some(at)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.areas.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: usize = 1 << 30;

    #[test]
    fn sites_far_apart_keep_their_own_areas() {
        let mut areas = Areas::new();
        let exe = 0x1_4000_0000;
        let dll = exe + 8 * GIB;
        let made = std::cell::Cell::new(0);
        let make = |site: usize| {
            made.set(made.get() + 1);
            Some(site + AREA * 4)
        };
        let a = areas.take(exe, 100, make).unwrap();
        assert_eq!(a, exe + AREA * 4);
        let b = areas.take(dll, 100, make).unwrap();
        assert_eq!(b, dll + AREA * 4);
        // taking turns: each goes back to its own area, nothing new is made
        assert_eq!(areas.take(exe + 0x1000, 20, make), Some(a + 112));
        assert_eq!(areas.take(dll + 0x1000, 20, make), Some(b + 112));
        assert_eq!((made.get(), areas.len()), (2, 2));
        // a site near both areas' windows takes from the first in reach
        let never = |_| -> Option<usize> { panic!("an area in reach was not used") };
        assert_eq!(areas.take(exe + GIB, 16, never), Some(a + 144));
    }

    #[test]
    fn a_full_area_gets_a_neighbour_and_the_count_is_capped() {
        let mut areas = Areas::new();
        let site = 0x7ff0_0000_0000;
        let mut next = site + AREA;
        let mut make = |_: usize| {
            let base = next;
            next += AREA;
            Some(base)
        };
        assert_eq!(areas.take(site, AREA, &mut make), Some(site + AREA));
        assert_eq!(areas.take(site, 1, &mut make), Some(site + 2 * AREA));
        assert_eq!(areas.len(), 2);
        for _ in 2..MAX_AREAS {
            assert!(areas.take(site, AREA, &mut make).is_some());
        }
        assert_eq!(areas.len(), MAX_AREAS);
        // every area is full: the site is left to the emulation
        assert_eq!(areas.take(site, AREA, |_| Some(0x1000)), None);
        // the second area still has room for small code
        assert_eq!(areas.take(site, 16, |_| None), Some(site + 2 * AREA + 16));
    }

    #[test]
    fn refusals_and_out_of_reach_memory_make_no_area() {
        let mut areas = Areas::new();
        let site = 0x1_4000_0000;
        assert_eq!(areas.take(site, 64, |_| None), None);
        assert_eq!(areas.take(site, 64, |s| Some(s + 4 * GIB)), None);
        assert_eq!(areas.take(site, AREA + 1, |s| Some(s + AREA)), None);
        assert_eq!(areas.take(site, usize::MAX, |s| Some(s + AREA)), None);
        assert_eq!(areas.len(), 0);
        assert!(reaches(site + 2 * GIB - 2 * AREA, site));
        assert!(!reaches(site + 2 * GIB - AREA, site));
        assert!(reaches(site - (2 * GIB - 2 * AREA), site));
        assert!(!reaches(site - 2 * GIB, site));
    }
}
