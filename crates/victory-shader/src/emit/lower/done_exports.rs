//! The DONE exports of each block, sorted: the next one past an instruction is a binary
//! search, not a map lookup per remaining instruction of the block.

use crate::resource::Site;

/// Per block of `blocks`: the instruction indices of its DONE exports, ascending.
pub(super) fn by_block(blocks: usize, exports: impl IntoIterator<Item = (Site, bool)>) -> Vec<Vec<usize>> {
    let mut at = vec![Vec::new(); blocks];
    for ((b, i), done) in exports {
        if done && let Some(sites) = at.get_mut(b) {
            sites.push(i);
        }
    }
    for sites in &mut at {
        sites.sort_unstable();
    }
    at
}

/// The first DONE export of block `b` past `after` (from the top for `None`) and before
/// `end`.
pub(super) fn next(at: &[Vec<usize>], b: usize, after: Option<usize>, end: usize) -> Option<usize> {
    let sites = at.get(b)?;
    let from = after.map_or(0, |i| sites.partition_point(|&j| j <= i));
    sites.get(from).copied().filter(|&j| j < end)
}

#[cfg(test)]
mod tests {
    use crate::fxhash::FxHashMap;

    use super::*;

    /// The scan it replaces: each instruction after `after` up to `end`, looked up.
    fn scan(exports: &FxHashMap<Site, bool>, b: usize, after: Option<usize>, end: usize) -> Option<usize> {
        (after.map_or(0, |i| i + 1)..end).find(|&j| exports.get(&(b, j)).copied().unwrap_or(false))
    }

    #[test]
    fn the_next_done_export_is_the_one_the_scan_finds() {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut random = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        for _ in 0..200 {
            let blocks = 1 + random(6);
            let mut exports = FxHashMap::default();
            for _ in 0..random(24) {
                // sites past the last block are never asked about
                exports.insert((random(blocks + 1), random(40)), random(3) != 0);
            }
            let at = by_block(blocks, exports.iter().map(|(&s, &d)| (s, d)));
            for b in 0..blocks {
                for end in [0, 1, 7, 20, 40, 41] {
                    let mut afters = vec![None];
                    afters.extend((0..42).map(Some));
                    for after in afters {
                        assert_eq!(
                            next(&at, b, after, end),
                            scan(&exports, b, after, end),
                            "{exports:?} block {b} after {after:?} end {end}"
                        );
                    }
                }
            }
        }
    }
}
