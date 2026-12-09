//! Lane facts lowering asks for over and over: the per-lane branches with their regions, the
//! blocks every lane runs, and whether masks are held as lane-constant sets.
//!
//! A [`LaneFacts`] makes each on first ask and borrows its [`Structured`] while it lives: one
//! lowering ([`super::lower_in_mode`], its phi and bank reruns included) shares one. Nothing is
//! kept in the `Structured` itself, so one changed or cloned later (a latch moved to
//! [`Structured::host_wide`]) has its facts made anew.

use std::cell::OnceCell;

use crate::structure::{Atom, LaneExit, Structured};

/// Lane branches with their regions ([`lane_regions`]).
type Regions = Vec<(usize, Vec<bool>)>;

pub(super) struct LaneFacts<'s> {
    st: &'s Structured,
    regions: OnceCell<Option<Regions>>,
    all: OnceCell<Option<Vec<bool>>>,
    constant_masks: OnceCell<bool>,
}

impl<'s> LaneFacts<'s> {
    pub(super) fn new(st: &'s Structured) -> Self {
        LaneFacts {
            st,
            regions: OnceCell::new(),
            all: OnceCell::new(),
            constant_masks: OnceCell::new(),
        }
    }

    /// [`lane_regions`].
    pub(super) fn regions(&self) -> Option<&[(usize, Vec<bool>)]> {
        self.regions.get_or_init(|| lane_regions(self.st)).as_deref()
    }

    /// Per IR block: every lane of the wave that started the program runs it – no per-lane
    /// branch separates it from the entry (it lies in no lane branch's region). None with an
    /// indirect exit (not followed).
    pub(super) fn all_lane_blocks(&self) -> Option<&[bool]> {
        self.all
            .get_or_init(|| {
                let mut all = vec![true; self.st.exits.len()];
                for (_, region) in self.regions()? {
                    for (every, &some) in all.iter_mut().zip(region) {
                        *every &= !some;
                    }
                }
                Some(all)
            })
            .as_deref()
    }

    /// [`super::lane_constant_masks`].
    pub(super) fn constant_masks(&self) -> bool {
        *self.constant_masks.get_or_init(|| super::lane_constant_masks(self.st))
    }
}

/// A lowering's [`LaneFacts`]: shared by the runs of one [`super::lower_in_mode`], or a test's
/// own.
pub(super) enum Lanes<'s> {
    Shared(&'s LaneFacts<'s>),
    #[cfg(test)]
    Own(LaneFacts<'s>),
}

impl<'s> std::ops::Deref for Lanes<'s> {
    type Target = LaneFacts<'s>;

    fn deref(&self) -> &LaneFacts<'s> {
        match self {
            Lanes::Shared(facts) => facts,
            #[cfg(test)]
            Lanes::Own(facts) => facts,
        }
    }
}

/// Every per-lane branch (by its block) with its region: the blocks reachable from it that do
/// not post-dominate it, which only some lanes run. Not the branches the wave takes together
/// ([`Structured::wide`]), nor those on scalar conditions. None with an indirect exit.
pub(super) fn lane_regions(st: &Structured) -> Option<Regions> {
    let n = st.exits.len();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b].push(t),
            LaneExit::Branch { taken, not_taken, .. } => {
                succ[b].push(taken);
                succ[b].push(not_taken);
            }
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    // post-dominators (bitsets; a virtual exit after every End)
    let words = n.div_ceil(64);
    let full = vec![u64::MAX; words];
    let mut pdom: Vec<Vec<u64>> = (0..n).map(|b| if succ[b].is_empty() { let mut v = vec![0; words]; v[b / 64] |= 1 << (b % 64); v } else { full.clone() }).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if succ[b].is_empty() {
                continue;
            }
            let mut v = full.clone();
            for &t in &succ[b] {
                for w in 0..words {
                    v[w] &= pdom[t][w];
                }
            }
            v[b / 64] |= 1 << (b % 64);
            if v != pdom[b] {
                pdom[b] = v;
                changed = true;
            }
        }
    }
    let mut regions = Vec::new();
    for (d, e) in st.exits.iter().enumerate() {
        let LaneExit::Branch { when, .. } = *e else { continue };
        if st.wide.contains(&d) && !st.host_wide.contains(&d) || st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_))) {
            continue; // a wave-wide or uniform branch: all lanes go the same way
        }
        // blocks reachable from the lane branch that do not post-dominate it
        let mut seen = vec![false; n];
        let mut stack: Vec<usize> = succ[d].clone();
        while let Some(b) = stack.pop() {
            // A loop branch can itself run a different number of times in each half.
            if b == d && st.host_wide.contains(&d) {
                seen[b] = true;
                continue;
            }
            if seen[b] || pdom[d][b / 64] >> (b % 64) & 1 == 1 {
                continue;
            }
            seen[b] = true;
            stack.extend(succ[b].iter().copied());
        }
        regions.push((d, seen));
    }
    Some(regions)
}
