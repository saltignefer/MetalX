//! The CFG's shape for structured printing: reverse post-order, dominators, back edges, loop
//! headers and merge blocks, as Ramsey's "Beyond Relooper" (ICFP 2022) needs them. MSL has
//! no `goto`, so an irreducible CFG has no form here (the lowering's CFGs are reducible).
//!
//! Every block is printed once, so the source is linear in the module. What grows is the
//! nesting: in the plain algorithm a block that a loop exits to sits inside the loop's
//! `while` (as its dominator's child), so each loop after a loop nested one level deeper.
//! Here such a block is a loop exit instead ([`Shape::exit`]): printed right after the
//! outermost loop it leaves, entered by a `break`. A block that only returns and is entered
//! once is not: it stays inside the loop, where its branch is.

use super::{Unsupported, unsupported};
use crate::emit::bitcode::{Module, Term};

pub(super) struct Shape {
    /// Each block's position in reverse post-order (`usize::MAX`: not reached).
    pub rpo: Vec<usize>,
    /// The reached blocks in reverse post-order (the entry first).
    pub order: Vec<usize>,
    /// Children in the print tree, in reverse post-order: the dominator tree, except that a
    /// loop exit is a child of the header of the outermost loop it leaves.
    pub children: Vec<Vec<usize>>,
    /// The target of a back edge.
    pub loop_header: Vec<bool>,
    /// Entered by jumps and printed after its parent's construct: two or more forward edges
    /// come in, or it is a loop exit.
    pub merge: Vec<bool>,
    /// Outside the loop its parent heads: printed after that loop, not inside it.
    pub exit: Vec<bool>,
    /// Each reached block's interval in a depth-first walk of the dominator tree (entry and
    /// exit times): `a` dominates `b` exactly when `a`'s interval holds `b`'s.
    dom_in: Vec<u32>,
    dom_out: Vec<u32>,
    /// The header of the innermost loop holding each block (itself for a header;
    /// `usize::MAX`: none), and the header of the loop around each header's.
    inner: Vec<usize>,
    outer: Vec<usize>,
}

impl Shape {
    /// Whether `from → to` is a back edge (to a loop header that dominates `from`).
    pub fn backward(&self, from: usize, to: usize) -> bool {
        self.rpo[to] <= self.rpo[from]
    }

    /// Whether every path from the entry to reached block `b` passes reached block `a`
    /// (`a == b` included).
    pub fn dominates(&self, a: usize, b: usize) -> bool {
        self.dom_in[a] <= self.dom_in[b] && self.dom_out[b] <= self.dom_out[a]
    }

    /// The headers of the loops holding block `b`, the innermost first.
    pub fn loops_of(&self, b: usize) -> Vec<usize> {
        let mut loops = Vec::new();
        let mut l = self.inner[b];
        while l != usize::MAX {
            loops.push(l);
            l = self.outer[l];
        }
        loops
    }

    /// Whether block `b` is in the natural loop headed by `h`.
    pub fn in_loop(&self, b: usize, h: usize) -> bool {
        let mut l = self.inner[b];
        while l != usize::MAX {
            if l == h {
                return true;
            }
            l = self.outer[l];
        }
        false
    }

    /// The reached blocks in an order for a state machine that keeps the lanes of a SIMD
    /// group together where the structured form joins them: the entry first, each block
    /// after every block with a forward edge into it, and each loop's blocks in one run
    /// (none outside a loop between its header and its last block), so a loop's exits
    /// follow all of its body. A machine that runs the lanes at the earliest block in this
    /// order first lets no lane past a join, or out of a loop, while another lane can still
    /// reach it.
    pub fn machine_order(&self, m: &Module) -> Result<Vec<usize>, Unsupported> {
        let mut waiting = vec![0usize; self.rpo.len()];
        for &b in &self.order {
            for s in successors(m.view_term(b)) {
                if !self.backward(b, s) {
                    waiting[s] += 1;
                }
            }
        }
        let mut ready = vec![self.order[0]];
        // The headers of the loops begun and not yet left, outermost first.
        let mut open: Vec<usize> = Vec::new();
        let mut out = Vec::with_capacity(self.order.len());
        while out.len() < self.order.len() {
            // The earliest ready block (reverse post-order) in the innermost open loop; a
            // loop none of whose blocks is ready any more is left.
            let next = loop {
                let within = |b: usize| open.last().is_none_or(|&h| self.in_loop(b, h));
                let pick = ready
                    .iter()
                    .enumerate()
                    .filter(|&(_, &b)| within(b))
                    .min_by_key(|&(_, &b)| self.rpo[b])
                    .map(|(k, _)| k);
                match pick {
                    Some(k) => break ready.swap_remove(k),
                    None if open.pop().is_some() => {}
                    None => return unsupported("a block no forward path reaches"),
                }
            };
            if self.loop_header[next] {
                open.push(next);
            }
            out.push(next);
            for s in successors(m.view_term(next)) {
                if !self.backward(next, s) {
                    waiting[s] -= 1;
                    if waiting[s] == 0 {
                        ready.push(s);
                    }
                }
            }
        }
        Ok(out)
    }
}

pub(super) fn successors(t: Option<Term>) -> Vec<usize> {
    match t {
        Some(Term::Br(b)) => vec![b],
        Some(Term::CondBr(_, a, b)) => vec![a, b],
        _ => Vec::new(),
    }
}

pub(super) fn shape(m: &Module) -> Result<Shape, Unsupported> {
    let n = m.view_block_count();
    if n == 0 {
        return unsupported("a module without blocks");
    }
    // Post-order by an explicit stack: (block, next successor).
    let mut seen = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(&(b, k)) = stack.last() {
        let term = m.view_term(b);
        if term.is_none() {
            return unsupported(format!("block {b} has no terminator"));
        }
        let succ = successors(term);
        if k < succ.len() {
            if let Some(top) = stack.last_mut() {
                top.1 += 1;
            }
            let s = succ[k];
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    let order: Vec<usize> = post.into_iter().rev().collect();
    let mut rpo = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        rpo[b] = i;
    }
    let mut preds = vec![Vec::new(); n];
    for &b in &order {
        for s in successors(m.view_term(b)) {
            preds[s].push(b);
        }
    }
    // Dominators (Cooper, Harvey and Kennedy, "A Simple, Fast Dominance Algorithm").
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
        while a != b {
            while rpo[a] > rpo[b] {
                a = idom[a];
            }
            while rpo[b] > rpo[a] {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order[1..] {
            let mut new = usize::MAX;
            for &p in &preds[b] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX {
                    p
                } else {
                    intersect(&idom, p, new)
                };
            }
            if new != idom[b] {
                idom[b] = new;
                changed = true;
            }
        }
    }
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        if b == 0 {
            return false;
        }
        b = idom[b];
    };
    let mut loop_header = vec![false; n];
    let mut forward_in = vec![0u32; n];
    for &b in &order {
        for s in successors(m.view_term(b)) {
            if rpo[s] <= rpo[b] {
                if !dominates(s, b) {
                    return unsupported(format!("irreducible control flow ({b} → {s})"));
                }
                loop_header[s] = true;
            } else {
                forward_in[s] += 1;
            }
        }
    }
    // Natural loops, innermost first (a header comes after the headers that enclose it in
    // reverse post-order): `inner[b]` is the header of the innermost loop holding `b` (`b`
    // itself for a header), `outer[h]` the header of the loop around `h`'s.
    let mut inner = vec![usize::MAX; n];
    let mut outer = vec![usize::MAX; n];
    let mut stamp = vec![usize::MAX; n];
    let mut stack = Vec::new();
    for &h in order.iter().rev().filter(|&&h| loop_header[h]) {
        stamp[h] = h;
        if inner[h] == usize::MAX {
            inner[h] = h;
        }
        stack.extend(preds[h].iter().copied().filter(|&p| rpo[p] >= rpo[h]));
        while let Some(b) = stack.pop() {
            if stamp[b] == h {
                continue;
            }
            stamp[b] = h;
            if inner[b] == usize::MAX {
                inner[b] = h;
            } else if b == inner[b] && outer[b] == usize::MAX {
                outer[b] = h;
            }
            stack.extend(preds[b].iter().copied().filter(|&p| stamp[p] != h));
        }
    }
    let in_loop = |b: usize, h: usize| {
        let mut l = inner[b];
        while l != usize::MAX {
            if l == h {
                return true;
            }
            l = outer[l];
        }
        false
    };
    // The dominator tree's intervals, by an explicit stack: (block, next child).
    let mut dom_children = vec![Vec::new(); n];
    for &b in &order[1..] {
        dom_children[idom[b]].push(b);
    }
    let (mut dom_in, mut dom_out) = (vec![0u32; n], vec![0u32; n]);
    let mut clock = 0u32;
    let mut walk = vec![(0usize, 0usize)];
    dom_in[0] = clock;
    while let Some(&(b, k)) = walk.last() {
        if let Some(&c) = dom_children[b].get(k) {
            if let Some(top) = walk.last_mut() {
                top.1 += 1;
            }
            clock += 1;
            dom_in[c] = clock;
            walk.push((c, 0));
        } else {
            clock += 1;
            dom_out[b] = clock;
            walk.pop();
        }
    }
    let mut children = vec![Vec::new(); n];
    let mut merge: Vec<bool> = forward_in.iter().map(|&k| k >= 2).collect();
    let mut exit = vec![false; n];
    for &b in &order[1..] {
        // The outermost loop that holds `b`'s dominator but not `b`. A bare return (no
        // instruction before `Ret`) entered once stays where it is entered
        // (`if (c) { return; }`); otherwise each early return in a loop opened its own
        // `do { } while (false)` around the loop. A return block that does anything first (a
        // store, a wave op, a barrier) is printed after the loop, where the lanes that left on
        // different iterations have reconverged.
        let mut parent = idom[b];
        let leaf = matches!(m.view_term(b), Some(Term::Ret))
            && m.view_body(b).is_empty()
            && forward_in[b] < 2;
        let mut l = if leaf { usize::MAX } else { inner[idom[b]] };
        while l != usize::MAX && !in_loop(b, l) {
            parent = l;
            exit[b] = true;
            l = outer[l];
        }
        merge[b] |= exit[b];
        children[parent].push(b);
    }
    Ok(Shape {
        rpo,
        order,
        children,
        loop_header,
        merge,
        exit,
        dom_in,
        dom_out,
        inner,
        outer,
    })
}
