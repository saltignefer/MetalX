//! Host-side DXIL barrier-freedom checks for `VICTORY_SHADER_WAVE64_BARRIER_DIET`
//! (`emit::wave64_barrier_diet`): every branch or local loop each host half decides on its own
//! lanes reconverges at its join/exit before any group barrier (`dx.op.barrier`) or return.

use super::{Module, Op, Term, successors};

thread_local! {
    /// Count of `dx.op.barrier` calls in the most recently emitted module (when barrier diet is on).
    static LAST_BARRIERS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Records `m`'s `dx.op.barrier` count for no-op suppression in `schedule_wave64`.
pub(crate) fn note_barriers(m: &Module) {
    LAST_BARRIERS.set(m.barrier_count());
}

/// Returns the `dx.op.barrier` count recorded by [`note_barriers`].
pub(crate) fn last_barriers() -> u32 {
    LAST_BARRIERS.get()
}

impl Module {
    /// Total number of `dx.op.barrier` calls in this module.
    pub(crate) fn barrier_count(&self) -> u32 {
        let Some(&barrier) = self.func_ids.get("dx.op.barrier") else {
            return 0;
        };
        self.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(&self.insts[i as usize].op, Op::Call(f, _) if *f == barrier))
            .count() as u32
    }
    /// Whether every path leaving block `from` reaches block `join` without passing through a
    /// group barrier (`dx.op.barrier`), a return, or an unterminated block.
    ///
    /// Note: `from` itself is the branch block (its own body ran before the branch decision).
    /// Every block strictly between `from` and `join` (including any inner local loops) must be
    /// barrier-free and return-free.
    pub(crate) fn reconverges_without_barrier(&self, from: usize, join: usize) -> bool {
        let Some(term) = self.blocks.get(from).and_then(|b| b.term) else {
            return false;
        };
        let barrier = self.func_ids.get("dx.op.barrier").copied();
        let mut seen = vec![false; self.blocks.len()];
        let mut stack: Vec<usize> = successors(Some(term)).iter().copied().collect();
        while let Some(b) = stack.pop() {
            if b == join || std::mem::replace(&mut seen[b], true) {
                continue;
            }
            let block = &self.blocks[b];
            let meets = block.body.iter().any(|&i| {
                matches!(&self.insts[i as usize].op, Op::Call(f, _) if Some(*f) == barrier)
            });
            match block.term {
                _ if meets => return false,
                None | Some(Term::Ret) => return false,
                Some(t) => stack.extend(successors(Some(t)).iter().copied()),
            }
        }
        true
    }

    /// Whether every path starting at loop `header` (inclusive) without crossing `exit` never
    /// hits a group barrier (`dx.op.barrier`), a return, or an unterminated block.
    pub(crate) fn loop_without_barrier(&self, header: usize, exit: usize) -> bool {
        if header >= self.blocks.len() || exit >= self.blocks.len() || header == exit {
            return false;
        }
        let barrier = self.func_ids.get("dx.op.barrier").copied();
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![header];
        while let Some(b) = stack.pop() {
            if b == exit || std::mem::replace(&mut seen[b], true) {
                continue;
            }
            let block = &self.blocks[b];
            let meets = block.body.iter().any(|&i| {
                matches!(&self.insts[i as usize].op, Op::Call(f, _) if Some(*f) == barrier)
            });
            match block.term {
                _ if meets => return false,
                None | Some(Term::Ret) => return false,
                Some(t) => stack.extend(successors(Some(t)).iter().copied()),
            }
        }
        true
    }

    #[cfg(test)]
    pub(crate) fn entry_alloca_count(&self) -> usize {
        self.blocks[0]
            .body
            .iter()
            .filter(|&&i| matches!(self.insts[i as usize].op, Op::Alloca(..)))
            .count()
    }

    #[cfg(test)]
    pub(crate) fn budget_alloca_non_entry_stores(&self) -> Vec<usize> {
        let allocas: Vec<super::V> = self.blocks[0]
            .body
            .iter()
            .copied()
            .filter(|&i| matches!(self.insts[i as usize].op, Op::Alloca(..)))
            .map(super::V::Inst)
            .collect();
        allocas
            .into_iter()
            .map(|ptr| {
                self.blocks[1..]
                    .iter()
                    .flat_map(|b| &b.body)
                    .filter(|&&i| matches!(self.insts[i as usize].op, Op::Store(p, _) if p == ptr))
                    .count()
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn has_local_ff1_selects(&self) -> (bool, bool) {
        let mut found_upper_offset = false;
        let mut found_empty_neg1 = false;
        for inst in &self.insts {
            if let Op::Select(cond, a, b) = inst.op {
                if self.int_value(a) == Some(32)
                    && self.int_value(b) == Some(0)
                    && let super::V::Inst(ci) = cond
                    && matches!(
                        self.insts[ci as usize].op,
                        Op::Cmp(super::pred::IUGE, _, k) if self.int_value(k) == Some(32)
                    )
                {
                    found_upper_offset = true;
                }
                if self.int_value(a).is_some_and(|v| v as u32 == u32::MAX)
                    && let super::V::Inst(ci) = cond
                    && matches!(
                        self.insts[ci as usize].op,
                        Op::Cmp(super::pred::EQ, _, z) if self.int_value(z) == Some(0)
                    )
                {
                    found_empty_neg1 = true;
                }
            }
        }
        (found_upper_offset, found_empty_neg1)
    }
}
