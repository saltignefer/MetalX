//! Reuse private slots across the logical control flow of a split-wave
//! shader. The emitted dispatcher can resume any piece at its switch, but
//! a lane can only resume along one of the original edges from its last
//! piece. Liveness on the dispatcher's CFG would miss that distinction.

use crate::fxhash::{FxHashMap, FxHashSet};

use super::{Cast, Inst, Module, Op, Ty, TypeDef, V, successors};

#[derive(Clone, Copy)]
enum Access {
    Load(usize),
    Store(usize),
}

/// Color equivalence class for spill slots:
/// - `Exact(ty)`: default mode, or non-32-bit types (`i1`, `i16`, `f16`, `i64`, `f64`).
/// - `Bits32`: under `VICTORY_SHADER_AGX_SPILL_UNIFORM=1|spill`, non-interfering `i32` and `f32`
///   slots share one 32-bit storage slot (using an `i32` representative when mixed so all 2^32 bit
///   patterns including sNaNs are preserved without FP canonicalization).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum ColorClass {
    Bits32,
    Exact(Ty),
}

/// Find blocks belonging to any loop in the logical CFG (`blocks`), using iterative DFS
/// back-edge detection + reverse walk to the loop header.
fn find_loop_blocks(
    entry: usize,
    blocks: &FxHashMap<usize, Block>,
    preds: &[Vec<usize>],
) -> FxHashSet<usize> {
    let mut visited = FxHashSet::default();
    let mut on_stack = FxHashSet::default();
    let mut back_edges = Vec::new();
    let mut stack = vec![(entry, 0usize)];
    visited.insert(entry);
    on_stack.insert(entry);

    while let Some((u, idx)) = stack.last_mut() {
        let u_val = *u;
        let next = &blocks[&u_val].next;
        if *idx < next.len() {
            let v = next[*idx];
            *idx += 1;
            if !visited.contains(&v) {
                visited.insert(v);
                on_stack.insert(v);
                stack.push((v, 0));
            } else if on_stack.contains(&v) {
                back_edges.push((u_val, v));
            }
        } else {
            on_stack.remove(&u_val);
            stack.pop();
        }
    }

    let mut loop_blocks = FxHashSet::default();
    for (latch, header) in back_edges {
        let mut seen = FxHashSet::default();
        seen.insert(header);
        if seen.insert(latch) {
            let mut work = vec![latch];
            while let Some(b) = work.pop() {
                if b == header {
                    continue;
                }
                for &p in &preds[b] {
                    if blocks.contains_key(&p) && seen.insert(p) {
                        work.push(p);
                    }
                }
            }
        }
        loop_blocks.extend(seen);
    }
    loop_blocks
}

/// Heap bytes one conflict (two hash-set entries) takes, roughly.
const CONFLICT_EDGE_BYTES: usize = 2 * 2 * size_of::<usize>();

struct Block {
    next: Vec<usize>,
    accesses: Vec<Access>,
    live_in: FxHashSet<usize>,
}

impl Module {
    /// `resume` gives each piece's exit edge its real successor, skipping
    /// the scheduler. A wave parked at a barrier preserves all of its slots.
    ///
    /// `promote_max` (slot diet part `colour`): with at most this many colours left, the
    /// coloured slots are left to the driver's promotion to SSA instead of kept private.
    ///
    /// `agx_spill` (`VICTORY_SHADER_AGX_SPILL_UNIFORM=1|spill`, W12-284):
    /// 1. Unifies 32-bit `i32`/`f32` spill coloring (`ColorClass::Bits32`) with bitcast
    ///    reinterpretation (picking an `i32` representative for mixed colors so all 2^32 bit
    ///    patterns including sNaNs are preserved bit-exactly).
    /// 2. Replaces the all-or-nothing `coloured > promote_max` cliff with frequency-ranked
    ///    selective hot-slot promotion: promotes the top `promote_max` hottest slots (loop-
    ///    weighted load/store count, tie-broken by fewer live blocks) out of `wave_spill_slots`
    ///    and keeps only the cold tail `volatile` private.
    pub(super) fn compact_wave_spills(
        &mut self,
        entry: usize,
        resume: &FxHashMap<usize, Option<usize>>,
        slots: &FxHashMap<u32, V>,
        promote_max: Option<usize>,
        agx_spill: bool,
    ) {
        let mut pointers: Vec<_> = slots.values().copied().collect();
        pointers.sort_unstable();
        let indices: FxHashMap<_, _> = pointers.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let mut blocks = FxHashMap::default();
        let mut preds = vec![Vec::new(); self.blocks.len()];
        let mut pending = vec![entry];
        let mut order = Vec::new();
        while let Some(b) = pending.pop() {
            if blocks.contains_key(&b) {
                continue;
            }
            let block = &self.blocks[b];
            let next = match resume.get(&b) {
                Some(to) => to.iter().copied().collect(),
                None => successors(block.term).to_vec(),
            };
            let accesses = block
                .body
                .iter()
                .filter_map(|&id| match self.insts[id as usize].op {
                    Op::Load(p) => Some(Access::Load(*indices.get(&p)?)),
                    Op::Store(p, _) => Some(Access::Store(*indices.get(&p)?)),
                    _ => None,
                })
                .collect();
            for &to in &next {
                preds[to].push(b);
                pending.push(to);
            }
            order.push(b);
            blocks.insert(
                b,
                Block {
                    next,
                    accesses,
                    live_in: FxHashSet::default(),
                },
            );
        }

        // Disjoint pieces can still share live values through a later edge
        // or a loop. Propagate the live sets until all edges agree.
        let mut queued = vec![false; self.blocks.len()];
        for &b in &order {
            queued[b] = true;
        }
        let mut work = order;
        let mut live = FxHashSet::default();
        // Retained capacities across all `block.live_in` sets plus scratch `live`:
        // guarded translations stop before liveness tables grow past `MAX_ALLOC_BYTES`.
        let mut total_capacity = 0usize;
        const ENTRY_BYTES: usize = std::mem::size_of::<usize>() * 2;
        // Hashbrown keeps a 7/8 load factor and doubles on growth; budgeting
        // `2 * needed` (at least `2 * cap`) upper-bounds the table before allocation.
        let check_scratch_growth = |total_cap: usize, live: &FxHashSet<usize>, extra: usize| {
            let needed = live.len().saturating_add(extra);
            if needed > live.capacity() {
                let next_cap = needed
                    .saturating_mul(2)
                    .max(live.capacity().saturating_mul(2))
                    .max(4);
                let projected = total_cap.saturating_add(next_cap);
                crate::budget::check_alloc_bytes(projected.saturating_mul(ENTRY_BYTES));
            }
        };
        while let Some(b) = work.pop() {
            crate::budget::tick();
            queued[b] = false;
            let block = &blocks[&b];
            live.clear();
            for to in &block.next {
                check_scratch_growth(total_capacity, &live, blocks[to].live_in.len());
                live.extend(&blocks[to].live_in);
            }
            for &access in block.accesses.iter().rev() {
                match access {
                    Access::Load(i) => {
                        check_scratch_growth(total_capacity, &live, 1);
                        live.insert(i);
                    }
                    Access::Store(i) => {
                        live.remove(&i);
                    }
                }
            }
            let block = blocks.get_mut(&b).unwrap();
            if live != block.live_in {
                // Dead-slot removals above keep `live`'s allocation; shrink before
                // storing into `block.live_in` so many blocks cannot retain huge tables.
                live.shrink_to_fit();
                let next_total = total_capacity
                    .saturating_sub(block.live_in.capacity())
                    .saturating_add(live.capacity());
                crate::budget::check_alloc_bytes(
                    next_total
                        .saturating_add(block.live_in.capacity())
                        .saturating_mul(ENTRY_BYTES),
                );
                total_capacity = next_total;
                std::mem::swap(&mut live, &mut block.live_in);
                for &from in &preds[b] {
                    if !std::mem::replace(&mut queued[from], true) {
                        work.push(from);
                    }
                }
            }
        }

        let types: Vec<_> = pointers.iter().map(|&v| self.type_of(v)).collect();
        let classes: Vec<ColorClass> = types
            .iter()
            .map(|&ty| {
                if agx_spill
                    && let TypeDef::Ptr(elem, 0) = self.types[ty.0 as usize]
                    && matches!(self.types[elem.0 as usize], TypeDef::Int(32) | TypeDef::Float)
                {
                    ColorClass::Bits32
                } else {
                    ColorClass::Exact(ty)
                }
            })
            .collect();
        let mut conflicts = vec![FxHashSet::default(); pointers.len()];
        // (quadratic in the slots live at a store: a guarded translation stops
        // before the graph reaches gigabytes, `crate::budget::MAX_ALLOC_BYTES`)
        let mut edges = 0usize;
        for block in blocks.values() {
            crate::budget::tick();
            live.clear();
            for to in &block.next {
                check_scratch_growth(total_capacity, &live, blocks[to].live_in.len());
                live.extend(&blocks[to].live_in);
            }
            for &access in block.accesses.iter().rev() {
                match access {
                    Access::Load(i) => {
                        check_scratch_growth(total_capacity, &live, 1);
                        live.insert(i);
                    }
                    Access::Store(i) => {
                        live.remove(&i);
                        // Even a dead store would overwrite a live slot.
                        for &j in &live {
                            crate::budget::tick();
                            if classes[i] == classes[j] && conflicts[i].insert(j) {
                                conflicts[j].insert(i);
                                edges += 1;
                                crate::budget::check_alloc_bytes(edges.saturating_mul(CONFLICT_EDGE_BYTES));
                            }
                        }
                    }
                }
            }
        }

        // Color the most constrained slots first. Ties use alloca order
        // so a translation is independent of the hash tables' seeds.
        let mut by_degree: Vec<_> = (0..pointers.len()).collect();
        by_degree.sort_unstable_by_key(|&i| (std::cmp::Reverse(conflicts[i].len()), i));
        let mut color = vec![None; pointers.len()];
        let mut colors = FxHashMap::<ColorClass, Vec<V>>::default();
        let mut blocked = FxHashSet::default();
        for i in by_degree {
            let choices = colors.entry(classes[i]).or_default();
            blocked.clear();
            blocked.extend(conflicts[i].iter().filter_map(|&j| color[j]));
            let n = (0..choices.len())
                .find(|n| !blocked.contains(n))
                .unwrap_or(choices.len());
            if n == choices.len() {
                choices.push(pointers[i]);
            }
            color[i] = Some(n);
        }

        // For mixed i32/f32 colors in `ColorClass::Bits32`, prefer an `i32` representative
        // alloca so all 2^32 bit patterns (including signaling NaNs) survive without FP
        // canonicalization. Pure f32 colors keep their f32 representative (zero bitcasts).
        if agx_spill && let Some(reps) = colors.get_mut(&ColorClass::Bits32) {
            let is_i32_ptr = |ty: Ty| {
                matches!(self.types[ty.0 as usize], TypeDef::Ptr(elem, 0)
                    if matches!(self.types[elem.0 as usize], TypeDef::Int(32)))
            };
            let mut first_i32 = vec![None; reps.len()];
            for (i, &cls) in classes.iter().enumerate() {
                if cls == ColorClass::Bits32 && is_i32_ptr(types[i]) {
                    let c = color[i].unwrap();
                    first_i32[c].get_or_insert(pointers[i]);
                }
            }
            for (c, rep) in reps.iter_mut().enumerate() {
                if let Some(i32_ptr) = first_i32[c] {
                    let rep_ty = self.type_of(*rep);
                    if !is_i32_ptr(rep_ty) {
                        *rep = i32_ptr;
                    }
                }
            }
        }

        let rep_for: Vec<V> = (0..pointers.len())
            .map(|i| colors[&classes[i]][color[i].unwrap()])
            .collect();

        if !agx_spill {
            for inst in &mut self.insts {
                if let Op::Load(p) | Op::Store(p, _) = &mut inst.op
                    && let Some(&i) = indices.get(p)
                {
                    *p = rep_for[i];
                }
            }
        } else {
            let rep_types: Vec<Ty> = rep_for.iter().map(|&v| self.type_of(v)).collect();
            for b in 0..self.blocks.len() {
                let body = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(body.len());
                for id in body {
                    match self.insts[id as usize].op {
                        Op::Store(p, val) if indices.contains_key(&p) => {
                            let i = indices[&p];
                            let rep = rep_for[i];
                            let rep_ty = rep_types[i];
                            if rep_ty == types[i] {
                                self.insts[id as usize].op = Op::Store(rep, val);
                                new_body.push(id);
                            } else {
                                let TypeDef::Ptr(rep_elem, _) = self.types[rep_ty.0 as usize] else {
                                    unreachable!();
                                };
                                let cast_id = self.append_inst(Inst {
                                    ty: rep_elem,
                                    op: Op::Cast(Cast::Bitcast, val),
                                });
                                self.insts[id as usize].op = Op::Store(rep, V::Inst(cast_id));
                                new_body.push(cast_id);
                                new_body.push(id);
                            }
                        }
                        Op::Load(p) if indices.contains_key(&p) => {
                            let i = indices[&p];
                            let rep = rep_for[i];
                            let rep_ty = rep_types[i];
                            if rep_ty == types[i] {
                                self.insts[id as usize].op = Op::Load(rep);
                                new_body.push(id);
                            } else {
                                let TypeDef::Ptr(rep_elem, _) = self.types[rep_ty.0 as usize] else {
                                    unreachable!();
                                };
                                let load_id = self.append_inst(Inst {
                                    ty: rep_elem,
                                    op: Op::Load(rep),
                                });
                                // Keep `self.insts[id].ty` (the original loaded type) intact so
                                // every downstream user of `V::Inst(id)` sees the exact same type.
                                self.insts[id as usize].op =
                                    Op::Cast(Cast::Bitcast, V::Inst(load_id));
                                new_body.push(load_id);
                                new_body.push(id);
                            }
                        }
                        _ => new_body.push(id),
                    }
                }
                self.blocks[b].body = new_body;
            }
        }
        self.blocks[0].body.retain(|id| {
            let p = V::Inst(*id);
            indices.get(&p).is_none_or(|&i| p == rep_for[i])
        });
        // Promoting these slots to SSA would recreate enormous merge
        // nodes in the dispatcher. Keep the bounded storage private
        // (unless only a few colours are left: a few merge nodes).
        if !agx_spill {
            let coloured: usize = colors.values().map(Vec::len).sum();
            if promote_max.is_none_or(|max| coloured > max) {
                self.wave_spill_slots.extend(colors.into_values().flatten());
            }
        } else {
            let all_reps: Vec<V> = colors.into_values().flatten().collect();
            if let Some(max) = promote_max {
                if all_reps.len() > max {
                    let loop_blocks = find_loop_blocks(entry, &blocks, &preds);
                    let rep_index: FxHashMap<V, usize> =
                        all_reps.iter().enumerate().map(|(k, &v)| (v, k)).collect();
                    let mut score = vec![0u64; all_reps.len()];
                    let mut live_blocks = vec![0usize; all_reps.len()];
                    for (&b, block) in &blocks {
                        let w = if loop_blocks.contains(&b) { 4u64 } else { 1u64 };
                        for &access in &block.accesses {
                            let (i, aw) = match access {
                                Access::Load(i) => (i, 2u64),
                                Access::Store(i) => (i, 1u64),
                            };
                            if let Some(&k) = rep_index.get(&rep_for[i]) {
                                score[k] = score[k].saturating_add(w * aw);
                            }
                        }
                        for &i in &block.live_in {
                            if let Some(&k) = rep_index.get(&rep_for[i]) {
                                live_blocks[k] += 1;
                            }
                        }
                    }
                    let mut ranked: Vec<usize> = (0..all_reps.len()).collect();
                    ranked.sort_unstable_by_key(|&k| {
                        (std::cmp::Reverse(score[k]), live_blocks[k], all_reps[k])
                    });
                    // Promote the top `max` hottest slots (omitted from `wave_spill_slots`);
                    // keep only the coldest tail in `volatile` private stack memory.
                    for &k in &ranked[max..] {
                        self.wave_spill_slots.insert(all_reps[k]);
                    }
                }
            } else {
                self.wave_spill_slots.extend(all_reps);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Term;

    #[test]
    fn reuses_spills_after_their_last_read_but_keeps_live_loop_state() {
        let mut m = Module::default();
        let prologue = m.new_block();
        let init = m.new_block();
        let loop_body = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        let meet = m.new_block();
        let int = m.int(32);
        let (old, next, loop_state) = (
            m.alloca(prologue, int),
            m.alloca(prologue, int),
            m.alloca(prologue, int),
        );
        let one = m.i32(1);
        let two = m.i32(2);
        let cond = m.bool(true);
        m.store(init, old, one);
        m.store(init, loop_state, two);
        m.terminate(init, Term::Br(meet));
        let old_value = m.load(loop_body, old);
        m.terminate(loop_body, Term::CondBr(cond, latch, exit));
        m.terminate(latch, Term::Br(meet));
        m.store(exit, next, old_value);
        let next_value = m.load(exit, next);
        let loop_value = m.load(exit, loop_state);
        m.terminate(exit, Term::Br(meet));

        let V::Inst(next_read) = next_value else {
            unreachable!()
        };
        let V::Inst(old_read) = old_value else {
            unreachable!()
        };
        let V::Inst(loop_read) = loop_value else {
            unreachable!()
        };
        let pointer = |m: &Module, i| match m.insts[i as usize].op {
            Op::Load(p) => p,
            _ => unreachable!(),
        };
        m.compact_wave_spills(
            init,
            &FxHashMap::from_iter([
                (init, Some(loop_body)),
                (latch, Some(loop_body)),
                (exit, None),
            ]),
            &FxHashMap::from_iter([(0, old), (1, next), (2, loop_state)]),
            None,
            false,
        );

        assert_eq!(pointer(&m, old_read), pointer(&m, next_read));
        assert_ne!(pointer(&m, old_read), pointer(&m, loop_read));
        assert_eq!(m.blocks[prologue].body.len(), 2);
        assert_eq!(m.wave_spill_slots.len(), 2);
    }

    #[test]
    fn agx_spill_shares_non_interfering_i32_and_f32_slots_with_i32_rep_and_bitcasts() {
        let build = |agx_spill: bool| {
            let mut m = Module::default();
            let prologue = m.new_block();
            let b1 = m.new_block();
            let b2 = m.new_block();
            let meet = m.new_block();
            let f32t = m.float();
            let i32t = m.int(32);
            // Put f32 alloca first to also prove mixed colors still pick the i32 representative.
            let fslot = m.alloca(prologue, f32t);
            let islot = m.alloca(prologue, i32t);
            let fone = m.f32(1.0_f32.to_bits());
            let ione = m.i32(42);
            m.store(b1, fslot, fone);
            let fload = m.load(b1, fslot);
            m.terminate(b1, Term::Br(meet));
            m.store(b2, islot, ione);
            let _iload = m.load(b2, islot);
            m.terminate(b2, Term::Br(meet));
            m.compact_wave_spills(
                b1,
                &FxHashMap::from_iter([(b1, Some(b2)), (b2, None)]),
                &FxHashMap::from_iter([(0, fslot), (1, islot)]),
                None,
                agx_spill,
            );
            (m, f32t, i32t, islot, fload)
        };

        let (m_off, _, _, _, _) = build(false);
        assert_eq!(m_off.blocks[0].body.len(), 2, "off keeps separate f32 and i32 slots");

        let (m_on, f32t, _, islot, fload) = build(true);
        assert_eq!(m_on.blocks[0].body.len(), 1, "on merges non-overlapping f32 and i32 into 1 slot");
        assert_eq!(V::Inst(m_on.blocks[0].body[0]), islot, "mixed color picks i32 representative");
        let V::Inst(fload_id) = fload else { unreachable!() };
        assert_eq!(m_on.insts[fload_id as usize].ty, f32t, "loaded value retains f32 type");
        assert!(
            matches!(m_on.insts[fload_id as usize].op, Op::Cast(Cast::Bitcast, _)),
            "f32 load from shared i32 slot is bitcast back to f32"
        );
    }

    #[test]
    fn agx_spill_never_merges_interfering_i32_and_f32_slots() {
        let mut m = Module::default();
        let prologue = m.new_block();
        let b1 = m.new_block();
        let b2 = m.new_block();
        let meet = m.new_block();
        let f32t = m.float();
        let i32t = m.int(32);
        let fslot = m.alloca(prologue, f32t);
        let islot = m.alloca(prologue, i32t);
        let fone = m.f32(1.0_f32.to_bits());
        let ione = m.i32(7);
        m.store(b1, fslot, fone);
        m.store(b1, islot, ione);
        m.terminate(b1, Term::Br(meet));
        let _fload = m.load(b2, fslot);
        let _iload = m.load(b2, islot);
        m.terminate(b2, Term::Br(meet));
        m.compact_wave_spills(
            b1,
            &FxHashMap::from_iter([(b1, Some(b2)), (b2, None)]),
            &FxHashMap::from_iter([(0, fslot), (1, islot)]),
            None,
            true,
        );
        assert_eq!(m.blocks[prologue].body.len(), 2, "interfering i32/f32 must remain separate");
    }

    #[test]
    fn agx_spill_selectively_promotes_hottest_slots_above_promote_max() {
        let build = |agx_spill: bool| {
            let mut m = Module::default();
            let prologue = m.new_block();
            let init = m.new_block();
            let loop_b = m.new_block();
            let exit = m.new_block();
            let meet = m.new_block();
            let i32t = m.int(32);
            let zero = m.i32(0);
            let cond = m.bool(true);
            // 4 simultaneously live slots; promote_max = 2.
            // s0 and s1 are heavily loaded inside the loop; s2 and s3 are only loaded once at exit.
            let slots: Vec<V> = (0..4).map(|_| m.alloca(prologue, i32t)).collect();
            for &s in &slots {
                m.store(init, s, zero);
            }
            m.terminate(init, Term::Br(meet));
            for _ in 0..3 {
                let _ = m.load(loop_b, slots[0]);
                let _ = m.load(loop_b, slots[1]);
            }
            m.terminate(loop_b, Term::CondBr(cond, loop_b, exit));
            for &s in &slots {
                let _ = m.load(exit, s);
            }
            m.terminate(exit, Term::Br(meet));
            let map: FxHashMap<u32, V> = slots.iter().enumerate().map(|(k, &v)| (k as u32, v)).collect();
            m.compact_wave_spills(
                init,
                &FxHashMap::from_iter([(init, Some(loop_b)), (exit, None)]),
                &map,
                Some(2),
                agx_spill,
            );
            (m, slots)
        };

        let (m_off, _) = build(false);
        assert_eq!(m_off.wave_spill_slots.len(), 4, "off cliff spills all 4 slots");

        let (m_on, slots) = build(true);
        assert_eq!(m_on.wave_spill_slots.len(), 2, "on promotes top 2 hottest slots");
        assert!(!m_on.wave_spill_slots.contains(&slots[0]), "hot loop slot 0 promoted");
        assert!(!m_on.wave_spill_slots.contains(&slots[1]), "hot loop slot 1 promoted");
        assert!(m_on.wave_spill_slots.contains(&slots[2]), "cold slot 2 stays volatile");
        assert!(m_on.wave_spill_slots.contains(&slots[3]), "cold slot 3 stays volatile");

        // When coloured <= promote_max, all slots are promoted (0 volatile).
        let mut m_small = Module::default();
        let prologue = m_small.new_block();
        let b1 = m_small.new_block();
        let meet = m_small.new_block();
        let i32t = m_small.int(32);
        let s0 = m_small.alloca(prologue, i32t);
        let zero = m_small.i32(0);
        m_small.store(b1, s0, zero);
        let _ = m_small.load(b1, s0);
        m_small.terminate(b1, Term::Br(meet));
        m_small.compact_wave_spills(
            b1,
            &FxHashMap::from_iter([(b1, None)]),
            &FxHashMap::from_iter([(0, s0)]),
            Some(4),
            true,
        );
        assert!(m_small.wave_spill_slots.is_empty(), "coloured <= promote_max promotes all slots");
    }

    #[test]
    fn find_loop_blocks_marks_outer_blocks_of_nested_loops() {
        // 0 entry -> 1 (outer header) -> 2 (outer body) -> 3 (inner header) -> 4 (inner latch)
        // 4 -> 3 (inner back-edge), 4 -> 5 (outer latch); 5 -> 1 (outer back-edge), 5 -> 6 (exit)
        let edges: [(usize, &[usize]); 7] = [
            (0, &[1]),
            (1, &[2]),
            (2, &[3]),
            (3, &[4]),
            (4, &[3, 5]),
            (5, &[1, 6]),
            (6, &[]),
        ];
        let mut blocks = FxHashMap::default();
        let mut preds = vec![Vec::new(); 7];
        for (b, next) in edges {
            for &to in next {
                preds[to].push(b);
            }
            blocks.insert(
                b,
                Block {
                    next: next.to_vec(),
                    accesses: Vec::new(),
                    live_in: FxHashSet::default(),
                },
            );
        }
        let mut marked: Vec<usize> = find_loop_blocks(0, &blocks, &preds).into_iter().collect();
        marked.sort_unstable();
        assert_eq!(marked, vec![1, 2, 3, 4, 5], "nested outer block 2 must be marked");
    }

    #[test]
    fn hot_loop_slot_beats_cold_straight_line_slot_above_32_cap() {
        let mut m = Module::default();
        let prologue = m.new_block();
        let init = m.new_block();
        let loop_b = m.new_block();
        let exit = m.new_block();
        let meet = m.new_block();
        let i32t = m.int(32);
        let zero = m.i32(0);
        let cond = m.bool(true);
        // 33 simultaneously live slots with promote_max = 32:
        // - slot 0: loaded once in loop (score = 1 + 4*2 = 9; would be 3 if loop weight were 1)
        // - slots 1..32: loaded 4x in loop (top 31)
        // - slot 32: loaded twice in straight-line exit (score = 1 + 1*4 = 5)
        let slots: Vec<V> = (0..33).map(|_| m.alloca(prologue, i32t)).collect();
        for &s in &slots {
            m.store(init, s, zero);
        }
        m.terminate(init, Term::Br(meet));
        let _ = m.load(loop_b, slots[0]);
        for &s in &slots[1..32] {
            for _ in 0..4 {
                let _ = m.load(loop_b, s);
            }
        }
        m.terminate(loop_b, Term::CondBr(cond, loop_b, exit));
        for &s in &slots[..32] {
            let _ = m.load(exit, s);
        }
        // Extra straight-line loads on slot 32 (score = 1 + 3*2 = 7) so it strictly beats
        // slot 0 (score = 11 with loop weight 4, vs 5 if loop weight is mutated to 1).
        for _ in 0..3 {
            let _ = m.load(exit, slots[32]);
        }
        m.terminate(exit, Term::Br(meet));

        let map: FxHashMap<u32, V> = slots.iter().enumerate().map(|(k, &v)| (k as u32, v)).collect();
        m.compact_wave_spills(
            init,
            &FxHashMap::from_iter([(init, Some(loop_b)), (exit, None)]),
            &map,
            Some(32),
            true,
        );
        assert_eq!(m.wave_spill_slots.len(), 1, "exactly 1 cold slot remains volatile");
        assert!(!m.wave_spill_slots.contains(&slots[0]), "hot loop slot 0 must be promoted");
        assert!(m.wave_spill_slots.contains(&slots[32]), "cold straight-line slot 32 stays volatile");
    }

    #[test]
    fn randomized_spill_coloring_preserves_types_and_exact_bits() {
        struct Rng(u64);
        impl Rng {
            fn next(&mut self) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0
            }
            fn below(&mut self, n: usize) -> usize {
                (self.next() % n as u64) as usize
            }
        }
        #[derive(Clone, Copy)]
        enum Src {
            Const(V),
            Load(u32),
        }
        #[derive(Clone, Copy)]
        enum Stmt {
            Store(usize, Src),
            Load(usize),
        }
        fn const_bits(m: &Module, v: V) -> u64 {
            let V::Const(c) = v else { panic!("not a constant") };
            match m.consts[c as usize].1 {
                crate::emit::bitcode::Const::Int(n) => (n as u64) & 0xffff_ffff,
                crate::emit::bitcode::Const::Float(b) => u64::from(b),
                _ => panic!("constant kind"),
            }
        }

        let mut compared = 0usize;
        for seed in 0..300u64 {
            for (promote_max, agx_spill) in [(None, true), (Some(2), true), (Some(32), true), (Some(3), false)] {
                let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
                let mut m = Module::default();
                let prologue = m.new_block();
                let nb = 2 + rng.below(7);
                let blocks: Vec<usize> = (0..nb).map(|_| m.new_block()).collect();
                let meet = m.new_block();
                let (i32t, f32t, i1) = (m.int(32), m.float(), m.int(1));
                let ns = 2 + rng.below(36);
                let kinds: Vec<usize> = (0..ns).map(|_| [0, 0, 0, 1, 1, 1, 2][rng.below(7)]).collect();
                let slots: Vec<V> = kinds.iter().map(|&k| m.alloca(prologue, [i32t, f32t, i1][k])).collect();
                let cond = m.bool(true);
                let mut token = 1u32;
                let mut stmts: FxHashMap<u32, Stmt> = FxHashMap::default();
                for &b in &blocks {
                    for _ in 0..rng.below(10) {
                        let s = rng.below(ns);
                        match rng.below(5) {
                            0 | 1 => {
                                let v = match kinds[s] {
                                    0 => m.i32(token),
                                    // sNaN / non-canonical payload bits test bit-exact preservation
                                    1 => m.f32(token | 0x7f80_0001),
                                    _ => m.bool(token % 2 == 0),
                                };
                                token += 1;
                                m.store(b, slots[s], v);
                                stmts.insert(*m.blocks[b].body.last().unwrap(), Stmt::Store(s, Src::Const(v)));
                            }
                            2 | 3 => {
                                let V::Inst(id) = m.load(b, slots[s]) else { unreachable!() };
                                stmts.insert(id, Stmt::Load(s));
                            }
                            _ => {
                                let same: Vec<usize> = (0..ns).filter(|&t| kinds[t] == kinds[s]).collect();
                                let d = same[rng.below(same.len())];
                                let x = m.load(b, slots[s]);
                                let V::Inst(id) = x else { unreachable!() };
                                stmts.insert(id, Stmt::Load(s));
                                m.store(b, slots[d], x);
                                stmts.insert(*m.blocks[b].body.last().unwrap(), Stmt::Store(d, Src::Load(id)));
                            }
                        }
                    }
                }
                let mut resume = FxHashMap::default();
                let mut next: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
                for &b in &blocks {
                    match rng.below(6) {
                        0 => {
                            m.terminate(b, Term::Br(meet));
                            resume.insert(b, None);
                            next.insert(b, vec![]);
                        }
                        1 => {
                            let to = blocks[rng.below(nb)];
                            m.terminate(b, Term::Br(meet));
                            resume.insert(b, Some(to));
                            next.insert(b, vec![to]);
                        }
                        2 => {
                            let to = blocks[rng.below(nb)];
                            m.terminate(b, Term::Br(to));
                            next.insert(b, vec![to]);
                        }
                        _ => {
                            let (t, f) = (blocks[rng.below(nb)], blocks[rng.below(nb)]);
                            m.terminate(b, Term::CondBr(cond, t, f));
                            next.insert(b, vec![t, f]);
                        }
                    }
                }
                let map: FxHashMap<u32, V> = slots.iter().enumerate().map(|(k, &v)| (k as u32, v)).collect();
                m.compact_wave_spills(blocks[0], &resume, &map, promote_max, agx_spill);

                let kept: FxHashSet<V> = m.blocks[prologue].body.iter().map(|&i| V::Inst(i)).collect();
                assert!(m.wave_spill_slots.iter().all(|p| kept.contains(p)), "seed {seed}: private slot not kept");
                if let Some(max) = promote_max
                    && agx_spill
                {
                    assert_eq!(kept.len() - m.wave_spill_slots.len(), kept.len().min(max), "seed {seed}: promoted cap");
                }
                let elem = |m: &Module, p: V| match m.types[m.type_of(p).0 as usize] {
                    TypeDef::Ptr(e, 0) => e,
                    _ => panic!("seed {seed}: not a pointer"),
                };
                for &b in &blocks {
                    for &id in &m.blocks[b].body {
                        let inst = &m.insts[id as usize];
                        match inst.op {
                            Op::Store(p, v) => {
                                assert!(kept.contains(&p), "seed {seed}: store to dropped slot");
                                assert_eq!(m.type_of(v), elem(&m, p), "seed {seed}: store value type mismatch");
                            }
                            Op::Load(p) => {
                                assert!(kept.contains(&p), "seed {seed}: load from dropped slot");
                                assert_eq!(inst.ty, elem(&m, p), "seed {seed}: load type mismatch");
                            }
                            Op::Cast(Cast::Bitcast, v) => {
                                assert!(agx_spill, "seed {seed}: bitcast with agx_spill off");
                                let (from, to) = (m.type_of(v), inst.ty);
                                assert!((from == i32t && to == f32t) || (from == f32t && to == i32t));
                            }
                            _ => panic!("seed {seed}: unexpected inst"),
                        }
                    }
                }
                for _ in 0..12 {
                    let mut orig_mem: Vec<Option<u64>> = vec![None; ns];
                    let mut orig_env: FxHashMap<u32, Option<u64>> = FxHashMap::default();
                    let mut new_mem: FxHashMap<V, Option<u64>> = FxHashMap::default();
                    let mut env: FxHashMap<u32, Option<u64>> = FxHashMap::default();
                    let mut b = blocks[0];
                    for _ in 0..48 {
                        for &id in &m.blocks[b].body {
                            let value = |env: &FxHashMap<u32, Option<u64>>, v: V| match v {
                                V::Const(_) => Some(const_bits(&m, v)),
                                V::Inst(i) => *env.get(&i).expect("value before use"),
                                _ => panic!(),
                            };
                            match m.insts[id as usize].op {
                                Op::Store(p, v) => {
                                    let x = value(&env, v);
                                    new_mem.insert(p, x);
                                }
                                Op::Load(p) => {
                                    env.insert(id, new_mem.get(&p).copied().flatten());
                                }
                                Op::Cast(Cast::Bitcast, v) => {
                                    let x = value(&env, v);
                                    env.insert(id, x);
                                }
                                _ => unreachable!(),
                            }
                            match stmts.get(&id) {
                                Some(&Stmt::Store(s, src)) => {
                                    orig_mem[s] = match src {
                                        Src::Const(v) => Some(const_bits(&m, v)),
                                        Src::Load(l) => orig_env[&l],
                                    };
                                }
                                Some(&Stmt::Load(s)) => {
                                    orig_env.insert(id, orig_mem[s]);
                                    if let Some(want) = orig_mem[s] {
                                        compared += 1;
                                        assert_eq!(env[&id], Some(want), "seed {seed}: bit mismatch on load {id} of slot {s}");
                                    }
                                }
                                None => {}
                            }
                        }
                        let to = &next[&b];
                        if to.is_empty() {
                            break;
                        }
                        b = to[rng.below(to.len())];
                    }
                }
            }
        }
        assert!(compared > 5_000, "too few defined loads compared: {compared}");
    }
}
