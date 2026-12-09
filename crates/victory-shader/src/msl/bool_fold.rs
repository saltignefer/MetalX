//! Dead-bool and redundant copy folding for Direct MSL ([`super::Options::bool_fold`],
//! `VICTORY_SHADER_REMAT_V3=1|on|fold`, W12-265).
//!
//! Two sound, SSA-preserving simplifications run before printing when `bool_fold` is enabled:
//!
//! 1. **Algebraic bool & trivial copy folding (whole-module).** Folds constant/tautological `i1`
//!    operations (`true & x -> x`, `false & x -> false`, `x & x -> x`, `x & !x -> false`,
//!    `false | x -> x`, `true | x -> true`, `x | x -> x`, `x | !x -> true`, `x ^ false -> x`,
//!    `x ^ true -> !x`, `!(!x) -> x`, `x ^ x -> false`, `x ^ !x -> true`, `select` and `icmp`
//!    identities on `i1`) and trivial `select(true/false, ...)` / `select(c, x, x)` / same-type
//!    scalar `bitcast` copies. Folded instructions are marked unprinted (`P::unprinted`) and their
//!    uses resolve directly through [`P::bool_subst`]. Any `Phi` incoming value only ever resolves
//!    to a literal (`true`/`false`) or an exact SSA variable (`v<k>`), never `!v<k>` or a compound
//!    expression, so [`sequential_copies`] cycle/hazard detection by exact name stays exact.
//! 2. **Single-use same-block `const bool` inlining.** Pure `i1` instructions (`Cmp`, `i1` `Bin`,
//!    `i1` `Select`, `Trunc` to `i1`) used exactly once in their defining block (and never in a
//!    `Phi` or as the duplicated condition of an `i1` `Select`) are parenthesized and inlined at
//!    their sole use site up to [`MAX_BOOL_INLINE`] bytes and [`MAX_BOOL_DEPTH`] nesting levels.
//!
//! This file is keyed apart (`crate::BOOL_FOLD_PATH`): only a source printed with `bool_fold` on
//! reads it, and only those keys hash it.

use super::*;

/// Maximum printed length (including outer parentheses) of an inlined single-use bool expression.
const MAX_BOOL_INLINE: usize = 160;

/// Maximum nesting depth of inlined single-use bool expressions.
const MAX_BOOL_DEPTH: u8 = 4;

/// Normalized length of an inlined bool expression, counting each `v<digits>` SSA identifier as a
/// fixed 5-byte width so inlining decisions never depend on `Module::insts` numbering digit counts.
fn norm_expr_len(s: &str) -> usize {
    let bytes = s.as_bytes();
    let mut len = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'v'
            && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
            && i + 1 < bytes.len()
            && bytes[i + 1].is_ascii_digit()
        {
            i += 2;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            len += 5;
        } else {
            i += 1;
            len += 1;
        }
    }
    len
}

/// How an unprinted folded/inlined instruction resolves in [`P::val`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BoolSubst {
    Const(bool),
    Var(u32),
    NotVar(u32),
    Expr(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FoldVal {
    Bool(bool),
    Var(u32),
    NotVar(u32),
}

impl FoldVal {
    fn negate(self) -> Self {
        match self {
            FoldVal::Bool(b) => FoldVal::Bool(!b),
            FoldVal::Var(a) => FoldVal::NotVar(a),
            FoldVal::NotVar(a) => FoldVal::Var(a),
        }
    }

    fn target_var(self) -> Option<u32> {
        match self {
            FoldVal::Bool(_) => None,
            FoldVal::Var(a) | FoldVal::NotVar(a) => Some(a),
        }
    }
}

impl P<'_> {
    /// Populates [`P::bool_subst`] and extends [`P::unprinted`] (see module docs).
    pub(super) fn fold_bools(&mut self) {
        let m = self.m;
        let n = self.live.len();
        if self.unprinted.len() < n {
            self.unprinted.resize(n, false);
        }

        // Map each instruction to its defining block.
        let mut def_block = vec![usize::MAX; n];
        for b in 0..m.view_block_count() {
            for &i in m.view_phis(b) {
                def_block[i as usize] = b;
            }
            for &i in m.view_body(b) {
                def_block[i as usize] = b;
            }
        }

        // Record instructions directly used as incoming values of any live Phi.
        let mut phi_used = vec![false; n];
        for b in 0..m.view_block_count() {
            for &phi in m.view_phis(b) {
                if !self.live[phi as usize] {
                    continue;
                }
                if let OpView::Phi(incoming) = m.view_inst(phi).1 {
                    for &(v, _) in incoming {
                        if let V::Inst(a) = v {
                            phi_used[a as usize] = true;
                        }
                    }
                }
            }
        }

        // Phase 1: Whole-module algebraic folding in RPO order (definitions precede uses in acyclic
        // paths; loop-carried Phis are never folded and remain `Var(phi)`).
        let mut rpo_blocks: Vec<usize> = (0..m.view_block_count())
            .filter(|&b| self.shape.rpo.get(b).copied().unwrap_or(usize::MAX) != usize::MAX)
            .collect();
        rpo_blocks.sort_unstable_by_key(|&b| self.shape.rpo[b]);
        let mut folded: Vec<Option<FoldVal>> = vec![None; n];
        for b in rpo_blocks {
            for &i in m.view_body(b) {
                if !self.live[i as usize] || self.unprinted[i as usize] {
                    continue;
                }
                let fv = self.try_algebraic_fold(i, &folded);
                if let Some(fv) = fv {
                    // `sequential_copies` tracks phi-copy hazards by exact variable name: never
                    // turn a Phi incoming value into `!v<k>`.
                    if phi_used[i as usize] && matches!(fv, FoldVal::NotVar(_)) {
                        continue;
                    }
                    folded[i as usize] = Some(fv);
                    if let Some(a) = fv.target_var() {
                        if phi_used[i as usize] {
                            phi_used[a as usize] = true;
                        }
                        if !self.local[i as usize] || def_block[a as usize] != def_block[i as usize] {
                            self.local[a as usize] = false;
                        }
                    }
                }
            }
        }

        for (idx, fv) in folded.iter().enumerate() {
            let Some(fv) = *fv else { continue };
            let subst = match fv {
                FoldVal::Bool(b) => BoolSubst::Const(b),
                FoldVal::Var(a) => BoolSubst::Var(a),
                FoldVal::NotVar(a) => BoolSubst::NotVar(a),
            };
            self.bool_subst.insert(idx as u32, subst);
            self.unprinted[idx] = true;
        }

        // Phase 2: Count remaining uses (after Phase 1 resolution) for single-use same-block
        // `const bool` inlining.
        let mut use_count = vec![0u32; n];
        let mut use_block = vec![usize::MAX; n];
        let mut cross_block = vec![false; n];

        let resolve_target = |v: V, folded: &[Option<FoldVal>]| -> Option<u32> {
            let V::Inst(a) = v else { return None };
            match folded[a as usize] {
                Some(FoldVal::Bool(_)) => None,
                Some(FoldVal::Var(t) | FoldVal::NotVar(t)) => Some(t),
                None => Some(a),
            }
        };

        {
            let mut note_use = |v: V, b: usize, weight: u32| {
                let Some(u) = resolve_target(v, &folded) else { return };
                let idx = u as usize;
                use_count[idx] = use_count[idx].saturating_add(weight);
                if use_block[idx] == usize::MAX {
                    use_block[idx] = b;
                } else if use_block[idx] != b {
                    cross_block[idx] = true;
                }
                if def_block[idx] != b {
                    cross_block[idx] = true;
                }
            };

            for b in 0..m.view_block_count() {
                for &j in m.view_body(b) {
                    if !self.live[j as usize] || self.unprinted[j as usize] {
                        continue;
                    }
                    let (t, op) = m.view_inst(j);
                    match op {
                        // `i1` Select prints `({c} & {x}) | (!{c} & {y})`, mentioning `c` twice.
                        OpView::Select(c, x, y) if matches!(m.view_ty(t), TyView::Int(1)) => {
                            note_use(c, b, 2);
                            note_use(x, b, 1);
                            note_use(y, b, 1);
                        }
                        _ => {
                            for_each_operand(op, |v| note_use(v, b, 1));
                        }
                    }
                }
                if let Some(Term::CondBr(c, ..)) = m.view_term(b) {
                    note_use(c, b, 1);
                }
            }
        }
        for b in 0..m.view_block_count() {
            for &phi in m.view_phis(b) {
                if !self.live[phi as usize] {
                    continue;
                }
                if let OpView::Phi(incoming) = m.view_inst(phi).1 {
                    for &(v, _) in incoming {
                        if let Some(u) = resolve_target(v, &folded) {
                            phi_used[u as usize] = true;
                            cross_block[u as usize] = true;
                        }
                    }
                }
            }
        }

        // Inline eligible single-use same-block pure `i1` instructions in forward block order.
        let mut depth = vec![0u8; n];
        for b in 0..m.view_block_count() {
            for &i in m.view_body(b) {
                let idx = i as usize;
                if !self.live[idx]
                    || self.unprinted[idx]
                    || use_count[idx] != 1
                    || cross_block[idx]
                    || phi_used[idx]
                    || use_block[idx] != b
                {
                    continue;
                }
                let (t, op) = m.view_inst(i);
                if !matches!(m.view_ty(t), TyView::Int(1)) {
                    continue;
                }
                if !matches!(
                    op,
                    OpView::Cmp(..)
                        | OpView::Bin(..)
                        | OpView::Select(..)
                        | OpView::Cast(Cast::Trunc, _)
                ) {
                    continue;
                }
                let mut max_child_depth = 0u8;
                for_each_operand(op, |v| {
                    if let Some(u) = resolve_target(v, &folded) {
                        max_child_depth = max_child_depth.max(depth[u as usize]);
                    }
                });
                let my_depth = max_child_depth.saturating_add(1);
                if my_depth > MAX_BOOL_DEPTH {
                    continue;
                }
                // Every inlined `i1` expression MUST have exact MSL type `bool` (never `int`):
                // in C++14/MSL, `bool & bool` and `bool | bool` promote to `int`, which fails
                // overload resolution in `select(..., bool)` and `simd_ballot(bool)`.
                let expr = match op {
                    OpView::Cmp(p, x, y) => self.cmp(p, x, y).ok().map(|rhs| format!("({rhs})")),
                    OpView::Bin(bin @ (Bin::And | Bin::Or), x, y) => {
                        self.bin(t, bin, x, y).ok().map(|rhs| format!("bool({rhs})"))
                    }
                    OpView::Bin(bin, x, y) => {
                        self.bin(t, bin, x, y).ok().map(|rhs| format!("({rhs})"))
                    }
                    OpView::Cast(c, x) => self.cast(t, c, x).ok().map(|rhs| format!("({rhs})")),
                    OpView::Select(c, x, y) => {
                        if let (Ok(cs), Ok(xs), Ok(ys)) = (self.val(c), self.val(x), self.val(y)) {
                            Some(format!("bool(({cs} & {xs}) | (!{cs} & {ys}))"))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(expr) = expr
                    && norm_expr_len(&expr) <= MAX_BOOL_INLINE
                {
                    depth[idx] = my_depth;
                    self.bool_subst.insert(i, BoolSubst::Expr(expr));
                    self.unprinted[idx] = true;
                }
            }
        }
    }

    fn resolve_bool_val(&self, v: V, folded: &[Option<FoldVal>]) -> Option<FoldVal> {
        match v {
            V::Const(_) => self.m.int_value(v).map(|x| FoldVal::Bool(x != 0)),
            V::Inst(a) => {
                if let Some(fv) = folded[a as usize] {
                    Some(fv)
                } else if !self.is_unprinted(a) {
                    Some(FoldVal::Var(a))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn resolve_scalar_var(&self, v: V, folded: &[Option<FoldVal>]) -> Option<u32> {
        let V::Inst(a) = v else { return None };
        let t = self.m.view_type_of(v);
        if self.is_handle_ty(t)
            || matches!(
                self.m.view_ty(t),
                TyView::Struct(..) | TyView::Array(..) | TyView::Ptr(..) | TyView::Void
            )
            || matches!(self.m.view_inst(a).1, OpView::Gep(..) | OpView::Alloca(..))
        {
            return None;
        }
        match folded[a as usize] {
            Some(FoldVal::Var(t)) if !self.is_unprinted(t) => Some(t),
            None if !self.is_unprinted(a) => Some(a),
            _ => None,
        }
    }

    fn try_algebraic_fold(&self, i: u32, folded: &[Option<FoldVal>]) -> Option<FoldVal> {
        let m = self.m;
        let (t, op) = m.view_inst(i);
        let is_bool = matches!(m.view_ty(t), TyView::Int(1));

        if !is_bool {
            return match op {
                OpView::Select(c, x, y) => {
                    let cf = self.resolve_bool_val(c, folded);
                    match cf {
                        Some(FoldVal::Bool(true)) => self.resolve_scalar_var(x, folded).map(FoldVal::Var),
                        Some(FoldVal::Bool(false)) => self.resolve_scalar_var(y, folded).map(FoldVal::Var),
                        _ => {
                            let xr = self.resolve_scalar_var(x, folded)?;
                            let yr = self.resolve_scalar_var(y, folded)?;
                            (xr == yr).then_some(FoldVal::Var(xr))
                        }
                    }
                }
                OpView::Cast(Cast::Bitcast, x) if m.view_type_of(x) == t => {
                    self.resolve_scalar_var(x, folded).map(FoldVal::Var)
                }
                _ => None,
            };
        }

        match op {
            OpView::Bin(Bin::And, x, y) => {
                let (xf, yf) = (self.resolve_bool_val(x, folded)?, self.resolve_bool_val(y, folded)?);
                match (xf, yf) {
                    (FoldVal::Bool(false), _) | (_, FoldVal::Bool(false)) => Some(FoldVal::Bool(false)),
                    (FoldVal::Bool(true), r) | (r, FoldVal::Bool(true)) => Some(r),
                    (a, b) if a == b => Some(a),
                    (a, b) if a == b.negate() => Some(FoldVal::Bool(false)),
                    _ => None,
                }
            }
            OpView::Bin(Bin::Or, x, y) => {
                let (xf, yf) = (self.resolve_bool_val(x, folded)?, self.resolve_bool_val(y, folded)?);
                match (xf, yf) {
                    (FoldVal::Bool(true), _) | (_, FoldVal::Bool(true)) => Some(FoldVal::Bool(true)),
                    (FoldVal::Bool(false), r) | (r, FoldVal::Bool(false)) => Some(r),
                    (a, b) if a == b => Some(a),
                    (a, b) if a == b.negate() => Some(FoldVal::Bool(true)),
                    _ => None,
                }
            }
            OpView::Bin(Bin::Xor | Bin::Add | Bin::Sub, x, y) => {
                let (xf, yf) = (self.resolve_bool_val(x, folded)?, self.resolve_bool_val(y, folded)?);
                match (xf, yf) {
                    (FoldVal::Bool(false), r) | (r, FoldVal::Bool(false)) => Some(r),
                    (FoldVal::Bool(true), r) | (r, FoldVal::Bool(true)) => Some(r.negate()),
                    (a, b) if a == b => Some(FoldVal::Bool(false)),
                    (a, b) if a == b.negate() => Some(FoldVal::Bool(true)),
                    _ => None,
                }
            }
            OpView::Select(c, x, y) => {
                let (cf, xf, yf) = (
                    self.resolve_bool_val(c, folded)?,
                    self.resolve_bool_val(x, folded)?,
                    self.resolve_bool_val(y, folded)?,
                );
                match (cf, xf, yf) {
                    (FoldVal::Bool(true), t_v, _) => Some(t_v),
                    (FoldVal::Bool(false), _, e_v) => Some(e_v),
                    (_, t_v, e_v) if t_v == e_v => Some(t_v),
                    (c_v, FoldVal::Bool(true), FoldVal::Bool(false)) => Some(c_v),
                    (c_v, FoldVal::Bool(false), FoldVal::Bool(true)) => Some(c_v.negate()),
                    (c_v, FoldVal::Bool(true), e_v) if c_v == e_v => Some(c_v),
                    (c_v, FoldVal::Bool(true), e_v) if c_v == e_v.negate() => Some(FoldVal::Bool(true)),
                    (c_v, FoldVal::Bool(false), e_v) if c_v == e_v => Some(FoldVal::Bool(false)),
                    (c_v, FoldVal::Bool(false), e_v) if c_v == e_v.negate() => Some(e_v),
                    (c_v, t_v, FoldVal::Bool(false)) if c_v == t_v => Some(c_v),
                    (c_v, t_v, FoldVal::Bool(false)) if c_v == t_v.negate() => Some(FoldVal::Bool(false)),
                    (c_v, t_v, FoldVal::Bool(true)) if c_v == t_v => Some(FoldVal::Bool(true)),
                    (c_v, t_v, FoldVal::Bool(true)) if c_v == t_v.negate() => Some(t_v),
                    _ => None,
                }
            }
            OpView::Cmp(p, x, y) if matches!(m.view_ty(m.view_type_of(x)), TyView::Int(1)) => {
                let (xf, yf) = (self.resolve_bool_val(x, folded)?, self.resolve_bool_val(y, folded)?);
                match p {
                    pred::EQ => match (xf, yf) {
                        (FoldVal::Bool(true), r) | (r, FoldVal::Bool(true)) => Some(r),
                        (FoldVal::Bool(false), r) | (r, FoldVal::Bool(false)) => Some(r.negate()),
                        (a, b) if a == b => Some(FoldVal::Bool(true)),
                        (a, b) if a == b.negate() => Some(FoldVal::Bool(false)),
                        _ => None,
                    },
                    pred::NE => match (xf, yf) {
                        (FoldVal::Bool(false), r) | (r, FoldVal::Bool(false)) => Some(r),
                        (FoldVal::Bool(true), r) | (r, FoldVal::Bool(true)) => Some(r.negate()),
                        (a, b) if a == b => Some(FoldVal::Bool(false)),
                        (a, b) if a == b.negate() => Some(FoldVal::Bool(true)),
                        _ => None,
                    },
                    _ => None,
                }
            }
            OpView::Cast(Cast::Bitcast, x) if m.view_type_of(x) == t => {
                self.resolve_bool_val(x, folded)
            }
            _ => None,
        }
    }
}
