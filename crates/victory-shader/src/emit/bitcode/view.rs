//! A read-only view of a [`Module`] for writers other than the bitcode one: the direct MSL
//! printer ([`crate::msl`]) prints the same module the DXIL path writes. Nothing here changes
//! a module or what [`Module::write`] makes of it.

use super::{Bin, Cast, Const, Module, Op, Rmw, Term, Ty, TypeDef, V};

/// A type.
#[derive(Debug, Clone, Copy)]
pub(crate) enum TyView<'a> {
    Void,
    Int(u32),
    Float,
    Half,
    Double,
    /// Pointee and address space.
    Ptr(Ty, u32),
    /// Name (if any) and fields.
    Struct(Option<&'a str>, &'a [Ty]),
    Array(u32, Ty),
    Func,
}

/// A module constant.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ConstView<'a> {
    Int(i64),
    /// The bits of a float (of the constant's type).
    Float(u32),
    Undef,
    /// Constant ids of the fields.
    Aggregate(&'a [u32]),
}

/// An instruction.
#[derive(Debug, Clone, Copy)]
pub(crate) enum OpView<'a> {
    Bin(Bin, V, V),
    Cast(Cast, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    /// Callee name and arguments.
    Call(&'a str, &'a [V]),
    /// (value, predecessor block).
    Phi(&'a [(V, usize)]),
    /// Pointee type, base pointer, indices.
    Gep(Ty, V, &'a [V]),
    /// Allocated type and count.
    Alloca(Ty, V),
    Load(V),
    /// Pointer, value.
    Store(V, V),
    AtomicRmw(Rmw, V, V),
    /// Pointer, expected, new.
    CmpXchg(V, V, V),
}

/// A global variable.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GlobalView<'a> {
    pub name: &'a str,
    /// The variable's type (not its pointer's).
    pub ty: Ty,
    pub space: u32,
    /// The constant it is initialised with (a constant table).
    pub init: Option<u32>,
}

impl Module {
    pub(crate) fn view_ty(&self, t: Ty) -> TyView<'_> {
        match &self.types[t.0 as usize] {
            TypeDef::Void => TyView::Void,
            TypeDef::Int(b) => TyView::Int(*b),
            TypeDef::Float => TyView::Float,
            TypeDef::Half => TyView::Half,
            TypeDef::Double => TyView::Double,
            TypeDef::Ptr(p, space) => TyView::Ptr(*p, *space),
            TypeDef::Struct(name, fields) => TyView::Struct(name.as_deref(), fields),
            TypeDef::Array(n, e) => TyView::Array(*n, *e),
            TypeDef::Func(..) => TyView::Func,
        }
    }

    /// Constant `c` (a [`V::Const`] id) and its type.
    pub(crate) fn view_const(&self, c: u32) -> (Ty, ConstView<'_>) {
        let (ty, value) = &self.consts[c as usize];
        let value = match value {
            Const::Int(x) => ConstView::Int(*x),
            Const::Float(bits) => ConstView::Float(*bits),
            Const::Undef => ConstView::Undef,
            Const::Aggregate(ids) => ConstView::Aggregate(ids),
        };
        (*ty, value)
    }

    pub(crate) fn view_global_count(&self) -> usize {
        self.globals.len()
    }

    pub(crate) fn view_global(&self, g: u32) -> GlobalView<'_> {
        let g = &self.globals[g as usize];
        GlobalView {
            name: &g.name,
            ty: g.ty,
            space: g.space,
            init: g.init,
        }
    }

    pub(crate) fn view_block_count(&self) -> usize {
        self.blocks.len()
    }

    pub(crate) fn view_phis(&self, b: usize) -> &[u32] {
        &self.blocks[b].phis
    }

    pub(crate) fn view_body(&self, b: usize) -> &[u32] {
        &self.blocks[b].body
    }

    pub(crate) fn view_term(&self, b: usize) -> Option<Term> {
        self.blocks[b].term
    }

    /// Instruction `i`'s result type and operation.
    pub(crate) fn view_inst(&self, i: u32) -> (Ty, OpView<'_>) {
        let inst = &self.insts[i as usize];
        let op = match &inst.op {
            Op::Bin(b, x, y) => OpView::Bin(*b, *x, *y),
            Op::Cast(c, x) => OpView::Cast(*c, *x),
            Op::Cmp(p, x, y) => OpView::Cmp(*p, *x, *y),
            Op::Select(c, t, f) => OpView::Select(*c, *t, *f),
            Op::Extract(x, k) => OpView::Extract(*x, *k),
            Op::Call(f, args) => OpView::Call(&self.funcs[*f as usize].name, args),
            Op::Phi(inc) => OpView::Phi(inc),
            Op::Gep(t, p, idx) => OpView::Gep(*t, *p, idx),
            Op::Alloca(t, n) => OpView::Alloca(*t, *n),
            Op::Load(p) => OpView::Load(*p),
            Op::Store(p, x) => OpView::Store(*p, *x),
            Op::AtomicRmw(op, p, x) => OpView::AtomicRmw(*op, *p, *x),
            Op::CmpXchg(p, e, n) => OpView::CmpXchg(*p, *e, *n),
        };
        (inst.ty, op)
    }

    /// The type of any value (see [`Module::type_of`]).
    pub(crate) fn view_type_of(&self, v: V) -> Ty {
        self.type_of(v)
    }

    /// Which instructions [`Module::write`] writes (indexed by instruction).
    pub(crate) fn view_live(&self) -> Vec<bool> {
        self.live()
    }

    /// The blocks reached from the entry (block 0).
    pub(crate) fn view_reached(&self) -> Vec<bool> {
        self.reached()
    }

    /// Whether `v` is a private split-wave slot that must stay in memory.
    pub(crate) fn view_spill_slot(&self, v: V) -> bool {
        self.wave_spill_slots.contains(&v)
    }

    /// Per instruction, the fields of its struct result anything (live or not) reads: bit `k`
    /// for an `extractvalue` of field `k`, every bit for any other read (a whole-value operand
    /// or a branch condition, or a field past 7).
    pub(crate) fn view_fields_read(&self) -> Vec<u8> {
        let mut read = vec![0u8; self.insts.len()];
        for inst in &self.insts {
            match inst.op {
                Op::Extract(V::Inst(a), k) => read[a as usize] |= 1u8.checked_shl(k).unwrap_or(!0),
                ref op => super::for_each_operand(op, |v| {
                    if let V::Inst(a) = v {
                        read[a as usize] = !0;
                    }
                }),
            }
        }
        for b in &self.blocks {
            if let Some(Term::CondBr(V::Inst(a), ..)) = b.term {
                read[a as usize] = !0;
            }
        }
        read
    }

    /// Whether any instruction (live or not) or branch reads the result of instruction `i`.
    pub(crate) fn view_is_read(&self, i: u32) -> bool {
        let target = V::Inst(i);
        let mut read = false;
        for inst in &self.insts {
            super::for_each_operand(&inst.op, |v| read |= v == target);
            if read {
                return true;
            }
        }
        self.blocks
            .iter()
            .any(|b| matches!(b.term, Some(Term::CondBr(c, ..)) if c == target))
    }
}
