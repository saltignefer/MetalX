//! A DXIL module and its LLVM 3.7 bitcode, written with unabbreviated
//! records only (the format DXIL fixes; codes from LLVM's `LLVMBitCodes.h`).
//!
//! Values are symbolic while the module is built ([`V`]) and numbered when
//! it is written: functions, then constants (all at module level), then the
//! instructions of `main` in block order.

use crate::fxhash::{FxHashMap, FxHashSet};

pub mod census;
pub mod opt;
#[cfg(test)]
pub(super) mod const_eval_tests;
#[cfg(test)]
pub(super) mod thread_ticket_tests;
pub(super) mod paired;
pub(crate) mod region_sync;
pub(crate) mod view;
pub(crate) mod wave_schedule;
mod wave_spills;
pub(crate) mod wave_xcl;
pub(crate) mod xcl_banks;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Ty(u32);

/// What the lowering made an instruction for, where it says so (counted by
/// [`census`], nothing else reads it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tag {
    /// The select that keeps a register's old value in lanes a guard masks.
    Guard,
    /// An index clamp the translation adds (the console has none).
    Clamp,
    /// The iteration counter and limit test the translation adds to a loop.
    Counter,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeDef {
    Void,
    Int(u32),
    Float,
    Half,
    Double,
    /// Pointee and address space.
    Ptr(Ty, u32),
    Struct(Option<String>, Vec<Ty>),
    Array(u32, Ty),
    Func(Ty, Vec<Ty>),
}

/// A value: a global variable, a function, a module constant, or an
/// instruction result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum V {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

/// A global variable declaration (thread-group shared memory).
struct Global {
    name: String,
    ty: Ty,
    /// Its pointer type.
    ptr: Ty,
    space: u32,
    /// An internal constant with this initialiser (a constant table).
    init: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Const {
    Int(i64),
    Float(u32),
    Undef,
    Aggregate(Vec<u32>),
}

/// LLVM binary opcodes (the same codes serve the float forms).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bin {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
}

/// `atomicrmw` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rmw {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cast {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FpToUi = 3,
    FpToSi = 4,
    UiToFp = 5,
    SiToFp = 6,
    /// `fptrunc`: made only as `float` to `half`, rounding to nearest even
    /// (`VICTORY_SHADER_F16_NEAREST_NATIVE`, `lower/round16.rs`).
    FpTrunc = 7,
    Bitcast = 11,
}

/// The bits of 65504.0, the largest finite 16-bit float.
pub(super) const HALF_MAX_BITS: u32 = 0x477F_E000;

/// Compare predicates: floats 0-15, integers 32-41.
pub(crate) mod pred {
    pub const FALSE: u8 = 0;
    pub const OEQ: u8 = 1;
    pub const OGT: u8 = 2;
    pub const OGE: u8 = 3;
    pub const OLT: u8 = 4;
    pub const OLE: u8 = 5;
    // Not emitted: the AMD D3D12 driver treats it as UNE, so `v_cmp_lg`
    // lowers as OLT | OGT instead.
    #[allow(dead_code)]
    pub const ONE: u8 = 6;
    pub const ORD: u8 = 7;
    pub const UNO: u8 = 8;
    pub const UEQ: u8 = 9;
    pub const UGT: u8 = 10;
    pub const UGE: u8 = 11;
    pub const ULT: u8 = 12;
    pub const ULE: u8 = 13;
    pub const UNE: u8 = 14;
    pub const TRUE: u8 = 15;
    pub const EQ: u8 = 32;
    pub const NE: u8 = 33;
    pub const IUGT: u8 = 34;
    pub const IUGE: u8 = 35;
    pub const IULT: u8 = 36;
    pub const IULE: u8 = 37;
    pub const SGT: u8 = 38;
    pub const SGE: u8 = 39;
    pub const SLT: u8 = 40;
    pub const SLE: u8 = 41;
}

#[derive(Debug, Clone)]
enum Op {
    Bin(Bin, V, V),
    Cast(Cast, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    /// Filled in later: (value, block).
    Phi(Vec<(V, usize)>),
    /// `getelementptr` over the pointee type, from a pointer.
    Gep(Ty, V, Vec<V>),
    /// Private storage for one per-thread value.
    Alloca(Ty, V),
    Load(V),
    /// Pointer, value.
    Store(V, V),
    AtomicRmw(Rmw, V, V),
    /// Pointer, expected, new; returns `{i32, i1}`.
    CmpXchg(V, V, V),
}

#[derive(Debug, Clone)]
struct Inst {
    ty: Ty,
    op: Op,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Term {
    Br(usize),
    CondBr(V, usize, usize),
    Ret,
}

#[derive(Debug, Clone, Default)]
struct Block {
    phis: Vec<u32>,
    body: Vec<u32>,
    term: Option<Term>,
}

/// Function attributes of a `dx.op` declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Attr {
    ReadNone = 1,
    NoUnwind = 2,
    ReadOnly = 3,
    /// Barriers.
    NoDuplicate = 4,
}

struct Func {
    name: String,
    ty: Ty,
    attr: Option<Attr>,
    body: bool,
}

/// A metadata node operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Md(u32);

enum MdDef {
    Str(String),
    Value(Ty, V),
    Node(Vec<Option<Md>>),
}

#[derive(Default)]
pub(crate) struct Module {
    types: Vec<TypeDef>,
    type_ids: FxHashMap<TypeDef, u32>,
    consts: Vec<(Ty, Const)>,
    const_ids: FxHashMap<(Ty, Const), u32>,
    globals: Vec<Global>,
    funcs: Vec<Func>,
    func_ids: FxHashMap<String, u32>,
    insts: Vec<Inst>,
    blocks: Vec<Block>,
    mds: Vec<MdDef>,
    named: Vec<(String, Vec<Md>)>,
    /// See [`Tag`]: by instruction.
    tags: FxHashMap<u32, Tag>,
    /// Private split-wave slots that must survive LLVM memory promotion.
    wave_spill_slots: FxHashSet<V>,
    /// Slim half-leader `exchange_halves` LDS stores to wrap in a shared-IR `waveIsFirstLane`
    /// branch before bitcode/MSL emission (`guard_exchange_stores`).
    exchange_stores: FxHashSet<u32>,
}

impl Module {
    pub(crate) fn mark_exchange_store(&mut self, id: u32) {
        self.exchange_stores.insert(id);
    }

    /// Wraps every surviving marked slim `exchange_halves` store in a shared-IR
    /// `dx.op.waveIsFirstLane` branch (`block --(leader)--> then -> join`), reconverging at
    /// `join` strictly before the following `dx.op.barrier` / dispatcher yield. Runs post-lowering
    /// so no caller holds stale block indices.
    pub(crate) fn guard_exchange_stores(&mut self) {
        if self.exchange_stores.is_empty() {
            return;
        }
        let mut stores = std::mem::take(&mut self.exchange_stores);
        let i1t = self.int(1);
        let i32t = self.int(32);
        let fty = self.func_ty(i1t, vec![i32t]);
        let f_first = self.function("dx.op.waveIsFirstLane", fty, Some(Attr::NoUnwind), false);
        let k110 = self.i32(110);
        let mut b = 0;
        while b < self.blocks.len() {
            let Some(pos) = self.blocks[b].body.iter().position(|id| stores.contains(id)) else {
                b += 1;
                continue;
            };
            let after = self.blocks[b].body.split_off(pos + 1);
            let store_id = self.blocks[b].body.pop().unwrap();
            stores.remove(&store_id);
            let orig_term = self.blocks[b].term.take();
            let leader = self.call(b, f_first, vec![k110]);
            let then = self.new_block();
            let join = self.new_block();
            self.blocks[b].term = Some(Term::CondBr(leader, then, join));
            self.blocks[then].body.push(store_id);
            self.blocks[then].term = Some(Term::Br(join));
            self.blocks[join].body = after;
            if let Some(term) = orig_term {
                self.blocks[join].term = Some(term);
                for &succ in successors(Some(term)).iter() {
                    let phis = self.blocks[succ].phis.clone();
                    for phi_id in phis {
                        if let Op::Phi(ref mut incoming) = self.insts[phi_id as usize].op {
                            for (_, pred) in incoming.iter_mut() {
                                if *pred == b {
                                    *pred = join;
                                }
                            }
                        }
                    }
                }
            }
            b += 1;
        }
    }

    /// For each shared-memory store: its dword index without added constants is
    /// `x + op(y, k)`; gives (op, k), or `None` for another shape.
    #[cfg(test)]
    pub(super) fn lds_store_lanes(&self) -> Vec<Option<(Bin, i64)>> {
        let int = |v: V| match v {
            V::Const(c) => match self.consts[c as usize].1 {
                Const::Int(n) => Some(n),
                _ => None,
            },
            _ => None,
        };
        let op = |v: V| match v {
            V::Inst(i) => Some(&self.insts[i as usize].op),
            _ => None,
        };
        let reached = self.reached();
        let mut out = Vec::new();
        for (_, block) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &id in &block.body {
                let Op::Store(p, _) = self.insts[id as usize].op else { continue };
                if !matches!(self.types[self.type_of(p).0 as usize], TypeDef::Ptr(_, 3)) {
                    continue;
                }
                let Some(Op::Gep(_, _, idx)) = op(p) else { out.push(None); continue };
                let mut index = idx[1];
                while let Some(&Op::Bin(Bin::Add, x, k)) = op(index) && int(k).is_some() {
                    index = x;
                }
                out.push(match op(index) {
                    Some(&Op::Bin(Bin::Add, _, y)) => match op(y) {
                        Some(&Op::Bin(b, _, k)) => int(k).map(|k| (b, k)),
                        _ => None,
                    },
                    _ => None,
                });
            }
        }
        out
    }

    #[cfg(test)]
    pub(super) fn assert_phi_predecessors(&self) {
        let reached = self.reached();
        let mut preds = vec![FxHashSet::default(); self.blocks.len()];
        for (from, block) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &to in successors(block.term).iter() {
                preds[to].insert(from);
            }
        }
        let live = self.live();
        for (b, block) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &id in block.phis.iter().filter(|&&id| live[id as usize]) {
                let Op::Phi(args) = &self.insts[id as usize].op else { unreachable!() };
                let from: FxHashSet<_> = args.iter().map(|&(_, from)| from).collect();
                assert_eq!(from, preds[b], "phi {id} in block {b}");
                assert_eq!(from.len(), args.len(), "duplicate phi inputs in block {b}");
            }
        }
    }

    fn ty(&mut self, def: TypeDef) -> Ty {
        if let Some(&t) = self.type_ids.get(&def) {
            return Ty(t);
        }
        let t = self.types.len() as u32;
        self.types.push(def.clone());
        self.type_ids.insert(def, t);
        Ty(t)
    }

    pub fn void(&mut self) -> Ty {
        self.ty(TypeDef::Void)
    }
    pub fn int(&mut self, bits: u32) -> Ty {
        self.ty(TypeDef::Int(bits))
    }
    pub fn float(&mut self) -> Ty {
        self.ty(TypeDef::Float)
    }
    pub fn half(&mut self) -> Ty {
        self.ty(TypeDef::Half)
    }
    pub fn double(&mut self) -> Ty {
        self.ty(TypeDef::Double)
    }
    pub fn ptr(&mut self, to: Ty) -> Ty {
        self.ty(TypeDef::Ptr(to, 0))
    }
    pub fn ptr_in(&mut self, to: Ty, space: u32) -> Ty {
        self.ty(TypeDef::Ptr(to, space))
    }
    pub fn array(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Array(n, of))
    }
    pub fn named_struct(&mut self, name: &str, fields: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Struct(Some(name.into()), fields))
    }
    pub fn func_ty(&mut self, ret: Ty, params: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Func(ret, params))
    }

    fn is_void(&self, t: Ty) -> bool {
        self.types[t.0 as usize] == TypeDef::Void
    }

    fn constant(&mut self, ty: Ty, c: Const) -> V {
        if let Some(&i) = self.const_ids.get(&(ty, c.clone())) {
            return V::Const(i);
        }
        let i = self.consts.len() as u32;
        self.consts.push((ty, c.clone()));
        self.const_ids.insert((ty, c), i);
        V::Const(i)
    }

    pub fn int_const(&mut self, ty: Ty, v: i64) -> V {
        self.constant(ty, Const::Int(v))
    }
    pub fn i32(&mut self, v: u32) -> V {
        let t = self.int(32);
        self.int_const(t, i64::from(v as i32))
    }
    pub fn i8(&mut self, v: u8) -> V {
        let t = self.int(8);
        self.int_const(t, i64::from(v as i8))
    }
    pub fn bool(&mut self, v: bool) -> V {
        let t = self.int(1);
        self.int_const(t, -i64::from(v))
    }
    pub fn f32(&mut self, bits: u32) -> V {
        let t = self.float();
        self.constant(t, Const::Float(bits))
    }
    pub fn f16(&mut self, bits: u16) -> V {
        let t = self.half();
        self.constant(t, Const::Float(u32::from(bits)))
    }
    pub fn undef(&mut self, ty: Ty) -> V {
        self.constant(ty, Const::Undef)
    }
    /// A constant struct or array of constants.
    pub fn aggregate(&mut self, ty: Ty, fields: &[V]) -> V {
        let ids = fields
            .iter()
            .map(|f| match f {
                V::Const(i) => *i,
                _ => panic!("aggregate of a non-constant"),
            })
            .collect();
        self.constant(ty, Const::Aggregate(ids))
    }

    /// The value of an integer constant; `None` for anything else.
    pub fn int_value(&self, v: V) -> Option<i64> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    /// The bits of a float constant; `None` for anything else.
    #[cfg(test)]
    pub(crate) fn float_bits(&self, v: V) -> Option<u32> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Float(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    /// Gives constant `old` the content of `new` (both stay valid).
    pub fn replace_const(&mut self, old: V, new: V) {
        if let (V::Const(o), V::Const(n)) = (old, new) {
            self.consts[o as usize] = self.consts[n as usize].clone();
        }
    }

    /// Whether a `ret` is reached from block `entry` by a way around a block that calls
    /// `dx.op.barrier` with the group sync bit (or a mode that is no constant): a thread
    /// group whose waves split there would leave one waiting at the barrier for ever.
    pub(crate) fn ret_around_group_sync(&self, entry: usize) -> bool {
        let syncs = (0..self.blocks.len()).filter(|&b| {
            self.blocks[b].body.iter().any(|&i| match &self.insts[i as usize].op {
                Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.barrier" => {
                    args.get(1).and_then(|&m| self.int_value(m)).is_none_or(|m| m & 1 != 0)
                }
                _ => false,
            })
        });
        syncs.into_iter().any(|sync| {
            let mut seen = vec![false; self.blocks.len()];
            let mut stack = vec![entry];
            while let Some(b) = stack.pop() {
                if b == sync || std::mem::replace(&mut seen[b], true) {
                    continue;
                }
                match self.blocks[b].term {
                    Some(Term::Ret) => return true,
                    term => stack.extend(successors(term).iter().copied()),
                }
            }
            false
        })
    }

    /// Whether a function `name` is declared (a `dx.op` the module calls).
    pub fn declares(&self, name: &str) -> bool {
        self.func_ids.contains_key(name)
    }

    /// A function declaration (or `main` with `body`), found by name.
    pub fn function(&mut self, name: &str, ty: Ty, attr: Option<Attr>, body: bool) -> V {
        if let Some(&i) = self.func_ids.get(name) {
            return V::Func(i);
        }
        let i = self.funcs.len() as u32;
        self.funcs.push(Func {
            name: name.into(),
            ty,
            attr,
            body,
        });
        self.func_ids.insert(name.into(), i);
        V::Func(i)
    }

    /// An external global of type `ty` in address space `space` (DXIL
    /// declares thread-group shared memory this way).
    pub fn global(&mut self, name: &str, ty: Ty, space: u32) -> V {
        let ptr = self.ptr_in(ty, space);
        self.globals.push(Global {
            name: name.into(),
            ty,
            ptr,
            space,
            init: None,
        });
        V::Global(self.globals.len() as u32 - 1)
    }

    /// The bytes of threadgroup memory the module's address space 3 globals take together,
    /// each at the 4-byte alignment every global is written with and laid out by the data
    /// layout [`Self::write`] gives the module: what Metal checks against its limit for the
    /// pipeline. `u64::MAX` (past any limit) where the sum overflows or a global's type has
    /// no layout here.
    pub fn threadgroup_bytes(&self) -> u64 {
        let native16 = self.uses_native16();
        self.globals
            .iter()
            .filter(|g| g.space == 3)
            .try_fold(0u64, |at, g| {
                at.checked_next_multiple_of(4)?.checked_add(self.alloc_layout(g.ty, native16)?.0)
            })
            .unwrap_or(u64::MAX)
    }

    /// (allocation size, ABI alignment) in bytes of a value of type `ty` under the module's
    /// data layout (`native16`: `i8:8-i16:16-f16:16`, else those at 32 bits; `i1:32`,
    /// `i64:64`, `f64:64`, `p:32:32`). An array's elements are allocation-size apart; an
    /// unpacked struct puts each field at its alignment and rounds up to the largest. `None`
    /// for an integer width the layout does not name, a type with no size, or a size past
    /// `u64`.
    fn alloc_layout(&self, ty: Ty, native16: bool) -> Option<(u64, u64)> {
        let narrow: u64 = if native16 { 0 } else { 4 };
        let (size, align) = match &self.types[ty.0 as usize] {
            TypeDef::Void | TypeDef::Func(..) => return None,
            TypeDef::Int(1) => (1, 4),
            TypeDef::Int(8) => (1, narrow.max(1)),
            TypeDef::Int(16) => (2, narrow.max(2)),
            TypeDef::Half => (2, narrow.max(2)),
            TypeDef::Int(32) | TypeDef::Float | TypeDef::Ptr(..) => (4, 4),
            TypeDef::Int(64) | TypeDef::Double => (8, 8),
            TypeDef::Int(_) => return None,
            &TypeDef::Array(n, of) => {
                let (stride, align) = self.alloc_layout(of, native16)?;
                (u64::from(n).checked_mul(stride)?, align)
            }
            TypeDef::Struct(_, fields) => {
                let mut at = 0u64;
                let mut align = 1u64;
                for &f in fields {
                    let (size, a) = self.alloc_layout(f, native16)?;
                    at = at.checked_next_multiple_of(a)?.checked_add(size)?;
                    align = align.max(a);
                }
                (at, align)
            }
        };
        Some((size.checked_next_multiple_of(align)?, align))
    }

    /// An internal constant global initialised with the constant `init`.
    pub fn constant_global(&mut self, name: &str, init: V) -> V {
        let V::Const(i) = init else {
            panic!("a global initialised with a non-constant")
        };
        let ty = self.consts[i as usize].0;
        let g = self.global(name, ty, 0);
        if let V::Global(n) = g {
            self.globals[n as usize].init = Some(i);
        }
        g
    }

    /// Notes what instruction `v` is for (see [`Tag`]); only when modules
    /// are counted.
    pub fn tag(&mut self, v: V, tag: Tag) {
        if let V::Inst(i) = v
            && census::enabled()
        {
            self.tags.insert(i, tag);
        }
    }

    pub fn new_block(&mut self) -> usize {
        self.blocks.push(Block::default());
        self.blocks.len() - 1
    }

    pub fn type_of(&self, v: V) -> Ty {
        match v {
            V::Global(i) => self.globals[i as usize].ptr,
            V::Const(i) => self.consts[i as usize].0,
            V::Inst(i) => self.insts[i as usize].ty,
            V::Func(i) => {
                let t = self.funcs[i as usize].ty;
                *self
                    .type_ids
                    .get(&TypeDef::Ptr(t, 0))
                    .map(|t| Ty(*t))
                    .as_ref()
                    .expect("function pointer type")
            }
        }
    }

    /// Appends `inst` to the module's instructions (in no block yet): the one
    /// way they grow, so a guarded translation stops at
    /// [`crate::budget::MAX_INSTS`] before the vector does.
    fn append_inst(&mut self, inst: Inst) -> u32 {
        crate::budget::tick_insts(self.insts.len());
        let i = self.insts.len() as u32;
        self.insts.push(inst);
        i
    }

    fn push(&mut self, block: usize, ty: Ty, op: Op) -> V {
        let i = self.append_inst(Inst { ty, op });
        // Terminators are kept apart, so a block can still grow at its end.
        self.blocks[block].body.push(i);
        V::Inst(i)
    }

    pub fn bin(&mut self, block: usize, op: Bin, a: V, b: V) -> V {
        let ty = self.type_of(a);
        self.push(block, ty, Op::Bin(op, a, b))
    }
    pub fn cast(&mut self, block: usize, op: Cast, v: V, to: Ty) -> V {
        self.push(block, to, Op::Cast(op, v))
    }
    pub fn cmp(&mut self, block: usize, pred: u8, a: V, b: V) -> V {
        let t = self.int(1);
        self.push(block, t, Op::Cmp(pred, a, b))
    }
    pub fn select(&mut self, block: usize, c: V, t: V, f: V) -> V {
        let ty = self.type_of(t);
        self.push(block, ty, Op::Select(c, t, f))
    }
    /// Keeps NaNs and infinities out of render targets and float image stores.
    /// Checking the exponent bits also works under fast-math assumptions.
    ///
    /// `hold_inf`: an infinity becomes the largest finite 16-bit float of its
    /// sign ([`HALF_MAX_BITS`]) instead of 0. An infinity is the brightest a
    /// colour can be; made 0 it is the darkest, and the sun's disc and bright
    /// highlights came out black (ProjectLeonida/mandy 9c31718bc, after
    /// felicienradio/cold-project-vi ec62312, GPL-3.0-or-later).
    pub(super) fn finite_or_zero_f32(&mut self, block: usize, f: V, hold_inf: bool) -> V {
        let i32t = self.int(32);
        let bits = self.cast(block, Cast::Bitcast, f, i32t);
        let mask = self.i32(0x7f80_0000);
        let exponent = self.bin(block, Bin::And, bits, mask);
        let nonfinite = self.cmp(block, pred::EQ, exponent, mask);
        let zero = self.f32(0);
        let bad = if hold_inf {
            let magnitude = self.i32(0x7fff_ffff);
            let abs = self.bin(block, Bin::And, bits, magnitude);
            let infinite = self.cmp(block, pred::EQ, abs, mask);
            let held = self.half_max_of_sign(block, bits);
            self.select(block, infinite, held, zero)
        } else {
            zero
        };
        self.select(block, nonfinite, bad, f)
    }
    /// For stores whose view may hold integers: only the NaN a GPU's
    /// arithmetic makes (0x7FC00000, either sign) becomes 0, so every other
    /// bit pattern (all-ones, any other NaN pattern) of an integer format
    /// passes as it is. An infinity is stored as it is, as on the console:
    /// the title stores one for "nothing there" (the water's transmission
    /// volumetrics along a ray toward the sun), and held at 65504 it was a
    /// surface 65 km off with no light left through it, a black disc
    /// (ProjectLeonida/mandy b8bd37111, after voidopcode/vilocity 767369a,
    /// GPL-3.0).
    pub(super) fn made_nan_to_zero_f32(&mut self, block: usize, f: V) -> V {
        let i32t = self.int(32);
        let bits = self.cast(block, Cast::Bitcast, f, i32t);
        let magnitude = self.i32(0x7fff_ffff);
        let abs = self.bin(block, Bin::And, bits, magnitude);
        let quiet = self.i32(0x7fc0_0000);
        let nan = self.cmp(block, pred::EQ, abs, quiet);
        let zero = self.f32(0);
        self.select(block, nan, zero, f)
    }
    /// ±65504.0 with the sign bit of `bits` (an `i32`).
    fn half_max_of_sign(&mut self, block: usize, bits: V) -> V {
        let sign = self.i32(0x8000_0000);
        let sign = self.bin(block, Bin::And, bits, sign);
        let max = self.i32(HALF_MAX_BITS);
        let held = self.bin(block, Bin::Or, sign, max);
        let f32t = self.float();
        self.cast(block, Cast::Bitcast, held, f32t)
    }
    pub fn extract(&mut self, block: usize, agg: V, index: u32) -> V {
        let ty = match &self.types[self.type_of(agg).0 as usize] {
            TypeDef::Struct(_, f) => f[index as usize],
            TypeDef::Array(_, t) => *t,
            t => panic!("extractvalue from {t:?}"),
        };
        self.push(block, ty, Op::Extract(agg, index))
    }
    pub fn call(&mut self, block: usize, f: V, args: Vec<V>) -> V {
        let V::Func(i) = f else {
            panic!("call of a non-function")
        };
        let TypeDef::Func(ret, _) = self.types[self.funcs[i as usize].ty.0 as usize] else {
            unreachable!()
        };
        self.push(block, ret, Op::Call(i, args))
    }

    #[cfg(test)]
    pub(crate) fn handle_props(&self, h: V) -> Option<(u32, u32)> {
        let V::Inst(i) = h else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let V::Const(ci) = *args.get(2)? else { return None };
        let Const::Aggregate(fields) = &self.consts[ci as usize].1 else { return None };
        let [a, b] = fields.as_slice() else { return None };
        Some((
            self.int_value(V::Const(*a))? as u32,
            self.int_value(V::Const(*b))? as u32,
        ))
    }
    #[cfg(test)]
    pub(crate) fn is_undef(&self, v: V) -> bool {
        matches!(v, V::Const(i) if matches!(self.consts[i as usize].1, Const::Undef))
    }
    /// The operands of `v` when it is the binary operation `want`.
    #[cfg(test)]
    pub(crate) fn bin_operands(&self, v: V, want: Bin) -> Option<(V, V)> {
        let V::Inst(i) = v else { return None };
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) if op == want => Some((a, b)),
            _ => None,
        }
    }
    /// Compares of integer operands with a float predicate (below
    /// [`pred::EQ`]): an `icmp` record with an `fcmp` predicate, which LLVM's
    /// reader rejects ("Invalid icmp predicate") and Metal Shader Converter
    /// crashes on.
    #[cfg(test)]
    pub(crate) fn int_compares_with_float_predicates(&self) -> Vec<V> {
        self.blocks.iter().flat_map(|block| &block.body).filter_map(|&i| match self.insts[i as usize].op {
            Op::Cmp(p, a, _) if p < pred::EQ && matches!(self.types[self.type_of(a).0 as usize], TypeDef::Int(_)) => {
                Some(V::Inst(i))
            }
            _ => None,
        }).collect()
    }
    #[cfg(test)]
    pub(crate) fn calls(&self, name: &str) -> Vec<(V, &[V])> {
        self.blocks.iter().flat_map(|block| &block.body).filter_map(|&i| {
            match &self.insts[i as usize].op {
                Op::Call(f, args) if self.funcs[*f as usize].name == name => {
                    Some((V::Inst(i), args.as_slice()))
                }
                _ => None,
            }
        }).collect()
    }
    /// [`Self::calls`] with the block each is in.
    #[cfg(test)]
    pub(crate) fn calls_in_blocks(&self, name: &str) -> Vec<(usize, &[V])> {
        let mut out = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            for &i in &block.body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name == name
                {
                    out.push((b, args.as_slice()));
                }
            }
        }
        out
    }
    /// Every block's terminator.
    #[cfg(test)]
    pub(crate) fn terms(&self) -> Vec<Option<Term>> {
        self.blocks.iter().map(|block| block.term).collect()
    }
    /// Whether `v` is a constant or a bitcast of a constant (such as `fsrc`'s bitcast of a guest
    /// immediate into `f32`).
    pub(crate) fn is_const_or_bitcast(&self, v: V) -> bool {
        match v {
            V::Const(_) => true,
            V::Inst(i) => matches!(self.insts[i as usize].op, Op::Cast(Cast::Bitcast, V::Const(_))),
            _ => false,
        }
    }

    /// The zero-or-subnormal tests in the blocks (`Lower::zero_or_subnormal`): bit tests
    /// `icmp eq (and x, 0x7f800000), 0` and float tests `fcmp olt (FAbs x), 0x00800000`.
    #[cfg(test)]
    pub(crate) fn zero_tests(&self) -> (usize, usize) {
        let op = |v: V| match v {
            V::Inst(i) => Some(&self.insts[i as usize].op),
            _ => None,
        };
        let is = |v: V, k: i64| self.int_value(v) == Some(k);
        let masked = |v: V| {
            matches!(op(v), Some(&Op::Bin(Bin::And, x, y)) if is(x, 0x7f80_0000) || is(y, 0x7f80_0000))
        };
        let magnitude = |v: V| match op(v) {
            Some(Op::Call(f, args)) => {
                self.funcs[*f as usize].name == "dx.op.unary.f32" && args.first().is_some_and(|&o| is(o, 6))
            }
            _ => false,
        };
        let min_normal = |v: V| matches!(v, V::Const(c) if self.consts[c as usize].1 == Const::Float(0x0080_0000));
        let (mut bits, mut floats) = (0, 0);
        for &i in self.blocks.iter().flat_map(|b| &b.body) {
            match self.insts[i as usize].op {
                Op::Cmp(pred::EQ, a, b) if (is(b, 0) && masked(a)) || (is(a, 0) && masked(b)) => bits += 1,
                Op::Cmp(pred::OLT, a, b) if magnitude(a) && min_normal(b) => floats += 1,
                _ => {}
            }
        }
        (bits, floats)
    }

    /// What the zero tests of legacy multiplies cost in the blocks: the one-compare tests
    /// `fcmp olt (FMin (FAbs a) (FAbs b)), 0x00800000` (`Lower::min_zero_test`), all
    /// compares, `or`s and FMin calls.
    #[cfg(test)]
    pub(crate) fn min_zero_test_census(&self) -> [usize; 4] {
        let call = |v: V, name: &str, opcode: i64| match v {
            V::Inst(i) => matches!(&self.insts[i as usize].op, Op::Call(f, args)
                if self.funcs[*f as usize].name == name && args.first().is_some_and(|&o| self.int_value(o) == Some(opcode))),
            _ => false,
        };
        let fmin_of_abs = |v: V| {
            let V::Inst(i) = v else { return false };
            match &self.insts[i as usize].op {
                Op::Call(_, args) => {
                    call(v, "dx.op.binary.f32", 36) && args[1..].iter().all(|&x| call(x, "dx.op.unary.f32", 6))
                }
                _ => false,
            }
        };
        let min_normal = |v: V| matches!(v, V::Const(c) if self.consts[c as usize].1 == Const::Float(0x0080_0000));
        let mut counts = [0; 4];
        for &i in self.blocks.iter().flat_map(|b| &b.body) {
            match self.insts[i as usize].op {
                Op::Cmp(p, a, b) => {
                    counts[0] += usize::from(p == pred::OLT && fmin_of_abs(a) && min_normal(b));
                    counts[1] += 1;
                }
                Op::Bin(Bin::Or, ..) => counts[2] += 1,
                _ => counts[3] += usize::from(call(V::Inst(i), "dx.op.binary.f32", 36)),
            }
        }
        counts
    }

    /// Float compares (`fcmp`: a predicate below [`pred::EQ`]) in the blocks.
    #[cfg(test)]
    pub(crate) fn float_compares(&self) -> usize {
        self.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(self.insts[i as usize].op, Op::Cmp(p, ..) if p < pred::EQ))
            .count()
    }

    /// Bit tests for NaN (`Lower::is_nan_f32`: `icmp ugt (and x, 0x7fffffff), 0x7f800000`).
    #[cfg(test)]
    pub(crate) fn nan_tests(&self) -> usize {
        let is = |v: V, k: i64| self.int_value(v) == Some(k);
        let magnitude = |v: V| match v {
            V::Inst(j) => matches!(self.insts[j as usize].op,
                Op::Bin(Bin::And, x, y) if is(x, 0x7fff_ffff) || is(y, 0x7fff_ffff)),
            _ => false,
        };
        self.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(self.insts[i as usize].op,
                Op::Cmp(pred::IUGT, a, b) if magnitude(a) && is(b, 0x7f80_0000)))
            .count()
    }

    #[cfg(test)]
    pub(crate) fn clamped_int_value(&self, v: V) -> Option<u32> {
        if let Some(value) = self.int_value(v) {
            return Some(value as u32);
        }
        let V::Inst(i) = v else { return None };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Shl, lhs, rhs) => {
                self.clamped_int_value(*lhs)?.checked_shl(self.int_value(*rhs)? as u32)
            }
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                let [op, a, b] = args.as_slice() else { return None };
                (self.int_value(*op) == Some(40))
                    .then_some((self.int_value(*a)? as u32).min(self.int_value(*b)? as u32))
            }
            _ => None,
        }
    }
    #[cfg(test)]
    pub(crate) fn or_with_constant(&self, value: i64) -> bool {
        self.has_bin_with_constant(Bin::Or, value)
    }
    #[cfg(test)]
    pub(crate) fn has_bin_with_constant(&self, bin: Bin, value: i64) -> bool {
        self.blocks.iter().flat_map(|block| &block.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Bin(op, a, b)
                if op == bin && [a, b].into_iter().any(|x| self.int_value(x) == Some(value)))
        })
    }
    #[cfg(test)]
    pub(crate) fn divides_dimension_by(&self, stride: i64) -> bool {
        self.calls("dx.op.getDimensions").iter().any(|&(dims, _)| {
            self.blocks.iter().flat_map(|b| &b.body).any(|&i| {
                let Op::Bin(Bin::UDiv, V::Inst(n), denominator) = self.insts[i as usize].op else {
                    return false;
                };
                self.int_value(denominator) == Some(stride)
                    && matches!(self.insts[n as usize].op, Op::Extract(value, 0) if value == dims)
            })
        })
    }

    #[cfg(test)]
    pub(crate) fn unconditional_calls(&self) -> Vec<(&str, &[V])> {
        let mut calls = Vec::new();
        let mut block = 0;
        let mut visited = FxHashSet::default();
        while visited.insert(block) {
            let b = &self.blocks[block];
            for &i in &b.body {
                if let Op::Call(f, args) = &self.insts[i as usize].op {
                    calls.push((self.funcs[*f as usize].name.as_str(), args.as_slice()));
                }
            }
            match b.term {
                Some(Term::Br(next)) => block = next,
                _ => break,
            }
        }
        calls
    }

    /// A phi at the top of `block`; incoming values come with [`Module::set_phi`].
    pub fn phi(&mut self, block: usize, ty: Ty) -> V {
        let i = self.append_inst(Inst {
            ty,
            op: Op::Phi(Vec::new()),
        });
        self.blocks[block].phis.push(i);
        V::Inst(i)
    }
    /// The address of element `index` of the array `ptr` points to.
    pub fn element(&mut self, block: usize, ptr: V, index: V) -> V {
        let TypeDef::Ptr(arr, space) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("element of a non-pointer")
        };
        let TypeDef::Array(_, elem) = self.types[arr.0 as usize] else {
            panic!("element of a non-array")
        };
        let ty = self.ptr_in(elem, space);
        let zero = self.i32(0);
        self.push(block, ty, Op::Gep(arr, ptr, vec![zero, index]))
    }
    pub(super) fn alloca(&mut self, block: usize, ty: Ty) -> V {
        let ptr = self.ptr(ty);
        let one = self.i32(1);
        self.push(block, ptr, Op::Alloca(ty, one))
    }

    pub fn load(&mut self, block: usize, ptr: V) -> V {
        let TypeDef::Ptr(ty, _) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("load from a non-pointer")
        };
        self.push(block, ty, Op::Load(ptr))
    }
    pub fn store(&mut self, block: usize, ptr: V, value: V) {
        let void = self.void();
        self.push(block, void, Op::Store(ptr, value));
    }
    pub fn atomic(&mut self, block: usize, op: Rmw, ptr: V, value: V) -> V {
        let ty = self.type_of(value);
        self.push(block, ty, Op::AtomicRmw(op, ptr, value))
    }
    /// The old value of a compare-exchange.
    pub fn cmpxchg(&mut self, block: usize, ptr: V, expected: V, new: V) -> V {
        let (i32t, i1) = (self.type_of(new), self.int(1));
        let pair = self.ty(TypeDef::Struct(None, vec![i32t, i1]));
        let r = self.push(block, pair, Op::CmpXchg(ptr, expected, new));
        self.extract(block, r, 0)
    }

    pub fn set_phi(&mut self, phi: V, incoming: Vec<(V, usize)>) {
        let V::Inst(i) = phi else { panic!() };
        self.insts[i as usize].op = Op::Phi(incoming);
    }
    /// Insert instructions before the block's existing non-PHI instructions.
    pub(super) fn prepend_body(&mut self, block: usize, emit: impl FnOnce(&mut Self)) {
        let old_len = self.blocks[block].body.len();
        emit(self);
        self.blocks[block].body.rotate_left(old_len);
    }

    pub fn terminate(&mut self, block: usize, t: Term) {
        self.blocks[block].term = Some(t);
    }

    pub fn md_str(&mut self, s: &str) -> Md {
        self.mds.push(MdDef::Str(s.into()));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_value(&mut self, v: V) -> Md {
        let ty = self.type_of(v);
        self.mds.push(MdDef::Value(ty, v));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_node(&mut self, ops: Vec<Option<Md>>) -> Md {
        self.mds.push(MdDef::Node(ops));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn named_md(&mut self, name: &str, nodes: Vec<Md>) {
        self.named.push((name.into(), nodes));
    }

    /// The module as bitcode.
    /// Which instructions are written: every body instruction, the branch
    /// conditions, and whatever they read, transitively (a phi nothing reads
    /// is dropped). A worklist visits each instruction once, so a long chain
    /// of merges costs one pass, not one pass per merge.
    fn live(&self) -> Vec<bool> {
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for b in &self.blocks {
            for &i in &b.body {
                mark(&mut live, &mut work, V::Inst(i));
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        live
    }

    pub(super) fn uses_native16(&self) -> bool {
        if !self.type_ids.contains_key(&TypeDef::Half) {
            return false;
        }
        let live = self.live();
        live.iter().zip(&self.insts).any(|(&live, inst)| {
            live && matches!(self.types[inst.ty.0 as usize], TypeDef::Half | TypeDef::Int(16))
        })
    }

    pub fn write(&self) -> Vec<u8> {
        let mut w = Writer::default();
        w.bytes(b"BC\xC0\xDE");
        w.enter(MODULE_BLOCK, 3);
        w.record(1, &[1]); // VERSION: relative value ids

        // Attribute groups 1-4 and one list per group.
        w.enter(PARAMATTR_GROUP_BLOCK, 3);
        for (id, kinds) in [
            (1, &[18u64, 20][..]),
            (2, &[18]),
            (3, &[18, 21]),
            (4, &[12, 18]),
        ] {
            let mut r = vec![id, 0xFFFF_FFFF];
            for &k in kinds {
                r.extend([0, k]);
            }
            w.record(3, &r);
        }
        w.exit();
        w.enter(PARAMATTR_BLOCK, 3);
        for id in 1..=4 {
            w.record(2, &[id]);
        }
        w.exit();

        w.enter(TYPE_BLOCK, 4);
        w.record(1, &[self.types.len() as u64]);
        for t in &self.types {
            match t {
                TypeDef::Void => w.record(2, &[]),
                TypeDef::Float => w.record(3, &[]),
                TypeDef::Half => w.record(10, &[]),
                TypeDef::Double => w.record(4, &[]),
                TypeDef::Int(b) => w.record(7, &[u64::from(*b)]),
                TypeDef::Ptr(p, space) => w.record(8, &[u64::from(p.0), u64::from(*space)]),
                TypeDef::Array(n, e) => w.record(11, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Struct(name, fields) => {
                    let mut r = vec![0];
                    r.extend(fields.iter().map(|f| u64::from(f.0)));
                    match name {
                        Some(n) => {
                            w.record(19, &chars(n));
                            w.record(20, &r);
                        }
                        None => w.record(18, &r),
                    }
                }
                TypeDef::Func(ret, params) => {
                    let mut r = vec![0, u64::from(ret.0)];
                    r.extend(params.iter().map(|p| u64::from(p.0)));
                    w.record(21, &r);
                }
            }
        }
        w.exit();

        w.record(2, &chars("dxil-ms-dx"));
        w.record(
            3,
            &chars(if self.uses_native16() {
                "e-m:e-p:32:32-i1:32-i8:8-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-n8:16:32:64"
            } else {
                "e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64"
            }),
        );
        let first_const = (self.globals.len() + self.funcs.len()) as u64;
        for g in &self.globals {
            // [type, address space << 2 | explicit type | constant, init id
            // + 1, linkage (external 0, internal 3), log2 alignment + 1,
            // section]
            let (constant, init, linkage) = match g.init {
                Some(i) => (1, first_const + u64::from(i) + 1, 3),
                None => (0, 0, 0),
            };
            w.record(
                7,
                &[
                    u64::from(g.ty.0),
                    u64::from(g.space) << 2 | 2 | constant,
                    init,
                    linkage,
                    3,
                    0,
                ],
            );
        }
        for f in &self.funcs {
            // [type, cc, isproto, linkage, paramattr, align, section,
            // visibility, gc, unnamed_addr, prologue, dllstorage, comdat, prefix]
            let attr = f.attr.map_or(0, |a| a as u64);
            w.record(
                8,
                &[
                    u64::from(f.ty.0),
                    0,
                    u64::from(!f.body),
                    0,
                    attr,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            );
        }

        // Value ids: globals, functions, constants, instructions.
        let globals = self.globals.len() as u32;
        let funcs = globals + self.funcs.len() as u32;
        let const_id = |i: u32| u64::from(funcs + i);
        w.enter(CONSTANTS_BLOCK, 4);
        let mut current = None;
        for (ty, c) in &self.consts {
            if current != Some(*ty) {
                w.record(1, &[u64::from(ty.0)]);
                current = Some(*ty);
            }
            match c {
                Const::Undef => w.record(3, &[]),
                Const::Int(v) => w.record(4, &[signed(*v)]),
                Const::Float(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Aggregate(ids) => {
                    let r: Vec<u64> = ids.iter().map(|&i| const_id(i)).collect();
                    w.record(7, &r);
                }
            }
        }
        w.exit();

        // Phis nothing reads are left out (one register per phi makes many).
        let live = self.live();

        // Blocks are laid out in reverse postorder, so every block follows
        // its forward predecessors (drivers take a branch to an earlier
        // block for a loop's back edge).
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; self.blocks.len()];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in post.iter().enumerate() {
            pos[b] = n as u64;
        }
        // An empty latch (only a branch back to its loop header) is folded
        // into its one predecessor, so the exiting block is the latch as in
        // DXC's loops; the AMD driver hangs on divergent loops otherwise.
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for &b in &post {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut fold = vec![None; self.blocks.len()];
        for &b in &post {
            let blk = &self.blocks[b];
            if let (Some(Term::Br(h)), true, [p]) = (
                blk.term,
                // (phis nothing reads are not written: paired lanes leave some in latches)
                blk.phis.iter().all(|&i| !live[i as usize]) && blk.body.is_empty(),
                &preds[b][..],
            ) && pos[h] < pos[b]
                && !succs(*p).contains(&h)
            {
                fold[b] = Some((*p, h));
            }
        }
        let layout: Vec<usize> = post.into_iter().filter(|&b| fold[b].is_none()).collect();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in layout.iter().enumerate() {
            pos[b] = n as u64;
        }
        // Branch targets and phi blocks through folded latches.
        let target = |t: usize| fold[t].map_or(pos[t], |(_, h)| pos[h]);
        let from = |b: usize| fold[b].map_or(pos[b], |(p, _)| pos[p]);

        // Instruction value ids, in layout order.
        let base = funcs + self.consts.len() as u32;
        let mut ids = vec![u32::MAX; self.insts.len()];
        let mut next = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                if !self.is_void(self.insts[i as usize].ty) {
                    ids[i as usize] = next;
                    next += 1;
                }
            }
        }
        let abs = |v: V| -> u32 {
            match v {
                V::Global(i) => i,
                V::Func(i) => globals + i,
                V::Const(i) => funcs + i,
                V::Inst(i) => {
                    let id = ids[i as usize];
                    assert_ne!(id, u32::MAX, "use of a void value");
                    id
                }
            }
        };

        w.enter(METADATA_BLOCK, 3);
        for m in &self.mds {
            match m {
                MdDef::Str(s) => w.record(1, &chars(s)),
                MdDef::Value(ty, v) => w.record(2, &[u64::from(ty.0), u64::from(abs(*v))]),
                MdDef::Node(ops) => {
                    let r: Vec<u64> = ops
                        .iter()
                        .map(|o| o.map_or(0, |m| u64::from(m.0) + 1))
                        .collect();
                    w.record(3, &r);
                }
            }
        }
        for (name, nodes) in &self.named {
            w.record(4, &chars(name));
            let r: Vec<u64> = nodes.iter().map(|m| u64::from(m.0)).collect();
            w.record(10, &r);
        }
        w.exit();
        // The metadata kinds an LLVM 3.7 module declares, as DXC writes them.
        w.enter(METADATA_BLOCK, 3);
        for (id, kind) in [
            "dbg",
            "tbaa",
            "prof",
            "fpmath",
            "range",
            "tbaa.struct",
            "invariant.load",
            "alias.scope",
            "noalias",
            "nontemporal",
            "llvm.mem.parallel_loop_access",
            "nonnull",
            "dereferenceable",
            "dereferenceable_or_null",
        ]
        .into_iter()
        .enumerate()
        {
            let mut r = vec![id as u64];
            r.extend(chars(kind));
            w.record(6, &r);
        }
        w.exit();

        w.enter(VALUE_SYMTAB_BLOCK, 4);
        let names = self.globals.iter().map(|g| &g.name);
        for (i, name) in names.chain(self.funcs.iter().map(|f| &f.name)).enumerate() {
            let mut r = vec![i as u64];
            r.extend(chars(name));
            w.record(1, &r);
        }
        w.exit();

        w.enter(FUNCTION_BLOCK, 4);
        w.record(1, &[layout.len() as u64]);
        let mut inst_id = base;
        // The operands of variable-length records, reused across them.
        let mut r: Vec<u64> = Vec::new();
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                let inst = &self.insts[i as usize];
                let rel = |v: V| {
                    let a = abs(v);
                    assert!(a < inst_id, "forward reference outside a phi");
                    u64::from(inst_id - a)
                };
                match &inst.op {
                    Op::Bin(op, a, b) => w.record(2, &[rel(*a), rel(*b), *op as u64]),
                    Op::Cast(op, v) => w.record(3, &[rel(*v), u64::from(inst.ty.0), *op as u64]),
                    Op::Cmp(p, a, b) => w.record(28, &[rel(*a), rel(*b), u64::from(*p)]),
                    Op::Select(c, t, f) => w.record(29, &[rel(*t), rel(*f), rel(*c)]),
                    Op::Extract(a, idx) => w.record(26, &[rel(*a), u64::from(*idx)]),
                    Op::Call(f, args) => {
                        r.clear();
                        r.extend([0, 1 << 15, u64::from(self.funcs[*f as usize].ty.0)]);
                        r.push(rel(V::Func(*f)));
                        r.extend(args.iter().map(|&a| rel(a)));
                        w.record(34, &r);
                    }
                    Op::Phi(incoming) => {
                        r.clear();
                        r.push(u64::from(inst.ty.0));
                        for &(v, b) in incoming {
                            r.push(signed(i64::from(inst_id) - i64::from(abs(v))));
                            r.push(from(b));
                        }
                        w.record(16, &r);
                    }
                    Op::Gep(ty, p, idx) => {
                        r.clear();
                        r.extend([0, u64::from(ty.0), rel(*p)]);
                        r.extend(idx.iter().map(|&i| rel(i)));
                        w.record(43, &r);
                    }
                    // Explicit allocated type (bit 6), byte alignment 8.
                    Op::Alloca(ty, size) => w.record(
                        19,
                        &[
                            u64::from(ty.0),
                            u64::from(self.type_of(*size).0),
                            u64::from(abs(*size)),
                            (1 << 6) | 4,
                        ],
                    ),
                    // Alignment 4 (log2 + 1). Keep only scheduled spill
                    // storage out of the driver's SSA promotion.
                    Op::Load(p) => w.record(
                        20,
                        &[rel(*p), u64::from(inst.ty.0), 3, u64::from(self.wave_spill_slots.contains(p))],
                    ),
                    Op::Store(p, v) => w.record(
                        44,
                        &[rel(*p), rel(*v), 3, u64::from(self.wave_spill_slots.contains(p))],
                    ),
                    // Sequentially consistent, across threads.
                    Op::AtomicRmw(op, p, v) => {
                        w.record(38, &[rel(*p), rel(*v), *op as u64, 0, 6, 1])
                    }
                    Op::CmpXchg(p, c, n) => {
                        w.record(46, &[rel(*p), rel(*c), rel(*n), 0, 6, 1, 6, 0]);
                    }
                }
                if !self.is_void(inst.ty) {
                    inst_id += 1;
                }
            }
            match b.term.expect("unterminated block") {
                Term::Ret => w.record(10, &[]),
                Term::Br(t) => w.record(11, &[target(t)]),
                Term::CondBr(c, t, f) => {
                    let a = abs(c);
                    assert!(a < inst_id);
                    w.record(11, &[target(t), target(f), u64::from(inst_id - a)]);
                }
            }
        }
        w.exit();
        w.exit();
        w.finish()
    }
}

const MODULE_BLOCK: u64 = 8;
const PARAMATTR_BLOCK: u64 = 9;
const PARAMATTR_GROUP_BLOCK: u64 = 10;
const CONSTANTS_BLOCK: u64 = 11;
const FUNCTION_BLOCK: u64 = 12;
const VALUE_SYMTAB_BLOCK: u64 = 14;
const METADATA_BLOCK: u64 = 15;
const TYPE_BLOCK: u64 = 17;

/// Calls `f` with every value `op` reads, in operand order.
fn for_each_operand(op: &Op, mut f: impl FnMut(V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(*a);
            f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Alloca(_, v) | Op::Load(v) => f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        Op::Call(_, args) => args.iter().copied().for_each(f),
        Op::Phi(inc) => inc.iter().for_each(|x| f(x.0)),
        Op::Gep(_, p, idx) => {
            f(*p);
            idx.iter().copied().for_each(f);
        }
    }
}

/// A block's successors (at most two), without allocating.
struct Succs {
    to: [usize; 2],
    len: usize,
}

impl std::ops::Deref for Succs {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.to[..self.len]
    }
}

fn successors(term: Option<Term>) -> Succs {
    match term {
        Some(Term::Br(t)) => Succs { to: [t, 0], len: 1 },
        Some(Term::CondBr(_, t, f)) => Succs { to: [t, f], len: 2 },
        _ => Succs { to: [0, 0], len: 0 },
    }
}

fn chars(s: &str) -> Vec<u64> {
    s.bytes().map(u64::from).collect()
}

/// LLVM's signed VBR operand: magnitude shifted left, sign in bit 0.
fn signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (v.unsigned_abs() << 1) | 1
    }
}

// The writer uses unabbreviated records. Read the module's value symbol
// table directly, without interpreting shader instruction operands.
pub(super) fn has_vertex_attribute_symbol(bytes: &[u8]) -> bool {
    fn read(bytes: &[u8], at: &mut usize, width: usize) -> Option<u64> {
        let mut value = 0;
        for bit in 0..width {
            value |= u64::from((bytes.get(*at / 8)? >> (*at % 8)) & 1) << bit;
            *at += 1;
        }
        Some(value)
    }
    fn vbr(bytes: &[u8], at: &mut usize, width: usize) -> Option<u64> {
        let mut value = 0u64;
        let high = 1 << (width - 1);
        for shift in (0..64).step_by(width - 1) {
            let word = read(bytes, at, width)?;
            value |= (word & (high - 1)).checked_shl(shift)?;
            if word & high == 0 {
                return Some(value);
            }
        }
        None
    }
    fn block(bytes: &[u8], at: &mut usize) -> Option<(u64, usize, usize)> {
        let id = vbr(bytes, at, 8)?;
        let width = usize::try_from(vbr(bytes, at, 4)?).ok()?;
        if !(2..=32).contains(&width) {
            return None;
        }
        *at = at.next_multiple_of(32);
        let words = usize::try_from(read(bytes, at, 32)?).ok()?;
        let end = at.checked_add(words.checked_mul(32)?)?;
        (end <= bytes.len() * 8).then_some((id, width, end))
    }
    fn find(bytes: &[u8]) -> Option<bool> {
        if !bytes.starts_with(b"BC\xC0\xDE") {
            return None;
        }
        let mut at = 32;
        if read(bytes, &mut at, 2)? != 1 {
            return None;
        }
        let (id, width, end) = block(bytes, &mut at)?;
        if id != MODULE_BLOCK {
            return None;
        }
        while at < end {
            match read(bytes, &mut at, width)? {
                0 => break,
                1 => {
                    let (id, width, end) = block(bytes, &mut at)?;
                    if id == VALUE_SYMTAB_BLOCK {
                        while at < end && read(bytes, &mut at, width)? == 3 {
                            let code = vbr(bytes, &mut at, 6)?;
                            let length = vbr(bytes, &mut at, 6)?;
                            let names = [b"dx.op.attributeAtVertex.f32", b"dx.op.attributeAtVertex.i32"];
                            let mut matches = names.map(|name| code == 1 && length == (name.len() + 1) as u64);
                            for index in 0..length {
                                let value = vbr(bytes, &mut at, 6)?;
                                if index > 0 {
                                    for (matches, name) in matches.iter_mut().zip(names) {
                                        *matches &= name.get(index as usize - 1).is_some_and(|&byte| value == u64::from(byte));
                                    }
                                }
                            }
                            if matches.into_iter().any(|matched| matched) {
                                return Some(true);
                            }
                        }
                        return Some(false);
                    }
                    at = end;
                }
                3 => {
                    vbr(bytes, &mut at, 6)?;
                    let count = vbr(bytes, &mut at, 6)?;
                    for _ in 0..count { vbr(bytes, &mut at, 6)?; }
                }
                _ => return None,
            }
        }
        Some(false)
    }
    find(bytes).unwrap_or(false)
}

/// The bitstream: little-endian 32-bit words filled from bit 0.
#[derive(Default)]
struct Writer {
    words: Vec<u32>,
    cur: u64,
    bits: u32,
    /// Per open block: abbreviation width, index of its length word.
    stack: Vec<(u32, usize)>,
}

impl Writer {
    fn width(&self) -> u32 {
        self.stack.last().map_or(2, |b| b.0)
    }

    fn emit(&mut self, v: u64, width: u32) {
        debug_assert!(width == 64 || v >> width == 0);
        self.cur |= v << self.bits;
        self.bits += width;
        while self.bits >= 32 {
            self.words.push(self.cur as u32);
            self.cur >>= 32;
            self.bits -= 32;
        }
    }

    fn vbr(&mut self, mut v: u64, width: u32) {
        let hi = 1u64 << (width - 1);
        while v >= hi {
            self.emit(v & (hi - 1) | hi, width);
            v >>= width - 1;
        }
        self.emit(v, width);
    }

    fn align(&mut self) {
        if self.bits > 0 {
            self.words.push(self.cur as u32);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.emit(u64::from(x), 8);
        }
    }

    fn enter(&mut self, id: u64, width: u32) {
        self.emit(1, self.width()); // ENTER_SUBBLOCK
        self.vbr(id, 8);
        self.vbr(u64::from(width), 4);
        self.align();
        self.words.push(0);
        self.stack.push((width, self.words.len()));
    }

    fn exit(&mut self) {
        self.emit(0, self.width()); // END_BLOCK
        self.align();
        let (_, start) = self.stack.pop().expect("open block");
        self.words[start - 1] = (self.words.len() - start) as u32;
    }

    /// An unabbreviated record.
    fn record(&mut self, code: u64, ops: &[u64]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr(ops.len() as u64, 6);
        for &o in ops {
            self.vbr(o, 6);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The threadgroup bytes are the emitted layout's: an unpacked struct pads each field to
    /// its alignment, `i8`/`i16` take 4 bytes without native 16-bit types, and a sum past
    /// `u64` or a type with no layout is past any limit.
    #[test]
    fn threadgroup_bytes_follow_the_written_data_layout() {
        let shared = |build: &dyn Fn(&mut Module) -> Ty| {
            let mut m = Module::default();
            let ty = build(&mut m);
            m.global("g", ty, 3);
            m.threadgroup_bytes()
        };
        // {i8, i32}: the i32 at byte 4, 8 bytes a struct: past 32 KiB where the fields alone fit
        let pair = |m: &mut Module, n| {
            let (i8t, i32t) = (m.int(8), m.int(32));
            let s = m.named_struct("pair", vec![i8t, i32t]);
            m.array(n, s)
        };
        assert_eq!(shared(&|m| pair(m, 4097)), 32_776);
        assert_eq!(shared(&|m| pair(m, 4096)), 32_768);
        // without native 16-bit types (no half in the module) i8 and i16 are 32-bit aligned
        for bits in [8, 16] {
            assert_eq!(shared(&|m| { let t = m.int(bits); m.array(100, t) }), 400, "i{bits}");
        }
        assert_eq!(shared(&|m| { let t = m.half(); m.array(100, t) }), 400);
        let mut m = Module::default();
        let (i1, i8t, i16t, f16) = (m.int(1), m.int(8), m.int(16), m.half());
        for (t, native, narrow) in [(i1, 4, 4), (i8t, 1, 4), (i16t, 2, 4), (f16, 2, 4)] {
            let a = m.array(100, t);
            assert_eq!(m.alloc_layout(a, true).map(|l| l.0), Some(100 * native));
            assert_eq!(m.alloc_layout(a, false).map(|l| l.0), Some(100 * narrow));
        }
        // with native 16-bit types a byte array has no padding; a struct ends at its alignment
        let short = m.array(3, i8t);
        let s = m.named_struct("short", vec![i16t, i8t]);
        assert_eq!(m.alloc_layout(short, true), Some((3, 1)));
        assert_eq!(m.alloc_layout(s, true), Some((4, 2)));
        // overflow fails closed: an array product and a sum of globals past u64
        let i32t = m.int(32);
        let wide = m.array(u32::MAX, i32t);
        let huge = m.array(u32::MAX, wide);
        assert_eq!(m.alloc_layout(huge, false), None);
        let bytes_squared = |m: &mut Module| {
            let t = m.int(8);
            let w = m.array(u32::MAX, t);
            m.array(u32::MAX, w)
        };
        assert_eq!(shared(&bytes_squared), u64::MAX);
        let mut m = Module::default();
        let i32t = m.int(32);
        let wide = m.array(u32::MAX, i32t);
        let near = m.array(1 << 30, wide);
        m.global("a", near, 3);
        assert_eq!(m.threadgroup_bytes(), (1u64 << 32) * u64::from(u32::MAX));
        m.global("b", near, 3);
        assert_eq!(m.threadgroup_bytes(), u64::MAX);
        // a width the layout does not name, and a type with no size
        assert_eq!(shared(&|m| m.int(24)), u64::MAX);
        assert_eq!(shared(&|m| { let v = m.void(); m.func_ty(v, vec![]) }), u64::MAX);
    }

    #[test]
    fn vbr_and_blocks() {
        let mut w = Writer::default();
        w.vbr(5, 6);
        w.vbr(100, 6); // two chunks: 100 = 0b1100100 -> 0b100100 | 32, then 3
        assert_eq!(w.cur, 5 | (0b10_0100 << 6) | (3 << 12));
        let mut w = Writer::default();
        w.enter(8, 3);
        w.record(1, &[1]);
        w.exit();
        let bytes = w.finish();
        // header word, length word, one record word, end word.
        assert_eq!(bytes.len() % 4, 0);
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 1);
        assert_eq!(signed(-3), 7);
        assert_eq!(signed(2), 4);
    }

    /// A structured shader's shape: `stages` if/else diamonds in a row, each
    /// merge with one phi per register (as the lowering makes them), then a
    /// loop, and a tail that reads only the first `read` registers.
    fn synthetic(regs: usize, stages: usize, read: usize) -> Module {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let f = m.function("dx.op.synthetic", fty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let mut b = m.new_block();
        let mut cur: Vec<V> = (0..regs).map(|r| m.i32(r as u32)).collect();
        for s in 0..stages {
            let c = m.cmp(b, pred::EQ, cur[0], cur[s % regs]);
            let (t, e, j) = (m.new_block(), m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(c, t, e));
            let x = m.call(t, f, vec![cur[s % regs], cur[(s + 1) % regs]]);
            m.terminate(t, Term::Br(j));
            m.terminate(e, Term::Br(j));
            cur = (0..regs)
                .map(|r| {
                    let p = m.phi(j, i32t);
                    let tv = if r == s % regs { x } else { cur[r] };
                    m.set_phi(p, vec![(tv, t), (cur[r], e)]);
                    p
                })
                .collect();
            b = j;
        }
        // A loop: header phis fed back from an empty latch (which is folded).
        let (head, body, latch, exit) =
            (m.new_block(), m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        let phis: Vec<V> = (0..regs).map(|_| m.phi(head, i32t)).collect();
        let one = m.i32(1);
        let stepped: Vec<V> = phis
            .iter()
            .map(|&p| m.bin(body, Bin::Add, p, one))
            .collect();
        let c = m.cmp(body, pred::IULT, stepped[0], cur[0]);
        m.terminate(head, Term::Br(body));
        m.terminate(body, Term::CondBr(c, latch, exit));
        m.terminate(latch, Term::Br(head));
        for r in 0..regs {
            m.set_phi(phis[r], vec![(cur[r], b), (stepped[r], latch)]);
        }
        let mut acc = stepped[0];
        for &v in &stepped[1..read.max(1)] {
            acc = m.bin(exit, Bin::Add, acc, v);
        }
        let _ = m.call(exit, f, vec![acc, cur[0]]);
        m.terminate(exit, Term::Ret);
        m
    }

    /// FNV-1a, to pin a written module's exact bytes.
    fn fnv(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// Liveness as `write` computed it before the worklist: whole passes over
    /// the instructions until one changes nothing.
    fn live_by_passes(m: &Module) -> Vec<bool> {
        let mut live = vec![false; m.insts.len()];
        for b in &m.blocks {
            for &i in &b.body {
                live[i as usize] = true;
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = b.term {
                live[c as usize] = true;
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for (i, inst) in m.insts.iter().enumerate() {
                if live[i] {
                    for_each_operand(&inst.op, |v| {
                        if let V::Inst(j) = v
                            && !live[j as usize]
                        {
                            live[j as usize] = true;
                            changed = true;
                        }
                    });
                }
            }
        }
        live
    }

    #[test]
    fn worklist_liveness_matches_passes() {
        for (regs, stages, read) in [(1, 0, 1), (1, 1, 1), (4, 3, 1), (8, 17, 3), (16, 40, 16)] {
            let m = synthetic(regs, stages, read);
            let live = m.live();
            assert_eq!(live, live_by_passes(&m), "{regs} regs x {stages} stages");
        }
    }

    #[test]
    fn unread_phis_are_dropped() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let (entry, join) = (m.new_block(), m.new_block());
        let (a, b) = (m.i32(1), m.i32(2));
        m.terminate(entry, Term::Br(join));
        let read = m.phi(join, i32t);
        let unread = m.phi(join, i32t);
        // A cycle of phis that only feed each other stays dead.
        let cyc_a = m.phi(join, i32t);
        let cyc_b = m.phi(join, i32t);
        m.set_phi(read, vec![(a, entry)]);
        m.set_phi(unread, vec![(b, entry)]);
        m.set_phi(cyc_a, vec![(cyc_b, entry)]);
        m.set_phi(cyc_b, vec![(cyc_a, entry)]);
        let sum = m.bin(join, Bin::Add, read, b);
        m.terminate(join, Term::Ret);
        let ids = |v: V| match v {
            V::Inst(i) => i as usize,
            _ => unreachable!(),
        };
        let live = m.live();
        assert!(live[ids(read)] && live[ids(sum)]);
        assert!(!live[ids(unread)] && !live[ids(cyc_a)] && !live[ids(cyc_b)]);
        assert_eq!(live, live_by_passes(&m));
    }

    #[test]
    fn successors_of_each_terminator() {
        assert!(successors(None).is_empty());
        assert!(successors(Some(Term::Ret)).is_empty());
        assert_eq!(&*successors(Some(Term::Br(7))), &[7]);
        assert_eq!(&*successors(Some(Term::CondBr(V::Const(0), 3, 5))), &[3, 5]);
    }

    /// The written bytes are pinned to what the writer produced before the
    /// worklist and the reused record buffers.
    #[test]
    fn written_bytes_unchanged() {
        for ((regs, stages, read), len, hash) in [
            ((64, 64, 64), 38_916, 0x9586_730c_f953_4a45),
            ((128, 256, 32), 295_952, 0x89e5_de2d_64f0_8785),
        ] {
            let bytes = synthetic(regs, stages, read).write();
            assert_eq!((bytes.len(), fnv(&bytes)), (len, hash), "{regs}x{stages}");
        }
    }

    #[test]
    #[ignore = "benchmark: cargo test --release -p victory-shader bitcode -- --ignored --nocapture"]
    fn bench_write() {
        for (regs, stages, read) in [(64, 64, 64), (128, 256, 32), (256, 512, 256)] {
            let m = synthetic(regs, stages, read);
            let bytes = m.write();
            let runs = 5;
            let t = std::time::Instant::now();
            for _ in 0..runs {
                std::hint::black_box(m.write());
            }
            let per = t.elapsed() / runs;
            println!(
                "write {regs} regs x {stages} stages ({} insts): {per:?}, {} bytes, fnv {:#018x}",
                m.insts.len(),
                bytes.len(),
                fnv(&bytes)
            );
        }
    }

    #[test]
    fn empty_latch_with_dead_phis_is_folded() {
        // Two identical loops except one has an unread phi in its empty latch;
        // both must fold the latch and emit identical bitcode.
        let build = |with_dead_phi: bool| {
            let mut m = Module::default();
            let i32t = m.int(32);
            let void = m.void();
            let fty = m.func_ty(void, vec![i32t]);
            let f = m.function("sink", fty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let (entry, head, body, latch, exit) = (
                m.new_block(),
                m.new_block(),
                m.new_block(),
                m.new_block(),
                m.new_block(),
            );
            let (z, one, ten) = (m.i32(0), m.i32(1), m.i32(10));
            m.terminate(entry, Term::Br(head));
            let i = m.phi(head, i32t);
            m.terminate(head, Term::Br(body));
            let next = m.bin(body, Bin::Add, i, one);
            let cond = m.cmp(body, pred::IULT, next, ten);
            m.terminate(body, Term::CondBr(cond, latch, exit));
            if with_dead_phi {
                let dead = m.phi(latch, i32t);
                m.set_phi(dead, vec![(next, body)]);
            }
            m.terminate(latch, Term::Br(head));
            m.set_phi(i, vec![(z, entry), (next, latch)]);
            let _ = m.call(exit, f, vec![next]);
            m.terminate(exit, Term::Ret);
            m.write()
        };
        assert_eq!(build(false), build(true));
    }
}
