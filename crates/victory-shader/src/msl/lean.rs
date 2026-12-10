//! The lean form of the printer ([`super::Options::lean`], `VICTORY_SHADER_DIRECT_MSL_LEAN=1` on
//! the GPU side, W12-227): the same program, printed so Metal's front end builds less of it.
//!
//! * **Declarations where they are live ([`scope`]).** The plain printer declares every value
//!   read outside its own block at the top of the function. Clang's `mem2reg` then sees each
//!   one live around every enclosing loop and gives it a loop-carried `phi` at each loop header
//!   (with an `undef` entry edge), whether or not a value ever crosses the back edge. Here each
//!   such variable is declared in the innermost `{ }` scope of the printed body that holds all
//!   its uses and from whose entry it is definitely assigned before every read; a variable with
//!   one assignment that heads its uses in that scope is declared by that assignment (`const`).
//! * **Constant buffer reads without branches ([`BUFFERS_WIDE`], [`BUFFERS_U32`]).** A
//!   `constant` read takes its address first: the view's bytes when they are inside it, else a
//!   zero row of the program's own (`vm_zero_u4`). A null view's address 0 is never read.
//! * **Device buffer vectors with one bounds branch.** `vm_ld4` past the end of a view reads
//!   its whole dwords from addresses inside the view and selects 0 for the rest.
//! * **SRV texel loads are the plain form's** (`ops.rs` `texture_load`): with
//!   `VICTORY_SHADER_DMSL_TEX_READ_OPT` off (the default) they keep the level and size bounds, as
//!   D3D reads 0 out of bounds where Metal reads (0, 0, 0, 1) for a format without alpha, and a
//!   view's component mapping can route that 1 into any channel (see `tex_read.rs` for the
//!   opt-in `lod == 0` fast paths).
//!
//! This file is keyed apart (`crate::LEAN_PATH`): only a source printed lean reads it, and only
//! those keys hash it. `scripts/formal/direct_msl_lean/check.py` models [`scope`] and the
//! helpers below.

use crate::fxhash::FxHashMap;

/// Whether a `VICTORY_SHADER_DIRECT_MSL_LEAN` value asks for the lean form: `1` or `on`, trimmed
/// (the GPU backend's reading, `metal_direct_msl_lean::on_for`, the launcher's
/// `OFF_UNLESS_ON_LEVERS` reading, and `examples/msl_why.rs`'s).
pub fn lever_on(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

// ---- prelude: the buffer helpers of the lean form, in place of `abi.rs`'s ----

macro_rules! lean_views_wide {
    () => {
        r#"// A buffer view: its base and its size in bytes (~0: a root descriptor, unbounded).
struct VBuf { device uchar* p; ulong size; };
struct VCBuf { constant uchar* p; ulong size; };

static inline VBuf vm_heap_buf(constant uchar* res, uint i) {
    constant VEntry* e = (constant VEntry*)(res + ulong(i) * 24ul);
    return VBuf{e->va, ulong(e->meta_lo)};
}
static inline VCBuf vm_heap_cbuf(constant uchar* res, uint i) {
    constant VEntryC* e = (constant VEntryC*)(res + ulong(i) * 24ul);
    return VCBuf{e->va, ulong(e->meta_lo)};
}
static inline VBuf vm_root_buf(constant uchar* top, uint off) {
    return VBuf{((constant VPtr*)(top + off))->p, ~0ul};
}
static inline VCBuf vm_root_cbuf(constant uchar* top, uint off) {
    return VCBuf{((constant VCPtr*)(top + off))->p, ~0ul};
}
static inline VBuf vm_table_buf(constant uchar* top, uint off) {
    constant VEntry* e = (constant VEntry*)(((constant VTab*)(top + off))->e);
    return VBuf{e->va, ulong(e->meta_lo)};
}
static inline VCBuf vm_table_cbuf(constant uchar* top, uint off) {
    constant VEntryC* e = (constant VEntryC*)(((constant VTabC*)(top + off))->e);
    return VCBuf{e->va, ulong(e->meta_lo)};
}

// D3D bounds per dword: a read past the view gives 0, a write past it is dropped.
static inline bool vm_fits(ulong size, ulong off, ulong n) { return size >= n && off <= size - n; }
static inline bool vm_in(ulong size, ulong off) { return vm_fits(size, off, 4ul); }
static inline uint vm_ld(VBuf b, ulong off) {
    return vm_in(b.size, off) ? *(device const uint*)(b.p + off) : 0u;
}
static inline void vm_st(VBuf b, ulong off, uint v) {
    if (vm_in(b.size, off)) { *(device uint*)(b.p + off) = v; }
}
// Lean: a constant read takes its address first, the view's bytes [off, off + n) when they
// are inside it, else the zero row: one select and one load, no branch, and a null view
// (address 0, size 0) is never read.
constant uint4 vm_zero_u4 = uint4(0u);
static inline constant uchar* vm_cat(VCBuf b, ulong off, ulong n) {
    return vm_fits(b.size, off, n) ? b.p + off : (constant uchar*)&vm_zero_u4;
}
static inline uint vm_cld(VCBuf b, ulong off) {
    return *(constant uint*)vm_cat(b, off, 4ul);
}
// A row at the view's end: each whole dword inside (dword k when [off, off + 4k + 4) is), the
// rest from the zero row.
static inline uint4 vm_cld4_tail(VCBuf b, ulong off) {
    constant uchar* z = (constant uchar*)&vm_zero_u4;
    return uint4(*(constant uint*)vm_cat(b, off, 4ul),
                 *(constant uint*)(vm_fits(b.size, off, 8ul) ? b.p + off + 4ul : z),
                 *(constant uint*)(vm_fits(b.size, off, 12ul) ? b.p + off + 8ul : z),
                 0u);
}
static inline uint4 vm_cld4(VCBuf b, ulong off) {
    uint4 v = uint4(*(constant packed_uint4*)vm_cat(b, off, 16ul));
    return vm_fits(b.size, off, 16ul) ? v : vm_cld4_tail(b, off);
}
// Lean: a vector past the view's end. Once its first dword is inside, every lane reads an
// address inside the view (its own dword when that is inside, else the first again) and
// keeps 0 for a dword outside: one bounds branch, no per-lane branch.
static inline uint4 vm_ld4(VBuf b, ulong off) {
    if (vm_fits(b.size, off, 16ul)) return uint4(*(device const packed_uint4*)(b.p + off));
    if (!vm_in(b.size, off)) return uint4(0u);
    device const uchar* q = b.p + off;
    bool y = vm_fits(b.size, off, 8ul), z = vm_fits(b.size, off, 12ul);
    uint ly = *(device const uint*)(y ? q + 4ul : q);
    uint lz = *(device const uint*)(z ? q + 8ul : q);
    return uint4(*(device const uint*)q, y ? ly : 0u, z ? lz : 0u, 0u);
}
// At most the first dword of a pair at the end of a view is inside: `vm_ld` of `off` alone.
static inline uint2 vm_ld2(VBuf b, ulong off) {
    if (vm_fits(b.size, off, 8ul)) return uint2(*(device const packed_uint2*)(b.p + off));
    return uint2(vm_ld(b, off), 0u);
}
static inline void vm_st4_tail(VBuf b, ulong off, uint4 v) {
    if (off >= b.size) return;
    ulong rem = b.size - off;
    if (rem >= 4ul) *(device uint*)(b.p + off) = v.x;
    if (rem >= 8ul) *(device uint*)(b.p + off + 4ul) = v.y;
    if (rem >= 12ul) *(device uint*)(b.p + off + 8ul) = v.z;
}
static inline void vm_st4(VBuf b, ulong off, uint4 v) {
    if (vm_fits(b.size, off, 16ul)) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }
    vm_st4_tail(b, off, v);
}
static inline void vm_st2(VBuf b, ulong off, uint2 v) {
    if (vm_fits(b.size, off, 8ul)) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }
    vm_st(b, off, v.x);
}
"#
    };
}

macro_rules! lean_views_u32 {
    () => {
        r#"// A buffer view: its base, its size in bytes, and `full`: a root descriptor, all 2^32 bytes the
// 32-bit offsets reach (its `size` 0xffffffff is then only a stand-in for `getDimensions`). A
// heap view of 0xffffffff bytes is not full: its last byte is 0xfffffffe.
struct VBuf { device uchar* p; uint size; bool full; };
struct VCBuf { constant uchar* p; uint size; bool full; };

static inline VBuf vm_heap_buf(constant uchar* res, uint i) {
    constant VEntry* e = (constant VEntry*)(res + ulong(i) * 24ul);
    return VBuf{e->va, e->meta_lo, false};
}
static inline VCBuf vm_heap_cbuf(constant uchar* res, uint i) {
    constant VEntryC* e = (constant VEntryC*)(res + ulong(i) * 24ul);
    return VCBuf{e->va, e->meta_lo, false};
}
static inline VBuf vm_root_buf(constant uchar* top, uint off) {
    return VBuf{((constant VPtr*)(top + off))->p, 0xffffffffu, true};
}
static inline VCBuf vm_root_cbuf(constant uchar* top, uint off) {
    return VCBuf{((constant VCPtr*)(top + off))->p, 0xffffffffu, true};
}
static inline VBuf vm_table_buf(constant uchar* top, uint off) {
    constant VEntry* e = (constant VEntry*)(((constant VTab*)(top + off))->e);
    return VBuf{e->va, e->meta_lo, false};
}
static inline VCBuf vm_table_cbuf(constant uchar* top, uint off) {
    constant VEntryC* e = (constant VEntryC*)(((constant VTabC*)(top + off))->e);
    return VCBuf{e->va, e->meta_lo, false};
}

// D3D bounds per dword, with `uint` offsets: see the plain prelude. No offset wraps back into
// a view (`vm_off_mad`, `vm_off_add` give 0xffffffff for one past 32 bits).
static inline uint vm_off_add(uint a, uint b) { uint s = a + b; return s < a ? 0xffffffffu : s; }
static inline uint vm_off_mad(uint i, uint stride, uint e) { return mulhi(i, stride) != 0u ? 0xffffffffu : vm_off_add(i * stride, e); }
static inline bool vm_fits(uint size, uint off, uint n) { return size >= n && off <= size - n; }
static inline bool vm_in(uint size, uint off) { return vm_fits(size, off, 4u); }
static inline bool vm_bfits(bool full, uint size, uint off, uint n) { return full ? off <= 0xffffffffu - (n - 1u) : vm_fits(size, off, n); }
static inline bool vm_bin(bool full, uint size, uint off) { return vm_bfits(full, size, off, 4u); }
static inline uint vm_ld(VBuf b, uint off) {
    return vm_bin(b.full, b.size, off) ? *(device const uint*)(b.p + off) : 0u;
}
static inline void vm_st(VBuf b, uint off, uint v) {
    if (vm_bin(b.full, b.size, off)) { *(device uint*)(b.p + off) = v; }
}
// Lean: a constant read takes its address first, the view's bytes [off, off + n) when they
// are inside it, else the zero row: one select and one load, no branch, and a null view
// (address 0, size 0) is never read.
constant uint4 vm_zero_u4 = uint4(0u);
static inline constant uchar* vm_cat(VCBuf b, uint off, uint n) {
    return vm_bfits(b.full, b.size, off, n) ? b.p + off : (constant uchar*)&vm_zero_u4;
}
static inline uint vm_cld(VCBuf b, uint off) {
    return *(constant uint*)vm_cat(b, off, 4u);
}
// A row at the view's end: each whole dword inside (dword k when [off, off + 4k + 4) is), the
// rest from the zero row. A lane is offset only once `vm_bfits` covers it.
static inline uint4 vm_cld4_tail(VCBuf b, uint off) {
    constant uchar* z = (constant uchar*)&vm_zero_u4;
    return uint4(*(constant uint*)vm_cat(b, off, 4u),
                 *(constant uint*)(vm_bfits(b.full, b.size, off, 8u) ? b.p + off + 4u : z),
                 *(constant uint*)(vm_bfits(b.full, b.size, off, 12u) ? b.p + off + 8u : z),
                 0u);
}
static inline uint4 vm_cld4(VCBuf b, uint off) {
    uint4 v = uint4(*(constant packed_uint4*)vm_cat(b, off, 16u));
    return vm_bfits(b.full, b.size, off, 16u) ? v : vm_cld4_tail(b, off);
}
// Lean: a vector past the view's end. Once its first dword is inside, every lane reads an
// address inside the view (its own dword when that is inside, else the first again) and
// keeps 0 for a dword outside: one bounds branch, no per-lane branch.
static inline uint4 vm_ld4(VBuf b, uint off) {
    if (vm_bfits(b.full, b.size, off, 16u)) return uint4(*(device const packed_uint4*)(b.p + off));
    if (!vm_bin(b.full, b.size, off)) return uint4(0u);
    device const uchar* q = b.p + off;
    bool y = vm_bfits(b.full, b.size, off, 8u), z = vm_bfits(b.full, b.size, off, 12u);
    uint ly = *(device const uint*)(y ? q + 4u : q);
    uint lz = *(device const uint*)(z ? q + 8u : q);
    return uint4(*(device const uint*)q, y ? ly : 0u, z ? lz : 0u, 0u);
}
// At most the first dword of a pair at the end of a view is inside: `vm_ld` of `off` alone.
static inline uint2 vm_ld2(VBuf b, uint off) {
    if (vm_bfits(b.full, b.size, off, 8u)) return uint2(*(device const packed_uint2*)(b.p + off));
    return uint2(vm_ld(b, off), 0u);
}
static inline void vm_st4_tail(VBuf b, uint off, uint4 v) {
    if (vm_bfits(b.full, b.size, off, 4u)) *(device uint*)(b.p + off) = v.x;
    if (vm_bfits(b.full, b.size, off, 8u)) *(device uint*)(b.p + off + 4u) = v.y;
    if (vm_bfits(b.full, b.size, off, 12u)) *(device uint*)(b.p + off + 8u) = v.z;
}
static inline void vm_st4(VBuf b, uint off, uint4 v) {
    if (vm_bfits(b.full, b.size, off, 16u)) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }
    vm_st4_tail(b, off, v);
}
static inline void vm_st2(VBuf b, uint off, uint2 v) {
    if (vm_bfits(b.full, b.size, off, 8u)) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }
    vm_st(b, off, v.x);
}
"#
    };
}

/// The lean buffer helpers with `ulong` offsets (`Addr::Wide`), in place of `abi.rs`'s.
pub(super) const BUFFERS_WIDE: &str = lean_views_wide!();

/// The lean buffer helpers with `uint` offsets (`Addr::U32`), in place of `abi.rs`'s.
pub(super) const BUFFERS_U32: &str = lean_views_u32!();
const _: () = assert!(super::abi::vm_bfits_widths_ok(BUFFERS_U32), "lean_views_u32!: a vm_bfits call takes n outside 2..=16");

// ---- declarations where they are live ----

/// A printed body with its variables declared in scope ([`scope`]).
#[derive(Debug)]
pub(super) struct Scoped {
    /// The body, with declarations added in it.
    pub body: String,
    /// The variables still declared at the top of the function (indices into the `vars`
    /// given), in the order given.
    pub top: Vec<u32>,
    /// The variables the body never names (the fields of a result nothing reads): no
    /// declaration is needed for them unless the caller's other text names them.
    pub unused: Vec<u32>,
}

/// Work steps [`scope`] takes before it gives up and leaves every declaration at the top.
const WORK_BUDGET: u64 = 400_000_000;

/// Names a declaration line holds at most, as at the top of the function.
const NAMES_PER_LINE: usize = 16;

/// `body` (the printed statements of a function) with each of `vars` (`(type, name)`, each
/// otherwise declared, uninitialized, at the top of the function) declared in the innermost
/// `{ }` scope `S` of `body` that
///
/// 1. holds every occurrence of the name, and
/// 2. from whose entry the variable is definitely assigned before each read, on every path
///    of `S`'s statements (each condition taken either way, a loop body run any number of
///    times, a `break`, `continue` or `return` going where C sends it).
///
/// The paths of (2) follow `vm_j`, the printer's multi-level jump variable: a constant
/// `vm_j = <n>u;` and the hand-off after a construct (`if (vm_j != 0u) { ... }`, `ops.rs`
/// `after_jump`) are taken as they run, so a hand-off's fall-through is only reached with
/// `vm_j` 0 and a jump only by the hand-off it targets.
///
/// A scope is entered afresh on every run (a loop body each iteration), so by (2) no read in
/// `S` sees a value from before `S` was entered, and by (1) none outside `S` reads at all:
/// every read sees the value it saw with the declaration at the top. A variable assigned once,
/// in a statement directly in `S` that comes before all its other occurrences, is declared by
/// that assignment (`const`). Any other is declared right before the statement of `S` that
/// holds its first occurrence, zero-initialized (`T v{}`): no read sees that zero, by (2), but
/// to Clang, which does not follow `vm_j`, the variable is then assigned at the top of each
/// run of `S` and so never live into a loop header inside which it was declared (no
/// loop-carried `phi` for it). Every other variable stays at the top: one read with no
/// assignment before it on some path from the function's entry, one not in the body, or one
/// only a `switch` body would hold (no declaration goes between `case` labels).
///
/// `None` when the body has a statement form this does not know, or the analysis passes its
/// budget: the caller then declares everything at the top, as the plain printer does.
pub(super) fn scope(body: &str, vars: &[(String, String)]) -> Option<Scoped> {
    let names: FxHashMap<&str, u32> = vars
        .iter()
        .enumerate()
        .map(|(k, (_, name))| (name.as_str(), k as u32))
        .collect();
    if names.len() != vars.len() {
        return None;
    }
    let mut parser = Parser {
        s: body.as_bytes(),
        i: 0,
        names: &names,
        nodes: Vec::new(),
        scopes: Vec::new(),
        occ: vec![Occ::default(); vars.len()],
        depth_guard: 0,
    };
    let root = parser.seq(None, None, true, false)?;
    if parser.i != parser.s.len() {
        return None;
    }
    let Parser { nodes, scopes, occ, .. } = parser;
    let mut da = Da {
        k: vec![-1; vars.len()],
        log: Vec::new(),
        need: vec![i32::MAX; vars.len()],
        targets: Vec::new(),
        reachable: true,
        j: Some(0),
        mark: vec![0; vars.len()],
        epoch: 0,
        work: 0,
    };
    da.seq(&root, 0)?;

    // Per variable: where it is declared.
    let mut inserts: Vec<(usize, u32, bool)> = Vec::new(); // (offset, var, at its assignment)
    let (mut top, mut unused) = (Vec::new(), Vec::new());
    for (v, o) in occ.iter().enumerate() {
        let Some(first) = o.first else {
            unused.push(v as u32);
            continue;
        };
        if da.need[v] < 0 {
            top.push(v as u32);
            continue;
        }
        let lca = o.lca.expect("an occurrence has a scope");
        let mut s = lca;
        while scopes[s as usize].depth as i32 > da.need[v] {
            s = scopes[s as usize].parent.expect("depth 0 is the root");
        }
        while !scopes[s as usize].placeable {
            s = scopes[s as usize].parent.expect("the root is placeable");
        }
        // The statement of `s` that holds the first occurrence.
        let mut n = first;
        while nodes[n as usize].scope != s {
            n = scopes[nodes[n as usize].scope as usize].owner.expect("inside `s`");
        }
        let at_assignment = o.writes == 1 && o.write == Some(n) && first == n;
        inserts.push((nodes[n as usize].start, v as u32, at_assignment));
    }
    inserts.sort_by_key(|&(at, v, def)| (at, def, v));

    let mut out = String::with_capacity(body.len() + inserts.len() * 12);
    let mut from = 0;
    let mut k = 0;
    while k < inserts.len() {
        let at = inserts[k].0;
        let mut end = k;
        while end < inserts.len() && inserts[end].0 == at {
            end += 1;
        }
        out.push_str(&body[from..at]);
        // Zero-initialized declarations first, grouped by type (a pointer type one a line),
        // then the one `const` the statement here may become.
        let mut groups: Vec<(&str, Vec<&str>)> = Vec::new();
        let mut def = None;
        for &(_, v, at_assignment) in &inserts[k..end] {
            let (ty, name) = &vars[v as usize];
            if at_assignment {
                def = Some(ty.as_str());
                continue;
            }
            match groups.iter_mut().find(|(t, _)| *t == ty.as_str() && !t.contains('*')) {
                Some((_, names)) => names.push(name),
                None => groups.push((ty, vec![name])),
            }
        }
        for (ty, names) in &groups {
            for line in names.chunks(NAMES_PER_LINE) {
                out.push_str(ty);
                out.push(' ');
                for (n, name) in line.iter().enumerate() {
                    if n > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(name);
                    out.push_str("{}");
                }
                out.push_str(";\n");
            }
        }
        if let Some(ty) = def {
            if ty.contains('*') {
                out.push_str(ty);
                out.push(' ');
            } else {
                out.push_str("const ");
                out.push_str(ty);
                out.push(' ');
            }
        }
        from = at;
        k = end;
    }
    out.push_str(&body[from..]);
    Some(Scoped { body: out, top, unused })
}

// ---- the statement tree ----

type Var = u32;
type NodeId = u32;
type ScopeId = u32;

#[derive(Debug)]
enum Stmt {
    /// Reads, then at most one assignment of a whole variable (`name = ...;`); `jump`: what it
    /// does to `vm_j` (`None`: nothing; `Some(Some(n))`: `vm_j = nu;`; `Some(None)`: something).
    Simple { reads: Vec<Var>, write: Option<Var>, jump: Option<Option<u32>> },
    /// The printer's multi-level jump hand-off after a construct (`ops.rs` `after_jump`):
    /// `if (vm_j != 0u) { if (vm_j == <target>u) { vm_j = 0u; [continue;] } break; }`.
    Dispatch { target: u32, cont: bool },
    /// `{ ... }`.
    Block(Seq),
    /// `if (...) { ... } [else { ... }]`.
    If { reads: Vec<Var>, then: Seq, other: Option<Seq> },
    /// `while (true) { ... }`.
    Loop(Seq),
    /// `do { ... } while (false);`.
    Once(Seq),
    /// `switch (...) { ... }`: a body holding [`Stmt::Label`]s.
    Switch { reads: Vec<Var>, body: Seq },
    /// `case ...:` (`false`) or `default:` (`true`).
    Label(bool),
    Break,
    Continue,
    Return(Vec<Var>),
}

#[derive(Debug)]
struct Node {
    stmt: Stmt,
}

#[derive(Debug)]
struct Seq {
    nodes: Vec<Node>,
}

struct NodeInfo {
    /// The scope whose statement list holds it.
    scope: ScopeId,
    /// Its first byte.
    start: usize,
}

struct ScopeInfo {
    parent: Option<ScopeId>,
    /// The statement whose `{ }` this is (none for the function body).
    owner: Option<NodeId>,
    depth: u32,
    /// A declaration may go in it: not a `switch` body.
    placeable: bool,
}

/// Where a variable occurs.
#[derive(Clone, Default)]
struct Occ {
    /// The innermost scope holding every occurrence.
    lca: Option<ScopeId>,
    /// The statement of its first occurrence.
    first: Option<NodeId>,
    /// How many statements assign it, and the last one.
    writes: u32,
    write: Option<NodeId>,
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    names: &'a FxHashMap<&'a str, u32>,
    nodes: Vec<NodeInfo>,
    scopes: Vec<ScopeInfo>,
    occ: Vec<Occ>,
    depth_guard: u32,
}

/// Statement nesting [`scope`] parses at most (the printer nests to `MAX_PRINT_DEPTH` scopes,
/// each a few statements deep).
const MAX_NESTING: u32 = 512;

fn is_ident(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    /// Whether keyword `kw` (a whole word) starts at the cursor.
    fn at_kw(&self, kw: &str) -> bool {
        self.s[self.i..].starts_with(kw.as_bytes())
            && self.s.get(self.i + kw.len()).is_none_or(|&c| !is_ident(c))
    }

    fn eat(&mut self, text: &str) -> Option<()> {
        self.ws();
        if self.s[self.i..].starts_with(text.as_bytes()) {
            self.i += text.len();
            Some(())
        } else {
            None
        }
    }

    /// A balanced `( ... )` at the cursor: the range inside it. No braces or `;` inside.
    fn parens(&mut self) -> Option<(usize, usize)> {
        self.ws();
        if self.s.get(self.i) != Some(&b'(') {
            return None;
        }
        let open = self.i;
        let mut depth = 0u32;
        while self.i < self.s.len() {
            match self.s[self.i] {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        self.i += 1;
                        return Some((open + 1, self.i - 1));
                    }
                }
                b'{' | b'}' | b';' | b'"' | b'\'' | b'#' => return None,
                b'/' if matches!(self.s.get(self.i + 1), Some(b'/' | b'*')) => return None,
                _ => {}
            }
            self.i += 1;
        }
        None
    }

    /// The tracked names in `s[a..b]`, in order (a name after `.` or `->` is a member, not
    /// a variable).
    fn names_in(&self, a: usize, b: usize) -> Vec<Var> {
        let mut out = Vec::new();
        let mut i = a;
        while i < b {
            let c = self.s[i];
            if c.is_ascii_alphabetic() || c == b'_' {
                let start = i;
                while i < b && is_ident(self.s[i]) {
                    i += 1;
                }
                let member = start > 0 && (self.s[start - 1] == b'.' || (start > 1 && &self.s[start - 2..start] == b"->"));
                if !member
                    && let Ok(word) = std::str::from_utf8(&self.s[start..i])
                    && let Some(&v) = self.names.get(word)
                {
                    out.push(v);
                }
            } else if c.is_ascii_digit() {
                while i < b && (is_ident(self.s[i]) || self.s[i] == b'.') {
                    i += 1;
                }
            } else {
                i += 1;
            }
        }
        out
    }

    /// Whether `s[a..b]` changes a tracked variable other than by a whole assignment heading it
    /// (`name = ...`, [`Parser::assignment`]): a compound assignment, an increment, an
    /// assignment to a member or an element, one inside an expression, or an address taken,
    /// the variable parenthesised or not (`(v1) += 2u`, `++(v1)`).
    /// [`scope`] then gives up: such a write is neither a declaration nor a read.
    fn changes_apart(&self, a: usize, b: usize) -> bool {
        let s = &self.s[..b];
        let mut i = a;
        while i < b {
            let c = s[i];
            if c.is_ascii_digit() {
                while i < b && (is_ident(s[i]) || s[i] == b'.') {
                    i += 1;
                }
                continue;
            }
            if !(c.is_ascii_alphabetic() || c == b'_') {
                i += 1;
                continue;
            }
            let start = i;
            while i < b && is_ident(s[i]) {
                i += 1;
            }
            let member = start > 0 && (s[start - 1] == b'.' || (start > 1 && &s[start - 2..start] == b"->"));
            let tracked = std::str::from_utf8(&s[start..i]).is_ok_and(|w| self.names.contains_key(w));
            if member || !tracked {
                continue;
            }
            // Parentheses around it (`(v1) += 2u`, `++(v1)`): `lead` is before the opening ones,
            // `opens` how many the closing ones after it may still match.
            let mut lead = start;
            let mut opens = 0u32;
            loop {
                let mut p = lead;
                while p > a && s[p - 1] == b' ' {
                    p -= 1;
                }
                if p > a && s[p - 1] == b'(' {
                    lead = p - 1;
                    opens += 1;
                } else {
                    break;
                }
            }
            // After it: members, elements and closing parentheses, then the operator.
            let mut k = i;
            let mut whole = true;
            loop {
                while k < b && s[k] == b' ' {
                    k += 1;
                }
                if k < b && s[k] == b')' && opens > 0 {
                    opens -= 1;
                    k += 1;
                } else if k < b && s[k] == b'.' {
                    whole = false;
                    k += 1;
                    while k < b && is_ident(s[k]) {
                        k += 1;
                    }
                } else if k < b && s[k] == b'[' {
                    whole = false;
                    let mut depth = 0u32;
                    while k < b {
                        match s[k] {
                            b'[' => depth += 1,
                            b']' => {
                                depth -= 1;
                                if depth == 0 {
                                    k += 1;
                                    break;
                                }
                            }
                            _ => {}
                        }
                        k += 1;
                    }
                } else {
                    break;
                }
            }
            let rest = &s[k..];
            let assigned = rest.first() == Some(&b'=') && rest.get(1) != Some(&b'=');
            if assigned && !(whole && start == a) {
                return true;
            }
            const OPS: [&[u8]; 12] = [b"++", b"--", b"+=", b"-=", b"*=", b"/=", b"%=", b"&=", b"|=", b"^=", b"<<=", b">>="];
            if OPS.iter().any(|op| rest.starts_with(op)) {
                return true;
            }
            // Before it (and its parentheses): an increment, or `&` taking its address (not a
            // binary `&` or `&&`).
            let mut k = lead;
            while k > a && s[k - 1] == b' ' {
                k -= 1;
            }
            let before = &s[a..k];
            if before.ends_with(b"++") || before.ends_with(b"--") {
                return true;
            }
            if before.ends_with(b"&") {
                let mut m = k - 1;
                while m > a && s[m - 1] == b' ' {
                    m -= 1;
                }
                let operand = m > a && (is_ident(s[m - 1]) || matches!(s[m - 1], b')' | b']' | b'&'));
                if !operand {
                    return true;
                }
            }
        }
        false
    }

    fn node(&mut self, scope: ScopeId, start: usize) -> NodeId {
        let id = self.nodes.len() as NodeId;
        self.nodes.push(NodeInfo { scope, start });
        id
    }

    fn scope_of(&mut self, parent: Option<ScopeId>, owner: Option<NodeId>, placeable: bool) -> ScopeId {
        let depth = parent.map_or(0, |p| self.scopes[p as usize].depth + 1);
        self.scopes.push(ScopeInfo { parent, owner, depth, placeable });
        (self.scopes.len() - 1) as ScopeId
    }

    fn lca(&self, mut a: ScopeId, mut b: ScopeId) -> ScopeId {
        while self.scopes[a as usize].depth > self.scopes[b as usize].depth {
            a = self.scopes[a as usize].parent.unwrap_or(a);
        }
        while self.scopes[b as usize].depth > self.scopes[a as usize].depth {
            b = self.scopes[b as usize].parent.unwrap_or(b);
        }
        while a != b {
            a = self.scopes[a as usize].parent.unwrap_or(a);
            b = self.scopes[b as usize].parent.unwrap_or(b);
        }
        a
    }

    /// Records that `vars` occur in statement `n` (of scope `scope`).
    fn occurs(&mut self, n: NodeId, scope: ScopeId, vars: &[Var]) {
        for &v in vars {
            let lca = match self.occ[v as usize].lca {
                Some(l) => self.lca(l, scope),
                None => scope,
            };
            let o = &mut self.occ[v as usize];
            o.lca = Some(lca);
            o.first.get_or_insert(n);
        }
    }

    /// A statement list: the function body (`owner` none, to the end of the text) or the
    /// inside of a `{ }` (the cursor past its `{`, ending at its `}`, which it eats).
    fn seq(&mut self, parent: Option<ScopeId>, owner: Option<NodeId>, placeable: bool, labels: bool) -> Option<Seq> {
        self.depth_guard += 1;
        if self.depth_guard > MAX_NESTING {
            return None;
        }
        let scope = self.scope_of(parent, owner, placeable);
        let mut nodes = Vec::new();
        loop {
            self.ws();
            if self.i >= self.s.len() {
                if owner.is_some() || parent.is_some() {
                    return None;
                }
                break;
            }
            if self.s[self.i] == b'}' {
                parent?;
                self.i += 1;
                break;
            }
            nodes.push(self.stmt(scope, labels)?);
        }
        self.depth_guard -= 1;
        Some(Seq { nodes })
    }

    /// A `{ }` block statement's list at the cursor.
    fn block(&mut self, scope: ScopeId, owner: NodeId, placeable: bool, labels: bool) -> Option<Seq> {
        self.eat("{")?;
        self.seq(Some(scope), Some(owner), placeable, labels)
    }

    fn stmt(&mut self, scope: ScopeId, labels: bool) -> Option<Node> {
        self.ws();
        let start = self.i;
        let id = self.node(scope, start);
        let c = self.s[self.i];
        let stmt = if c == b'{' {
            Stmt::Block(self.block(scope, id, true, false)?)
        } else if let Some(dispatch) = self.dispatch() {
            dispatch
        } else if self.at_kw("if") {
            self.i += 2;
            let (a, b) = self.parens()?;
            if self.changes_apart(a, b) {
                return None;
            }
            let reads = self.names_in(a, b);
            self.occurs(id, scope, &reads);
            self.ws();
            let then = self.block(scope, id, true, false)?;
            self.ws();
            let other = if self.at_kw("else") {
                self.i += 4;
                self.ws();
                Some(self.block(scope, id, true, false)?)
            } else {
                None
            };
            Stmt::If { reads, then, other }
        } else if self.at_kw("while") {
            self.i += 5;
            let (a, b) = self.parens()?;
            if &self.s[a..b] != b"true" {
                return None;
            }
            Stmt::Loop(self.block(scope, id, true, false)?)
        } else if self.at_kw("do") {
            self.i += 2;
            let body = self.block(scope, id, true, false)?;
            self.eat("while")?;
            let (a, b) = self.parens()?;
            if &self.s[a..b] != b"false" {
                return None;
            }
            self.eat(";")?;
            Stmt::Once(body)
        } else if self.at_kw("switch") {
            self.i += 6;
            let (a, b) = self.parens()?;
            if self.changes_apart(a, b) {
                return None;
            }
            let reads = self.names_in(a, b);
            self.occurs(id, scope, &reads);
            let body = self.block(scope, id, false, true)?;
            Stmt::Switch { reads, body }
        } else if self.at_kw("case") || self.at_kw("default") {
            if !labels {
                return None;
            }
            let default = self.at_kw("default");
            while self.i < self.s.len() && self.s[self.i] != b':' {
                if matches!(self.s[self.i], b';' | b'{' | b'}' | b'\n') {
                    return None;
                }
                self.i += 1;
            }
            self.i += 1;
            Stmt::Label(default)
        } else if self.at_kw("break") {
            self.i += 5;
            self.eat(";")?;
            Stmt::Break
        } else if self.at_kw("continue") {
            self.i += 8;
            self.eat(";")?;
            Stmt::Continue
        } else if self.at_kw("else") || self.at_kw("goto") || self.at_kw("for") {
            return None;
        } else {
            let ret = self.at_kw("return");
            let (a, b) = self.simple()?;
            if self.changes_apart(a, b) {
                return None;
            }
            if ret {
                let reads = self.names_in(a + 6, b);
                self.occurs(id, scope, &reads);
                Stmt::Return(reads)
            } else {
                let (reads, write) = self.assignment(a, b);
                let mut all = reads.clone();
                all.extend(write);
                self.occurs(id, scope, &all);
                if let Some(w) = write {
                    let o = &mut self.occ[w as usize];
                    o.writes += 1;
                    o.write = Some(id);
                }
                Stmt::Simple { reads, write, jump: self.jump(a, b) }
            }
        };
        Some(Node { stmt })
    }

    /// What plain statement `s[a..b]` does to `vm_j`: `vm_j = <n>u` sets it to `n`; any other
    /// statement naming it may change it to anything.
    fn jump(&self, a: usize, b: usize) -> Option<Option<u32>> {
        let text = std::str::from_utf8(&self.s[a..b]).ok()?;
        if let Some(n) = text.strip_prefix("vm_j = ").and_then(|n| n.strip_suffix('u'))
            && !n.is_empty()
            && n.bytes().all(|c| c.is_ascii_digit())
        {
            return Some(n.parse().ok());
        }
        let named = text.match_indices("vm_j").any(|(i, _)| {
            let before = i.checked_sub(1).map(|k| text.as_bytes()[k]);
            let after = text.as_bytes().get(i + 4).copied();
            !before.is_some_and(is_ident) && before != Some(b'.') && !after.is_some_and(is_ident)
        });
        named.then_some(None)
    }

    /// The printer's jump hand-off ([`Stmt::Dispatch`]) at the cursor, exactly as `after_jump`
    /// writes it; the cursor is left alone otherwise.
    fn dispatch(&mut self) -> Option<Stmt> {
        const HEAD: &[u8] = b"if (vm_j != 0u) { if (vm_j == ";
        let rest = self.s[self.i..].strip_prefix(HEAD)?;
        let digits = rest.iter().take_while(|c| c.is_ascii_digit()).count();
        if digits == 0 || digits > 9 {
            return None;
        }
        let target: u32 = std::str::from_utf8(&rest[..digits]).ok()?.parse().ok()?;
        let tail = &rest[digits..];
        const CONT: &[u8] = b"u) { vm_j = 0u; continue; } break; }";
        const BREAK: &[u8] = b"u) { vm_j = 0u; } break; }";
        let (cont, len) = if tail.starts_with(CONT) {
            (true, CONT.len())
        } else if tail.starts_with(BREAK) {
            (false, BREAK.len())
        } else {
            return None;
        };
        self.i += HEAD.len() + digits + len;
        Some(Stmt::Dispatch { target, cont })
    }

    /// A plain statement at the cursor, up to its `;` outside parentheses and brackets: its
    /// text range (without the `;`). `None` when a brace, a comment or a literal string comes
    /// first.
    fn simple(&mut self) -> Option<(usize, usize)> {
        let start = self.i;
        let mut depth = 0i32;
        while self.i < self.s.len() {
            match self.s[self.i] {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth -= 1,
                b';' if depth == 0 => {
                    let end = self.i;
                    self.i += 1;
                    return Some((start, end));
                }
                b'{' | b'}' | b'"' | b'\'' | b'#' => return None,
                b'/' if matches!(self.s.get(self.i + 1), Some(b'/' | b'*')) => return None,
                _ => {}
            }
            if depth < 0 {
                return None;
            }
            self.i += 1;
        }
        None
    }

    /// The reads and the assigned variable of plain statement `s[a..b]`: `name = rhs` assigns
    /// `name` (after reading `rhs`); any other occurrence, a compound assignment or an address
    /// taken included, counts as a read only.
    fn assignment(&self, a: usize, b: usize) -> (Vec<Var>, Option<Var>) {
        let mut i = a;
        while i < b && is_ident(self.s[i]) {
            i += 1;
        }
        if i > a
            && !self.s[a].is_ascii_digit()
            && let Ok(word) = std::str::from_utf8(&self.s[a..i])
            && let Some(&v) = self.names.get(word)
        {
            let mut j = i;
            while j < b && self.s[j] == b' ' {
                j += 1;
            }
            if j + 1 < b && self.s[j] == b'=' && self.s[j + 1] != b'=' {
                return (self.names_in(j + 1, b), Some(v));
            }
        }
        (self.names_in(a, b), None)
    }
}

// ---- definite assignment, by scope depth ----

/// `vm_j` on a path: `Some(n)` known, `None` unknown. The printer's multi-level jumps set it
/// to a constant (`vm_j = <n>u; break;`) and the hand-offs after a construct test it
/// ([`Stmt::Dispatch`]); following the constant keeps a path that is never run (a hand-off's
/// fall-through with `vm_j` set, a jump past its target) from asking for an assignment.
type J = Option<u32>;

/// A `while`, `do` or `switch` a `break` (or a `continue`, for the first two) may leave.
struct Target {
    /// The depth of the scope holding the statement (its body is one deeper).
    depth: u32,
    /// The log length when its body was entered.
    log: usize,
    /// Per `vm_j` on the ways out so far, the variables definitely assigned since its body was
    /// entered on each of them (sorted).
    exits: Vec<(J, Vec<Var>)>,
    /// A `while` (a `continue` goes to its next run) or a `do` (a `continue` leaves it).
    looping: bool,
    /// A `do { } while (false)`: `continue` leaves it.
    once: bool,
    /// `vm_j` when the body was entered: a `while`'s every next run must enter with it, or
    /// (`None`) with anything.
    j: J,
    /// A next run of a `while` would enter with another `vm_j` than `j`.
    mismatch: bool,
}

/// The state: per variable `k[v]`, the depth of the innermost enclosing scope from whose entry
/// `v` is definitely assigned here (−1: none, not even the function's). A scope's depth is
/// one more than its parent's. If `v` is assigned from a scope's entry, it is from every
/// enclosing scope's: so `k[v]` says it for each depth up to it.
struct Da {
    k: Vec<i32>,
    /// `(v, k before)` for each change, to restore a branch's entry state.
    log: Vec<(Var, i32)>,
    /// Per variable, the least `k` seen at a reachable read (`i32::MAX`: none).
    need: Vec<i32>,
    targets: Vec<Target>,
    reachable: bool,
    /// `vm_j` here.
    j: J,
    mark: Vec<u32>,
    epoch: u32,
    work: u64,
}

impl Da {
    fn tick(&mut self, n: usize) -> Option<()> {
        self.work += n as u64 + 1;
        (self.work <= WORK_BUDGET).then_some(())
    }

    fn set(&mut self, v: Var, k: i32) {
        let old = self.k[v as usize];
        if old != k {
            self.log.push((v, old));
            self.k[v as usize] = k;
        }
    }

    fn restore(&mut self, to: usize) {
        while self.log.len() > to {
            let (v, old) = self.log.pop().expect("longer than `to`");
            self.k[v as usize] = old;
        }
    }

    /// The variables changed since log length `from` whose `k` is at least `depth` (assigned
    /// since the entry of the scope at `depth` that holds the cursor), sorted.
    fn since(&mut self, from: usize, depth: u32) -> Option<Vec<Var>> {
        self.tick(self.log.len() - from)?;
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.mark.iter_mut().for_each(|m| *m = 0);
            self.epoch = 1;
        }
        let mut out = Vec::new();
        for &(v, _) in &self.log[from..] {
            if self.mark[v as usize] != self.epoch && self.k[v as usize] >= depth as i32 {
                self.mark[v as usize] = self.epoch;
                out.push(v);
            }
        }
        out.sort_unstable();
        Some(out)
    }

    /// Leaving a scope at `depth + 1` for its parent at `depth`: what was assigned since the
    /// inner scope's entry is so since the parent's.
    fn clamp(&mut self, from: usize, depth: u32) -> Option<()> {
        let inner = self.since(from, depth + 1)?;
        for v in inner {
            self.set(v, depth as i32);
        }
        Some(())
    }

    fn meet(a: Option<Vec<Var>>, b: Vec<Var>) -> Vec<Var> {
        let Some(a) = a else { return b };
        let (mut i, mut j, mut out) = (0, 0, Vec::new());
        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    out.push(a[i]);
                    i += 1;
                    j += 1;
                }
            }
        }
        out
    }

    /// A way out of target `t` from here, with this `vm_j`.
    fn exit(&mut self, t: usize) -> Option<()> {
        let j = self.j;
        let at = self.targets[t].exits.iter().position(|(x, _)| *x == j);
        if at.is_some_and(|at| self.targets[t].exits[at].1.is_empty()) {
            return Some(());
        }
        let (log, depth) = (self.targets[t].log, self.targets[t].depth);
        let here = self.since(log, depth + 1)?;
        match at {
            Some(at) => {
                let old = std::mem::take(&mut self.targets[t].exits[at].1);
                self.targets[t].exits[at].1 = Self::meet(Some(old), here);
            }
            None => self.targets[t].exits.push((j, here)),
        }
        Some(())
    }

    /// A `continue` (or a `while` body's end) from here to target `t`: the next run of a
    /// `while` starts in its entry state (each run only adds assignments) if `vm_j` is the one
    /// it was walked with, else the body is walked again with `vm_j` unknown
    /// ([`Target::mismatch`]); a `do` is left.
    fn next_run(&mut self, t: usize) -> Option<()> {
        if self.targets[t].once {
            return self.exit(t);
        }
        if self.targets[t].j.is_some() && self.targets[t].j != self.j {
            self.targets[t].mismatch = true;
        }
        Some(())
    }

    fn read(&mut self, vars: &[Var]) {
        for &v in vars {
            let k = self.k[v as usize];
            let need = &mut self.need[v as usize];
            *need = (*need).min(k);
        }
    }

    /// The state of one way out of a construct entered at log length `from`, in the scope at
    /// `depth`: the construct's entry state with `assigned` assigned and `vm_j` at `j`.
    fn take_way(&mut self, from: usize, depth: u32, j: J, assigned: &[Var]) {
        self.restore(from);
        for &v in assigned {
            self.set(v, depth as i32);
        }
        self.j = j;
        self.reachable = true;
    }

    /// After a construct entered at log length `from` in the scope at `depth`, left by
    /// `exits`; `dispatch`, the hand-off right after it, is taken for each way out on its own.
    fn after(&mut self, from: usize, depth: u32, exits: Vec<(J, Vec<Var>)>, dispatch: Option<(u32, bool)>) -> Option<()> {
        let Some((target, cont)) = dispatch else {
            self.restore(from);
            let mut joined: Option<Vec<Var>> = None;
            let mut j = exits.first().and_then(|e| e.0);
            for (x, assigned) in exits.iter() {
                if *x != j {
                    j = None;
                }
                joined = Some(Self::meet(joined, assigned.clone()));
            }
            match joined {
                None => self.reachable = false,
                Some(assigned) => self.take_way(from, depth, j, &assigned),
            }
            return Some(());
        };
        let mut fall: Option<Vec<Var>> = None;
        for (j, assigned) in exits {
            self.take_way(from, depth, j, &assigned);
            self.hand_off(target, cont, &mut fall, &assigned)?;
        }
        self.restore(from);
        match fall {
            None => self.reachable = false,
            Some(assigned) => self.take_way(from, depth, Some(0), &assigned),
        }
        Some(())
    }

    /// [`Stmt::Dispatch`] taken from the current state (whose assignments since the construct
    /// before it are `assigned`): the ways it may go with this `vm_j`. The fall-through (only
    /// with `vm_j` 0) meets into `fall`.
    fn hand_off(&mut self, target: u32, cont: bool, fall: &mut Option<Vec<Var>>, assigned: &[Var]) -> Option<()> {
        let j = self.j;
        if j != Some(0) {
            if j.is_none() || j == Some(target) {
                // `vm_j = 0u;` then `continue;` or `break;`.
                self.j = Some(0);
                if cont {
                    let t = self.targets.iter().rposition(|t| t.looping)?;
                    self.next_run(t)?;
                } else {
                    let t = self.targets.len().checked_sub(1)?;
                    self.exit(t)?;
                }
                self.j = j;
            }
            if j.is_none() || j != Some(target) {
                let t = self.targets.len().checked_sub(1)?;
                self.exit(t)?;
            }
        }
        if j.is_none() || j == Some(0) {
            *fall = Some(Self::meet(fall.take(), assigned.to_vec()));
        }
        Some(())
    }

    fn seq(&mut self, seq: &Seq, depth: u32) -> Option<()> {
        let mut i = 0;
        while i < seq.nodes.len() {
            let node = &seq.nodes[i];
            let next = seq.nodes.get(i + 1).and_then(|n| match n.stmt {
                Stmt::Dispatch { target, cont } => Some((target, cont)),
                _ => None,
            });
            if matches!(node.stmt, Stmt::Loop(_) | Stmt::Once(_)) && next.is_some() {
                self.construct(node, depth, next)?;
                i += 2;
                continue;
            }
            self.node(node, depth)?;
            i += 1;
        }
        Some(())
    }

    /// A `while (true)` or `do { } while (false)`, and the hand-off right after it if any.
    fn construct(&mut self, node: &Node, depth: u32, dispatch: Option<(u32, bool)>) -> Option<()> {
        self.tick(1)?;
        if !self.reachable {
            return Some(());
        }
        let (Stmt::Loop(body) | Stmt::Once(body)) = &node.stmt else {
            unreachable!("a loop or a block");
        };
        let once = matches!(node.stmt, Stmt::Once(_));
        let from = self.log.len();
        loop {
            let j = self.j;
            self.targets.push(Target { depth, log: from, exits: Vec::new(), looping: true, once, j, mismatch: false });
            self.seq(body, depth + 1)?;
            if self.reachable {
                // A `do` body's end leaves it; a `while` body's end goes back to its entry: its
                // next run is a new entry of the body's scope, and the state there is the one it
                // was first entered with (each run only adds assignments since the outer scopes'
                // entry).
                let t = self.targets.len() - 1;
                if once {
                    self.exit(t)?;
                } else {
                    self.next_run(t)?;
                }
            }
            let t = self.targets.pop().expect("pushed");
            if t.mismatch {
                // Walked again from the same entry with `vm_j` unknown: every read's `need`
                // and every outer way out only take more paths (meets), never fewer.
                self.restore(from);
                self.reachable = true;
                self.j = None;
                continue;
            }
            return self.after(from, depth, t.exits, dispatch);
        }
    }

    fn node(&mut self, node: &Node, depth: u32) -> Option<()> {
        self.tick(1)?;
        if !self.reachable {
            return Some(());
        }
        match &node.stmt {
            Stmt::Simple { reads, write, jump } => {
                self.read(reads);
                if let Some(w) = *write {
                    self.set(w, depth as i32);
                }
                if let Some(j) = *jump {
                    self.j = j;
                }
            }
            Stmt::Return(reads) => {
                self.read(reads);
                self.reachable = false;
            }
            Stmt::Block(body) => {
                let from = self.log.len();
                self.seq(body, depth + 1)?;
                if self.reachable {
                    self.clamp(from, depth)?;
                }
            }
            Stmt::If { reads, then, other } => {
                self.read(reads);
                let (from, j) = (self.log.len(), self.j);
                self.seq(then, depth + 1)?;
                let a = if self.reachable { Some((self.j, self.since(from, depth + 1)?)) } else { None };
                self.restore(from);
                self.reachable = true;
                self.j = j;
                let b = match other {
                    Some(other) => {
                        self.seq(other, depth + 1)?;
                        let b = if self.reachable { Some((self.j, self.since(from, depth + 1)?)) } else { None };
                        self.restore(from);
                        b
                    }
                    None => Some((j, Vec::new())),
                };
                let exits = a.into_iter().chain(b).collect();
                self.after(from, depth, exits, None)?;
            }
            Stmt::Loop(_) | Stmt::Once(_) => self.construct(node, depth, None)?,
            Stmt::Dispatch { target, cont } => {
                let mut fall = None;
                let from = self.log.len();
                self.hand_off(*target, *cont, &mut fall, &[])?;
                match fall {
                    None => self.reachable = false,
                    Some(_) => self.take_way(from, depth, Some(0), &[]),
                }
            }
            Stmt::Switch { reads, body } => {
                self.read(reads);
                let (from, j) = (self.log.len(), self.j);
                self.targets.push(Target { depth, log: from, exits: Vec::new(), looping: false, once: false, j, mismatch: false });
                // Before the first label nothing runs; at each label the state is the one at
                // the switch met with whatever falls through from the case before: the
                // assignments since the switch are dropped (the jump from it has none), and
                // `vm_j` stays known only when the fall-through has the switch's own.
                self.reachable = false;
                let mut default = false;
                for n in &body.nodes {
                    if let Stmt::Label(d) = n.stmt {
                        default |= d;
                        let fall = self.reachable.then_some(self.j);
                        self.restore(from);
                        self.reachable = true;
                        self.j = match fall {
                            Some(fall) if fall != j => None,
                            _ => j,
                        };
                        continue;
                    }
                    self.node(n, depth + 1)?;
                }
                let t = self.targets.len() - 1;
                if self.reachable {
                    self.exit(t)?;
                }
                if !default {
                    self.restore(from);
                    self.j = j;
                    self.exit(t)?;
                }
                let t = self.targets.pop().expect("pushed");
                self.after(from, depth, t.exits, None)?;
            }
            Stmt::Label(_) => return None,
            Stmt::Break => {
                let t = self.targets.len().checked_sub(1)?;
                self.exit(t)?;
                self.reachable = false;
            }
            Stmt::Continue => {
                let t = self.targets.iter().rposition(|t| t.looping)?;
                // `continue` in `do { } while (false)` tests `false`: it leaves.
                self.next_run(t)?;
                self.reachable = false;
            }
        }
        Some(())
    }
}

#[cfg(test)]
pub(super) fn scope_for_tests(body: &str, vars: &[(&str, &str)]) -> Option<Scoped> {
    let vars: Vec<(String, String)> = vars.iter().map(|&(t, n)| (t.to_string(), n.to_string())).collect();
    scope(body, &vars)
}
