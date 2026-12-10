//! Lossless Direct MSL raw/root bounds-check collapse and fragment descriptor caching
//! ([`super::Options::bounds_v2`], `VICTORY_SHADER_DMSL_BOUNDS_V2=1` on the GPU side, W12-250).
//!
//! Three 100%-lossless optimizations on top of `fast_bounds` (W12-242):
//! 1. **Dominated-guard unchecked loads & constant-offset whole-diamond collapse.**
//!    Tracks dominated `size >= span && base <= size - span` guards from `getDimensions` on raw
//!    heap views (`vec_raw_load.rs` and user guards) and prints unchecked `packed_uint4`/
//!    `packed_uint2`/`uint` loads inside the dominated region. When a `vec_raw_load` diamond
//!    guards a constant 4-byte-aligned non-wrapping `span ∈ {8, 16}` read, collapses the entire
//!    `getDimensions` + `if/else` diamond into a single `vm_ld2_v2`/`vm_ld4_v2`.
//! 2. **Root-buffer zero-check elision, single-`rem` heap vector helpers, and fragment
//!    descriptor caching.**
//!    Elides bounds checks on root descriptors (`VM_SRV_*`/`VM_UAV_*`, `full=true` / `size=~0ul`)
//!    when offsets are provably non-wrapping (always in `Addr::Wide`; bounded `max_u32` in
//!    `Addr::U32`, keeping exact checks when bound as a 1-entry table `TableSrv`/`TableUav`).
//!    Replaces 4×`vm_bfits` in `vm_ld4`/`vm_ld2`/`vm_st4`/`vm_st2` with a single `off >= b.size` +
//!    `rem = b.size - off` check, preserving exact partial-tail semantics for arbitrary byte sizes.
//!    Enables dominator-scoped descriptor caching (`cache_on: true`) in fragment shaders.
//! 3. **Same-BB / dominator base-offset bounds coalescing.**
//!    Groups contiguous heap raw buffer loads/stores sharing `(VBuf, base)` at constant deltas
//!    `c_i` with `M = max(c_i + w_i)` behind one `(base < b.size && b.size - base >= M)` guard
//!    with exact per-op fallback, reusing dominating guards across dominated blocks.
//!
//! This file is keyed apart (`crate::BOUNDS_V2_PATH`): only a source printed with `bounds_v2`
//! reads it, and only those keys hash it. Formal proofs and mutation tests live in
//! `scripts/formal/dmsl_bounds_v2/check.py`.

use crate::fxhash::{FxHashMap, FxHashSet};

use crate::emit::bitcode::view::{ConstView, OpView, TyView};
use crate::emit::bitcode::{Bin, Cast, Module, Term, Ty, V, pred};

use super::Addr;
use super::cfg::{Shape, successors};

/// Whether a `VICTORY_SHADER_DMSL_BOUNDS_V2` value asks for bounds v2: `1` or `on`, trimmed.
pub fn lever_on(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

// ---- prelude helpers ----

macro_rules! helpers_wide {
    () => {
        r#"// Bounds v2 (Wide): single-rem vector helpers and non-wrapping root-buffer fast paths.
static inline uint vm_ld_nw(VBuf b, ulong off) {
    if (b.size == ~0ul) return *(device const uint*)(b.p + off);
    return vm_in(b.size, off) ? *(device const uint*)(b.p + off) : 0u;
}
static inline void vm_st_nw(VBuf b, ulong off, uint v) {
    if (b.size == ~0ul) { *(device uint*)(b.p + off) = v; return; }
    if (vm_in(b.size, off)) { *(device uint*)(b.p + off) = v; }
}
static inline uint4 vm_ld4_v2(VBuf b, ulong off) {
    if (off >= b.size) return uint4(0u);
    ulong rem = b.size - off;
    if (rem >= 16ul) return uint4(*(device const packed_uint4*)(b.p + off));
    if (rem < 4ul) return uint4(0u);
    device const uchar* q = b.p + off;
    bool y = rem >= 8ul, z = rem >= 12ul;
    uint ly = *(device const uint*)(y ? q + 4ul : q);
    uint lz = *(device const uint*)(z ? q + 8ul : q);
    return uint4(*(device const uint*)q, y ? ly : 0u, z ? lz : 0u, 0u);
}
static inline uint2 vm_ld2_v2(VBuf b, ulong off) {
    if (off >= b.size) return uint2(0u);
    ulong rem = b.size - off;
    if (rem >= 8ul) return uint2(*(device const packed_uint2*)(b.p + off));
    return uint2(rem >= 4ul ? *(device const uint*)(b.p + off) : 0u, 0u);
}
static inline void vm_st4_v2(VBuf b, ulong off, uint4 v) {
    if (off >= b.size) return;
    ulong rem = b.size - off;
    if (rem >= 16ul) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }
    if (rem >= 4ul) *(device uint*)(b.p + off) = v.x;
    if (rem >= 8ul) *(device uint*)(b.p + off + 4ul) = v.y;
    if (rem >= 12ul) *(device uint*)(b.p + off + 8ul) = v.z;
}
static inline void vm_st2_v2(VBuf b, ulong off, uint2 v) {
    if (off >= b.size) return;
    ulong rem = b.size - off;
    if (rem >= 8ul) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }
    if (rem >= 4ul) *(device uint*)(b.p + off) = v.x;
}
static inline uint4 vm_ld4_nw(VBuf b, ulong off) {
    if (b.size == ~0ul) return uint4(*(device const packed_uint4*)(b.p + off));
    return vm_ld4_v2(b, off);
}
static inline uint2 vm_ld2_nw(VBuf b, ulong off) {
    if (b.size == ~0ul) return uint2(*(device const packed_uint2*)(b.p + off));
    return vm_ld2_v2(b, off);
}
static inline void vm_st4_nw(VBuf b, ulong off, uint4 v) {
    if (b.size == ~0ul) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }
    vm_st4_v2(b, off, v);
}
static inline void vm_st2_nw(VBuf b, ulong off, uint2 v) {
    if (b.size == ~0ul) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }
    vm_st2_v2(b, off, v);
}
"#
    };
}

macro_rules! helpers_u32 {
    () => {
        r#"// Bounds v2 (U32): single-rem vector helpers (zero vm_bfits) and non-wrapping root fast paths.
static inline uint vm_ld_nw(VBuf b, uint off) {
    if (b.full) return *(device const uint*)(b.p + off);
    return vm_in(b.size, off) ? *(device const uint*)(b.p + off) : 0u;
}
static inline void vm_st_nw(VBuf b, uint off, uint v) {
    if (b.full) { *(device uint*)(b.p + off) = v; return; }
    if (vm_in(b.size, off)) { *(device uint*)(b.p + off) = v; }
}
static inline uint4 vm_ld4_v2(VBuf b, uint off) {
    if (b.full) {
        if (off <= 0xfffffff0u) return uint4(*(device const packed_uint4*)(b.p + off));
        return uint4(off <= 0xfffffffcu ? *(device const uint*)(b.p + off) : 0u,
                     off <= 0xfffffff8u ? *(device const uint*)(b.p + off + 4u) : 0u,
                     off <= 0xfffffff4u ? *(device const uint*)(b.p + off + 8u) : 0u,
                     0u);
    }
    if (off >= b.size) return uint4(0u);
    uint rem = b.size - off;
    if (rem >= 16u) return uint4(*(device const packed_uint4*)(b.p + off));
    if (rem < 4u) return uint4(0u);
    device const uchar* q = b.p + off;
    bool y = rem >= 8u, z = rem >= 12u;
    uint ly = *(device const uint*)(y ? q + 4u : q);
    uint lz = *(device const uint*)(z ? q + 8u : q);
    return uint4(*(device const uint*)q, y ? ly : 0u, z ? lz : 0u, 0u);
}
static inline uint2 vm_ld2_v2(VBuf b, uint off) {
    if (b.full) {
        if (off <= 0xfffffff8u) return uint2(*(device const packed_uint2*)(b.p + off));
        return uint2(off <= 0xfffffffcu ? *(device const uint*)(b.p + off) : 0u, 0u);
    }
    if (off >= b.size) return uint2(0u);
    uint rem = b.size - off;
    if (rem >= 8u) return uint2(*(device const packed_uint2*)(b.p + off));
    return uint2(rem >= 4u ? *(device const uint*)(b.p + off) : 0u, 0u);
}
static inline void vm_st4_v2(VBuf b, uint off, uint4 v) {
    if (b.full) {
        if (off <= 0xfffffff0u) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }
        if (off <= 0xfffffffcu) *(device uint*)(b.p + off) = v.x;
        if (off <= 0xfffffff8u) *(device uint*)(b.p + off + 4u) = v.y;
        if (off <= 0xfffffff4u) *(device uint*)(b.p + off + 8u) = v.z;
        return;
    }
    if (off >= b.size) return;
    uint rem = b.size - off;
    if (rem >= 16u) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }
    if (rem >= 4u) *(device uint*)(b.p + off) = v.x;
    if (rem >= 8u) *(device uint*)(b.p + off + 4u) = v.y;
    if (rem >= 12u) *(device uint*)(b.p + off + 8u) = v.z;
}
static inline void vm_st2_v2(VBuf b, uint off, uint2 v) {
    if (b.full) {
        if (off <= 0xfffffff8u) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }
        if (off <= 0xfffffffcu) *(device uint*)(b.p + off) = v.x;
        return;
    }
    if (off >= b.size) return;
    uint rem = b.size - off;
    if (rem >= 8u) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }
    if (rem >= 4u) *(device uint*)(b.p + off) = v.x;
}
static inline uint4 vm_ld4_nw(VBuf b, uint off) {
    if (b.full) return uint4(*(device const packed_uint4*)(b.p + off));
    return vm_ld4_v2(b, off);
}
static inline uint2 vm_ld2_nw(VBuf b, uint off) {
    if (b.full) return uint2(*(device const packed_uint2*)(b.p + off));
    return vm_ld2_v2(b, off);
}
static inline void vm_st4_nw(VBuf b, uint off, uint4 v) {
    if (b.full) { *(device packed_uint4*)(b.p + off) = packed_uint4(v); return; }
    vm_st4_v2(b, off, v);
}
static inline void vm_st2_nw(VBuf b, uint off, uint2 v) {
    if (b.full) { *(device packed_uint2*)(b.p + off) = packed_uint2(v); return; }
    vm_st2_v2(b, off, v);
}
"#
    };
}

/// The bounds-v2 helpers with `ulong` offsets (`Addr::Wide`).
pub(super) const HELPERS_WIDE: &str = helpers_wide!();

/// The bounds-v2 helpers with `uint` offsets (`Addr::U32`).
pub(super) const HELPERS_U32: &str = helpers_u32!();

/// The bounds-v2 helpers for `addr`.
pub(super) fn helpers(addr: Addr) -> &'static str {
    match addr {
        Addr::Wide => HELPERS_WIDE,
        Addr::U32 => HELPERS_U32,
    }
}

// ---- canonical keys ----

/// Canonical identity of a raw heap buffer view (`kind == 11`, `Src::Heap(idx)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum HeapKey {
    Const(u32),
    Inst(u32),
}

/// Canonical base of a byte offset expression (`base + const_delta`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum BaseKey {
    Zero,
    Inst(u32),
}

/// A dominated bounds guard fact: in any block dominated by `guard_bb`,
/// `handle.size >= span && base <= handle.size - span` holds in unsigned 32-bit arithmetic.
#[derive(Debug, Clone, Copy)]
pub(super) struct GuardFact {
    pub guard_bb: usize,
    pub handle: HeapKey,
    pub base: BaseKey,
    pub base_const: u32,
    pub span: u32,
}

/// A collapsed constant-offset `vec_raw_load` diamond (`span ∈ {8, 16}`).
#[derive(Debug, Clone)]
pub(super) struct CollapsedDiamond {
    pub join_bb: usize,
    pub handle_v: V,
    pub offset: u32,
    /// Number of dwords (`2` or `4`).
    pub count: u32,
    /// Live phis of `join_bb`: `(phi_inst, lane_index, phi_ty)`.
    pub phis: Vec<(u32, u32, Ty)>,
}

/// A contiguous run of heap raw buffer loads/stores in one basic block sharing `(handle, base)`
/// to be wrapped in a single `(base < b.size && b.size - base >= max_end)` fast check.
#[derive(Debug, Clone)]
pub(super) struct CoalesceRun {
    /// Inclusive index range in `m.view_body(block)`.
    pub start: usize,
    pub end: usize,
    pub handle_v: V,
    pub handle: HeapKey,
    pub base: BaseKey,
    /// Maximum `delta + width` across all member ops in the run (`1..=4096`, or `<= u32::MAX` for `BaseKey::Zero`).
    pub max_end: u32,
    /// Instruction IDs of member `rawBufferLoad`/`rawBufferStore` ops inside `[start..=end]`.
    pub members: FxHashSet<u32>,
}

/// Precomputed bounds-v2 analysis for a module.
#[derive(Debug, Default)]
pub(super) struct Analysis {
    /// Dominated bounds guards established by `CondBr`s.
    pub guards: Vec<GuardFact>,
    /// Collapsed constant-offset VRL diamonds, keyed by `head_bb`.
    pub diamonds: FxHashMap<usize, CollapsedDiamond>,
    /// Blocks skipped because they belong to a collapsed diamond (`fast_bb`, `slow_bb`).
    pub skipped_blocks: FxHashSet<usize>,
    /// Dead instructions skipped because their diamond collapsed.
    pub dead_insts: FxHashSet<u32>,
    /// Per-block coalesced runs, sorted by `start` (non-overlapping).
    pub runs: FxHashMap<usize, Vec<CoalesceRun>>,
    /// Instructions whose `def_site_locals` must be disabled because they sit inside a
    /// coalesced `if/else` run and may be read after it.
    pub non_local_insts: FxHashSet<u32>,
    /// Computed heap index SSA instructions (`V::Inst(idx)`) allowed to use dominator-scoped
    /// descriptor caching (`P::cached`). Empty when barrier or register pressure is high;
    /// otherwise capped to the top `<= 24` reused (`>= 2` accesses) indices (never single-use).
    pub cache_allowed: FxHashSet<u32>,
}

/// Maximum `max_end` for a variable-base coalesced run (matches Z3 Lemma 4).
const MAX_COALESCE_SPAN: u64 = 4096;
/// Maximum instruction span of a coalesced run (prevents duplicating large ALU blocks in `else`).
const MAX_RUN_LEN: usize = 64;
/// Maximum number of reused heap descriptor indices cached per shader under `bounds_v2`.
const MAX_CACHED_DESCS: usize = 24;
/// Barrier count above which function-scope descriptor caching is disabled to avoid AGX spills.
const MAX_CACHE_BARRIERS: usize = 32;
/// Peak cross-block live SSA count above which function-scope descriptor caching is disabled
/// (for fragments, still allowed when a single descriptor has extreme reuse `>= 32`).
const MAX_CACHE_LIVE: usize = 130;
const FRAG_EXTREME_REUSE: usize = 32;

impl Analysis {
    pub(super) fn build(m: &Module, shape: &Shape, live: &[bool], is_fragment: bool) -> Self {
        let mut a = Self::default();
        let n_blocks = m.view_block_count();
        let mut pred_count = vec![0usize; n_blocks];
        for &b in &shape.order {
            for s in successors(m.view_term(b)) {
                pred_count[s] += 1;
            }
        }

        // Map instruction -> defining block for dominance / run-boundary checks.
        let mut def_block: FxHashMap<u32, usize> = FxHashMap::default();
        for &b in &shape.order {
            for &p in m.view_phis(b) {
                def_block.insert(p, b);
            }
            for &i in m.view_body(b) {
                def_block.insert(i, b);
            }
        }

        // Count instruction uses across reached blocks (for safe dead-code elimination on
        // collapsed diamonds).
        let mut uses: FxHashMap<u32, u32> = FxHashMap::default();
        for &b in &shape.order {
            for &p in m.view_phis(b) {
                if !live[p as usize] {
                    continue;
                }
                if let OpView::Phi(inc) = m.view_inst(p).1 {
                    for &(v, _) in inc {
                        if let V::Inst(k) = v {
                            *uses.entry(k).or_default() += 1;
                        }
                    }
                }
            }
            for &i in m.view_body(b) {
                visit_inst_uses(m, i, |k| *uses.entry(k).or_default() += 1);
            }
            if let Some(Term::CondBr(V::Inst(k), _, _)) = m.view_term(b) {
                *uses.entry(k).or_default() += 1;
            }
        }

        // Rank #1: discover dominated guards & collapsible constant-offset VRL diamonds.
        let mut vrl_slow_blocks: FxHashSet<usize> = FxHashSet::default();
        for &head in &shape.order {
            let Some(Term::CondBr(cond, true_bb, false_bb)) = m.view_term(head) else {
                continue;
            };
            if true_bb == false_bb || pred_count[true_bb] != 1 {
                continue;
            }
            let Some(parsed) = parse_guard_cond(m, cond) else {
                continue;
            };

            // Try Rank #1b: whole-diamond collapse for constant aligned non-wrapping span ∈ {8, 16}.
            if parsed.exact_vrl_const
                && matches!(parsed.span, 8 | 16)
                && let BaseKey::Zero = parsed.base
                && parsed.base_const & 3 == 0
                && (parsed.base_const as u64) + (parsed.span as u64) <= u32::MAX as u64
                && pred_count[false_bb] == 1
                && let Some(diamond) = try_collapse_diamond(
                    m,
                    live,
                    &pred_count,
                    &uses,
                    true_bb,
                    false_bb,
                    parsed.handle,
                    parsed.handle_v,
                    parsed.base_const,
                    parsed.span,
                )
            {
                a.skipped_blocks.insert(true_bb);
                a.skipped_blocks.insert(false_bb);
                // Mark fast_bb and slow_bb instructions dead.
                for &i in m.view_body(true_bb).iter().chain(m.view_body(false_bb)) {
                    a.dead_insts.insert(i);
                }
                // Mark dead guard instructions in head_bb (only those with no external uses).
                mark_dead_cond_tree(m, cond, &mut uses, &mut a.dead_insts, head, &def_block);
                a.diamonds.insert(head, diamond);
                continue;
            }

            // Skip coalescing inside `vec_raw_load` `else` slow arms (reached only when the
            // fast-path bounds/alignment guard failed, so wrapping them in a second `vm_bg`
            // diamond bloats cold i-cache for zero gain).
            if pred_count[false_bb] == 1
                && matches!(
                    (m.view_term(true_bb), m.view_term(false_bb)),
                    (Some(Term::Br(j1)), Some(Term::Br(j2))) if j1 == j2
                )
            {
                vrl_slow_blocks.insert(false_bb);
            }

            // Never record a dominated guard fact on `true_bb` when `false_bb` is a demoting
            // discard arm in a fragment shader: `ops.rs` prints `false_bb` without `return`, so
            // discarded lanes fall through into `true_bb` with the guard condition false.
            if is_fragment && super::ops::is_demoting_discard_block(m, shape, false_bb) {
                continue;
            }

            // Otherwise, record Rank #1a dominated guard fact for `true_bb` and its dominator subtree.
            a.guards.push(GuardFact {
                guard_bb: true_bb,
                handle: parsed.handle,
                base: parsed.base,
                base_const: parsed.base_const,
                span: parsed.span,
            });
        }

        // Rank #3: discover same-BB coalescing runs on remaining heap raw buffer ops.
        for &b in &shape.order {
            if a.skipped_blocks.contains(&b) || vrl_slow_blocks.contains(&b) {
                continue;
            }
            let body = m.view_body(b);
            let runs = find_coalesce_runs(m, shape, b, body, &a.guards, &a.dead_insts, &def_block);
            if !runs.is_empty() {
                for r in &runs {
                    if let BaseKey::Inst(bi) = r.base {
                        a.non_local_insts.insert(bi);
                    }
                    for &i in &body[r.start..=r.end] {
                        a.non_local_insts.insert(i);
                    }
                }
                a.runs.insert(b, runs);
            }
        }

        // Rank #2c (pressure-safe descriptor caching for both CS and PS, W12-251 / W12-308):
        a.cache_allowed = select_cached_indices(
            m,
            shape,
            live,
            &a.dead_insts,
            &a.diamonds,
            &def_block,
            is_fragment,
        );

        a
    }

    /// Whether a `rawBufferLoad` on raw heap buffer `handle` at `off_v` with `mask` in block `cur`
    /// is proven strictly in-bounds and non-wrapping by a dominating Rank #1 guard.
    pub(super) fn is_guarded_load(
        &self,
        m: &Module,
        shape: &Shape,
        cur: usize,
        handle: HeapKey,
        off_v: V,
        mask: i64,
    ) -> bool {
        let Some(width) = mask_span(mask) else {
            return false;
        };
        let (base, delta) = decompose_offset(m, off_v);
        self.guards.iter().any(|g| {
            g.handle == handle
                && shape.dominates(g.guard_bb, cur)
                && offset_in_guard(base, delta, g, width)
        })
    }
}

/// Checks if `[base + delta, base + delta + width)` lies within `[g.base + g.base_const, g.base + g.base_const + g.span)`.
fn offset_in_guard(base: BaseKey, delta: u32, g: &GuardFact, width: u32) -> bool {
    if base != g.base {
        return false;
    }
    if delta < g.base_const {
        return false;
    }
    let rel = (delta - g.base_const) as u64;
    rel + (width as u64) <= (g.span as u64)
}

/// Span in bytes covered by `mask` (1..=15): `max_{k in mask} (4 * k + 4)`.
pub(super) fn mask_span(mask: i64) -> Option<u32> {
    if !(1..=0xf).contains(&mask) {
        return None;
    }
    let hi = 31 - (mask as u32).leading_zeros();
    Some((hi + 1) * 4)
}

/// Extracts `HeapKey` if `v` is an annotated raw heap buffer (`kind == 11`, `createHandleFromHeap`
/// with resource heap class 0).
pub(super) fn raw_heap_key(m: &Module, v: V) -> Option<HeapKey> {
    let V::Inst(i) = v else { return None };
    let OpView::Call("dx.op.annotateHandle", args) = m.view_inst(i).1 else {
        return None;
    };
    let V::Const(props_c) = *args.get(2)? else { return None };
    let ConstView::Aggregate(fields) = m.view_const(props_c).1 else {
        return None;
    };
    let ConstView::Int(p0) = m.view_const(*fields.first()?).1 else {
        return None;
    };
    let p0 = p0 as u32;
    if p0 & 0xff != 11 || p0 & 0x2000 != 0 {
        return None;
    }
    let V::Inst(h) = *args.get(1)? else { return None };
    let OpView::Call("dx.op.createHandleFromHeap", hargs) = m.view_inst(h).1 else {
        return None;
    };
    if m.int_value(*hargs.get(2)?) != Some(0) {
        return None;
    }
    match *hargs.get(1)? {
        V::Const(c) => match m.view_const(c).1 {
            ConstView::Int(idx) => Some(HeapKey::Const(idx as u32)),
            _ => None,
        },
        V::Inst(idx) => Some(HeapKey::Inst(idx)),
        _ => None,
    }
}

/// Decomposes a 32-bit byte offset `v` into `(BaseKey, delta)`.
pub(super) fn decompose_offset(m: &Module, v: V) -> (BaseKey, u32) {
    if let Some(c) = m.int_value(v) {
        return (BaseKey::Zero, c as u32);
    }
    if let V::Inst(i) = v
        && let OpView::Bin(Bin::Add, x, y) = m.view_inst(i).1
    {
        if let Some(c) = m.int_value(y)
            && let V::Inst(b) = x
        {
            return (BaseKey::Inst(b), c as u32);
        }
        if let Some(c) = m.int_value(x)
            && let V::Inst(b) = y
        {
            return (BaseKey::Inst(b), c as u32);
        }
    }
    match v {
        V::Inst(i) => (BaseKey::Inst(i), 0),
        _ => (BaseKey::Zero, 0),
    }
}

// ---- Rank #2a: sound 32-bit unsigned upper bound ----

/// Computes a sound upper bound on the 32-bit unsigned value of `v` (bounded recursion).
/// Used for Rank #2a root-buffer zero-check elision under `Addr::U32`:
/// - width 4: safe when `max_u32(v) <= 0xffff_fffc`
/// - width 8: safe when `max_u32(v) <= 0xffff_fff8`
/// - width 16: safe when `max_u32(v) <= 0xffff_fff0`
///
/// Returns `u32::MAX` whenever 32-bit wrap-around cannot be ruled out.
pub(super) fn max_u32(m: &Module, v: V, depth: u8) -> u32 {
    if let Some(c) = m.int_value(v) {
        return c as u32;
    }
    if depth == 0 {
        return u32::MAX;
    }
    let V::Inst(i) = v else {
        return u32::MAX;
    };
    let (ty, op) = m.view_inst(i);
    match op {
        OpView::Bin(Bin::And, a, b) => max_u32(m, a, depth - 1).min(max_u32(m, b, depth - 1)),
        OpView::Bin(Bin::LShr, a, b) => {
            if let Some(k) = m.int_value(b)
                && (1..32).contains(&k)
            {
                max_u32(m, a, depth - 1) >> (k as u32)
            } else {
                u32::MAX
            }
        }
        OpView::Bin(Bin::Shl, a, b) => {
            if let Some(k) = m.int_value(b)
                && (1..32).contains(&k)
            {
                let k = k as u32;
                let ma = max_u32(m, a, depth - 1) as u64;
                let shifted = ma << k;
                if shifted <= u32::MAX as u64 {
                    shifted as u32
                } else {
                    u32::MAX << k
                }
            } else {
                u32::MAX
            }
        }
        OpView::Bin(Bin::Add, a, b) => {
            let sum = (max_u32(m, a, depth - 1) as u64) + (max_u32(m, b, depth - 1) as u64);
            u32::try_from(sum).unwrap_or(u32::MAX)
        }
        OpView::Bin(Bin::Mul, a, b) => {
            let prod = (max_u32(m, a, depth - 1) as u64) * (max_u32(m, b, depth - 1) as u64);
            u32::try_from(prod).unwrap_or(u32::MAX)
        }
        OpView::Cast(Cast::ZExt, a) => match m.view_ty(m.view_type_of(a)) {
            TyView::Int(1) => 1,
            TyView::Int(8) => u8::MAX as u32,
            TyView::Int(16) => u16::MAX as u32,
            _ => max_u32(m, a, depth - 1),
        },
        OpView::Select(_, a, b) => max_u32(m, a, depth - 1).max(max_u32(m, b, depth - 1)),
        OpView::Call(name, args) if name.starts_with("dx.op.") => {
            if args.first().and_then(|&c| m.int_value(c)) == Some(40) && args.len() >= 3 {
                // dx.op.binary UMin (40)
                max_u32(m, args[1], depth - 1).min(max_u32(m, args[2], depth - 1))
            } else {
                let _ = ty;
                u32::MAX
            }
        }
        _ => u32::MAX,
    }
}

/// Whether raw buffer offset `off_v` + `delta` bytes is provably non-wrapping for a `width`-byte
/// access on an unbounded root view (`Addr::Wide` always; `Addr::U32` when `max_u32 + delta + width - 1 <= u32::MAX`).
pub(super) fn root_non_wrapping(m: &Module, addr: Addr, off_v: V, delta: u32, width: u32) -> bool {
    match addr {
        Addr::Wide => true,
        Addr::U32 => {
            let max_off = max_u32(m, off_v, 4) as u64;
            max_off + (delta as u64) + (width as u64) <= (u32::MAX as u64) + 1
        }
    }
}

// ---- Rank #1 parsing & diamond collapse ----

struct ParsedGuard {
    handle: HeapKey,
    handle_v: V,
    base: BaseKey,
    base_const: u32,
    span: u32,
    /// True iff `cond` has NO conjuncts other than `size >= span` and `at <= size - span`
    /// (so `cond` is 100% equivalent to `vm_fits(size, at, span)`).
    exact_vrl_const: bool,
}

fn collect_conjuncts(m: &Module, v: V, out: &mut Vec<V>, depth: u8) {
    if depth == 0 {
        out.push(v);
        return;
    }
    if let V::Inst(i) = v
        && let OpView::Bin(Bin::And, a, b) = m.view_inst(i).1
    {
        collect_conjuncts(m, a, out, depth - 1);
        collect_conjuncts(m, b, out, depth - 1);
        return;
    }
    out.push(v);
}

/// Matches `size = extractvalue(getDimensions(h, _), 0)` on a raw heap buffer `h`.
fn match_raw_size(m: &Module, v: V) -> Option<(HeapKey, V)> {
    let V::Inst(i) = v else { return None };
    let OpView::Extract(V::Inst(call_i), 0) = m.view_inst(i).1 else {
        return None;
    };
    let OpView::Call(name, args) = m.view_inst(call_i).1 else {
        return None;
    };
    if !name.starts_with("dx.op.") || args.first().and_then(|&c| m.int_value(c)) != Some(72) {
        return None;
    }
    let h_v = *args.get(1)?;
    let key = raw_heap_key(m, h_v)?;
    Some((key, h_v))
}

fn parse_guard_cond(m: &Module, cond: V) -> Option<ParsedGuard> {
    let mut conjs = Vec::new();
    collect_conjuncts(m, cond, &mut conjs, 4);

    // Find `size >= span` (IUGE(size, C) or IULE(C, size)) with positive u32 `span`.
    let mut room: Option<(usize, V, HeapKey, V, u32)> = None;
    for (idx, &c) in conjs.iter().enumerate() {
        let V::Inst(i) = c else { continue };
        let OpView::Cmp(p, x, y) = m.view_inst(i).1 else { continue };
        let candidate = match p {
            pred::IUGE => m.int_value(y).map(|s| (x, s as u32)),
            pred::IULE => m.int_value(x).map(|s| (y, s as u32)),
            _ => None,
        };
        if let Some((size_v, span)) = candidate
            && span > 0
            && let Some((hkey, hv)) = match_raw_size(m, size_v)
        {
            room = Some((idx, size_v, hkey, hv, span));
            break;
        }
    }
    let (room_idx, size_v, handle, handle_v, span) = room?;

    // Find `at <= size - span` (IULE(at, last) or IUGE(last, at)) where `last = Sub(size_v, span)`.
    let mut inside: Option<(usize, V)> = None;
    for (idx, &c) in conjs.iter().enumerate() {
        if idx == room_idx {
            continue;
        }
        let V::Inst(i) = c else { continue };
        let OpView::Cmp(p, x, y) = m.view_inst(i).1 else { continue };
        let is_sub = |v: V| -> bool {
            let V::Inst(si) = v else { return false };
            matches!(m.view_inst(si).1, OpView::Bin(Bin::Sub, a, b)
                if a == size_v && m.int_value(b).map(|k| k as u32) == Some(span))
        };
        let at = match p {
            pred::IULE if is_sub(y) => Some(x),
            pred::IUGE if is_sub(x) => Some(y),
            _ => None,
        };
        if let Some(at_v) = at {
            inside = Some((idx, at_v));
            break;
        }
    }
    let (inside_idx, at_v) = inside?;
    let (base, base_const) = decompose_offset(m, at_v);
    let exact_vrl_const = conjs.len() == 2 && room_idx != inside_idx;
    Some(ParsedGuard {
        handle,
        handle_v,
        base,
        base_const,
        span,
        exact_vrl_const,
    })
}

#[allow(clippy::too_many_arguments)]
fn try_collapse_diamond(
    m: &Module,
    live: &[bool],
    pred_count: &[usize],
    uses: &FxHashMap<u32, u32>,
    fast_bb: usize,
    slow_bb: usize,
    handle: HeapKey,
    handle_v: V,
    offset: u32,
    span: u32,
) -> Option<CollapsedDiamond> {
    let Term::Br(join_fast) = m.view_term(fast_bb)? else {
        return None;
    };
    let Term::Br(join_slow) = m.view_term(slow_bb)? else {
        return None;
    };
    if join_fast != join_slow || pred_count[join_fast] != 2 {
        return None;
    }
    let join_bb = join_fast;
    let n = span / 4; // 2 or 4
    let expected_mask = (1i64 << n) - 1;

    // Validate `fast_bb`: exactly one `rawBufferLoad` at `offset` with `expected_mask`,
    // plus only `Extract` / `Cast(Bitcast)` / handle annotations.
    let mut fast_load: Option<u32> = None;
    // Map inst_id -> lane index (0..n)
    let mut fast_lane: FxHashMap<u32, u32> = FxHashMap::default();
    let mut fast_set: FxHashSet<u32> = FxHashSet::default();
    for &i in m.view_body(fast_bb) {
        fast_set.insert(i);
        match m.view_inst(i).1 {
            OpView::Call("dx.op.annotateHandle" | "dx.op.createHandleFromHeap", _) => {}
            OpView::Call(name, args)
                if name.starts_with("dx.op.")
                    && args.first().and_then(|&c| m.int_value(c)) == Some(139) =>
            {
                if fast_load.is_some() {
                    return None;
                }
                let h = raw_heap_key(m, *args.get(1)?)?;
                if h != handle {
                    return None;
                }
                if m.int_value(*args.get(2)?).map(|x| x as u32) != Some(offset) {
                    return None;
                }
                if m.int_value(*args.get(4)?) != Some(expected_mask) {
                    return None;
                }
                fast_load = Some(i);
            }
            OpView::Extract(V::Inst(src), lane) if Some(src) == fast_load && lane < n => {
                fast_lane.insert(i, lane);
            }
            OpView::Cast(Cast::Bitcast, V::Inst(src)) if fast_lane.contains_key(&src) => {
                fast_lane.insert(i, fast_lane[&src]);
            }
            _ => return None,
        }
    }
    fast_load?;

    // Validate `slow_bb`: `n` `rawBufferLoad`s (mask 1) at `offset + 4*k`, plus `Bin::Add`,
    // `Extract(_, 0)`, `Cast(Bitcast)`, handle annotations.
    let mut slow_loads: FxHashMap<u32, u32> = FxHashMap::default(); // load_inst -> lane k
    let mut slow_lane: FxHashMap<u32, u32> = FxHashMap::default();
    let mut slow_const_add: FxHashMap<u32, u32> = FxHashMap::default();
    let mut slow_set: FxHashSet<u32> = FxHashSet::default();
    for &i in m.view_body(slow_bb) {
        slow_set.insert(i);
        match m.view_inst(i).1 {
            OpView::Call("dx.op.annotateHandle" | "dx.op.createHandleFromHeap", _) => {}
            OpView::Bin(Bin::Add, x, y) => {
                let a = m.int_value(x).map(|v| v as u32)?;
                let b = m.int_value(y).map(|v| v as u32)?;
                slow_const_add.insert(i, a.wrapping_add(b));
            }
            OpView::Call(name, args)
                if name.starts_with("dx.op.")
                    && args.first().and_then(|&c| m.int_value(c)) == Some(139) =>
            {
                let h = raw_heap_key(m, *args.get(1)?)?;
                if h != handle {
                    return None;
                }
                if m.int_value(*args.get(4)?) != Some(1) {
                    return None;
                }
                let off_val = match *args.get(2)? {
                    V::Inst(k) if slow_const_add.contains_key(&k) => slow_const_add[&k],
                    v => m.int_value(v).map(|x| x as u32)?,
                };
                if off_val < offset || !(off_val - offset).is_multiple_of(4) {
                    return None;
                }
                let lane = (off_val - offset) / 4;
                if lane >= n {
                    return None;
                }
                slow_loads.insert(i, lane);
            }
            OpView::Extract(V::Inst(src), 0) if slow_loads.contains_key(&src) => {
                slow_lane.insert(i, slow_loads[&src]);
            }
            OpView::Cast(Cast::Bitcast, V::Inst(src)) if slow_lane.contains_key(&src) => {
                slow_lane.insert(i, slow_lane[&src]);
            }
            _ => return None,
        }
    }

    // Verify no instruction in `fast_bb` or `slow_bb` is used outside its block except by `join_bb` phis.
    let mut phi_uses: FxHashMap<u32, u32> = FxHashMap::default();
    let mut phis = Vec::new();
    for &p in m.view_phis(join_bb) {
        if !live[p as usize] {
            continue;
        }
        let (phi_ty, OpView::Phi(inc)) = m.view_inst(p) else {
            return None;
        };
        if inc.len() != 2 {
            return None;
        }
        let &(fv, _) = inc.iter().find(|&&(_, b)| b == fast_bb)?;
        let &(sv, _) = inc.iter().find(|&&(_, b)| b == slow_bb)?;
        let (V::Inst(fi), V::Inst(si)) = (fv, sv) else {
            return None;
        };
        let fl = *fast_lane.get(&fi)?;
        let sl = *slow_lane.get(&si)?;
        if fl != sl {
            return None;
        }
        // Only float/uint 32-bit phi types (which `from_u32` handles directly).
        if !matches!(m.view_ty(phi_ty), TyView::Int(32) | TyView::Float) {
            return None;
        }
        *phi_uses.entry(fi).or_default() += 1;
        *phi_uses.entry(si).or_default() += 1;
        phis.push((p, fl, phi_ty));
    }

    // Ensure every instruction in `fast_bb`/`slow_bb` has all uses accounted for internally or in `join_bb` phis.
    for (bb, set) in [(fast_bb, &fast_set), (slow_bb, &slow_set)] {
        let mut internal_uses: FxHashMap<u32, u32> = FxHashMap::default();
        for &i in m.view_body(bb) {
            visit_inst_uses(m, i, |k| {
                if set.contains(&k) {
                    *internal_uses.entry(k).or_default() += 1;
                }
            });
        }
        for &i in m.view_body(bb) {
            let total = uses.get(&i).copied().unwrap_or(0);
            let accounted = internal_uses.get(&i).copied().unwrap_or(0)
                + phi_uses.get(&i).copied().unwrap_or(0);
            if total != accounted {
                return None;
            }
        }
    }

    Some(CollapsedDiamond {
        join_bb,
        handle_v,
        offset,
        count: n,
        phis,
    })
}

fn mark_dead_cond_tree(
    m: &Module,
    cond: V,
    uses: &mut FxHashMap<u32, u32>,
    dead: &mut FxHashSet<u32>,
    head: usize,
    def_block: &FxHashMap<u32, usize>,
) {
    let mut work = Vec::new();
    if let V::Inst(k) = cond
        && let Some(u) = uses.get_mut(&k)
    {
        *u = u.saturating_sub(1);
        if *u == 0 {
            work.push(k);
        }
    }
    while let Some(i) = work.pop() {
        if def_block.get(&i) != Some(&head) || dead.contains(&i) {
            continue;
        }
        // Only delete pure guard ops and `getDimensions` (never delete side-effecting ops).
        let deletable = match m.view_inst(i).1 {
            OpView::Bin(..) | OpView::Cmp(..) | OpView::Extract(..) => true,
            OpView::Call(name, args)
                if name.starts_with("dx.op.")
                    && args.first().and_then(|&c| m.int_value(c)) == Some(72) =>
            {
                true
            }
            _ => false,
        };
        if !deletable {
            continue;
        }
        dead.insert(i);
        visit_inst_uses(m, i, |k| {
            if let Some(u) = uses.get_mut(&k) {
                *u = u.saturating_sub(1);
                if *u == 0 {
                    work.push(k);
                }
            }
        });
    }
}

fn visit_inst_uses(m: &Module, i: u32, mut f: impl FnMut(u32)) {
    let mut push = |v: V| {
        if let V::Inst(k) = v {
            f(k);
        }
    };
    match m.view_inst(i).1 {
        OpView::Bin(_, a, b) | OpView::Cmp(_, a, b) | OpView::Store(a, b) | OpView::AtomicRmw(_, a, b) => {
            push(a);
            push(b);
        }
        OpView::Cast(_, a) | OpView::Extract(a, _) | OpView::Load(a) => push(a),
        OpView::Select(a, b, c) | OpView::CmpXchg(a, b, c) => {
            push(a);
            push(b);
            push(c);
        }
        OpView::Gep(_, base, idx) => {
            push(base);
            for &v in idx {
                push(v);
            }
        }
        OpView::Call(_, args) => {
            for &v in args {
                push(v);
            }
        }
        OpView::Alloca(..) | OpView::Phi(_) => {}
    }
}

// ---- Rank #3: Same-BB coalescing runs ----

struct HeapOpInfo {
    inst: u32,
    handle_v: V,
    handle: HeapKey,
    base: BaseKey,
    end_byte: u64,
}

fn inspect_coalesce_op(
    m: &Module,
    shape: &Shape,
    block: usize,
    inst: u32,
    guards: &[GuardFact],
) -> Option<HeapOpInfo> {
    let OpView::Call(name, args) = m.view_inst(inst).1 else {
        return None;
    };
    if !name.starts_with("dx.op.") {
        return None;
    }
    let code = args.first().and_then(|&c| m.int_value(c))? as u32;
    if !matches!(code, 139 | 140) {
        return None;
    }
    let handle_v = *args.get(1)?;
    let handle = raw_heap_key(m, handle_v)?;
    let off_v = *args.get(2)?;
    let mask_idx = if code == 139 { 4 } else { 8 };
    let mask = m.int_value(*args.get(mask_idx)?)?;
    let width = mask_span(mask)?;

    // Skip loads already proven unchecked by Rank #1.
    if code == 139 {
        let (base, delta) = decompose_offset(m, off_v);
        if guards.iter().any(|g| {
            g.handle == handle
                && shape.dominates(g.guard_bb, block)
                && offset_in_guard(base, delta, g, width)
        }) {
            return None;
        }
    }

    let (base, delta) = decompose_offset(m, off_v);
    let end_byte = (delta as u64) + (width as u64);
    let max_allowed = match base {
        BaseKey::Zero => u32::MAX as u64,
        BaseKey::Inst(_) => MAX_COALESCE_SPAN,
    };
    if end_byte == 0 || end_byte > max_allowed {
        return None;
    }
    Some(HeapOpInfo {
        inst,
        handle_v,
        handle,
        base,
        end_byte,
    })
}

/// Whether instruction `i` is pure (no memory reads/writes, no descriptor caching, no barriers/discards)
/// so it can safely sit between two ops of a coalesced `(handle, base)` run.
fn is_pure_between(m: &Module, i: u32) -> bool {
    matches!(
        m.view_inst(i).1,
        OpView::Bin(..)
            | OpView::Cast(..)
            | OpView::Cmp(..)
            | OpView::Select(..)
            | OpView::Extract(..)
            | OpView::Call("dx.op.annotateHandle" | "dx.op.createHandleFromHeap", _)
    )
}

fn find_coalesce_runs(
    m: &Module,
    shape: &Shape,
    block: usize,
    body: &[u32],
    guards: &[GuardFact],
    dead_insts: &FxHashSet<u32>,
    def_block: &FxHashMap<u32, usize>,
) -> Vec<CoalesceRun> {
    // Map each instruction in `body` to its position for checking "defined strictly before start".
    let pos_in_block: FxHashMap<u32, usize> = body.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let defined_before = |v: Option<u32>, start: usize| -> bool {
        let Some(inst) = v else { return true };
        if def_block.get(&inst) == Some(&block) {
            pos_in_block.get(&inst).is_some_and(|&p| p < start)
        } else {
            true
        }
    };

    let mut runs = Vec::new();
    let mut k = 0usize;
    while k < body.len() {
        let inst = body[k];
        if dead_insts.contains(&inst) {
            k += 1;
            continue;
        }
        let Some(first) = inspect_coalesce_op(m, shape, block, inst, guards) else {
            k += 1;
            continue;
        };
        let base_inst = match first.base {
            BaseKey::Zero => None,
            BaseKey::Inst(bi) => Some(bi),
        };
        let idx_inst = match first.handle {
            HeapKey::Const(_) => None,
            HeapKey::Inst(ii) => Some(ii),
        };
        if !defined_before(base_inst, k) || !defined_before(idx_inst, k) {
            k += 1;
            continue;
        }

        let mut last_pos = k;
        let mut max_end = first.end_byte as u32;
        let mut members = FxHashSet::default();
        members.insert(first.inst);

        let mut j = k + 1;
        while j < body.len() && j - k <= MAX_RUN_LEN {
            let ji = body[j];
            if dead_insts.contains(&ji) {
                j += 1;
                continue;
            }
            if let Some(op) = inspect_coalesce_op(m, shape, block, ji, guards) {
                if op.handle == first.handle && op.base == first.base {
                    max_end = max_end.max(op.end_byte as u32);
                    last_pos = j;
                    members.insert(op.inst);
                    j += 1;
                    continue;
                }
                break;
            }
            if is_pure_between(m, ji) {
                j += 1;
                continue;
            }
            break;
        }

        if members.len() >= 2 {
            runs.push(CoalesceRun {
                start: k,
                end: last_pos,
                handle_v: first.handle_v,
                handle: first.handle,
                base: first.base,
                max_end,
                members,
            });
            k = last_pos + 1;
        } else {
            k += 1;
        }
    }
    runs
}

// ---- Rank #2c: Pressure-safe descriptor caching (W12-251) ----

/// Counts group-sync barriers (`dx.op.barrier` opcode 80 with sync bit 1, or non-constant mode)
/// across reached blocks.
fn count_barriers(m: &Module, shape: &Shape) -> usize {
    let mut n = 0usize;
    for &b in &shape.order {
        for &i in m.view_body(b) {
            if let OpView::Call(name, args) = m.view_inst(i).1
                && name.starts_with("dx.op.")
                && args.first().and_then(|&c| m.int_value(c)) == Some(80)
                && args.get(1).and_then(|&mode| m.int_value(mode)).is_none_or(|mode| mode & 1 != 0)
            {
                n += 1;
            }
        }
    }
    n
}

/// Computes peak cross-block live SSA value count via backward bitset liveness over reached blocks.
fn peak_cross_block_live(
    m: &Module,
    shape: &Shape,
    live: &[bool],
    def_block: &FxHashMap<u32, usize>,
) -> usize {
    let n_blocks = m.view_block_count();
    let mut cross_id: FxHashMap<u32, usize> = FxHashMap::default();
    let mut mark_if_cross = |k: u32, use_bb: usize| {
        if (k as usize) < live.len()
            && live[k as usize]
            && def_block.get(&k).is_some_and(|&db| db != use_bb)
            && !cross_id.contains_key(&k)
        {
            let id = cross_id.len();
            cross_id.insert(k, id);
        }
    };

    for &b in &shape.order {
        for &p in m.view_phis(b) {
            if !live[p as usize] {
                continue;
            }
            if let OpView::Phi(inc) = m.view_inst(p).1 {
                for &(v, pred_bb) in inc {
                    if let V::Inst(k) = v {
                        mark_if_cross(k, pred_bb);
                    }
                }
            }
        }
        for &i in m.view_body(b) {
            visit_inst_uses(m, i, |k| mark_if_cross(k, b));
        }
        if let Some(Term::CondBr(V::Inst(k), _, _)) = m.view_term(b) {
            mark_if_cross(k, b);
        }
    }

    let n_vars = cross_id.len();
    if n_vars == 0 {
        return 0;
    }
    let words = n_vars.div_ceil(64);
    let mut use_gen = vec![0u64; n_blocks * words];
    let mut def_kill = vec![0u64; n_blocks * words];
    let set_bit = |arr: &mut [u64], b: usize, id: usize| {
        arr[b * words + (id >> 6)] |= 1u64 << (id & 63);
    };

    for &b in &shape.order {
        for &p in m.view_phis(b) {
            if let Some(&id) = cross_id.get(&p) {
                set_bit(&mut def_kill, b, id);
            }
            if live[p as usize]
                && let OpView::Phi(inc) = m.view_inst(p).1
            {
                for &(v, pred_bb) in inc {
                    if let V::Inst(k) = v
                        && let Some(&id) = cross_id.get(&k)
                        && def_block.get(&k) != Some(&pred_bb)
                    {
                        set_bit(&mut use_gen, pred_bb, id);
                    }
                }
            }
        }
        for &i in m.view_body(b) {
            visit_inst_uses(m, i, |k| {
                if let Some(&id) = cross_id.get(&k)
                    && def_block.get(&k) != Some(&b)
                {
                    set_bit(&mut use_gen, b, id);
                }
            });
            if let Some(&id) = cross_id.get(&i) {
                set_bit(&mut def_kill, b, id);
            }
        }
        if let Some(Term::CondBr(V::Inst(k), _, _)) = m.view_term(b)
            && let Some(&id) = cross_id.get(&k)
            && def_block.get(&k) != Some(&b)
        {
            set_bit(&mut use_gen, b, id);
        }
    }

    let mut live_in = vec![0u64; n_blocks * words];
    let mut live_out = vec![0u64; n_blocks * words];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in shape.order.iter().rev() {
            let base = b * words;
            for s in successors(m.view_term(b)) {
                let sbase = s * words;
                for w in 0..words {
                    let next = live_out[base + w] | live_in[sbase + w];
                    if next != live_out[base + w] {
                        live_out[base + w] = next;
                        changed = true;
                    }
                }
            }
            for w in 0..words {
                let next = use_gen[base + w] | (live_out[base + w] & !def_kill[base + w]);
                if next != live_in[base + w] {
                    live_in[base + w] = next;
                    changed = true;
                }
            }
        }
    }

    let mut peak = 0usize;
    for &b in &shape.order {
        let base = b * words;
        let cin: usize = live_in[base..base + words].iter().map(|w| w.count_ones() as usize).sum();
        let cout: usize = live_out[base..base + words].iter().map(|w| w.count_ones() as usize).sum();
        peak = peak.max(cin).max(cout);
    }
    peak
}

/// Extracts the computed heap index `V::Inst(idx)` from an annotated handle, if any.
fn heap_inst_index(m: &Module, v: V) -> Option<u32> {
    let V::Inst(i) = v else { return None };
    let OpView::Call("dx.op.annotateHandle", args) = m.view_inst(i).1 else {
        return None;
    };
    let V::Inst(h) = *args.get(1)? else { return None };
    let OpView::Call("dx.op.createHandleFromHeap", hargs) = m.view_inst(h).1 else {
        return None;
    };
    match *hargs.get(1)? {
        V::Inst(idx) => Some(idx),
        _ => None,
    }
}

/// Selects the set of computed heap index instructions eligible for dominator-scoped `P::cached`.
/// - Never caches single-use indices (requires `>= 2` accesses with a dominating/same-BB reuse).
/// - For compute shaders (`!is_fragment`): preserves `BOUNDS_V2=0` dominator-scoped caching for
///   every reused index regardless of barrier count or `max_live`, preventing `vm_heap_buf` reload
///   explosions while still omitting useless single-use `vm_d<n>` variables.
/// - For fragment shaders (`is_fragment`):
///   - Disables function-scope caching when `barriers > 32`.
///   - Disables function-scope caching when `max_live > 130` unless a descriptor has extreme reuse
///     `>= 32` (e.g. `1cd9bc63.ps` 80× and `5ad3a82b.ps` 45×, while keeping `15c34c90.ps` at 0).
///   - Caps to at most `MAX_CACHED_DESCS` (24) highest-reuse indices.
fn select_cached_indices(
    m: &Module,
    shape: &Shape,
    live: &[bool],
    dead_insts: &FxHashSet<u32>,
    diamonds: &FxHashMap<usize, CollapsedDiamond>,
    def_block: &FxHashMap<u32, usize>,
    is_fragment: bool,
) -> FxHashSet<u32> {
    if is_fragment && count_barriers(m, shape) > MAX_CACHE_BARRIERS {
        return FxHashSet::default();
    }

    // Collect every block where each computed heap index is used by a descriptor op.
    let mut uses_by_idx: FxHashMap<u32, Vec<usize>> = FxHashMap::default();
    for (&head, d) in diamonds {
        if let Some(idx) = heap_inst_index(m, d.handle_v) {
            uses_by_idx.entry(idx).or_default().push(head);
        }
    }
    for &b in &shape.order {
        for &i in m.view_body(b) {
            if dead_insts.contains(&i) {
                continue;
            }
            let OpView::Call(name, args) = m.view_inst(i).1 else {
                continue;
            };
            if !name.starts_with("dx.op.") {
                continue;
            }
            let Some(code) = args.first().and_then(|&c| m.int_value(c)) else {
                continue;
            };
            // Opcodes that take a resource handle at arg 1 (and optionally sampler at arg 2).
            let handle_slots: &[usize] = match code {
                59 | 66..=69 | 72 | 78 | 79 | 139 | 140 => &[1],
                60..=65 | 73 | 74 | 81 => &[1, 2],
                _ => &[],
            };
            for &slot in handle_slots {
                if let Some(&hv) = args.get(slot)
                    && let Some(idx) = heap_inst_index(m, hv)
                {
                    uses_by_idx.entry(idx).or_default().push(b);
                }
            }
        }
    }

    // Keep only indices with >= 2 uses where at least one use block dominates another (actual reuse).
    let mut reused: Vec<(u32, usize)> = Vec::new();
    for (idx, blocks) in uses_by_idx {
        if blocks.len() < 2 {
            continue;
        }
        let has_dom_reuse = blocks.iter().enumerate().any(|(a_i, &a)| {
            blocks.iter().enumerate().any(|(b_i, &b)| a_i != b_i && shape.dominates(a, b))
        });
        if has_dom_reuse {
            reused.push((idx, blocks.len()));
        }
    }
    if reused.is_empty() {
        return FxHashSet::default();
    }

    if !is_fragment {
        return reused.into_iter().map(|(idx, _)| idx).collect();
    }

    let max_reuse = reused.iter().map(|&(_, c)| c).max().unwrap_or(0);
    let max_live = peak_cross_block_live(m, shape, live, def_block);
    if max_live > MAX_CACHE_LIVE && !(is_fragment && max_reuse >= FRAG_EXTREME_REUSE) {
        return FxHashSet::default();
    }

    // Sort by highest reuse count first (tie-break by SSA id for determinism), cap at MAX_CACHED_DESCS.
    reused.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    reused.truncate(MAX_CACHED_DESCS);
    reused.into_iter().map(|(idx, _)| idx).collect()
}
