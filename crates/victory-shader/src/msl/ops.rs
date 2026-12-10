//! The printer: values, instructions, `dx.op` calls and structured control flow.
//!
//! A one-line instruction result read only after it in its own block (by later
//! instructions, the block's branch or its outgoing phi copies) is a `const` declared where
//! the module computes it ([`def_site_locals`]). Every other result is a variable declared at
//! the top of the kernel (`v<id>`; a struct result is one variable per field,
//! `v<id>_<field>`), assigned where the module computes it. Phis are assigned on their
//! incoming edges. Pointers (`getelementptr`, globals, `alloca`) and handles are not values:
//! they are printed where they are used. A buffer view, texture handle or sampler read from the
//! heap (or the static samplers' table) at a constant index in the entry block (before its
//! terminator or a discard) is read once, at the function's entry, and every later read of it
//! names that one ([`P::hoist`]). In a kernel, a heap entry at a computed index is read where
//! it is first used and named again by each read of the same index in a block that block
//! dominates ([`P::cached`]).
//!
//! A kernel whose structured form nests past [`MAX_PRINT_DEPTH`] prints as a state machine
//! instead ([`P::machine`]): `while (true) { switch (vm_bb) { ... } }`, one `case` per block.

use std::collections::BTreeSet;
use crate::fxhash::{FxHashMap, FxHashSet};
use std::fmt::Write;

use super::cfg::{self, Shape};
use super::fragment::{Io, Slot};
use super::{Addr, ENTRY, Options, Root, Unsupported, unsupported};
use crate::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE};
use crate::emit::bitcode::view::{ConstView, OpView, TyView};
use crate::emit::bitcode::{Bin, Cast, Module, Rmw, Term, Ty, V, pred};

#[path = "narrow.rs"]
mod narrow;
#[path = "bool_fold.rs"]
mod bool_fold;

type R<T> = Result<T, Unsupported>;

/// Where a handle's view comes from.
#[derive(Debug, Clone, Copy)]
enum Src {
    /// The user-data constants (`b0, space0`).
    UserData,
    /// Root parameter `slot` bound as resource class `class` (0 SRV, 1 UAV, 2 CBV).
    Root { class: i64, slot: u8 },
    /// `ResourceDescriptorHeap[index]`.
    Heap(V),
    /// `SamplerDescriptorHeap[index]`.
    SamplerHeap(V),
    /// Static sampler `s<n>, space0` of the root signature.
    StaticSampler(u32),
}

/// A view handle: `createHandle*` and its `annotateHandle`.
#[derive(Debug, Clone, Copy)]
struct Handle {
    src: Src,
    /// DXIL resource kind (2 Texture2D, 4 Texture3D, 5 TextureCube, 7 Texture2DArray,
    /// 10 typed buffer, 11 raw, 12 structured, 13 CBV, 14 sampler).
    kind: u32,
    uav: bool,
    /// Structured: the stride. Typed: the component type in bits 0..7.
    props1: u32,
}

#[derive(Debug, Clone, Copy)]
enum Ctx {
    /// `do { } while (false)` ending where block `n` begins.
    Block(usize),
    /// A [`Ctx::Block`] holding only a loop that exits to `n`: a `break` from that loop ends it.
    Exit(usize),
    /// `while (true) { ... break; }` headed by block `n`.
    Loop(usize),
}

struct P<'a> {
    m: &'a Module,
    shape: Shape,
    live: Vec<bool>,
    /// Per instruction, the fields of its struct result anything reads (`view_fields_read`).
    fields_read: Vec<u8>,
    out: String,
    indent: usize,
    ctx: Vec<Ctx>,
    /// Multi-level jumps printed so far (`vm_j = <label>`).
    jumps: usize,
    /// A line was refused: it would have taken `out` past the source limit.
    too_big: bool,
    roots: BTreeSet<Root>,
    /// The fragment's inputs and outputs; `None` for a compute kernel.
    io: Option<&'a Io>,
    /// Per instruction, whether its value may be declared where it is computed
    /// ([`def_site_locals`]).
    local: Vec<bool>,
    /// Per instruction, whether it was declared where it is computed (so not at the top).
    declared_at_def: Vec<bool>,
    /// The entry's `const` declarations of [`P::hoist`], one line each.
    hoisted: String,
    /// Each hoisted expression and the name it is read through.
    hoist_names: FxHashMap<String, String>,
    /// Printing the entry block's body before anything that may skip the rest of it (its
    /// terminator, a discard): a read here runs on every invocation.
    at_entry: bool,
    /// How buffer offsets are printed (the kernel's [`Options::addr`]).
    addr: Addr,
    /// The longest source printed ([`Options::source_limit`]).
    limit: usize,
    /// The block whose body is being printed.
    cur: usize,
    /// Defining block of each instruction (`usize::MAX` if unreached).
    def_block: Vec<usize>,
    /// Whether heap reads at computed indices are named again ([`P::cached`]): kernels.
    cache_on: bool,
    /// Per heap read (its expression), the blocks that read it into a variable and the
    /// variable ([`P::cached`]).
    caches: FxHashMap<String, Vec<(usize, String)>>,
    /// Those variables' declarations at the top of the function, one line each.
    cache_decls: String,
    /// How many of those variables there are.
    cache_vars: usize,
    /// Ray queries are printed ([`Options::rays`]).
    rays: bool,
    /// The query declarations at the top of the function ([`super::rays::QUERY_TYPE`]),
    /// one line each; non-empty: the kernel takes [`super::rays::PRELUDE`].
    rq_decls: String,
    /// A pixel program whose lanes may run on after an unconditional discard
    /// ([`discard_falls_through`]): the discarding arm of a branch then prints no `return`.
    demote: bool,
    /// `VICTORY_SHADER_DIRECT_MSL_PS_DISCARD_RETURN=1` ([`super::fragment::discard_return`]):
    /// a demoting arm keeps its `return` when no lane past it reads its quad or SIMD group
    /// ([`reads_neighbours_from`]).
    discard_return: bool,
    /// [`Options::narrow64`] (kernels only): ballots as one 32-lane word.
    narrow64: bool,
    /// Per `trunc` to `i32`, the low half it prints as ([`narrow`]).
    trunc_lo: FxHashMap<u32, String>,
    /// Per instruction, an `i64` nothing printed reads: not printed nor declared ([`narrow`]).
    unprinted: Vec<bool>,
    /// [`Options::lean`]: declarations in scope ([`P::lean_layout`]).
    lean: bool,
    /// [`Options::fast_bounds`]: constant buffer rows read by `vm_crow` ([`super::fast_bounds`]).
    fast_bounds: bool,
    /// [`Options::bounds_v2`]: lossless raw/root bounds collapse & fragment descriptor caching ([`super::bounds_v2`]).
    bounds_v2: bool,
    /// Precomputed bounds-v2 analysis (`Some` iff `bounds_v2 && !bounds_v3`).
    bv2: Option<super::bounds_v2::Analysis>,
    /// [`Options::bounds_v3`]: tail-free/aligned helpers, `KnownBits` + dominating guards +
    /// generalized VRL collapse, loop-invariant range hoisting, and `contract(on)` (W12-316).
    bounds_v3: bool,
    /// Precomputed bounds-v3 analysis (`Some` iff `bounds_v3`).
    bv3: Option<super::bounds_v3::AnalysisV3>,
    /// Member instructions of the currently active coalesced fast arm (printed unchecked).
    bv2_unchecked_run: Option<FxHashSet<u32>>,
    /// Run-local `VBuf` alias (`vm_rb`) for an uncached heap descriptor inside a coalesced run.
    bv2_run_buf: Option<(super::bounds_v2::HeapKey, String)>,
    /// Dominating coalesced bounds guards: `(dom_bb, handle, base, max_end, guard_var)`.
    bv2_dom_guards: Vec<(usize, super::bounds_v2::HeapKey, super::bounds_v2::BaseKey, u32, String)>,
    /// Counter for `vm_bg<n>` bounds-coalescing guard variables.
    bv2_guard_vars: usize,
    /// [`Options::tex_read`]: lossless SRV `texture.read` optimization ([`super::tex_read`]).
    tex_read: super::TexReadOpt,
    /// Cached `lod == 0` texture dimensions / `vm_tex_meta` values (`vm_td<n>`), keyed by expression.
    tex_dim_caches: FxHashMap<String, Vec<(usize, String)>>,
    /// Count of allocated `vm_td<n>` variables (capped at `MAX_TEX_DIM_CACHE_VARS`).
    tex_dim_vars: usize,
    /// Per folded/inlined instruction, its direct MSL substitution ([`bool_fold`]).
    bool_subst: FxHashMap<u32, bool_fold::BoolSubst>,
    /// [`Options::typed_buf_cse`]: block-local `(vm_t, vm_s, vm_w)` CSE and anticipatable
    /// diamond-head `vm_skip` caching for typed buffers (W12-266).
    typed_buf_cse: bool,
    /// Block-local typed-buffer `(tex, at) -> (t_var, s_var, w_var)` cache for `self.cur`.
    local_tbuf: FxHashMap<(String, String), (String, String, String)>,
    /// Typed-buffer access counts in `self.cur`, keyed by `(heap_slot, uav, component_type)`.
    local_tbuf_counts: FxHashMap<(V, bool, u32), usize>,
    /// Counter for block-local typed-buffer CSE variable names.
    local_tbuf_vars: usize,
    /// Anticipatable `vm_skip(res, slot)` variables hoisted at 3-way typed-buffer diamond heads.
    tbuf_skips: FxHashMap<V, Vec<(usize, String)>>,
    /// Single variable name per `slot` reused across sibling diamond heads.
    tbuf_skip_var_for_slot: FxHashMap<V, String>,
    /// Number of distinct hoisted `vm_skip` variables (capped at `MAX_TBUF_SKIP_VARS`).
    tbuf_skip_vars: usize,
    /// [`Options::agx_uniform`]: uniform-base `UReg64` bounds & descriptor caching (W12-284).
    agx_uniform: bool,
    /// [`Options::agx_fp16_sat`]: native `ushort` ops, `-h`, and NaN-safe `saturate(x)` folds.
    agx_fp16_sat: crate::emit::AgxFp16SatOpt,
    /// [`Options::agx_vec_ballot`]: AGX vector-load, ballot, and uniform-atomic optimizations.
    agx_vec_ballot: super::AgxVecBallotOpt,
}

/// Deeper structured MSL nesting is not printed. The printer recurses only where it nests (a
/// straight chain or a block after its merge is a loop, not a call), so this also bounds its
/// stack (an overflow is not caught by `catch_unwind`); and it stays under clang's default
/// bracket depth (256) with room for an instruction's own braces. A kernel past it prints as
/// a state machine ([`P::machine`]); a fragment is refused.
pub(super) const MAX_PRINT_DEPTH: usize = 192;

/// The refusal of a structured form nested past [`MAX_PRINT_DEPTH`].
const TOO_DEEP: &str = "cfg nesting depth";

/// The refusal of a state machine ([`P::machine`]) for a kernel with a group barrier.
pub(super) const GROUP_SYNC_MACHINE: &str = "cfg nesting depth with a group barrier";

/// Maximum number of dispatch states a state machine ([`P::machine`]) may emit.
/// Larger switch tables hit quadratic compile times and memory blow-up in Metal's `clang -cc1`.
pub(super) const MAX_MACHINE_STATES: usize = 2048;

/// The refusal of a state machine ([`P::machine`]) with more than [`MAX_MACHINE_STATES`] states.
pub(super) const MACHINE_TOO_MANY_STATES: &str = "state machine exceeds Metal compiler limit";

/// Whether `m` has a `barrier` (80) that syncs the group (mode bit 1, or a mode that is not a
/// constant): one printed as `threadgroup_barrier`.
fn has_group_sync(m: &Module) -> bool {
    (0..m.view_block_count()).any(|b| {
        m.view_body(b).iter().any(|&i| match m.view_inst(i).1 {
            OpView::Call(name, args) if name.starts_with("dx.op.") => {
                args.first().and_then(|&code| m.int_value(code)) == Some(80)
                    && args.get(1).and_then(|&mode| m.int_value(mode)).is_none_or(|mode| mode & 1 != 0)
            }
            _ => false,
        })
    })
}

/// Names a top-of-function declaration line holds at most (`uint v1, v2, ...;`).
const DECLS_PER_LINE: usize = 16;

/// Refuses adding `added` bytes to a source of `current` when it would pass `limit`.
pub(super) fn check_size(current: usize, added: usize, limit: usize) -> R<()> {
    match current.checked_add(added) {
        Some(total) if total <= limit => Ok(()),
        _ => unsupported(format!(
            "direct MSL: source size limit ({current} + {added} bytes, limit {limit})"
        )),
    }
}

/// Appends `text` to `s` unless the source (`base` bytes besides `s`, and `s`) would pass
/// `limit`.
fn push_capped(s: &mut String, base: usize, text: &str, limit: usize) -> R<()> {
    check_size(base.saturating_add(s.len()), text.len(), limit)?;
    s.push_str(text);
    Ok(())
}

/// `parts` in a row, refused before anything is copied when they pass `limit`.
pub(super) fn assemble(parts: &[&str], limit: usize) -> R<String> {
    let total = parts.iter().try_fold(0usize, |n, part| {
        check_size(n, part.len(), limit)?;
        Ok::<usize, Unsupported>(n + part.len())
    })?;
    let mut s = String::with_capacity(total);
    for part in parts {
        s.push_str(part);
    }
    Ok(s)
}

/// The printed code of `m` (as a kernel when `io` is `None`, else as a fragment): its
/// structured form, or for a kernel nested past [`MAX_PRINT_DEPTH`] its state machine.
fn printed<'a>(m: &'a Module, io: Option<&'a Io>, options: Options) -> R<P<'a>> {
    let mut p = P::new(m, io, options, false)?;
    match p.run(Some(0)).and_then(|()| p.check_limits()) {
        Ok(()) => Ok(p),
        Err(e) if e.0 == TOO_DEEP && io.is_none() => {
            let mut p = P::new(m, io, options, true)?;
            p.machine()?;
            p.check_limits()?;
            Ok(p)
        }
        Err(e) => Err(e),
    }
}

/// The root bindings a pixel module reads and the MSL of its `fragment` function after the
/// ABI defines (see [`super::fragment`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn print_fragment(
    m: &Module,
    io: &Io,
    addr: Addr,
    lean: bool,
    fast_bounds: bool,
    bounds_v2: bool,
    bounds_v3: bool,
    tex_read: super::TexReadOpt,
    bool_fold: bool,
    typed_buf_cse: bool,
    agx_uniform: bool,
    agx_fp16_sat: crate::emit::AgxFp16SatOpt,
    agx_vec_ballot: super::AgxVecBallotOpt,
) -> R<(Vec<Root>, String)> {
    let p = printed(
        m,
        Some(io),
        Options { addr, lean, fast_bounds, bounds_v2, bounds_v3, tex_read, bool_fold, typed_buf_cse, agx_uniform, agx_fp16_sat, agx_vec_ballot, ..Options::DEFAULT },
    )?;
    let (tables, shared) = p.globals(p.out.len())?;
    if !shared.is_empty() {
        return unsupported("group-shared memory in a pixel program");
    }
    let decls = p.declarations(p.out.len() + tables.len())?;
    let head = super::fragment::head(io);
    let parts = |decls: &str, cache: &str, body: &str| {
        assemble(
            &[
                &tables,
                &head,
                decls,
                cache,
                &p.hoisted,
                "    uint vm_j = 0u;\n    (void)vm_j;\n    (void)vm_lane;\n    (void)vm_lanes;\n",
                body,
                "}\n",
            ],
            p.limit,
        )
    };
    let s = p.laid_out(&decls, parts)?;
    Ok((p.roots.into_iter().collect(), s))
}

/// The root bindings `m` reads and the MSL after the ABI defines, printed with `options`.
pub(super) fn print(m: &Module, threads: [u32; 3], options: Options) -> R<(Vec<Root>, String)> {
    let p = printed(m, None, options)?;
    let (mut tables, shared) = p.globals(p.out.len())?;
    if !p.rq_decls.is_empty() {
        tables.insert_str(0, super::rays::PRELUDE);
    }
    let decls = p.declarations(p.out.len() + tables.len() + shared.len())?;
    let mut head = String::new();
    let total = threads
        .iter()
        .map(|&t| u64::from(t.max(1)))
        .product::<u64>();
    let _ = writeln!(head, "[[max_total_threads_per_threadgroup({total})]]");
    let _ = writeln!(head, "kernel void {ENTRY}(");
    head.push_str(concat!(
        "    constant uchar* res [[buffer(0)]],\n",
        "    constant uchar* smp [[buffer(1)]],\n",
        "    constant uchar* top [[buffer(2)]],\n",
        "    uint3 vm_tid [[thread_position_in_grid]],\n",
        "    uint3 vm_gid [[threadgroup_position_in_grid]],\n",
        "    uint3 vm_ltid [[thread_position_in_threadgroup]],\n",
        "    uint vm_lidx [[thread_index_in_threadgroup]],\n",
        "    uint vm_lane [[thread_index_in_simdgroup]],\n",
        "    uint vm_lanes [[threads_per_simdgroup]])\n",
        "{\n",
    ));
    let parts = |decls: &str, cache: &str, body: &str| {
        assemble(
            &[
                &tables,
                &head,
                &shared,
                decls,
                cache,
                &p.rq_decls,
                &p.hoisted,
                "    uint vm_j = 0u;\n    (void)vm_j;\n",
                body,
                "}\n",
            ],
            p.limit,
        )
    };
    let s = p.laid_out(&decls, parts)?;
    Ok((p.roots.into_iter().collect(), s))
}

impl<'a> P<'a> {
    /// The function `parts` assembles from top declarations, heap read variables and body:
    /// as printed (`decls`, [`P::cache_decls`], [`P::out`]), or lean ([`P::lean_layout`]) when
    /// [`Options::lean`] asks. The lean body is kept when it fits the source limit with the
    /// most the source puts before it ([`super::abi::lean_head_bound`]). Past that, both
    /// layouts get the same prelude and defines, so the strictly shorter body is printed and
    /// `source_with` holds the whole source to the limit: a program that fits only with its
    /// declarations at the top is printed so, and one that fits only scoped stays scoped.
    fn laid_out(&self, decls: &str, parts: impl Fn(&str, &str, &str) -> R<String>) -> R<String> {
        let top = || parts(decls, &self.cache_decls, &self.out);
        let lean = self.lean.then(|| self.lean_layout()).flatten();
        let Some(scoped) = lean.and_then(|(d, c, b)| parts(&d, &c, &b).ok()) else {
            return top();
        };
        if scoped.len().saturating_add(super::abi::lean_head_bound(
            self.addr,
            self.roots.len(),
            self.fast_bounds,
            self.bounds_v2,
            self.bounds_v3,
            self.tex_read,
            self.agx_uniform,
            self.agx_vec_ballot,
        )) <= self.limit
        {
            return Ok(scoped);
        }
        match top() {
            Ok(top) if top.len() <= scoped.len() => Ok(top),
            _ => Ok(scoped),
        }
    }

    fn new(m: &'a Module, io: Option<&'a Io>, options: Options, in_machine: bool) -> R<Self> {
        let shape = cfg::shape(m)?;
        let live = m.view_live();
        let mut def_block = vec![usize::MAX; live.len()];
        for &b in &shape.order {
            for &id in m.view_phis(b).iter().chain(m.view_body(b)) {
                if let Some(slot) = def_block.get_mut(id as usize) {
                    *slot = b;
                }
            }
        }
        let local = def_site_locals(m, live.len());
        let narrow64 = options.narrow64 && io.is_none();
        let mut p = P {
            m,
            shape,
            declared_at_def: vec![false; live.len()],
            live,
            fields_read: m.view_fields_read(),
            out: String::new(),
            indent: 1,
            ctx: Vec::new(),
            jumps: 0,
            too_big: false,
            roots: BTreeSet::new(),
            io,
            local,
            hoisted: String::new(),
            hoist_names: FxHashMap::default(),
            at_entry: true,
            addr: options.addr,
            limit: options.source_limit,
            cur: 0,
            def_block,
            cache_on: io.is_none() || options.bounds_v2 || options.bounds_v3,
            caches: FxHashMap::default(),
            cache_decls: String::new(),
            cache_vars: 0,
            demote: io.is_some() && discard_falls_through(m),
            discard_return: io.is_some() && super::fragment::discard_return(),
            rays: options.rays,
            rq_decls: String::new(),
            narrow64,
            trunc_lo: FxHashMap::default(),
            unprinted: Vec::new(),
            lean: options.lean,
            fast_bounds: options.fast_bounds,
            bounds_v2: options.bounds_v2,
            bv2: None,
            bounds_v3: options.bounds_v3,
            bv3: None,
            bv2_unchecked_run: None,
            bv2_run_buf: None,
            bv2_dom_guards: Vec::new(),
            bv2_guard_vars: 0,
            tex_read: options.tex_read,
            tex_dim_caches: FxHashMap::default(),
            tex_dim_vars: 0,
            bool_subst: FxHashMap::default(),
            typed_buf_cse: options.typed_buf_cse,
            local_tbuf: FxHashMap::default(),
            local_tbuf_counts: FxHashMap::default(),
            local_tbuf_vars: 0,
            tbuf_skips: FxHashMap::default(),
            tbuf_skip_var_for_slot: FxHashMap::default(),
            tbuf_skip_vars: 0,
            agx_uniform: options.agx_uniform,
            agx_fp16_sat: options.agx_fp16_sat,
            agx_vec_ballot: options.agx_vec_ballot,
        };
        // Run `fold_bools` BEFORE `narrow_i64` so `narrow_i64` resolves folded/inlined bool
        // operands through `self.val()` and never bakes an unprinted `v<N>` into `trunc_lo`.
        if options.bool_fold {
            p.fold_bools();
        }
        if narrow64 {
            p.narrow_i64();
        }
        if options.bounds_v3 {
            let analysis = super::bounds_v3::AnalysisV3::build(
                m,
                &p.shape,
                &p.live,
                io.is_some(),
                in_machine,
            );
            if !analysis.dead_insts.is_empty() {
                if p.unprinted.len() < p.live.len() {
                    p.unprinted.resize(p.live.len(), false);
                }
                for &i in &analysis.dead_insts {
                    if let Some(slot) = p.unprinted.get_mut(i as usize) {
                        *slot = true;
                    }
                }
            }
            for &i in &analysis.non_local_insts {
                if let Some(slot) = p.local.get_mut(i as usize) {
                    *slot = false;
                }
            }
            p.bv3 = Some(analysis);
        } else if options.bounds_v2 {
            let analysis = super::bounds_v2::Analysis::build(m, &p.shape, &p.live, io.is_some());
            if !analysis.dead_insts.is_empty() {
                if p.unprinted.len() < p.live.len() {
                    p.unprinted.resize(p.live.len(), false);
                }
                for &i in &analysis.dead_insts {
                    if let Some(slot) = p.unprinted.get_mut(i as usize) {
                        *slot = true;
                    }
                }
            }
            for &i in &analysis.non_local_insts {
                if let Some(slot) = p.local.get_mut(i as usize) {
                    *slot = false;
                }
            }
            p.bv2 = Some(analysis);
        }
        Ok(p)
    }

    /// Whether instruction `i` is an `i64` nothing printed reads ([`narrow`]).
    fn is_unprinted(&self, i: u32) -> bool {
        self.unprinted.get(i as usize).copied().unwrap_or(false)
    }

    /// Appends a line, or (past the source limit) appends nothing more and latches
    /// `too_big`, which [`P::check_limits`] turns into the refusal. Lines carry no leading
    /// indentation: it was ~half of the largest sources (up to 32 spaces a line) and
    /// counted against the limit; `indent` still tracks the nesting depth.
    fn line(&mut self, text: &str) {
        if self.too_big || check_size(self.out.len(), text.len() + 1, self.limit).is_err() {
            self.too_big = true;
            return;
        }
        self.out.push_str(text);
        self.out.push('\n');
    }

    /// `v<i> = rhs;`, as a `const` declared right here when every read of `i` follows in
    /// this scope ([`def_site_locals`]); [`P::declarations`] then leaves it out.
    fn assign(&mut self, i: u32, t: Ty, rhs: &str) {
        if self.local[i as usize]
            && let Ok(ty) = self.ty(t)
        {
            self.declared_at_def[i as usize] = true;
            self.line(&format!("const {ty} v{i} = {rhs};"));
        } else {
            self.line(&format!("v{i} = {rhs};"));
        }
    }

    /// `expr`, a heap descriptor read at a constant index (of MSL type `ty`: a buffer view, a
    /// texture handle ([`P::tex_ref`]) or a sampler ([`P::sampler`])). Read first in
    /// the entry block's body, it becomes a `const` read once at the function's entry, and
    /// printed again anywhere it names that one. The heap is bound for every dispatch and
    /// never written by it, so the read gives the same value there as where it was used.
    /// Read first anywhere else it stays at the use: the heap's length is not checked, so
    /// moving a read out from under a branch could fault on an index the branch guarded.
    fn hoist(&mut self, ty: &str, expr: String) -> String {
        if let Some(name) = self.hoist_names.get(&expr) {
            return name.clone();
        }
        if !self.at_entry {
            return expr;
        }
        let name = format!("vm_h{}", self.hoist_names.len());
        let _ = writeln!(self.hoisted, "const {ty} {name} = {expr};");
        self.hoist_names.insert(expr, name.clone());
        name
    }

    /// `expr` (of MSL type `ty`), a read of the descriptor heap (never written by a dispatch)
    /// at a computed index, in the block being printed. The first read in a block keeps its
    /// value in a variable declared at the top of the function and assigned right here, where
    /// the module reads it anyway; a later read in a block this one dominates names that
    /// variable. Nothing is read earlier than the module reads it, so no read moves out from
    /// under a branch, a loop exit or a discard.
    ///
    /// Why the variable still holds this read's value: the index is an SSA value, defined in
    /// a block that dominates the assigning block `a`. If the index were defined again after
    /// `a`'s last run and before the read in `d` (dominated by `a`), there would be a path
    /// from the definition to `d` that avoids `a`; and as `a` does not dominate the
    /// definition's block (it is dominated by it), a path from the entry to that block that
    /// avoids `a`: together a path to `d` without `a`. (A definition in `a` itself is before
    /// the read there, so before the assignment.)
    fn cached(&mut self, ty: &str, expr: &str) -> String {
        if !self.cache_on {
            return expr.to_string();
        }
        let cur = self.cur;
        let shape = &self.shape;
        let known = self.caches.get(expr).and_then(|reads| {
            reads.iter().find(|&&(b, _)| shape.dominates(b, cur)).map(|(_, name)| name.clone())
        });
        if let Some(name) = known {
            return name;
        }
        let name = format!("vm_d{}", self.cache_vars);
        self.cache_vars += 1;
        let _ = writeln!(self.cache_decls, "{ty} {name};");
        self.line(&format!("{name} = {expr};"));
        self.caches.entry(expr.to_string()).or_default().push((cur, name.clone()));
        name
    }

    /// Whether computed heap index `index` may be cached in a dominator-scoped `vm_d<n>` variable.
    /// Off `bounds_v2`, every computed index is cached when `cache_on`; under `bounds_v2`, only
    /// pressure-safe reused indices in `bv2.cache_allowed` are cached (W12-251).
    fn may_cache_index(&self, index: V) -> bool {
        if !self.cache_on {
            return false;
        }
        if self.bounds_v3 {
            return matches!(index, V::Inst(i) if self.bv3.as_ref().is_some_and(|a| a.cache_allowed.contains(&i)));
        }
        if !self.bounds_v2 {
            return matches!(index, V::Inst(_));
        }
        matches!(index, V::Inst(i) if self.bv2.as_ref().is_some_and(|a| a.cache_allowed.contains(&i)))
    }

    /// Caches a `uint` SRV texture dimension or `vm_tex_meta` expression in a `vm_td<n>`
    /// variable per dominating block, capped at [`super::tex_read::MAX_TEX_DIM_CACHE_VARS`].
    /// Returns `Some(name)` when cached, or `None` if the cap is reached so the caller can
    /// fall back to an inline expression without bloating register pressure.
    fn cached_tex_dim(&mut self, expr: String) -> Option<String> {
        let cur = self.cur;
        let shape = &self.shape;
        let known = self.tex_dim_caches.get(&expr).and_then(|reads| {
            reads.iter().find(|&&(b, _)| shape.dominates(b, cur)).map(|(_, name)| name.clone())
        });
        if let Some(name) = known {
            return Some(name);
        }
        if self.tex_dim_vars >= super::tex_read::MAX_TEX_DIM_CACHE_VARS {
            return None;
        }
        let name = format!("vm_td{}", self.tex_dim_vars);
        self.tex_dim_vars += 1;
        let _ = writeln!(self.cache_decls, "uint {name};");
        self.line(&format!("{name} = {expr};"));
        self.tex_dim_caches.entry(expr).or_default().push((cur, name.clone()));
        Some(name)
    }

    /// The arguments `table, index` of a helper reading heap `table` (`res`, `smp`) at
    /// `index`. A computed index's entry address is computed once per dominating block
    /// ([`P::cached`]) and the helpers read that entry (`vm_d<n>, 0u`): one 64-bit multiply
    /// fewer per read.
    fn entry_at(&mut self, table: &str, index: V) -> R<String> {
        let i = self.val(index)?;
        if !self.may_cache_index(index) {
            return Ok(format!("{table}, {i}"));
        }
        let entry = self.cached("constant uchar*", &format!("{table} + ulong({i}) * 24ul"));
        Ok(format!("{entry}, 0u"))
    }

    // ---- buffer offsets ([`Addr`]) ----

    /// The MSL type of a byte offset.
    fn off_ty(&self) -> &'static str {
        match self.addr {
            Addr::Wide => "ulong",
            Addr::U32 => "uint",
        }
    }

    /// The byte offset `k` bytes past `base` (a printed offset): exact as `ulong`; as `uint`
    /// a carry gives `0xffffffff`, past every view (see the U32 prelude).
    fn plus(&self, base: &str, k: usize) -> String {
        match self.addr {
            Addr::Wide => format!("{base} + {k}ul"),
            Addr::U32 if k == 0 => base.to_string(),
            Addr::U32 => format!("vm_off_add({base}, {k}u)"),
        }
    }

    /// Like [`P::plus`], eliding `vm_off_add` under `bounds_v3` when `offset(h, index, element) + k`
    /// is proven non-overflowing in 32-bit unsigned arithmetic at `self.cur` (for structured
    /// buffers `kind == 12`, includes `max(index) * stride + max(element) + k <= u32::MAX` so
    /// `vm_off_mad` saturation cannot wrap `0xffffffff + k`).
    fn plus_for(&self, base: &str, h: Handle, index: V, element: V, k: usize) -> String {
        if self.bounds_v3
            && self.addr == Addr::U32
            && k > 0
            && self.bv3.as_ref().is_some_and(|a| {
                a.offset_plus_no_overflow(
                    self.m,
                    &self.shape,
                    self.cur,
                    h.kind,
                    index,
                    h.props1,
                    element,
                    k as u32,
                )
            })
        {
            return format!("({base} + {k}u)");
        }
        self.plus(base, k)
    }

    // ---- types and values ----

    fn ty(&self, t: Ty) -> R<&'static str> {
        Ok(match self.m.view_ty(t) {
            TyView::Int(1) => "bool",
            TyView::Int(8) => "uchar",
            TyView::Int(16) => "ushort",
            TyView::Int(32) => "uint",
            TyView::Int(64) => "ulong",
            TyView::Float => "float",
            TyView::Half => "half",
            other => return unsupported(format!("value type {other:?}")),
        })
    }

    fn signed(&self, t: Ty) -> R<&'static str> {
        Ok(match self.ty(t)? {
            "uchar" => "char",
            "ushort" => "short",
            "uint" => "int",
            "ulong" => "long",
            other => return unsupported(format!("signed form of {other}")),
        })
    }

    fn is_float(&self, t: Ty) -> bool {
        matches!(self.m.view_ty(t), TyView::Float | TyView::Half)
    }

    fn is_handle_ty(&self, t: Ty) -> bool {
        matches!(self.m.view_ty(t), TyView::Struct(Some(name), _) if name.starts_with("dx.types.Handle"))
    }

    /// The fields of a struct type (a `dx.op` result or a compare-exchange pair).
    fn fields(&self, t: Ty) -> R<&'a [Ty]> {
        let m: &'a Module = self.m;
        match m.view_ty(t) {
            TyView::Struct(_, fields) => Ok(fields),
            other => unsupported(format!("fields of {other:?}")),
        }
    }

    fn literal(&self, t: Ty, c: ConstView<'_>) -> R<String> {
        let bits = match c {
            ConstView::Int(x) => x as u64,
            ConstView::Float(x) => u64::from(x),
            ConstView::Undef => 0,
            ConstView::Aggregate(_) => return unsupported("an aggregate constant as a value"),
        };
        Ok(match self.m.view_ty(t) {
            TyView::Int(1) => (if bits != 0 { "true" } else { "false" }).to_string(),
            TyView::Int(8) => format!("uchar({:#x})", bits as u8),
            TyView::Int(16) => format!("ushort({:#x})", bits as u16),
            TyView::Int(32) => format!("{:#x}u", bits as u32),
            TyView::Int(64) => format!("{bits:#x}ul"),
            TyView::Float => format!("as_type<float>({:#010x}u)", bits as u32),
            TyView::Half => format!("as_type<half>(ushort({:#06x}))", bits as u16),
            other => return unsupported(format!("constant of type {other:?}")),
        })
    }

    fn val(&self, v: V) -> R<String> {
        match v {
            V::Const(c) => {
                let (t, c) = self.m.view_const(c);
                self.literal(t, c)
            }
            V::Inst(i) => {
                if let Some(sub) = self.bool_subst.get(&i) {
                    return match sub {
                        bool_fold::BoolSubst::Const(b) => Ok(if *b { "true" } else { "false" }.into()),
                        bool_fold::BoolSubst::Var(a) => self.val(V::Inst(*a)),
                        bool_fold::BoolSubst::NotVar(a) => Ok(format!("!{}", self.val(V::Inst(*a))?)),
                        bool_fold::BoolSubst::Expr(s) => Ok(s.clone()),
                    };
                }
                let (t, op) = self.m.view_inst(i);
                if matches!(op, OpView::Gep(..) | OpView::Alloca(..)) || self.is_handle_ty(t) {
                    return unsupported(format!("pointer or handle {i} used as a value"));
                }
                if matches!(
                    self.m.view_ty(t),
                    TyView::Struct(..) | TyView::Array(..) | TyView::Ptr(..)
                ) {
                    return unsupported(format!("aggregate {i} used as a value"));
                }
                Ok(format!("v{i}"))
            }
            V::Global(_) | V::Func(_) => unsupported("a global or function as a value"),
        }
    }

    /// An operand that may be `undef` where the operation ignores it: 0 then.
    fn is_zero_or_undef(&self, v: V) -> bool {
        match v {
            V::Const(c) => {
                matches!(self.m.view_const(c).1, ConstView::Undef) || self.m.int_value(v) == Some(0)
            }
            _ => false,
        }
    }

    fn val_or_zero(&self, v: V) -> R<String> {
        if let V::Const(c) = v
            && matches!(self.m.view_const(c).1, ConstView::Undef)
        {
            return Ok("0u".into());
        }
        self.val(v)
    }

    /// Atomics print on `uint`: any other width would be truncated silently.
    fn require_i32(&self, v: V, what: &str) -> R<()> {
        match self.m.view_ty(self.m.view_type_of(v)) {
            TyView::Int(32) => Ok(()),
            _ => unsupported(format!("{what} on a value that is not 32-bit")),
        }
    }

    /// Whether `def_b` lies inside a loop that `use_b` is outside of (so lanes could exit
    /// that loop on different iterations and hold divergent values at `use_b`).
    fn leaves_loop(&self, def_b: usize, use_b: usize) -> bool {
        self.shape.loops_of(def_b).into_iter().any(|h| !self.shape.in_loop(use_b, h))
    }

    /// Whether `v` is provably uniform across every active lane in a 32-lane SIMD-group at
    /// `use_b` (so `simd_broadcast(x, ushort(v))` is exact in place of dynamic `simd_shuffle`).
    fn is_wave_uniform(&self, v: V, use_b: usize, depth: u8) -> bool {
        match v {
            V::Const(_) => true,
            V::Inst(_) if depth == 0 => false,
            V::Inst(id) => {
                let def_b = self.def_block.get(id as usize).copied().unwrap_or(usize::MAX);
                if def_b == usize::MAX || !self.shape.dominates(def_b, use_b) {
                    return false;
                }
                let op = self.m.view_inst(id).1;
                if matches!(
                    op,
                    OpView::Call("dx.op.groupId.i32" | "dx.op.waveGetLaneCount", _)
                ) {
                    return true;
                }
                if self.leaves_loop(def_b, use_b) {
                    return false;
                }
                match op {
                    OpView::Extract(agg, _) | OpView::Cast(_, agg) => {
                        self.is_wave_uniform(agg, def_b, depth - 1)
                    }
                    OpView::Bin(_, a, b) | OpView::Cmp(_, a, b) => {
                        self.is_wave_uniform(a, def_b, depth - 1)
                            && self.is_wave_uniform(b, def_b, depth - 1)
                    }
                    OpView::Select(c, a, b) => {
                        self.is_wave_uniform(c, def_b, depth - 1)
                            && self.is_wave_uniform(a, def_b, depth - 1)
                            && self.is_wave_uniform(b, def_b, depth - 1)
                    }
                    OpView::Call(name, args) => {
                        if matches!(
                            name,
                            "dx.op.waveAnyTrue"
                                | "dx.op.waveAllTrue"
                                | "dx.op.waveActiveBallot"
                        ) || name.starts_with("dx.op.waveReadLaneFirst.")
                            || name.starts_with("dx.op.waveActiveOp.")
                            || name.starts_with("dx.op.waveActiveBit.")
                            || name.starts_with("dx.op.waveAllEqual.")
                        {
                            true
                        } else if name.starts_with("dx.op.waveReadLaneAt.") {
                            args.get(2)
                                .is_some_and(|&lane| self.is_wave_uniform(lane, def_b, depth - 1))
                        } else if name.starts_with("dx.op.cbufferLoadLegacy.")
                            || name.starts_with("dx.op.cbufferLoad.")
                        {
                            args.get(1)
                                .is_some_and(|&handle| self.is_wave_uniform(handle, def_b, depth - 1))
                                && args
                                    .get(2)
                                    .is_some_and(|&row| self.is_wave_uniform(row, def_b, depth - 1))
                        } else if matches!(
                            name,
                            "dx.op.annotateHandle"
                                | "dx.op.createHandleFromBinding"
                                | "dx.op.createHandleFromHeap"
                                | "dx.op.createHandle"
                        ) || name.starts_with("dx.op.unary.")
                            || name.starts_with("dx.op.unaryBits.")
                            || name.starts_with("dx.op.binary.")
                            || name.starts_with("dx.op.tertiary.")
                            || name.starts_with("dx.op.ibfe.")
                            || name.starts_with("dx.op.ubfe.")
                            || name.starts_with("dx.op.bfi.")
                        {
                            args.iter().skip(1).all(|&a| self.is_wave_uniform(a, def_b, depth - 1))
                        } else {
                            false
                        }
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn int(&self, v: V, what: &str) -> R<i64> {
        self.m
            .int_value(v)
            .map_or_else(|| unsupported(format!("{what} is not a constant")), Ok)
    }

    fn const_ints(&self, v: V) -> R<Vec<i64>> {
        let V::Const(c) = v else {
            return unsupported("a non-constant aggregate");
        };
        let ConstView::Aggregate(ids) = self.m.view_const(c).1 else {
            return unsupported("not an aggregate");
        };
        ids.iter()
            .map(|&id| match self.m.view_const(id).1 {
                ConstView::Int(x) => Ok(x),
                _ => unsupported("a non-integer field"),
            })
            .collect()
    }

    /// The value as the bits of a `uint` (a 32-bit integer or float).
    fn as_u32(&self, v: V) -> R<String> {
        let x = self.val(v)?;
        match self.m.view_ty(self.m.view_type_of(v)) {
            TyView::Int(32) => Ok(x),
            TyView::Float => Ok(format!("as_type<uint>({x})")),
            other => unsupported(format!("{other:?} where 32 bits are stored")),
        }
    }

    /// `bits` (a `uint` expression) as a value of field type `t`.
    fn from_u32(&self, bits: &str, t: Ty) -> R<String> {
        match self.m.view_ty(t) {
            TyView::Int(32) => Ok(bits.into()),
            TyView::Float => Ok(format!("as_type<float>({bits})")),
            other => unsupported(format!("{other:?} loaded as 32 bits")),
        }
    }

    // ---- declarations ----

    /// Constant tables (program scope) and group-shared memory (kernel scope), refused when
    /// they take the source (`base` bytes already) past the source limit.
    fn globals(&self, base: usize) -> R<(String, String)> {
        let (mut tables, mut shared) = (String::new(), String::new());
        for g in 0..self.m.view_global_count() as u32 {
            let global = self.m.view_global(g);
            let (elem, len) = match self.m.view_ty(global.ty) {
                TyView::Array(n, e) => (e, Some(n)),
                _ => (global.ty, None),
            };
            let elem = self.ty(elem)?;
            let dims = len.map_or(String::new(), |n| format!("[{n}]"));
            match (global.space, global.init) {
                (3, None) => {
                    let text =
                        format!("threadgroup {elem} vm_g{g}{dims}; // {}\n", global.name);
                    push_capped(&mut shared, base + tables.len(), &text, self.limit)?;
                }
                (0, Some(init)) => {
                    // A table of `n` items prints at least two bytes per item: refuse it before
                    // printing it.
                    let n = len.map_or(1, |n| usize::try_from(n).unwrap_or(usize::MAX));
                    check_size(
                        base + tables.len() + shared.len(),
                        n.saturating_mul(2),
                        self.limit,
                    )?;
                    // Each literal goes straight into `tables` against the budget: a table
                    // past it is refused at the item that crosses it, never built aside first.
                    let base = base + shared.len();
                    let (open, close) = if len.is_some() { ("{", "}") } else { ("", "") };
                    let decl = format!("constant {elem} vm_g{g}{dims} = {open}");
                    push_capped(&mut tables, base, &decl, self.limit)?;
                    let (t, c) = self.m.view_const(init);
                    match c {
                        ConstView::Aggregate(ids) => {
                            let TyView::Array(_, e) = self.m.view_ty(t) else {
                                return unsupported("a constant table of a struct");
                            };
                            for (k, &id) in ids.iter().enumerate() {
                                if k > 0 {
                                    push_capped(&mut tables, base, ", ", self.limit)?;
                                }
                                let item = self.literal(e, self.m.view_const(id).1)?;
                                push_capped(&mut tables, base, &item, self.limit)?;
                            }
                        }
                        other => push_capped(&mut tables, base, &self.literal(t, other)?, self.limit)?,
                    }
                    let end = format!("{close}; // {}\n", global.name);
                    push_capped(&mut tables, base, &end, self.limit)?;
                }
                (space, _) => {
                    return unsupported(format!("global {} in address space {space}", global.name));
                }
            }
        }
        Ok((tables, shared))
    }

    /// A variable per live result in the reached blocks, those of one type together
    /// (`uint v1, v2, ...;`, [`DECLS_PER_LINE`] a line, the types in the order first met);
    /// storage per `alloca`. Refused when it takes the source (`base` bytes already) past the
    /// limit.
    fn declarations(&self, base: usize) -> R<String> {
        let mut s = String::new();
        let mut groups: Vec<(&'static str, Vec<String>)> = Vec::new();
        let group = |ty: &'static str, name: String| match groups.iter_mut().find(|(t, _)| *t == ty) {
            Some((_, names)) => names.push(name),
            None => groups.push((ty, vec![name])),
        };
        self.declared(|text| push_capped(&mut s, base, &text, self.limit), group)?;
        for (ty, names) in &groups {
            for line in names.chunks(DECLS_PER_LINE) {
                let text = format!("{ty} {};\n", line.join(", "));
                push_capped(&mut s, base, &text, self.limit)?;
            }
        }
        Ok(s)
    }

    /// What [`P::declarations`] declares, in its order: each `alloca`'s storage line to
    /// `storage`, every other variable's type and name to `group`.
    fn declared(
        &self,
        mut storage: impl FnMut(String) -> R<()>,
        mut group: impl FnMut(&'static str, String),
    ) -> R<()> {
        for &b in &self.shape.order {
            let phis = self
                .m
                .view_phis(b)
                .iter()
                .filter(|&&i| self.live[i as usize]);
            for &i in phis.chain(self.m.view_body(b)) {
                if self.declared_at_def[i as usize] || self.is_unprinted(i) {
                    continue;
                }
                let (t, op) = self.m.view_inst(i);
                match op {
                    OpView::Gep(..) => continue,
                    // A ray query is declared by its own line ([`P::ray_query`]).
                    OpView::Call(name, _)
                        if is_handle_call(name) || name == "dx.op.allocateRayQuery" =>
                    {
                        continue;
                    }
                    OpView::Alloca(at, n) => {
                        if self.m.int_value(n) != Some(1) {
                            return unsupported("an alloca of a variable count");
                        }
                        let volatile = if self.m.view_spill_slot(V::Inst(i)) {
                            "volatile "
                        } else {
                            ""
                        };
                        let (elem, dims) = match self.m.view_ty(at) {
                            TyView::Array(n, e) => (self.ty(e)?, format!("[{n}]")),
                            _ => (self.ty(at)?, String::new()),
                        };
                        storage(format!("{volatile}{elem} v{i}_s{dims};\n"))?;
                        continue;
                    }
                    _ => {}
                }
                match self.m.view_ty(t) {
                    TyView::Void => {}
                    TyView::Struct(_, fields) if !self.is_handle_ty(t) => {
                        for (k, &f) in fields.iter().enumerate() {
                            group(self.ty(f)?, format!("v{i}_{k}"));
                        }
                    }
                    _ => group(self.ty(t)?, format!("v{i}")),
                }
            }
        }
        Ok(())
    }

    /// The lean layout ([`Options::lean`], [`super::lean::scope`]): the top declarations, the
    /// heap reads' variables still at the top, and the body with the rest declared in it.
    /// `None` when the body is not one `scope` reads: the caller lays it out as printed.
    fn lean_layout(&self) -> Option<(String, String, String)> {
        let mut storage = String::new();
        let mut vars: Vec<(String, String)> = Vec::new();
        let mut types: Vec<&'static str> = Vec::new();
        self.declared(
            |text| {
                storage.push_str(&text);
                Ok(())
            },
            |ty, name| {
                types.push(ty);
                vars.push((ty.to_string(), name));
            },
        )
        .ok()?;
        let plain = vars.len();
        for line in self.cache_decls.lines() {
            let (ty, name) = line.strip_suffix(';')?.rsplit_once(' ')?;
            vars.push((ty.to_string(), name.to_string()));
        }
        let scoped = super::lean::scope(&self.out, &vars)?;
        // A variable the body never names is declared only if the entry's hoisted reads or the
        // ray queries name it (they never do: kept for safety).
        let named_elsewhere = |name: &str| self.hoisted.contains(name) || self.rq_decls.contains(name);
        let mut kept: Vec<u32> = scoped.unused.into_iter().filter(|&v| named_elsewhere(&vars[v as usize].1)).collect();
        kept.extend(scoped.top);
        kept.sort_unstable();
        let mut groups: Vec<(&'static str, Vec<&str>)> = Vec::new();
        let mut cache = String::new();
        for &v in &kept {
            let v = v as usize;
            if v >= plain {
                let _ = writeln!(cache, "{} {};", vars[v].0, vars[v].1);
                continue;
            }
            match groups.iter_mut().find(|(t, _)| *t == types[v]) {
                Some((_, names)) => names.push(&vars[v].1),
                None => groups.push((types[v], vec![&vars[v].1])),
            }
        }
        let mut decls = storage;
        for (ty, names) in &groups {
            for line in names.chunks(DECLS_PER_LINE) {
                let _ = writeln!(decls, "{ty} {};", line.join(", "));
            }
        }
        Some((decls, cache, scoped.body))
    }

    // ---- control flow ----

    /// Prints the tree of `first` and every tree that follows it at the same place (tail
    /// positions are a loop here, not a recursion), one MSL nesting level below the caller's.
    fn run(&mut self, first: Option<usize>) -> R<()> {
        let mut next = first;
        while let Some(x) = next {
            next = self.tree(x)?;
        }
        Ok(())
    }

    /// Refuses a source the Metal compiler would choke on: nesting past `MAX_PRINT_DEPTH`
    /// (also the printer's recursion bound) or text past the source limit.
    fn check_limits(&self) -> R<()> {
        if self.indent >= MAX_PRINT_DEPTH {
            return unsupported(TOO_DEEP);
        }
        if self.too_big {
            return unsupported(format!(
                "direct MSL: source size limit ({} bytes printed, limit {})",
                self.out.len(),
                self.limit
            ));
        }
        Ok(())
    }

    /// The whole function as a state machine, for a kernel whose structured form nests past
    /// [`MAX_PRINT_DEPTH`]: `while (true) { switch (vm_bb) { ... } }`, with a state per block
    /// in [`Shape::machine_order`] and, right after each loop's last block, a state its back
    /// edges go to, which goes on to the loop's header. Each pass runs one state for the lanes
    /// whose state comes first (`simd_min`), the others waiting.
    ///
    /// Each block's code, its branch and its edges' phi copies are those of the structured
    /// form, so loops, branches and returns keep their meaning for each lane. And the lanes
    /// meet where the structured form joins them, so wave ops and barriers see the same
    /// lanes: a lane waits at a join while another lane can still reach it (every block that
    /// reaches it by forward edges comes before it), at a loop's exit while any lane is still
    /// in the loop (the loop's states come first), and at its back edge until every lane of
    /// this iteration got there or left (the back state follows the whole loop), so an
    /// iteration starts with all of them, as `continue` in a `while (true)` does. The nesting
    /// is the loop, the switch and a block's own: constant.
    ///
    /// Not with a group barrier: the dispatcher picks a state per SIMD group, so two SIMD groups
    /// of one threadgroup can reach a common `threadgroup_barrier` on different passes, which
    /// Metal does not allow. A fence alone (no group sync) waits for no other lane: allowed.
    fn machine(&mut self) -> R<()> {
        let m = self.m;
        if has_group_sync(m) {
            return unsupported(GROUP_SYNC_MACHINE);
        }
        let order = self.shape.machine_order(m)?;
        let n = self.shape.rpo.len();
        // Each loop's last block, by its place in `order`.
        let mut last = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            for h in self.shape.loops_of(b) {
                last[h] = k;
            }
        }
        // The states: (block, false) runs the block; (header, true) is the header's back state.
        let (mut block_at, mut back_at) = (vec![usize::MAX; n], vec![usize::MAX; n]);
        let mut states = Vec::with_capacity(order.len());
        for (k, &b) in order.iter().enumerate() {
            block_at[b] = states.len();
            states.push((b, false));
            for h in self.shape.loops_of(b) {
                if last[h] == k {
                    back_at[h] = states.len();
                    states.push((h, true));
                }
            }
        }
        if states.len() > MAX_MACHINE_STATES {
            return unsupported(MACHINE_TOO_MANY_STATES);
        }
        let shape = &self.shape;
        let target = |from: usize, to: usize| {
            if shape.backward(from, to) {
                back_at[to]
            } else {
                block_at[to]
            }
        };
        let targets: Vec<Option<(usize, usize)>> = states
            .iter()
            .map(|&(b, back)| match (back, m.view_term(b)) {
                (false, Some(Term::Br(t))) => Some((target(b, t), usize::MAX)),
                (false, Some(Term::CondBr(_, t, f))) => Some((target(b, t), target(b, f))),
                _ => None,
            })
            .collect();
        self.line("uint vm_bb = 0u;");
        self.line("while (true) {");
        self.line("if (vm_bb == simd_min(vm_bb)) {");
        self.line("switch (vm_bb) {");
        self.indent += 4;
        for (pos, &(b, back)) in states.iter().enumerate() {
            self.check_limits()?;
            if back {
                self.line(&format!("case {pos}u: vm_bb = {}u; break;", block_at[b]));
                continue;
            }
            self.cur = b;
            self.begin_block_tbuf(b);
            self.line(&format!("case {pos}u: {{"));
            if self.bv2.as_ref().is_some_and(|a| a.skipped_blocks.contains(&b))
                || self.bv3.as_ref().is_some_and(|a| a.skipped_blocks.contains(&b))
            {
                self.line("break;");
                self.line("}");
                continue;
            }
            self.print_block_body(b)?;
            self.at_entry = false;
            if let Some(diamond) = self.bv3.as_ref().and_then(|a| a.diamonds.get(&b).cloned()) {
                self.emit_collapsed_diamond_v3(&diamond)?;
                self.line(&format!("vm_bb = {}u; break;", block_at[diamond.join_bb]));
                self.line("}");
                continue;
            }
            if let Some(diamond) = self.bv2.as_ref().and_then(|a| a.diamonds.get(&b).cloned()) {
                self.emit_collapsed_diamond(&diamond)?;
                self.line(&format!("vm_bb = {}u; break;", block_at[diamond.join_bb]));
                self.line("}");
                continue;
            }
            match (m.view_term(b), targets[pos]) {
                (Some(Term::Ret), _) => self.line("return;"),
                (Some(Term::Br(t)), Some((to, _))) => {
                    self.phi_copies(b, t)?;
                    self.line(&format!("vm_bb = {to}u; break;"));
                }
                (Some(Term::CondBr(c, t, f)), Some((to_t, to_f))) => {
                    let c = self.val(c)?;
                    self.line(&format!("if ({c}) {{"));
                    self.phi_copies(b, t)?;
                    self.line(&format!("vm_bb = {to_t}u;"));
                    self.line("} else {");
                    self.phi_copies(b, f)?;
                    self.line(&format!("vm_bb = {to_f}u;"));
                    self.line("}");
                    self.line("break;");
                }
                _ => return unsupported(format!("block {b} has no terminator")),
            }
            self.line("}");
        }
        self.line("default: return;");
        self.indent -= 4;
        self.line("}");
        self.line("}");
        self.line("}");
        Ok(())
    }

    /// Prints `x` and its dominator subtree; gives the block whose tree follows right after
    /// it at the same level (the last merge child, or the one forward successor), if any.
    fn tree(&mut self, x: usize) -> R<Option<usize>> {
        self.check_limits()?;
        let (exits, merges): (Vec<usize>, Vec<usize>) = self.shape.children[x]
            .iter()
            .copied()
            .filter(|&c| self.shape.merge[c])
            .partition(|&c| self.shape.exit[c]);
        if !self.shape.loop_header[x] {
            return self.node_within(x, &merges);
        }
        self.loop_within(x, &exits, &merges)
    }

    /// The loop headed by `x` inside a block per exit (`exits` in reverse post-order: the last
    /// one's block is the outermost), each followed by that exit's tree. `merges` are the
    /// merge children inside the loop. Gives the tree that follows (the outermost exit).
    fn loop_within(&mut self, x: usize, exits: &[usize], merges: &[usize]) -> R<Option<usize>> {
        if let Some((&y, inner)) = exits.split_last() {
            self.check_limits()?;
            let before = self.jumps;
            self.line("do {");
            self.indent += 1;
            self.ctx.push(if inner.is_empty() {
                Ctx::Exit(y)
            } else {
                Ctx::Block(y)
            });
            let tail = self.loop_within(x, inner, merges)?;
            self.run(tail)?;
            self.ctx.pop();
            self.indent -= 1;
            self.line("} while (false);");
            if self.jumps > before {
                self.after_jump();
            }
            return Ok(Some(y));
        }
        let before = self.jumps;
        self.emit_loop_hoists(x)?;
        self.line("while (true) {");
        self.indent += 1;
        self.ctx.push(Ctx::Loop(x));
        let tail = self.node_within(x, merges)?;
        self.run(tail)?;
        self.line("break;");
        self.ctx.pop();
        self.indent -= 1;
        self.line("}");
        if self.jumps > before {
            self.after_jump();
        }
        Ok(None)
    }

    /// `x`'s code inside a block per merge child (`merges` in reverse post-order: the last
    /// one's block is the outermost); each child's own tree follows its block. Gives the tree
    /// that follows (the outermost merge child, or `x`'s own tail).
    fn node_within(&mut self, x: usize, merges: &[usize]) -> R<Option<usize>> {
        let Some((&y, inner)) = merges.split_last() else {
            return self.code(x);
        };
        self.check_limits()?;
        let before = self.jumps;
        self.line("do {");
        self.indent += 1;
        self.ctx.push(Ctx::Block(y));
        let tail = self.node_within(x, inner)?;
        self.run(tail)?;
        self.ctx.pop();
        self.indent -= 1;
        self.line("} while (false);");
        if self.jumps > before {
            self.after_jump();
        }
        Ok(Some(y))
    }

    /// After a construct a multi-level jump left: take it here or pass it outward.
    fn after_jump(&mut self) {
        let text = match self.ctx.last() {
            None => return,
            Some(Ctx::Block(l) | Ctx::Exit(l)) => format!(
                "if (vm_j != 0u) {{ if (vm_j == {}u) {{ vm_j = 0u; }} break; }}",
                l + 1
            ),
            Some(Ctx::Loop(l)) => {
                format!(
                    "if (vm_j != 0u) {{ if (vm_j == {}u) {{ vm_j = 0u; continue; }} break; }}",
                    l + 1
                )
            }
        };
        self.line(&text);
    }

    /// Prints block `b`'s body instructions, wrapping any bounds-v2 coalesced runs in a single
    /// `(base < b.size && b.size - base >= M)` guard with exact per-op fallback.
    fn print_block_body(&mut self, b: usize) -> R<()> {
        let body = self.m.view_body(b);
        let runs = if self.bounds_v3 {
            self.bv3.as_ref().and_then(|a| a.runs.get(&b).cloned())
        } else {
            self.bv2.as_ref().and_then(|a| a.runs.get(&b).cloned())
        };
        let Some(runs) = runs else {
            for &i in body {
                self.inst(i)?;
            }
            return Ok(());
        };
        let mut k = 0usize;
        let mut r_idx = 0usize;
        while k < body.len() {
            if r_idx < runs.len() && runs[r_idx].start == k {
                let run = &runs[r_idx];
                r_idx += 1;
                let h = self.handle(run.handle_v)?;
                let raw_buf = self.buffer(h)?;
                let local_run_buf = raw_buf.starts_with("vm_heap_buf(");
                let buf = if local_run_buf {
                    self.line("{");
                    self.indent += 1;
                    self.line(&format!("VBuf vm_rb = {raw_buf};"));
                    "vm_rb".to_string()
                } else {
                    raw_buf
                };
                let existing = self.bv2_dom_guards.iter().find_map(|(dom_bb, hk, bk, dm, name)| {
                    (self.shape.dominates(*dom_bb, b)
                        && *hk == run.handle
                        && *bk == run.base
                        && *dm >= run.max_end)
                        .then(|| name.clone())
                });
                let guard = if let Some(name) = existing {
                    name
                } else {
                    let name = format!("vm_bg{}", self.bv2_guard_vars);
                    self.bv2_guard_vars += 1;
                    let _ = writeln!(self.cache_decls, "bool {name};");
                    let suf = match self.addr {
                        Addr::Wide => "ul",
                        Addr::U32 => "u",
                    };
                    match run.base {
                        super::bounds_v2::BaseKey::Zero => {
                            self.line(&format!(
                                "{{ VBuf vm_cb = {buf}; {name} = vm_cb.size >= {}{suf}; }}",
                                run.max_end
                            ));
                        }
                        super::bounds_v2::BaseKey::Inst(bi) => {
                            let bval = self.val(V::Inst(bi))?;
                            match self.addr {
                                Addr::Wide => self.line(&format!(
                                    "{{ VBuf vm_cb = {buf}; ulong vm_co = ulong({bval}); {name} = vm_co < vm_cb.size && vm_cb.size - vm_co >= {}ul; }}",
                                    run.max_end
                                )),
                                Addr::U32 => self.line(&format!(
                                    "{{ VBuf vm_cb = {buf}; uint vm_co = {bval}; {name} = vm_co < vm_cb.size && vm_cb.size - vm_co >= {}u; }}",
                                    run.max_end
                                )),
                            }
                        }
                    }
                    self.bv2_dom_guards.push((b, run.handle, run.base, run.max_end, name.clone()));
                    name
                };
                if local_run_buf {
                    self.bv2_run_buf = Some((run.handle, "vm_rb".to_string()));
                }
                self.line(&format!("if ({guard}) {{"));
                self.indent += 1;
                self.bv2_unchecked_run = Some(run.members.clone());
                for &i in &body[run.start..=run.end] {
                    self.inst(i)?;
                }
                self.bv2_unchecked_run = None;
                self.indent -= 1;
                self.line("} else {");
                self.indent += 1;
                for &i in &body[run.start..=run.end] {
                    self.inst(i)?;
                }
                self.indent -= 1;
                self.line("}");
                self.bv2_run_buf = None;
                if local_run_buf {
                    self.indent -= 1;
                    self.line("}");
                }
                k = run.end + 1;
            } else {
                self.inst(body[k])?;
                k += 1;
            }
        }
        Ok(())
    }

    /// Emits preheader range checks hoisted before `while (true)` of loop header `x` (`bounds_v3`).
    fn emit_loop_hoists(&mut self, x: usize) -> R<()> {
        let Some(hoists) = self.bv3.as_ref().and_then(|a| a.loop_hoists.get(&x).cloned()) else {
            return Ok(());
        };
        let saved_cur = self.cur;
        self.cur = x;
        for hoist in &hoists {
            let name = format!("vm_lg{}", hoist.id);
            let _ = writeln!(self.cache_decls, "bool {name};");
            let h = self.handle(hoist.handle_v)?;
            let buf = match h.src {
                Src::Heap(index) => {
                    let view = format!("vm_heap_buf(res, {})", self.val(index)?);
                    if let Some(name) = self.hoist_names.get(&view) {
                        name.clone()
                    } else if let Some(cached) = self.caches.get(&view).and_then(|reads| {
                        reads
                            .iter()
                            .find(|&&(b, _)| self.shape.dominates(b, x))
                            .map(|(_, n)| n.clone())
                    }) {
                        cached
                    } else if matches!(index, V::Const(_)) {
                        self.hoist("VBuf", view)
                    } else {
                        view
                    }
                }
                _ => self.buffer(h)?,
            };
            let suf = match self.addr {
                Addr::Wide => "ul",
                Addr::U32 => "u",
            };
            match &hoist.kind {
                super::bounds_v3::LoopGuardKind::Invariant { base, max_end } => {
                    match *base {
                        super::bounds_v2::BaseKey::Zero => {
                            self.line(&format!(
                                "{{ VBuf vm_lb = {buf}; {name} = vm_lb.size >= {max_end}{suf}; }}"
                            ));
                        }
                        super::bounds_v2::BaseKey::Inst(bi) => {
                            let bval = self.val(V::Inst(bi))?;
                            match self.addr {
                                Addr::Wide => self.line(&format!(
                                    "{{ VBuf vm_lb = {buf}; ulong vm_lo = ulong({bval}); {name} = vm_fits(vm_lb.size, vm_lo, {max_end}ul); }}"
                                )),
                                Addr::U32 => self.line(&format!(
                                    "{{ VBuf vm_lb = {buf}; uint vm_lo = {bval}; {name} = vm_fits(vm_lb.size, vm_lo, {max_end}u); }}"
                                )),
                            }
                        }
                    }
                    self.bv2_dom_guards.push((x, hoist.handle, *base, *max_end, name));
                }
                super::bounds_v3::LoopGuardKind::Affine {
                    base,
                    init_v,
                    bound_v,
                    inclusive,
                    latch_guarded,
                    stride,
                    max_end,
                } => {
                    let bound = self.val(*bound_v)?;
                    let init_cond = if *latch_guarded {
                        let init = self.val(*init_v)?;
                        if *inclusive {
                            format!("{init} <= {bound} && ")
                        } else {
                            format!("{init} < {bound} && ")
                        }
                    } else {
                        String::new()
                    };
                    match self.addr {
                        Addr::Wide => {
                            let base_expr = match *base {
                                super::bounds_v2::BaseKey::Zero => "0ul".to_string(),
                                super::bounds_v2::BaseKey::Inst(bi) => {
                                    format!("ulong({})", self.val(V::Inst(bi))?)
                                }
                            };
                            if *inclusive {
                                self.line(&format!(
                                    "{{ VBuf vm_lb = {buf}; {name} = {init_cond}vm_fits(vm_lb.size, {base_expr} + ulong({bound}) * {stride}ul, {max_end}ul); }}"
                                ));
                            } else {
                                self.line(&format!(
                                    "{{ VBuf vm_lb = {buf}; {name} = {init_cond}{bound} > 0u && vm_fits(vm_lb.size, {base_expr} + ulong({bound} - 1u) * {stride}ul, {max_end}ul); }}"
                                ));
                            }
                        }
                        Addr::U32 => {
                            let max_iv = if *inclusive {
                                bound.clone()
                            } else {
                                format!("({bound} - 1u)")
                            };
                            let span_expr = if *stride == 1 {
                                max_iv
                            } else {
                                format!("vm_off_mad({max_iv}, {stride}u, 0u)")
                            };
                            let end_expr = match *base {
                                super::bounds_v2::BaseKey::Zero => span_expr,
                                super::bounds_v2::BaseKey::Inst(bi) => {
                                    format!("vm_off_add({}, {span_expr})", self.val(V::Inst(bi))?)
                                }
                            };
                            if *inclusive {
                                self.line(&format!(
                                    "{{ VBuf vm_lb = {buf}; {name} = {init_cond}vm_fits(vm_lb.size, {end_expr}, {max_end}u); }}"
                                ));
                            } else {
                                self.line(&format!(
                                    "{{ VBuf vm_lb = {buf}; {name} = {init_cond}{bound} > 0u && vm_fits(vm_lb.size, {end_expr}, {max_end}u); }}"
                                ));
                            }
                        }
                    }
                }
            }
        }
        self.cur = saved_cur;
        Ok(())
    }

    /// Emits chunked heap vector loads for a generalized collapsed `vec_raw_load` diamond (`bounds_v3`,
    /// `count ∈ 2..=8`, constant OR proven 4B-aligned non-wrapping variable offset).
    fn emit_collapsed_diamond_v3(&mut self, d: &super::bounds_v3::CollapsedDiamondV3) -> R<()> {
        let h = self.handle(d.handle_v)?;
        let buf = self.buffer(h)?;
        let at_str = self.val(d.at_v)?;
        let off_init = match self.addr {
            Addr::Wide => format!("ulong({at_str})"),
            Addr::U32 => at_str,
        };
        let addr = self.addr;
        let may_wrap = d.may_wrap;
        let add_bytes = |k: u32| -> String {
            if k == 0 {
                "vm_o".to_string()
            } else {
                match addr {
                    Addr::Wide if may_wrap => format!("ulong(uint(vm_o) + {k}u)"),
                    Addr::Wide => format!("vm_o + {k}ul"),
                    Addr::U32 => format!("vm_o + {k}u"),
                }
            }
        };
        let n = d.count;
        let ld4 = if may_wrap {
            "vm_ld4_w"
        } else if d.low_zeros >= 4 {
            "vm_ld4_a16"
        } else {
            "vm_ld4_h"
        };
        let ld2 = if may_wrap {
            "vm_ld2_w"
        } else if d.low_zeros >= 3 {
            "vm_ld2_a8"
        } else {
            "vm_ld2_h"
        };
        self.line("{");
        self.indent += 1;
        self.line(&format!("VBuf vm_b = {buf};"));
        self.line(&format!("{} vm_o = {off_init};", self.off_ty()));
        // Emit chunked loads covering lanes 0..n (at most 2 chunks of <= 4 dwords each).
        let mut lane_exprs: Vec<String> = Vec::with_capacity(n as usize);
        let mut start = 0u32;
        let mut chunk_idx = 0u32;
        while start < n {
            let rem = (n - start).min(4);
            let at = add_bytes(start * 4);
            match rem {
                4 => {
                    if d.unchecked {
                        self.line(&format!(
                            "uint4 vm_v{chunk_idx} = uint4(*(device const packed_uint4*)(vm_b.p + {at}));"
                        ));
                    } else {
                        self.line(&format!("uint4 vm_v{chunk_idx} = {ld4}(vm_b, {at});"));
                    }
                    for comp in ["x", "y", "z", "w"] {
                        lane_exprs.push(format!("vm_v{chunk_idx}.{comp}"));
                    }
                }
                3 => {
                    let at2 = add_bytes((start + 2) * 4);
                    if d.unchecked {
                        self.line(&format!(
                            "uint2 vm_v{chunk_idx} = uint2(*(device const packed_uint2*)(vm_b.p + {at}));"
                        ));
                        self.line(&format!(
                            "uint vm_v{chunk_idx}z = *(device const uint*)(vm_b.p + {at2});"
                        ));
                        lane_exprs.push(format!("vm_v{chunk_idx}.x"));
                        lane_exprs.push(format!("vm_v{chunk_idx}.y"));
                        lane_exprs.push(format!("vm_v{chunk_idx}z"));
                    } else {
                        self.line(&format!("uint3 vm_v{chunk_idx} = vm_ld3_w(vm_b, {at});"));
                        lane_exprs.push(format!("vm_v{chunk_idx}.x"));
                        lane_exprs.push(format!("vm_v{chunk_idx}.y"));
                        lane_exprs.push(format!("vm_v{chunk_idx}.z"));
                    }
                }
                2 => {
                    if d.unchecked {
                        self.line(&format!(
                            "uint2 vm_v{chunk_idx} = uint2(*(device const packed_uint2*)(vm_b.p + {at}));"
                        ));
                    } else {
                        self.line(&format!("uint2 vm_v{chunk_idx} = {ld2}(vm_b, {at});"));
                    }
                    lane_exprs.push(format!("vm_v{chunk_idx}.x"));
                    lane_exprs.push(format!("vm_v{chunk_idx}.y"));
                }
                1 => {
                    if d.unchecked {
                        self.line(&format!(
                            "uint vm_v{chunk_idx}x = *(device const uint*)(vm_b.p + {at});"
                        ));
                    } else {
                        self.line(&format!("uint vm_v{chunk_idx}x = vm_ld_h(vm_b, {at});"));
                    }
                    lane_exprs.push(format!("vm_v{chunk_idx}x"));
                }
                _ => unreachable!(),
            }
            start += rem;
            chunk_idx += 1;
        }
        for &(phi, lane, phi_ty) in &d.phis {
            let val = self.from_u32(&lane_exprs[lane as usize], phi_ty)?;
            self.line(&format!("v{phi} = {val};"));
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    /// Emits a single `vm_ld2_v2`/`vm_ld4_v2` for a collapsed constant-offset `vec_raw_load` diamond.
    fn emit_collapsed_diamond(&mut self, d: &super::bounds_v2::CollapsedDiamond) -> R<()> {
        let h = self.handle(d.handle_v)?;
        let buf = self.buffer(h)?;
        let n = d.count;
        let off = match self.addr {
            Addr::Wide => format!("{}ul", d.offset),
            Addr::U32 => format!("{}u", d.offset),
        };
        self.line("{");
        self.indent += 1;
        self.line(&format!("VBuf vm_b = {buf};"));
        self.line(&format!("uint{n} vm_v = vm_ld{n}_v2(vm_b, {off});"));
        for &(phi, lane, phi_ty) in &d.phis {
            let comp = ["x", "y", "z", "w"][lane as usize];
            let val = self.from_u32(&format!("vm_v.{comp}"), phi_ty)?;
            self.line(&format!("v{phi} = {val};"));
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    /// `x`'s body and terminator; gives the block printed next at this level, if any.
    fn code(&mut self, x: usize) -> R<Option<usize>> {
        let m = self.m;
        self.cur = x;
        self.begin_block_tbuf(x);
        self.print_block_body(x)?;
        self.hoist_diamond_skip(x)?;
        self.at_entry = false;
        self.check_limits()?;
        if let Some(diamond) = self.bv3.as_ref().and_then(|a| a.diamonds.get(&x).cloned()) {
            self.emit_collapsed_diamond_v3(&diamond)?;
            self.jump(diamond.join_bb, false)?;
            return Ok(None);
        }
        if let Some(diamond) = self.bv2.as_ref().and_then(|a| a.diamonds.get(&x).cloned()) {
            self.emit_collapsed_diamond(&diamond)?;
            self.jump(diamond.join_bb, false)?;
            return Ok(None);
        }
        match m.view_term(x) {
            Some(Term::Ret) => {
                match self.io {
                    Some(io) if io.has_outputs() => self.line("return vm_out;"),
                    _ => self.line("return;"),
                }
                Ok(None)
            }
            Some(Term::Br(t)) => self.edge(x, t),
            Some(Term::CondBr(c, t, f)) => {
                let c = self.val(c)?;
                // An arm that leaves (a jump to a merge or a loop header, or a block that
                // returns) needs no `else`: the other arm follows at this level. Without this
                // a chain of early exits, early returns or `case`-like compares nested one
                // level per link.
                let (guard, leaves, stays) = if self.leaves(x, t) {
                    (c, t, f)
                } else if self.leaves(x, f) {
                    (format!("!({c})"), f, t)
                } else {
                    self.line(&format!("if ({c}) {{"));
                    self.indent += 1;
                    let tail = self.edge(x, t)?;
                    self.run(tail)?;
                    self.indent -= 1;
                    self.line("} else {");
                    self.indent += 1;
                    let tail = self.edge(x, f)?;
                    self.run(tail)?;
                    self.indent -= 1;
                    self.line("}");
                    return Ok(None);
                };
                self.line(&format!("if ({guard}) {{"));
                self.indent += 1;
                let tail = self.edge(x, leaves)?;
                if tail == Some(leaves) && self.demotes(leaves) && !self.returns_after_discard(stays) {
                    // The discarded lanes run on through the other arm (see `demote`).
                    // Switch `cur` to `leaves` so any cached descriptor read inside the discarding
                    // arm is never attributed to `x` (which dominates `stays`).
                    self.cur = leaves;
                    self.print_block_body(leaves)?;
                    self.cur = x;
                    self.check_limits()?;
                } else {
                    self.run(tail)?;
                }
                self.indent -= 1;
                self.line("}");
                self.edge(x, stays)
            }
            None => unsupported(format!("block {x} has no terminator")),
        }
    }

    /// Whether `b`, a block that returns, prints without its `return`: `demote` holds, `b`
    /// discards unconditionally and holds no other block.
    ///
    /// MTLCompilerService crashed (`XPC_ERROR_CONNECTION_INTERRUPTED` in AGX
    /// `MCObjectStreamer::emitInstruction`) building pixel program 468b18514f04645c, whose
    /// dithered alpha test is `if (c) { discard_fragment(); return vm_out; }` before the
    /// rest of the shader. Every form in which the discarded lanes skip the rest (an early
    /// return, the rest in an `else`, the body in a helper function with the discard at
    /// its end, a return once the whole SIMD group is discarded) crashed it; the discard
    /// alone, the lanes running on, compiled. From MSL 2.3 a discarded fragment runs on
    /// anyway: its outputs and every later buffer and texture write are discarded, so
    /// skipping the rest only saves work.
    fn demotes(&self, b: usize) -> bool {
        self.demote && is_demoting_discard_block(self.m, &self.shape, b)
    }

    /// Whether a demoting arm ([`P::demotes`]) keeps its `return` under `discard_return`:
    /// nothing from `stays`, the code the surviving lanes run next, on reads another lane
    /// ([`reads_neighbours_from`]). The discarded lanes would only compute values no lane
    /// reads and writes Metal drops (`scripts/formal/ps_discard_return/check.py`). Pixel
    /// program 468b18514f04645c crashed MTLCompilerService in this form (see
    /// [`P::demotes`]); a fragment Metal does not compile keeps MSC's.
    fn returns_after_discard(&mut self, stays: usize) -> bool {
        if !self.discard_return {
            return false;
        }
        let reads = reads_neighbours_from(self.m, stays);
        super::fragment::count_discard_arm(reads);
        reads.is_none()
    }

    /// Whether the edge `from → to` is printed as a jump (`break`, `continue` or a
    /// multi-level one), not as `to`'s tree.
    fn jumps_to(&self, from: usize, to: usize) -> bool {
        self.shape.backward(from, to) || self.shape.merge[to]
    }

    /// Whether the arm `from → to` never reaches what follows the branch: a jump, or a block
    /// entered only here that returns and holds no other block.
    fn leaves(&self, from: usize, to: usize) -> bool {
        self.jumps_to(from, to)
            || (matches!(self.m.view_term(to), Some(Term::Ret))
                && self.shape.children[to].is_empty())
    }

    /// The edge's phi copies, then its jump; or, for a block entered only here, that block
    /// (its tree is printed next, at this level).
    fn edge(&mut self, from: usize, to: usize) -> R<Option<usize>> {
        self.phi_copies(from, to)?;
        if self.shape.backward(from, to) {
            self.jump(to, true)?;
            Ok(None)
        } else if self.shape.merge[to] {
            self.jump(to, false)?;
            Ok(None)
        } else {
            Ok(Some(to))
        }
    }

    fn jump(&mut self, to: usize, back: bool) -> R<()> {
        let is_target = |c: &Ctx| match *c {
            Ctx::Loop(l) => back && l == to,
            Ctx::Block(l) | Ctx::Exit(l) => !back && l == to,
        };
        if self.ctx.last().is_some_and(is_target) {
            self.line(if back { "continue;" } else { "break;" });
            return Ok(());
        }
        if let [.., Ctx::Exit(l), Ctx::Loop(_)] = self.ctx.as_slice()
            && !back
            && *l == to
        {
            self.line("break;");
            return Ok(());
        }
        if !self.ctx.iter().any(is_target) {
            return unsupported(format!("a branch to block {to} outside its construct"));
        }
        self.line(&format!("vm_j = {}u; break;", to + 1));
        self.jumps += 1;
        Ok(())
    }

    /// The phis of `to` take their values for the edge from `from` (as a parallel copy).
    fn phi_copies(&mut self, from: usize, to: usize) -> R<()> {
        let m = self.m;
        let mut copies = Vec::new();
        for &phi in m.view_phis(to).iter().filter(|&&i| self.live[i as usize]) {
            let (t, OpView::Phi(incoming)) = m.view_inst(phi) else {
                unreachable!("a phi")
            };
            let Some(&(v, _)) = incoming.iter().find(|&&(_, b)| b == from) else {
                return unsupported(format!("phi {phi} has no value from block {from}"));
            };
            copies.push((format!("v{phi}"), self.ty(t)?, self.val(v)?));
        }
        let (lines, scoped) = sequential_copies(copies);
        if scoped {
            self.line("{");
        }
        for l in &lines {
            self.line(l);
        }
        if scoped {
            self.line("}");
        }
        Ok(())
    }

    // ---- instructions ----

    fn inst(&mut self, i: u32) -> R<()> {
        let m = self.m;
        let (t, op) = m.view_inst(i);
        if self.is_unprinted(i) {
            return Ok(());
        }
        let rhs = match op {
            OpView::Cast(Cast::Trunc, _) if self.trunc_lo.contains_key(&i) => self.trunc_lo[&i].clone(),
            OpView::Gep(..) | OpView::Alloca(..) | OpView::Phi(_) => return Ok(()),
            OpView::Call(name, args) => return self.call(i, t, name, args),
            OpView::Bin(b, x, y) => self.bin(t, b, x, y)?,
            OpView::Cast(c, x) => self.cast(t, c, x)?,
            OpView::Cmp(p, x, y) => self.cmp(p, x, y)?,
            // Both arms are computed values: pick without a branch. Clang turns a `?:` with
            // non-constant arms into a branch, and long chains of them stall Metal's compiler.
            // `select(a, b, c)` is `c ? b : a`, so the false arm comes first.
            OpView::Select(c, x, y) => {
                let (c, x, y) = (self.val(c)?, self.val(x)?, self.val(y)?);
                if matches!(m.view_ty(t), TyView::Int(1)) {
                    format!("({c} & {x}) | (!{c} & {y})")
                } else {
                    format!("select({y}, {x}, {c})")
                }
            }
            OpView::Extract(agg, k) => {
                let V::Inst(a) = agg else {
                    return unsupported("extract from a constant");
                };
                format!("v{a}_{k}")
            }
            OpView::Load(p) => self.lvalue(p)?.0,
            OpView::Store(p, x) => {
                let (lv, _) = self.lvalue(p)?;
                let x = self.val(x)?;
                self.line(&format!("{lv} = {x};"));
                return Ok(());
            }
            OpView::AtomicRmw(op, p, x) => {
                let (lv, space) = self.lvalue(p)?;
                if space != 3 || self.ty(t)? != "uint" {
                    return unsupported("an atomic outside 32-bit group-shared memory");
                }
                let x = self.val(x)?;
                let (f, signed) = match op {
                    Rmw::Xchg => ("atomic_exchange_explicit", false),
                    Rmw::Add => ("atomic_fetch_add_explicit", false),
                    Rmw::Sub => ("atomic_fetch_sub_explicit", false),
                    Rmw::And => ("atomic_fetch_and_explicit", false),
                    Rmw::Or => ("atomic_fetch_or_explicit", false),
                    Rmw::Xor => ("atomic_fetch_xor_explicit", false),
                    Rmw::Max => ("atomic_fetch_max_explicit", true),
                    Rmw::Min => ("atomic_fetch_min_explicit", true),
                    Rmw::UMax => ("atomic_fetch_max_explicit", false),
                    Rmw::UMin => ("atomic_fetch_min_explicit", false),
                };
                if signed {
                    format!(
                        "as_type<uint>({f}((threadgroup atomic_int*)&{lv}, as_type<int>({x}), memory_order_relaxed))"
                    )
                } else {
                    format!("{f}((threadgroup atomic_uint*)&{lv}, {x}, memory_order_relaxed)")
                }
            }
            OpView::CmpXchg(p, e, n) => {
                let (lv, space) = self.lvalue(p)?;
                if space != 3 {
                    return unsupported("a compare-exchange outside group-shared memory");
                }
                self.require_i32(e, "a compare-exchange")?;
                self.require_i32(n, "a compare-exchange")?;
                let (e, n) = (self.val(e)?, self.val(n)?);
                self.line(&format!(
                    "v{i}_0 = vm_cas_tg((threadgroup atomic_uint*)&{lv}, {e}, {n});"
                ));
                self.line(&format!("v{i}_1 = v{i}_0 == {e};"));
                return Ok(());
            }
        };
        self.assign(i, t, &rhs);
        Ok(())
    }

    /// The lvalue a pointer names, and its address space.
    fn lvalue(&self, p: V) -> R<(String, u32)> {
        match p {
            V::Global(g) => Ok((format!("vm_g{g}"), self.m.view_global(g).space)),
            V::Inst(i) => match self.m.view_inst(i).1 {
                OpView::Alloca(..) => Ok((format!("v{i}_s"), 0)),
                OpView::Gep(_, base, idx) => {
                    if idx.len() != 2 || self.m.int_value(idx[0]) != Some(0) {
                        return unsupported("a getelementptr other than &array[i]");
                    }
                    let (base, space) = self.lvalue(base)?;
                    Ok((format!("{base}[{}]", self.val(idx[1])?), space))
                }
                _ => unsupported(format!("a pointer from instruction {i}")),
            },
            _ => unsupported("a pointer constant"),
        }
    }

    fn is_neg_zero(&self, t: Ty, v: V) -> bool {
        match (self.m.view_ty(t), v) {
            (TyView::Float, V::Const(c)) => matches!(
                self.m.view_const(c),
                (ct, ConstView::Float(0x8000_0000)) if matches!(self.m.view_ty(ct), TyView::Float)
            ),
            (TyView::Half, V::Const(c)) => matches!(
                self.m.view_const(c),
                (ct, ConstView::Float(bits))
                    if matches!(self.m.view_ty(ct), TyView::Half) && (bits as u16) == 0x8000
            ),
            (TyView::Half, V::Inst(i)) => matches!(
                self.m.view_inst(i).1,
                OpView::Cast(Cast::Bitcast, src)
                    if self.m.int_value(src).is_some_and(|x| (x as u16) == 0x8000)
            ),
            _ => false,
        }
    }

    fn bin(&self, t: Ty, b: Bin, x: V, y: V) -> R<String> {
        let (xs, ys) = (self.val(x)?, self.val(y)?);
        if self.is_float(t) {
            if self.agx_fp16_sat.fp16()
                && b == Bin::Sub
                && matches!(self.m.view_ty(t), TyView::Half)
                && self.is_half_neg_zero(x)
            {
                return Ok(format!("-{ys}"));
            }
            if self.lean {
                // Under `math_mode(safe)`, `fast::divide` matches MSC's `air.fast_divide` (RDNA2
                // `v_rcp_f32` is a 1-ULP hardware op, not exact IEEE-754 software division).
                if b == Bin::SDiv && matches!(self.m.view_ty(t), TyView::Float) {
                    return Ok(format!("fast::divide({xs}, {ys})"));
                }
                // IEEE-754 `(-0.0) - y` is a bit-31 sign flip (`-y`) for finite, signed zero, Inf,
                // and NaN, matching RDNA2's free `v.neg` operand modifier (`+0.0 - (+0.0) = +0.0`
                // differs from `-(+0.0) = -0.0`, so strictly `-0.0` only).
                if b == Bin::Sub && self.is_neg_zero(t, x) {
                    return Ok(format!("(-{ys})"));
                }
            }
            let op = match b {
                Bin::Add => "+",
                Bin::Sub => "-",
                Bin::Mul => "*",
                // (LLVM writes fdiv with the sdiv code)
                Bin::SDiv => "/",
                other => return unsupported(format!("float {other:?}")),
            };
            return Ok(format!("{xs} {op} {ys}"));
        }
        let ty = self.ty(t)?;
        if ty == "bool" {
            return match b {
                // Bitwise: `&&`/`||` short-circuit into branches; both sides are values.
                Bin::And => Ok(format!("{xs} & {ys}")),
                Bin::Or => Ok(format!("{xs} | {ys}")),
                Bin::Xor | Bin::Add | Bin::Sub => Ok(format!("{xs} != {ys}")),
                other => unsupported(format!("i1 {other:?}")),
            };
        }
        let s = self.signed(t)?;
        let narrow = matches!(ty, "uchar" | "ushort");
        let native_u16 = self.agx_fp16_sat.fp16() && ty == "ushort";
        let plain = |op: &str| {
            if narrow {
                format!("{ty}(uint({xs}) {op} uint({ys}))")
            } else {
                format!("{xs} {op} {ys}")
            }
        };
        Ok(match b {
            Bin::Add if native_u16 => format!("ushort({xs} + {ys})"),
            Bin::Sub if native_u16 => format!("ushort({xs} - {ys})"),
            Bin::And if native_u16 => format!("ushort({xs} & {ys})"),
            Bin::Or if native_u16 => format!("ushort({xs} | {ys})"),
            Bin::Xor if native_u16 => format!("ushort({xs} ^ {ys})"),
            Bin::Add => plain("+"),
            Bin::Sub => plain("-"),
            Bin::Mul => plain("*"),
            Bin::UDiv => plain("/"),
            Bin::URem => plain("%"),
            Bin::Shl => plain("<<"),
            Bin::LShr => plain(">>"),
            Bin::And => plain("&"),
            Bin::Or => plain("|"),
            Bin::Xor => plain("^"),
            Bin::SDiv if narrow => {
                format!("{ty}(int(as_type<{s}>({xs})) / int(as_type<{s}>({ys})))")
            }
            Bin::SDiv => format!("as_type<{ty}>(as_type<{s}>({xs}) / as_type<{s}>({ys}))"),
            Bin::AShr if narrow => format!("{ty}(int(as_type<{s}>({xs})) >> uint({ys}))"),
            Bin::AShr => format!("as_type<{ty}>(as_type<{s}>({xs}) >> {ys})"),
        })
    }

    fn is_half_neg_zero(&self, v: V) -> bool {
        let V::Const(c) = v else { return false };
        let (ct, cv) = self.m.view_const(c);
        matches!(self.m.view_ty(ct), TyView::Half)
            && matches!(cv, ConstView::Float(bits) if bits as u16 == 0x8000)
    }

    fn float_const_bits(&self, v: V, t: Ty) -> Option<u32> {
        let V::Const(c) = v else { return None };
        let (ct, cv) = self.m.view_const(c);
        if ct != t {
            return None;
        }
        let ConstView::Float(bits) = cv else { return None };
        match self.m.view_ty(t) {
            TyView::Float => Some(bits),
            TyView::Half => Some(u32::from(bits as u16)),
            _ => None,
        }
    }

    fn in_scope_here(&self, v: V) -> bool {
        match v {
            V::Const(_) => true,
            V::Inst(i) => {
                !self.is_unprinted(i)
                    && (!self.declared_at_def[i as usize] || self.m.view_body(self.cur).contains(&i))
            }
            _ => false,
        }
    }

    /// Whether `v` is provably not NaN (bounded depth, exact).
    fn is_known_not_nan(&self, v: V, depth: u32) -> bool {
        let t = self.m.view_type_of(v);
        match v {
            V::Const(_) => {
                let Some(bits) = self.float_const_bits(v, t) else {
                    return false;
                };
                match self.m.view_ty(t) {
                    TyView::Float => (bits & 0x7FFF_FFFF) <= 0x7F80_0000,
                    TyView::Half => (bits & 0x7FFF) <= 0x7C00,
                    _ => false,
                }
            }
            V::Inst(i) => {
                if depth == 0 {
                    return false;
                }
                match self.m.view_inst(i).1 {
                    OpView::Cast(Cast::UiToFp | Cast::SiToFp, _) => true,
                    OpView::Call(name, args) => {
                        let code = args.first().and_then(|&o| self.m.int_value(o));
                        match (name, code) {
                            ("dx.op.unary.f32" | "dx.op.unary.f16", Some(7)) => true,
                            ("dx.op.unary.f32" | "dx.op.unary.f16", Some(6 | 26..=29))
                                if args.len() == 2 =>
                            {
                                self.is_known_not_nan(args[1], depth - 1)
                            }
                            ("dx.op.binary.f32" | "dx.op.binary.f16", Some(35 | 36))
                                if args.len() == 3 =>
                            {
                                self.is_known_not_nan(args[1], depth - 1)
                                    || self.is_known_not_nan(args[2], depth - 1)
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Fold `fmin(fmax(x, +0.0), +1.0)` (always NaN-safe) and `fmax(fmin(x, +1.0), +0.0)`
    /// (when `x` is provably non-NaN) into `{f}saturate(x)` for free AGX `.sat`.
    /// Bit for bit this equals the unfolded form only if Metal's `fmax(-0.0, +0.0)` is `+0.0`,
    /// which the MSL spec does not promise; as values (D3D's min/max may give either zero) it
    /// holds either way (`scripts/formal/agx_fp16_sat_opt/check.py`, `fmax_signed_zero`).
    fn try_fold_saturate(&self, t: Ty, code: u32, a: V, b: V, f: &str) -> R<Option<String>> {
        let (zero_bits, one_bits, bin_name) = match self.m.view_ty(t) {
            TyView::Float => (0x0000_0000u32, 0x3F80_0000u32, "dx.op.binary.f32"),
            TyView::Half => (0x0000u32, 0x3C00u32, "dx.op.binary.f16"),
            _ => return Ok(None),
        };
        let (outer_k, inner_code, inner_k, need_not_nan) = match code {
            36 => (one_bits, 35i64, zero_bits, false),
            35 => (zero_bits, 36i64, one_bits, true),
            _ => return Ok(None),
        };
        let inner = if self.float_const_bits(a, t) == Some(outer_k) {
            b
        } else if self.float_const_bits(b, t) == Some(outer_k) {
            a
        } else {
            return Ok(None);
        };
        let V::Inst(j) = inner else { return Ok(None) };
        let OpView::Call(name, args) = self.m.view_inst(j).1 else {
            return Ok(None);
        };
        if name != bin_name
            || args.len() != 3
            || self.m.int_value(args[0]) != Some(inner_code)
        {
            return Ok(None);
        }
        let x = if self.float_const_bits(args[1], t) == Some(inner_k) {
            args[2]
        } else if self.float_const_bits(args[2], t) == Some(inner_k) {
            args[1]
        } else {
            return Ok(None);
        };
        if !self.in_scope_here(x) {
            return Ok(None);
        }
        if need_not_nan && !self.is_known_not_nan(x, 4) {
            return Ok(None);
        }
        Ok(Some(format!("{f}saturate({})", self.val(x)?)))
    }

    fn cast(&self, t: Ty, c: Cast, x: V) -> R<String> {
        let to = self.ty(t)?;
        let from_t = self.m.view_type_of(x);
        let from = self.ty(from_t)?;
        let xs = self.val(x)?;
        Ok(match c {
            Cast::Trunc if to == "bool" => format!("bool({xs} & 1)"),
            // A float to half conversion rounds to nearest even in Metal.
            Cast::Trunc | Cast::ZExt | Cast::FpToUi | Cast::UiToFp | Cast::FpTrunc => format!("{to}({xs})"),
            Cast::SExt if from == "bool" => format!("({xs} ? {to}(~{to}(0)) : {to}(0))"),
            Cast::SExt => format!(
                "as_type<{to}>({}(as_type<{}>({xs})))",
                self.signed(t)?,
                self.signed(from_t)?
            ),
            Cast::FpToSi => format!("as_type<{to}>({}({xs}))", self.signed(t)?),
            Cast::SiToFp if from == "bool" => format!("({xs} ? {to}(-1) : {to}(0))"),
            Cast::SiToFp => format!("{to}(as_type<{}>({xs}))", self.signed(from_t)?),
            Cast::Bitcast if to == "bool" || from == "bool" => {
                return unsupported("a bitcast of i1");
            }
            Cast::Bitcast => format!("as_type<{to}>({xs})"),
        })
    }

    /// Whether a float or half is a NaN, by its bits (no compare a math mode could fold).
    fn is_nan(&self, v: V) -> R<String> {
        let x = self.val(v)?;
        Ok(match self.m.view_ty(self.m.view_type_of(v)) {
            TyView::Half => format!("((as_type<ushort>({x}) & 0x7fff) > 0x7c00)"),
            _ => format!("((as_type<uint>({x}) & 0x7fffffffu) > 0x7f800000u)"),
        })
    }

    fn cmp(&self, p: u8, x: V, y: V) -> R<String> {
        let t = self.m.view_type_of(x);
        let (xs, ys) = (self.val(x)?, self.val(y)?);
        if self.is_float(t) {
            return Ok(match p {
                pred::FALSE => "false".into(),
                pred::TRUE => "true".into(),
                pred::OEQ => format!("{xs} == {ys}"),
                pred::OGT => format!("{xs} > {ys}"),
                pred::OGE => format!("{xs} >= {ys}"),
                pred::OLT => format!("{xs} < {ys}"),
                pred::OLE => format!("{xs} <= {ys}"),
                pred::ONE => format!("({xs} < {ys} || {xs} > {ys})"),
                pred::ORD => format!("!({} || {})", self.is_nan(x)?, self.is_nan(y)?),
                pred::UNO => format!("({} || {})", self.is_nan(x)?, self.is_nan(y)?),
                pred::UEQ => format!("!({xs} < {ys} || {xs} > {ys})"),
                pred::UGT => format!("!({xs} <= {ys})"),
                pred::UGE => format!("!({xs} < {ys})"),
                pred::ULT => format!("!({xs} >= {ys})"),
                pred::ULE => format!("!({xs} > {ys})"),
                pred::UNE => format!("!({xs} == {ys})"),
                other => return unsupported(format!("float predicate {other}")),
            });
        }
        let op = match p {
            pred::EQ => "==",
            pred::NE => "!=",
            pred::IUGT | pred::SGT => ">",
            pred::IUGE | pred::SGE => ">=",
            pred::IULT | pred::SLT => "<",
            pred::IULE | pred::SLE => "<=",
            other => return unsupported(format!("integer predicate {other}")),
        };
        if (pred::SGT..=pred::SLE).contains(&p) {
            let s = self.signed(t)?;
            return Ok(format!("as_type<{s}>({xs}) {op} as_type<{s}>({ys})"));
        }
        Ok(format!("{xs} {op} {ys}"))
    }

    // ---- dx.op calls ----

    fn handle(&self, v: V) -> R<Handle> {
        let m = self.m;
        let V::Inst(i) = v else {
            return unsupported("a handle that is no instruction");
        };
        let OpView::Call("dx.op.annotateHandle", args) = m.view_inst(i).1 else {
            return unsupported(format!("handle {i} is not annotated"));
        };
        let props = self.const_ints(args[2])?;
        let (p0, p1) = (props[0] as u32, props.get(1).copied().unwrap_or(0) as u32);
        // A rasterizer-ordered view (the lowering's POPS handles): the printer has no
        // `[[raster_order_group]]`, so the ordering between overlapping fragments would be lost.
        if p0 & 0x2000 != 0 {
            return unsupported("a rasterizer-ordered view");
        }
        let V::Inst(h) = args[1] else {
            return unsupported("an annotated constant");
        };
        let src = match m.view_inst(h).1 {
            OpView::Call("dx.op.createHandleFromBinding", hargs) => {
                let bind = self.const_ints(hargs[1])?;
                let (lo, space, class) = (bind[0], bind[2] as u32, bind[3]);
                match (space, class) {
                    (0, 2) if lo == 0 => Src::UserData,
                    (SAMPLER_SPACE, 3) => Src::StaticSampler(lo as u32),
                    (ROOT_CBV_SPACE, 0..=2) => Src::Root {
                        class,
                        slot: lo as u8,
                    },
                    _ => return unsupported(format!("binding space {space} class {class}")),
                }
            }
            OpView::Call("dx.op.createHandleFromHeap", hargs) => {
                match self.m.int_value(hargs[2]) {
                    Some(0) => Src::Heap(hargs[1]),
                    Some(_) => Src::SamplerHeap(hargs[1]),
                    None => return unsupported("a heap handle of unknown class"),
                }
            }
            _ => return unsupported(format!("handle {h} is not made from a binding or the heap")),
        };
        Ok(Handle {
            src,
            kind: p0 & 0xff,
            uav: p0 & 0x1000 != 0,
            props1: p1,
        })
    }

    /// A raw or structured buffer view as a `VBuf` expression.
    fn buffer(&mut self, h: Handle) -> R<String> {
        Ok(match h.src {
            Src::Root { class: 0, slot } => {
                self.roots.insert(Root::Srv(slot));
                format!("VM_SRV_{slot}")
            }
            Src::Root { class: 1, slot } => {
                self.roots.insert(Root::Uav(slot));
                format!("VM_UAV_{slot}")
            }
            Src::Heap(index) => {
                if h.kind == 11
                    && let Some((super::bounds_v2::HeapKey::Inst(ri), ref name)) = self.bv2_run_buf
                    && index == V::Inst(ri)
                {
                    return Ok(name.clone());
                }
                let view = format!("vm_heap_buf(res, {})", self.val(index)?);
                if matches!(index, V::Const(_)) {
                    self.hoist("VBuf", view)
                } else if self.may_cache_index(index) {
                    self.cached("VBuf", &view)
                } else {
                    view
                }
            }
            other => return unsupported(format!("{other:?} read as a buffer")),
        })
    }

    /// The byte offset of element `index` (+ `element` bytes) of a raw or structured view, of
    /// type [`P::off_ty`]: exact as `ulong`; as `uint` `0xffffffff` when it does not fit.
    fn offset(&self, h: Handle, index: V, element: V) -> R<String> {
        match (h.kind, self.addr) {
            (11, Addr::Wide) => Ok(format!("ulong({})", self.val(index)?)),
            (11, Addr::U32) => self.val(index),
            (12, Addr::Wide) => Ok(format!(
                "ulong({}) * {}ul + ulong({})",
                self.val(index)?,
                h.props1,
                self.val_or_zero(element)?
            )),
            (12, Addr::U32) => {
                if self.bounds_v3
                    && self.bv3.as_ref().is_some_and(|a| {
                        a.structured_no_overflow(
                            self.m,
                            &self.shape,
                            self.cur,
                            index,
                            h.props1,
                            element,
                        )
                    })
                {
                    let iv = self.val(index)?;
                    let mul_part = if h.props1.is_power_of_two() && h.props1 > 1 {
                        format!("({iv} << {}u)", h.props1.trailing_zeros())
                    } else if h.props1 == 1 {
                        iv
                    } else {
                        format!("({iv} * {}u)", h.props1)
                    };
                    if self.is_zero_or_undef(element) {
                        Ok(mul_part)
                    } else {
                        Ok(format!("({mul_part} + {})", self.val_or_zero(element)?))
                    }
                } else {
                    Ok(format!(
                        "vm_off_mad({}, {}u, {})",
                        self.val(index)?,
                        h.props1,
                        self.val_or_zero(element)?
                    ))
                }
            }
            (k, _) => unsupported(format!("resource kind {k} as a raw or structured buffer")),
        }
    }

    /// A typed buffer's first element and its element count past that, for the typed view
    /// `tex` at heap entry `at` ([`P::view`]), when `h`'s index is computed in a kernel: each
    /// read once per dominating block ([`P::cached`]). `None` otherwise: the access reads
    /// them itself (`vm_skip`, `get_width()`).
    fn typed_bounds(&mut self, h: Handle, tex: &str, at: &str) -> Option<(String, String)> {
        let Src::Heap(index) = h.src else {
            return None;
        };
        if !self.may_cache_index(index) {
            return None;
        }
        let skip = self.cached("uint", &format!("vm_skip({at})"));
        let width = self.cached("uint", &format!("vm_tex<{tex}>({at}).get_width() - {skip}"));
        Some((skip, width))
    }

    /// Maximum anticipatable `vm_skip` variables hoisted at 3-way typed-buffer diamond heads.
    const MAX_TBUF_SKIP_VARS: usize = 8;

    /// Resets block-local typed-buffer CSE state on entering block `b` and counts
    /// typed-buffer (`kind == 10`) loads/stores per `(heap_slot, uav, component)` in `b`.
    fn begin_block_tbuf(&mut self, b: usize) {
        if !self.typed_buf_cse {
            return;
        }
        self.local_tbuf.clear();
        self.local_tbuf_counts.clear();
        for &i in self.m.view_body(b) {
            let OpView::Call(name, args) = self.m.view_inst(i).1 else {
                continue;
            };
            let is_typed_op = name.starts_with("dx.op.bufferLoad.") || name.starts_with("dx.op.bufferStore.");
            if !is_typed_op || args.len() < 2 {
                continue;
            }
            if let Ok(h) = self.handle(args[1])
                && h.kind == 10
                && let Src::Heap(slot) = h.src
            {
                *self.local_tbuf_counts.entry((slot, h.uav, h.props1 & 0xff)).or_default() += 1;
            }
        }
    }

    /// Returns the first heap slot unconditionally accessed by a typed-buffer load/store
    /// in `arm` (before any side-effecting call), if any.
    fn arm_tbuf_slot(&self, arm: usize) -> Option<V> {
        for &i in self.m.view_body(arm) {
            let OpView::Call(name, args) = self.m.view_inst(i).1 else {
                continue;
            };
            if (name.starts_with("dx.op.bufferLoad.") || name.starts_with("dx.op.bufferStore."))
                && args.len() >= 2
                && let Ok(h) = self.handle(args[1])
                && h.kind == 10
                && let Src::Heap(slot) = h.src
            {
                return Some(slot);
            }
            if name == "dx.op.discard" || name == "dx.op.barrier" {
                return None;
            }
        }
        None
    }

    /// If `b` ends a 3-way typed-buffer diamond whose all 3 arms unconditionally access the
    /// same heap `slot`, hoist `vm_skip` to the end of `b` (100% anticipatable, zero speculation,
    /// bounded by `MAX_TBUF_SKIP_VARS`).
    fn hoist_diamond_skip(&mut self, b: usize) -> R<()> {
        if !self.typed_buf_cse {
            return Ok(());
        }
        let Some(Term::CondBr(_, int_bb, float_bb)) = self.m.view_term(b) else {
            return Ok(());
        };
        if !self.m.view_body(int_bb).is_empty() {
            return Ok(());
        }
        let Some(Term::CondBr(_, sint_bb, uint_bb)) = self.m.view_term(int_bb) else {
            return Ok(());
        };
        let (Some(sf), Some(su), Some(ss)) = (
            self.arm_tbuf_slot(float_bb),
            self.arm_tbuf_slot(uint_bb),
            self.arm_tbuf_slot(sint_bb),
        ) else {
            return Ok(());
        };
        if sf != su || sf != ss {
            return Ok(());
        }
        if self.find_tbuf_skip(sf).is_some() {
            return Ok(());
        }
        let at = self.entry_at("res", sf)?;
        if self.cache_on && matches!(sf, V::Inst(_)) {
            let name = self.cached("uint", &format!("vm_skip({at})"));
            self.tbuf_skips.entry(sf).or_default().push((b, name));
            return Ok(());
        }
        let name = if let Some(existing) = self.tbuf_skip_var_for_slot.get(&sf) {
            existing.clone()
        } else {
            if self.tbuf_skip_vars >= Self::MAX_TBUF_SKIP_VARS {
                return Ok(());
            }
            let name = format!("vm_tbs_d{}", self.tbuf_skip_vars);
            self.tbuf_skip_vars += 1;
            let _ = writeln!(self.cache_decls, "uint {name};");
            self.tbuf_skip_var_for_slot.insert(sf, name.clone());
            name
        };
        self.line(&format!("{name} = vm_skip({at});"));
        self.tbuf_skips.entry(sf).or_default().push((b, name));
        Ok(())
    }

    /// Looks up a dominating hoisted `vm_skip` variable for heap `slot`.
    fn find_tbuf_skip(&self, slot: V) -> Option<String> {
        let cur = self.cur;
        let shape = &self.shape;
        self.tbuf_skips.get(&slot).and_then(|defs| {
            defs.iter()
                .find(|&&(b, _)| shape.dominates(b, cur))
                .map(|(_, name)| name.clone())
        })
    }

    /// When `typed_buf_cse` is on and `h` (`kind == 10`) is accessed >= 2 times in `self.cur`,
    /// emits `(vm_t, vm_s, vm_w)` once in block scope (cooperating with the cross-block
    /// [`P::typed_bounds`] cache when active) and returns their names for all accesses.
    fn local_tbuf_cse(&mut self, h: Handle, tex: &str, at: &str) -> Option<(String, String, String)> {
        if !self.typed_buf_cse {
            return None;
        }
        let Src::Heap(slot) = h.src else {
            return None;
        };
        let count = self
            .local_tbuf_counts
            .get(&(slot, h.uav, h.props1 & 0xff))
            .copied()
            .unwrap_or(0);
        if count < 2 {
            return None;
        }
        let key = (tex.to_string(), at.to_string());
        if let Some(vars) = self.local_tbuf.get(&key) {
            return Some(vars.clone());
        }
        let n = self.local_tbuf_vars;
        self.local_tbuf_vars += 1;
        let t_var = format!("vm_tbt{n}");
        let vm_t = self.tex_ref(h, tex, at);
        let qual = if h.uav { "auto" } else { "const auto" };
        self.line(&format!("{qual} {t_var} = {vm_t};"));
        let (s_var, w_var) = if let Some((skip, width)) = self.typed_bounds(h, tex, at) {
            (skip, width)
        } else {
            let s_var = if let Some(skip) = self.find_tbuf_skip(slot) {
                skip
            } else {
                let s = format!("vm_tbs{n}");
                self.line(&format!("const uint {s} = vm_skip({at});"));
                s
            };
            let w_var = format!("vm_tbw{n}");
            self.line(&format!("const uint {w_var} = {t_var}.get_width() - {s_var};"));
            (s_var, w_var)
        };
        let vars = (t_var, s_var, w_var);
        self.local_tbuf.insert(key, vars.clone());
        Some(vars)
    }

    /// Single-access typed-buffer bounds: prefers the cross-block [`P::typed_bounds`] cache,
    /// otherwise reuses a dominating hoisted `vm_skip` when `typed_buf_cse` is on.
    fn typed_bounds_or_skip(&mut self, h: Handle, tex: &str, at: &str) -> (String, String) {
        if let Some(bounds) = self.typed_bounds(h, tex, at) {
            return bounds;
        }
        if self.typed_buf_cse
            && let Src::Heap(slot) = h.src
            && let Some(skip) = self.find_tbuf_skip(slot)
        {
            return (skip, "vm_t.get_width() - vm_s".into());
        }
        (format!("vm_skip({at})"), "vm_t.get_width() - vm_s".into())
    }

    /// The texture type of a heap view read or written texel by texel
    /// (`texture2d<T, access>` and the like), its `T` and its heap entry ([`P::view`]).
    fn texture(&mut self, h: Handle, form: &str) -> R<(String, &'static str, String)> {
        let access = if h.uav {
            "access::read_write"
        } else {
            "access::read"
        };
        self.view(h, form, access)
    }

    /// The type `form<T, access>` of a heap view, its `T` and the arguments naming its heap
    /// entry for the helpers (`res, <index>`, or a cached entry, [`P::entry_at`]).
    fn view(&mut self, h: Handle, form: &str, access: &str) -> R<(String, &'static str, String)> {
        let Src::Heap(index) = h.src else {
            return unsupported("a texture that is not in the heap");
        };
        let scalar = match h.props1 & 0xff {
            4 => "int",
            5 => "uint",
            8 | 9 | 11..=14 => "float",
            c => return unsupported(format!("texture component type {c}")),
        };
        Ok((
            format!("{form}<{scalar}, {access}>"),
            scalar,
            self.entry_at("res", index)?,
        ))
    }

    /// A texel component (`T` scalar expression) as field type `t`.
    fn from_texel(&self, x: &str, scalar: &str, t: Ty) -> R<String> {
        match (self.m.view_ty(t), scalar) {
            (TyView::Float, "float") | (TyView::Int(32), "uint") => Ok(x.into()),
            (TyView::Float | TyView::Int(32), _) => Ok(format!(
                "as_type<{}>({x})",
                if self.is_float(t) { "float" } else { "uint" }
            )),
            (other, _) => unsupported(format!("texel as {other:?}")),
        }
    }

    /// A stored value as a texel component of scalar type `scalar`.
    fn to_texel(&self, v: V, scalar: &str) -> R<String> {
        let x = self.val(v)?;
        Ok(match (self.m.view_ty(self.m.view_type_of(v)), scalar) {
            (TyView::Float, "float") | (TyView::Int(32), "uint") => x,
            (TyView::Float | TyView::Int(32), _) => format!("as_type<{scalar}>({x})"),
            (other, _) => return unsupported(format!("{other:?} stored as a texel")),
        })
    }

    fn call(&mut self, i: u32, t: Ty, name: &str, args: &[V]) -> R<()> {
        if !name.starts_with("dx.op.") {
            return unsupported(format!("call of {name}"));
        }
        let code = self.int(args[0], "a dx.op code")? as u32;
        let fragment = self.io.is_some();
        match code {
            // Group sync and thread IDs: compute only.
            80 | 93..=96 if fragment => {
                return unsupported(format!("{name} (opcode {code}) in a pixel program"));
            }
            // Inputs, outputs, discard, implicit-LOD sampling and level queries, and helper
            // lanes: pixel only.
            4 | 5 | 60 | 61 | 64 | 81 | 82 | 221 if !fragment => {
                return unsupported(format!("{name} (opcode {code})"));
            }
            _ => {}
        }
        let a = |k: usize| {
            args.get(k)
                .copied()
                .ok_or_else(|| Unsupported(format!("{name}: argument {k}")))
        };
        // Math whose result is one value.
        if let Some(rhs) = self.math(t, code, args)? {
            self.assign(i, t, &rhs);
            return Ok(());
        }
        match code {
            // Handles are printed where they are used.
            57 | 216..=218 => {}
            59 => self.cbuffer_load(i, t, a(1)?, a(2)?)?,
            68 | 139 => self.buffer_load(i, t, code, args)?,
            69 | 140 => self.buffer_store(i, code, args)?,
            66 => self.texture_load(i, t, args)?,
            60..=65 | 73 | 74 => self.sample(i, t, code, args)?,
            81 => self.calculate_lod(i, args)?,
            4 => self.load_input(i, t, args)?,
            5 => self.store_output(args)?,
            82 => {
                let c = self.val(a(1)?)?;
                self.line(&format!("if ({c}) {{ discard_fragment(); }}"));
                self.at_entry = false;
            }
            221 => self.line(&format!("v{i} = simd_is_helper_thread();")),
            67 => self.texture_store(args)?,
            72 => self.dimensions(i, t, a(1)?, a(2)?)?,
            78 | 79 => self.buffer_atomic(i, code, args)?,
            80 => {
                let mode = self.int(a(1)?, "a barrier mode")?;
                if mode & 1 == 0 {
                    self.fence(mode);
                    return Ok(());
                }
                let mut flags = Vec::new();
                if mode & 8 != 0 {
                    flags.push("mem_flags::mem_threadgroup");
                }
                if mode & 6 != 0 {
                    flags.push("mem_flags::mem_device");
                    flags.push("mem_flags::mem_texture");
                }
                let flags = if flags.is_empty() {
                    "mem_flags::mem_none".to_string()
                } else {
                    flags.join(" | ")
                };
                self.line(&format!("threadgroup_barrier({flags});"));
            }
            178..=210 if self.rays && !fragment => self.ray_query(i, t, code, args)?,
            // A SIMD group is 32 lanes (`print` refuses another wave size): the high word is 0.
            // `uint(vote_t)` is the integer conversion (modulo 2^32): the low word, lanes 0..31,
            // whatever the byte order, as the popcounts below read it.
            116 if self.narrow64 || self.agx_vec_ballot.ballot_on() => {
                let c = self.val(a(1)?)?;
                self.line(&format!(
                    "v{i}_0 = uint(simd_vote::vote_t(simd_ballot({c}))); v{i}_1 = 0u; v{i}_2 = 0u; v{i}_3 = 0u;"
                ));
            }
            116 => {
                let c = self.val(a(1)?)?;
                self.line(&format!(
                    "{{ ulong vm_m = ulong(simd_vote::vote_t(simd_ballot({c})));"
                ));
                self.line(&format!("v{i}_0 = uint(vm_m); v{i}_1 = uint(vm_m >> 32); v{i}_2 = 0u; v{i}_3 = 0u; }}"));
            }
            _ => return unsupported(format!("{name} (opcode {code})")),
        }
        Ok(())
    }

    /// The query a ray query op names: `vm_rq<i>` of its `allocateRayQuery`, and the flags
    /// it was allocated with.
    fn query(&self, v: V) -> R<(String, u32)> {
        let V::Inst(q) = v else {
            return unsupported("a ray query that is no instruction");
        };
        match self.m.view_inst(q).1 {
            OpView::Call("dx.op.allocateRayQuery", args) => {
                let flags = args
                    .get(1)
                    .copied()
                    .ok_or_else(|| Unsupported("allocateRayQuery: flags".into()))?;
                let flags = self.int(flags, "a ray query's flags")?;
                Ok((format!("vm_rq{q}"), flags as u32))
            }
            _ => unsupported("a ray query not allocated by the module"),
        }
    }

    /// A ray query op ([`super::rays`]): the allocation declares the query at the top of
    /// the function, a trace resets it with the parameters of its constant flags, the
    /// others call it.
    fn ray_query(&mut self, i: u32, t: Ty, code: u32, args: &[V]) -> R<()> {
        use super::rays::{QUERY_TYPE, op, params};
        let a = |k: usize| {
            args.get(k)
                .copied()
                .ok_or_else(|| Unsupported(format!("ray query opcode {code}: argument {k}")))
        };
        if code == op::ALLOCATE {
            let line = format!("    {QUERY_TYPE} vm_rq{i};\n");
            push_capped(&mut self.rq_decls, self.out.len(), &line, self.limit)?;
            return Ok(());
        }
        let (q, allocated) = self.query(a(1)?)?;
        let committed_type = format!("{q}.get_committed_intersection_type()");
        let rhs = match code {
            op::TRACE_INLINE => {
                let traced = self.int(a(3)?, "run-time ray flags")? as u32;
                let p = params(allocated | traced).or_else(unsupported)?;
                let h = self.handle(a(2)?)?;
                let Src::Heap(index) = h.src else {
                    return unsupported(format!("a ray-tracing structure from {:?}", h.src));
                };
                if h.kind != 16 {
                    return unsupported(format!("a trace through resource kind {}", h.kind));
                }
                let v = |k: usize| a(k).and_then(|v| self.val(v));
                let structure = format!("vm_heap_as(res, {})", self.val(index)?);
                // A zero direction is no valid Metal ray (MSL 3.2 §2.17.2) and has no portable
                // miss: it is traced along +z with mask 0, which every instance misses ([`super::rays::ZERO_DIR`]).
                self.line(&format!(
                    "{{ raytracing::intersection_params vm_p; {} float3 vm_rdir = float3({}, {}, {}); {} {q}.reset(raytracing::ray(float3({}, {}, {}), vm_rzero ? float3(0.0f, 0.0f, 1.0f) : vm_rdir, {}, {}), {structure}, vm_rzero ? 0u : (({}) & 0xffu), vm_p); }}",
                    p.statements("vm_p"),
                    v(9)?, v(10)?, v(11)?, super::rays::ZERO_DIR, v(5)?, v(6)?, v(7)?, v(8)?, v(12)?, v(4)?
                ));
                return Ok(());
            }
            op::COMMIT_TRIANGLE => {
                self.line(&format!("{q}.commit_triangle_intersection();"));
                return Ok(());
            }
            op::PROCEED => format!("{q}.next()"),
            op::COMMITTED_STATUS => format!(
                "({committed_type} == raytracing::intersection_type::triangle ? 1u : {committed_type} == raytracing::intersection_type::bounding_box ? 2u : 0u)"
            ),
            op::CANDIDATE_FRONT_FACE => format!("{q}.is_candidate_triangle_front_facing()"),
            op::COMMITTED_FRONT_FACE => format!("{q}.is_committed_triangle_front_facing()"),
            op::CANDIDATE_BARYCENTRICS | op::COMMITTED_BARYCENTRICS => {
                let c = self.int(a(2)?, "a barycentric component")?;
                if !(0..2).contains(&c) {
                    return unsupported(format!("barycentric component {c}"));
                }
                let which = if code == op::CANDIDATE_BARYCENTRICS { "candidate" } else { "committed" };
                format!("{q}.get_{which}_triangle_barycentric_coord()[{c}]")
            }
            op::CANDIDATE_T => format!("{q}.get_candidate_triangle_distance()"),
            op::COMMITTED_T => format!("{q}.get_committed_distance()"),
            op::CANDIDATE_INSTANCE_INDEX => format!("{q}.get_candidate_instance_id()"),
            op::CANDIDATE_GEOMETRY_INDEX => format!("{q}.get_candidate_geometry_id()"),
            op::CANDIDATE_PRIMITIVE_INDEX => format!("{q}.get_candidate_primitive_id()"),
            op::COMMITTED_INSTANCE_INDEX => format!("{q}.get_committed_instance_id()"),
            op::COMMITTED_GEOMETRY_INDEX => format!("{q}.get_committed_geometry_id()"),
            op::COMMITTED_PRIMITIVE_INDEX => format!("{q}.get_committed_primitive_id()"),
            _ => return unsupported(format!("ray query opcode {code}")),
        };
        self.assign(i, t, &rhs);
        Ok(())
    }

    /// A `barrier` (80) without the group sync bit: the memory fences of `mode` alone, with
    /// no thread waiting for the group. The lowering keeps such a barrier where not every
    /// lane is sure to reach it, so a `threadgroup_barrier` there could hang the group.
    ///
    /// Mode bits: 2 a device-wide UAV fence, 4 a group-wide UAV fence, 8 a group-shared
    /// memory fence. UAVs are buffers and textures (`mem_device | mem_texture`); the scope
    /// is the device when bit 2 is set, the thread group otherwise. Sequentially consistent,
    /// as D3D's `*MemoryBarrier()` and MSC's `air.atomic.fence`.
    ///
    /// A barrier without the group-sync bit: a memory fence alone, using the prelude's
    /// `vm_fence_*` helpers so kernel bodies stay free of `#if` directives (required by
    /// `lean::scope()`).
    fn fence(&mut self, mode: i64) {
        let has_uav = mode & 6 != 0;
        let has_tg = mode & 8 != 0;
        let dev_scope = mode & 2 != 0;
        let helper = match (dev_scope, has_uav, has_tg) {
            (false, false, false) => return,
            (false, false, true) => "vm_fence_tg_lds();",
            (false, true, false) => "vm_fence_tg_uav();",
            (false, true, true) => "vm_fence_tg_all();",
            (true, _, false) => "vm_fence_dev_uav();",
            (true, _, true) => "vm_fence_dev_all();",
        };
        self.line(helper);
    }

    /// The one-value `dx.op` calls: math, bits, IDs and wave ops. `None` for the others.
    fn math(&self, t: Ty, code: u32, args: &[V]) -> R<Option<String>> {
        let arg = |p: &Self, k: usize| -> R<String> {
            args.get(k).map_or_else(
                || unsupported(format!("opcode {code}: argument {k}")),
                |&v| p.val(v),
            )
        };
        let float = matches!(self.m.view_ty(t), TyView::Float);
        // MSC calls the `air.fast_*` forms; half math is unprefixed.
        let f = if float { "fast::" } else { "" };
        let x = || arg(self, 1);
        let lane_bool = |p: &Self, k: usize| -> R<(String, bool)> {
            let v = args
                .get(k)
                .copied()
                .ok_or_else(|| Unsupported(format!("opcode {code}: argument {k}")))?;
            let is_bool = matches!(p.m.view_ty(p.m.view_type_of(v)), TyView::Int(1));
            Ok((p.val(v)?, is_bool))
        };
        let id = |p: &Self, var: &str| -> R<String> {
            let k = p.int(args[1], "a thread ID component")?;
            let c = ["x", "y", "z"]
                .get(k as usize)
                .ok_or_else(|| Unsupported(format!("component {k}")))?;
            Ok(format!("{var}.{c}"))
        };
        Ok(Some(match code {
            6 => format!("{f}fabs({})", x()?),
            7 => format!("{f}saturate({})", x()?),
            8..=11 => {
                let v = args[1];
                let xs = self.val(v)?;
                let half = matches!(self.m.view_ty(self.m.view_type_of(v)), TyView::Half);
                let (bits, inf) = if half {
                    (format!("(as_type<ushort>({xs}) & 0x7fff)"), "0x7c00")
                } else {
                    (
                        format!("(as_type<uint>({xs}) & 0x7fffffffu)"),
                        "0x7f800000u",
                    )
                };
                match code {
                    8 => format!("{bits} > {inf}"),
                    9 => format!("{bits} == {inf}"),
                    10 => format!("{bits} < {inf}"),
                    _ => {
                        let min = if half { "0x0400" } else { "0x00800000u" };
                        format!("({bits} >= {min} && {bits} < {inf})")
                    }
                }
            }
            12 => format!("{f}cos({})", x()?),
            13 => format!("{f}sin({})", x()?),
            14 => format!("{f}tan({})", x()?),
            15 => format!("{f}acos({})", x()?),
            16 => format!("{f}asin({})", x()?),
            17 => format!("{f}atan({})", x()?),
            18 => format!("{f}cosh({})", x()?),
            19 => format!("{f}sinh({})", x()?),
            20 => format!("{f}tanh({})", x()?),
            21 => format!("{f}exp2({})", x()?),
            // As MSC lowers frc (`air.fast_fract` in the seed's AIR).
            22 => format!("{f}fract({})", x()?),
            23 => format!("{f}log2({})", x()?),
            24 => format!("{f}sqrt({})", x()?),
            25 => format!("{f}rsqrt({})", x()?),
            26 => format!("{f}rint({})", x()?),
            27 => format!("{f}floor({})", x()?),
            28 => format!("{f}ceil({})", x()?),
            29 => format!("{f}trunc({})", x()?),
            30..=34 => {
                if self.ty(self.m.view_type_of(args[1]))? != "uint" {
                    return unsupported(format!("bit opcode {code} on a non-32-bit value"));
                }
                let xs = x()?;
                match code {
                    30 => format!("reverse_bits({xs})"),
                    31 => format!("popcount({xs})"),
                    32 => format!("({xs} == 0u ? 0xFFFFFFFFu : ctz({xs}))"),
                    33 => format!("({xs} == 0u ? 0xFFFFFFFFu : clz({xs}))"),
                    _ => format!("vm_fbshi({xs})"),
                }
            }
            35 => {
                if self.agx_fp16_sat.sat()
                    && args.len() == 3
                    && let Some(sat) = self.try_fold_saturate(t, 35, args[1], args[2], f)?
                {
                    sat
                } else {
                    format!("{f}fmax({}, {})", x()?, arg(self, 2)?)
                }
            }
            36 => {
                if self.agx_fp16_sat.sat()
                    && args.len() == 3
                    && let Some(sat) = self.try_fold_saturate(t, 36, args[1], args[2], f)?
                {
                    sat
                } else {
                    format!("{f}fmin({}, {})", x()?, arg(self, 2)?)
                }
            }
            37..=40 => {
                let ty = self.ty(t)?;
                let (ys, xs) = (arg(self, 2)?, x()?);
                let s = self.signed(t)?;
                match code {
                    37 => format!("as_type<{ty}>(max(as_type<{s}>({xs}), as_type<{s}>({ys})))"),
                    38 => format!("as_type<{ty}>(min(as_type<{s}>({xs}), as_type<{s}>({ys})))"),
                    39 => format!("max({xs}, {ys})"),
                    _ => format!("min({xs}, {ys})"),
                }
            }
            // FMad as MSC does it (`air.fma`), and Fma.
            46 | 47 => format!("fma({}, {}, {})", x()?, arg(self, 2)?, arg(self, 3)?),
            48 | 49 => {
                let ty = self.ty(t)?;
                let (xs, ys, zs) = (x()?, arg(self, 2)?, arg(self, 3)?);
                if matches!(ty, "uchar" | "ushort") {
                    format!("{ty}(uint({xs}) * uint({ys}) + uint({zs}))")
                } else {
                    format!("{xs} * {ys} + {zs}")
                }
            }
            51 => format!("vm_ibfe({}, {}, {})", x()?, arg(self, 2)?, arg(self, 3)?),
            52 => format!("vm_ubfe({}, {}, {})", x()?, arg(self, 2)?, arg(self, 3)?),
            53 => format!(
                "vm_bfi({}, {}, {}, {})",
                x()?,
                arg(self, 2)?,
                arg(self, 3)?,
                arg(self, 4)?
            ),
            54..=56 => {
                let n = (code - 52) as usize;
                let mut sum = String::new();
                for k in 0..n {
                    let term = format!("{} * {}", arg(self, 1 + k)?, arg(self, 1 + n + k)?);
                    sum = if k == 0 {
                        term
                    } else {
                        format!("({sum}) + {term}")
                    };
                }
                sum
            }
            93 => id(self, "vm_tid")?,
            94 => id(self, "vm_gid")?,
            95 => id(self, "vm_ltid")?,
            96 => "vm_lidx".into(),
            110 => "simd_is_first()".into(),
            111 => "vm_lane".into(),
            112 => "vm_lanes".into(),
            113 => format!("simd_any({})", x()?),
            114 => format!("simd_all({})", x()?),
            115 => {
                let (xs, is_bool) = lane_bool(self, 1)?;
                let xs = if is_bool { format!("uint({xs})") } else { xs };
                format!("simd_all({xs} == simd_broadcast_first({xs}))")
            }
            117 | 118 | 122 => {
                let (xs, is_bool) = lane_bool(self, 1)?;
                let xs = if is_bool { format!("uint({xs})") } else { xs };
                let r = match code {
                    117 if crate::agx_exchange_slim::mode().bcast()
                        && self.is_wave_uniform(args[2], self.cur, 8) =>
                    {
                        format!("simd_broadcast({xs}, ushort({}))", arg(self, 2)?)
                    }
                    117 => format!("simd_shuffle({xs}, ushort({}))", arg(self, 2)?),
                    118 => format!("simd_broadcast_first({xs})"),
                    _ => format!("quad_shuffle({xs}, ushort({}))", arg(self, 2)?),
                };
                if is_bool { format!("({r} != 0u)") } else { r }
            }
            119 | 121 => {
                let op = self.int(args[2], "a wave op kind")?;
                let unsigned = args.get(3).and_then(|&s| self.m.int_value(s)).unwrap_or(1) != 0;
                let xs = x()?;
                let ty = self.ty(t)?;
                let signed_int = !self.is_float(t) && !unsigned;
                let wrap = |f: &str| -> R<String> {
                    if signed_int {
                        let s = self.signed(t)?;
                        Ok(format!("as_type<{ty}>({f}(as_type<{s}>({xs})))"))
                    } else {
                        Ok(format!("{f}({xs})"))
                    }
                };
                match (code, op) {
                    (119, 0) => wrap("simd_sum")?,
                    (119, 1) => wrap("simd_product")?,
                    (119, 2) => wrap("simd_min")?,
                    (119, 3) => wrap("simd_max")?,
                    (121, 0) => wrap("simd_prefix_exclusive_sum")?,
                    (121, 1) => wrap("simd_prefix_exclusive_product")?,
                    _ => return unsupported(format!("wave op {code} kind {op}")),
                }
            }
            120 => {
                let xs = x()?;
                match self.int(args[2], "a wave bit op")? {
                    0 => format!("simd_and({xs})"),
                    1 => format!("simd_or({xs})"),
                    2 => format!("simd_xor({xs})"),
                    op => return unsupported(format!("wave bit op {op}")),
                }
            }
            123 => {
                let (xs, is_bool) = lane_bool(self, 1)?;
                let xs = if is_bool { format!("uint({xs})") } else { xs };
                let mask = match self.int(args[2], "a quad op")? {
                    0 => 1,
                    1 => 2,
                    2 => 3,
                    op => return unsupported(format!("quad op {op}")),
                };
                let r = format!("quad_shuffle_xor({xs}, ushort({mask}))");
                if is_bool { format!("({r} != 0u)") } else { r }
            }
            130 => format!("uint(as_type<ushort>(half({})))", x()?),
            131 => format!("float(as_type<half>(ushort({})))", x()?),
            135 => format!("popcount(uint(simd_vote::vote_t(simd_ballot({}))))", x()?),
            136 if self.agx_vec_ballot.ballot_on() => {
                format!("simd_prefix_exclusive_sum(uint({}))", x()?)
            }
            136 => format!(
                "popcount(uint(simd_vote::vote_t(simd_ballot({}))) & ((1u << vm_lane) - 1u))",
                x()?
            ),
            _ => return Ok(None),
        }))
    }

    fn cbuffer_load(&mut self, i: u32, t: Ty, h: V, row_v: V) -> R<()> {
        let h = self.handle(h)?;
        let row = self.val(row_v)?;
        let const_row = if self.agx_uniform { self.m.int_value(row_v) } else { None };
        let fields = self.fields(t)?;
        let base = match h.src {
            Src::UserData => {
                self.roots.insert(Root::UserData);
                None
            }
            Src::Root { class: 2, slot } => {
                self.roots.insert(Root::Cbv(slot));
                Some(format!("VM_CBV_{slot}"))
            }
            Src::Heap(index) if h.kind == 13 => {
                let view = format!("vm_heap_cbuf(res, {})", self.val(index)?);
                Some(if matches!(index, V::Const(_)) {
                    self.hoist("VCBuf", view)
                } else if self.may_cache_index(index) {
                    self.cached("VCBuf", &view)
                } else {
                    view
                })
            }
            other => return unsupported(format!("{other:?} read as a constant buffer")),
        };
        self.line("{");
        self.indent += 1;
        let u32_view = base.is_some() && self.addr == Addr::U32;
        if let Some(base) = base {
            self.line(&format!("VCBuf vm_b = {base};"));
        }
        // Fast bounds / bounds v3: the row whole or 0 (`vm_crow`, [`super::fast_bounds`]), as long a call.
        let read = if self.fast_bounds || self.bounds_v3 { "vm_crow" } else { "vm_cld4" };
        if let Some(r) = const_row {
            let r = r as u32;
            if matches!(h.src, Src::UserData) {
                let off = r.wrapping_mul(16);
                self.line(&format!("uint4 vm_v = uint4(*(constant packed_uint4*)(top + VM_UD_OFF + {off}u));"));
            } else {
                let off = if u32_view {
                    if r < (1 << 28) {
                        format!("{}u", r * 16)
                    } else {
                        "0xffffffffu".to_string()
                    }
                } else {
                    format!("{}ul", u64::from(r.wrapping_mul(16)))
                };
                self.line(&format!("uint4 vm_v = {read}(vm_b, {off});"));
            }
        } else {
            if u32_view {
                // (a row past 2^28 is past every view, not row `row mod 2^28`)
                if self.bounds_v3 {
                    if self
                        .bv3
                        .as_ref()
                        .is_some_and(|a| a.max_u32(self.m, &self.shape, self.cur, row_v) < (1u32 << 28))
                    {
                        self.line(&format!("uint vm_o = {row} << 4u;"));
                    } else {
                        self.line(&format!(
                            "uint vm_o = {row} >= 0x10000000u ? 0xffffffffu : ({row} << 4u);"
                        ));
                    }
                } else if self.bounds_v2 || self.lean {
                    if super::bounds_v2::max_u32(self.m, row_v, 4) < (1u32 << 28) {
                        self.line(&format!("uint vm_o = {row} << 4u;"));
                    } else {
                        self.line(&format!(
                            "uint vm_o = {row} >= 0x10000000u ? 0xffffffffu : ({row} << 4u);"
                        ));
                    }
                } else {
                    self.line(&format!("uint vm_o = vm_off_mad({row}, 16u, 0u);"));
                }
            } else {
                self.line(&format!("uint vm_o = {row} * 16u;"));
            }
            if matches!(h.src, Src::UserData) {
                self.line("uint4 vm_v = uint4(*(constant packed_uint4*)(top + VM_UD_OFF + vm_o));");
            } else {
                let off = if u32_view { "vm_o" } else { "ulong(vm_o)" };
                self.line(&format!("uint4 vm_v = {read}(vm_b, {off});"));
            }
        }
        for (k, (&f, comp)) in fields.iter().zip(["x", "y", "z", "w"]).enumerate() {
            let value = self.from_u32(&format!("vm_v.{comp}"), f)?;
            self.line(&format!("v{i}_{k} = {value};"));
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    /// Whether a raw root buffer access at `off_v + delta` of `width` bytes is provably non-wrapping.
    fn is_root_nw(&self, is_root_raw: bool, off_v: V, delta: u32, width: u32) -> bool {
        if !is_root_raw {
            return false;
        }
        if self.bounds_v3 {
            self.bv3.as_ref().is_some_and(|a| {
                a.root_non_wrapping(self.m, &self.shape, self.cur, self.addr, off_v, delta, width)
            })
        } else {
            super::bounds_v2::root_non_wrapping(self.m, self.addr, off_v, delta, width)
        }
    }

    /// `rawBufferLoad` (139) and `bufferLoad` (68).
    fn buffer_load(&mut self, i: u32, t: Ty, code: u32, args: &[V]) -> R<()> {
        let h = self.handle(args[1])?;
        let fields = self.fields(t)?;
        if fields.len() != 5 {
            return unsupported("a buffer load without a status field");
        }
        if code == 68 && h.kind == 10 {
            let (tex, scalar, at) = self.texture(h, "texture_buffer")?;
            let c = self.val(args[2])?;
            if let Some((t_var, s_var, w_var)) = self.local_tbuf_cse(h, &tex, &at) {
                self.line("{");
                self.indent += 1;
                self.line(&format!("uint vm_c = {c};"));
                self.line(&format!(
                    "vec<{scalar}, 4> vm_r = vm_c < {w_var} ? {t_var}.read(vm_c + {s_var}) : vec<{scalar}, 4>(0);"
                ));
                for (k, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                    let value = self.from_texel(&format!("vm_r.{comp}"), scalar, fields[k])?;
                    self.line(&format!("v{i}_{k} = {value};"));
                }
                self.line(&format!("v{i}_4 = 0u;"));
                self.indent -= 1;
                self.line("}");
                return Ok(());
            }
            let (skip, width) = self.typed_bounds_or_skip(h, &tex, &at);
            self.line("{");
            self.indent += 1;
            let vm_t = self.tex_ref(h, &tex, &at);
            self.line(&format!("auto vm_t = {vm_t};"));
            self.line(&format!("uint vm_s = {skip};"));
            self.line(&format!("uint vm_c = {c};"));
            self.line(&format!(
                "vec<{scalar}, 4> vm_r = vm_c < {width} ? vm_t.read(vm_c + vm_s) : vec<{scalar}, 4>(0);"
            ));
            for (k, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                let value = self.from_texel(&format!("vm_r.{comp}"), scalar, fields[k])?;
                self.line(&format!("v{i}_{k} = {value};"));
            }
            self.line(&format!("v{i}_4 = 0u;"));
            self.indent -= 1;
            self.line("}");
            return Ok(());
        }
        let buffer = self.buffer(h)?;
        let (offset, mask) = if code == 139 {
            (
                self.offset(h, args[2], args[3])?,
                self.int(args[4], "a load mask")?,
            )
        } else {
            (self.offset(h, args[2], args[3])?, 0xf)
        };
        let in_run = self.bv2_unchecked_run.as_ref().is_some_and(|s| s.contains(&i));
        let in_guard = !in_run
            && code == 139
            && h.kind == 11
            && ((self.bounds_v3
                && self.bv3.as_ref().is_some_and(|a| {
                    super::bounds_v2::raw_heap_key(self.m, args[1])
                        .is_some_and(|hk| a.is_guarded_load(self.m, &self.shape, self.cur, hk, args[2], mask))
                }))
                || (self.bounds_v2
                    && !self.bounds_v3
                    && self.bv2.as_ref().is_some_and(|a| {
                        super::bounds_v2::raw_heap_key(self.m, args[1])
                            .is_some_and(|hk| a.is_guarded_load(self.m, &self.shape, self.cur, hk, args[2], mask))
                    })));
        let unchecked = in_run || in_guard;
        let hoisted_lg = if !unchecked && self.bounds_v3 {
            self.bv3
                .as_ref()
                .and_then(|a| a.hoisted_op.get(&i).map(|&(_, id)| format!("vm_lg{id}")))
        } else {
            None
        };
        let is_heap = matches!(h.src, Src::Heap(_));
        let is_root_raw = (self.bounds_v2 || self.bounds_v3)
            && matches!(h.src, Src::Root { class: 0 | 1, .. })
            && h.kind == 11;
        let off_lz = if self.bounds_v3 {
            super::bounds_v3::AnalysisV3::offset_low_zeros(self.m, h.kind, args[2], h.props1, args[3])
        } else {
            0
        };
        // One dword of which nothing reads the other fields (the view words of `slot_word` and
        // `view_min_lod`): one line. The fields left unassigned are never read.
        if mask == 1 && self.fields_read[i as usize] & !1 == 0 {
            let load_expr = if unchecked {
                format!("*(device const uint*)(({buffer}).p + {offset})")
            } else if let Some(ref lg) = hoisted_lg {
                format!("({lg} ? *(device const uint*)(({buffer}).p + {offset}) : vm_ld_h({buffer}, {offset}))")
            } else if self.bounds_v3 && is_heap {
                format!("vm_ld_h({buffer}, {offset})")
            } else if self.is_root_nw(is_root_raw, args[2], 0, 4) {
                format!("vm_ld_nw({buffer}, {offset})")
            } else if self.bounds_v3 {
                format!("vm_ld_r({buffer}, {offset})")
            } else {
                format!("vm_ld({buffer}, {offset})")
            };
            let value = self.from_u32(&load_expr, fields[0])?;
            self.line(&format!("v{i}_0 = {value};"));
            return Ok(());
        }
        self.line("{");
        self.indent += 1;
        self.line(&format!("VBuf vm_b = {buffer};"));
        self.line(&format!("{} vm_o = {offset};", self.off_ty()));
        let wide = match mask {
            0xf => 0..4,
            0x7 if self.agx_vec_ballot.vec_on() => 0..3,
            0xe if self.agx_vec_ballot.vec_on() => 1..4,
            0x3 | 0x7 => 0..2,
            0xc => 2..4,
            0x6 => 1..3,
            _ => 0..0,
        };
        let addr = self.addr;
        let raw_plus = |base: &str, k: usize| -> String {
            if k == 0 {
                base.to_string()
            } else {
                match addr {
                    Addr::Wide => format!("{base} + {k}ul"),
                    Addr::U32 => format!("{base} + {k}u"),
                }
            }
        };
        if !wide.is_empty() {
            let n = wide.len();
            let at = if unchecked {
                raw_plus("vm_o", 4 * wide.start)
            } else if wide.start == 0 {
                "vm_o".to_string()
            } else {
                self.plus_for("vm_o", h, args[2], args[3], 4 * wide.start)
            };
            let align_lz = if wide.start == 0 {
                off_lz
            } else {
                off_lz.min((4 * wide.start as u32).trailing_zeros())
            };
            let heap_ld = match (n, align_lz) {
                (4, 4..) => "vm_ld4_a16",
                (4, _) => "vm_ld4_h",
                (3, _) => "vm_ld3_h",
                (2, 3..) => "vm_ld2_a8",
                (2, _) => "vm_ld2_h",
                _ => unreachable!(),
            };
            if unchecked {
                self.line(&format!("uint{n} vm_v = uint{n}(*(device const packed_uint{n}*)(vm_b.p + {at}));"));
            } else if let Some(ref lg) = hoisted_lg {
                let at_fast = raw_plus("vm_o", 4 * wide.start);
                let at_chk = self.plus("vm_o", 4 * wide.start);
                self.line(&format!(
                    "uint{n} vm_v = {lg} ? uint{n}(*(device const packed_uint{n}*)(vm_b.p + {at_fast})) : {heap_ld}(vm_b, {at_chk});"
                ));
            } else if self.bounds_v3 && is_heap {
                self.line(&format!("uint{n} vm_v = {heap_ld}(vm_b, {at});"));
            } else if self.is_root_nw(is_root_raw, args[2], (4 * wide.start) as u32, (4 * n) as u32) {
                self.line(&format!("uint{n} vm_v = vm_ld{n}_nw(vm_b, {at});"));
            } else if self.bounds_v3 {
                self.line(&format!("uint{n} vm_v = vm_ld{n}_r(vm_b, {at});"));
            } else if self.bounds_v2 {
                self.line(&format!("uint{n} vm_v = vm_ld{n}_v2(vm_b, {at});"));
            } else {
                self.line(&format!("uint{n} vm_v = vm_ld{n}(vm_b, {at});"));
            }
        }
        for (k, &f) in fields.iter().enumerate().take(4) {
            let bits = if wide.contains(&k) {
                format!("vm_v.{}", ["x", "y", "z", "w"][k - wide.start])
            } else if mask >> k & 1 != 0 {
                if unchecked {
                    format!("*(device const uint*)(vm_b.p + {})", raw_plus("vm_o", 4 * k))
                } else if let Some(ref lg) = hoisted_lg {
                    let at_fast = raw_plus("vm_o", 4 * k);
                    let at_chk = self.plus("vm_o", 4 * k);
                    format!("({lg} ? *(device const uint*)(vm_b.p + {at_fast}) : vm_ld_h(vm_b, {at_chk}))")
                } else if self.bounds_v3 && is_heap {
                    format!("vm_ld_h(vm_b, {})", self.plus_for("vm_o", h, args[2], args[3], 4 * k))
                } else if self.is_root_nw(is_root_raw, args[2], (4 * k) as u32, 4) {
                    format!("vm_ld_nw(vm_b, {})", self.plus_for("vm_o", h, args[2], args[3], 4 * k))
                } else if self.bounds_v3 {
                    format!("vm_ld_r(vm_b, {})", self.plus_for("vm_o", h, args[2], args[3], 4 * k))
                } else {
                    format!("vm_ld(vm_b, {})", self.plus("vm_o", 4 * k))
                }
            } else {
                "0u".to_string()
            };
            let value = self.from_u32(&bits, f)?;
            self.line(&format!("v{i}_{k} = {value};"));
        }
        self.line(&format!("v{i}_4 = 0u;"));
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    /// `rawBufferStore` (140) and `bufferStore` (69).
    fn buffer_store(&mut self, i: u32, code: u32, args: &[V]) -> R<()> {
        if args.len() < 9 {
            return unsupported("a buffer store with too few arguments");
        }
        let h = self.handle(args[1])?;
        let mask = self.int(args[8], "a store mask")?;
        if code == 69 && h.kind == 10 {
            let (tex, scalar, at) = self.texture(h, "texture_buffer")?;
            let c = self.val(args[2])?;
            let texel = (4..8)
                .map(|k| self.to_texel(args[k], scalar))
                .collect::<R<Vec<_>>>()?
                .join(", ");
            if let Some((t_var, s_var, w_var)) = self.local_tbuf_cse(h, &tex, &at) {
                self.line("{");
                self.indent += 1;
                self.line(&format!("uint vm_c = {c};"));
                self.line(&format!(
                    "if (vm_c < {w_var}) {{ {t_var}.write(vec<{scalar}, 4>({texel}), vm_c + {s_var}); }}"
                ));
                self.indent -= 1;
                self.line("}");
                return Ok(());
            }
            let (skip, width) = self.typed_bounds_or_skip(h, &tex, &at);
            self.line("{");
            self.indent += 1;
            let vm_t = self.tex_ref(h, &tex, &at);
            self.line(&format!("auto vm_t = {vm_t};"));
            self.line(&format!("uint vm_s = {skip};"));
            self.line(&format!("uint vm_c = {c};"));
            self.line(&format!(
                "if (vm_c < {width}) {{ vm_t.write(vec<{scalar}, 4>({texel}), vm_c + vm_s); }}"
            ));
            self.indent -= 1;
            self.line("}");
            return Ok(());
        }
        let buffer = self.buffer(h)?;
        let offset = self.offset(h, args[2], args[3])?;
        self.line("{");
        self.indent += 1;
        self.line(&format!("VBuf vm_b = {buffer};"));
        self.line(&format!("{} vm_o = {offset};", self.off_ty()));
        let wide = match mask {
            0xf => 0..4,
            0x7 if self.agx_vec_ballot.vec_on() => 0..3,
            0xe if self.agx_vec_ballot.vec_on() => 1..4,
            0x3 | 0x7 => 0..2,
            0xc => 2..4,
            0x6 => 1..3,
            _ => 0..0,
        };
        let unchecked = self.bv2_unchecked_run.as_ref().is_some_and(|s| s.contains(&i));
        let hoisted_lg = if !unchecked && self.bounds_v3 {
            self.bv3
                .as_ref()
                .and_then(|a| a.hoisted_op.get(&i).map(|&(_, id)| format!("vm_lg{id}")))
        } else {
            None
        };
        let is_heap = matches!(h.src, Src::Heap(_));
        let is_root_raw = (self.bounds_v2 || self.bounds_v3)
            && matches!(h.src, Src::Root { class: 0 | 1, .. })
            && h.kind == 11;
        let off_lz = if self.bounds_v3 {
            super::bounds_v3::AnalysisV3::offset_low_zeros(self.m, h.kind, args[2], h.props1, args[3])
        } else {
            0
        };
        let addr = self.addr;
        let raw_plus = |base: &str, k: usize| -> String {
            if k == 0 {
                base.to_string()
            } else {
                match addr {
                    Addr::Wide => format!("{base} + {k}ul"),
                    Addr::U32 => format!("{base} + {k}u"),
                }
            }
        };
        if !wide.is_empty() {
            let n = wide.len();
            let at = if unchecked {
                raw_plus("vm_o", 4 * wide.start)
            } else if wide.start == 0 {
                "vm_o".to_string()
            } else {
                self.plus_for("vm_o", h, args[2], args[3], 4 * wide.start)
            };
            let align_lz = if wide.start == 0 {
                off_lz
            } else {
                off_lz.min((4 * wide.start as u32).trailing_zeros())
            };
            let heap_st = match (n, align_lz) {
                (4, 4..) => "vm_st4_a16",
                (4, _) => "vm_st4_h",
                (3, _) => "vm_st3_h",
                (2, 3..) => "vm_st2_a8",
                (2, _) => "vm_st2_h",
                _ => unreachable!(),
            };
            let values = wide
                .clone()
                .map(|k| self.as_u32(args[4 + k]))
                .collect::<R<Vec<_>>>()?
                .join(", ");
            if unchecked {
                self.line(&format!("*(device packed_uint{n}*)(vm_b.p + {at}) = packed_uint{n}({values});"));
            } else if let Some(ref lg) = hoisted_lg {
                let at_fast = raw_plus("vm_o", 4 * wide.start);
                let at_chk = self.plus("vm_o", 4 * wide.start);
                self.line(&format!(
                    "if ({lg}) {{ *(device packed_uint{n}*)(vm_b.p + {at_fast}) = packed_uint{n}({values}); }} else {{ {heap_st}(vm_b, {at_chk}, uint{n}({values})); }}"
                ));
            } else if self.bounds_v3 && is_heap {
                self.line(&format!("{heap_st}(vm_b, {at}, uint{n}({values}));"));
            } else if self.is_root_nw(is_root_raw, args[2], (4 * wide.start) as u32, (4 * n) as u32) {
                self.line(&format!("vm_st{n}_nw(vm_b, {at}, uint{n}({values}));"));
            } else if self.bounds_v3 {
                self.line(&format!("vm_st{n}_r(vm_b, {at}, uint{n}({values}));"));
            } else if self.bounds_v2 {
                self.line(&format!("vm_st{n}_v2(vm_b, {at}, uint{n}({values}));"));
            } else {
                self.line(&format!("vm_st{n}(vm_b, {at}, uint{n}({values}));"));
            }
        }
        for k in 0..4 {
            if mask >> k & 1 != 0 && !wide.contains(&k) {
                let value = self.as_u32(args[4 + k])?;
                if unchecked {
                    self.line(&format!("*(device uint*)(vm_b.p + {}) = {value};", raw_plus("vm_o", 4 * k)));
                } else if let Some(ref lg) = hoisted_lg {
                    let at_fast = raw_plus("vm_o", 4 * k);
                    let at_chk = self.plus("vm_o", 4 * k);
                    self.line(&format!(
                        "if ({lg}) {{ *(device uint*)(vm_b.p + {at_fast}) = {value}; }} else {{ vm_st_h(vm_b, {at_chk}, {value}); }}"
                    ));
                } else if self.bounds_v3 && is_heap {
                    self.line(&format!("vm_st_h(vm_b, {}, {value});", self.plus_for("vm_o", h, args[2], args[3], 4 * k)));
                } else if self.is_root_nw(is_root_raw, args[2], (4 * k) as u32, 4) {
                    self.line(&format!("vm_st_nw(vm_b, {}, {value});", self.plus_for("vm_o", h, args[2], args[3], 4 * k)));
                } else if self.bounds_v3 {
                    self.line(&format!("vm_st_r(vm_b, {}, {value});", self.plus_for("vm_o", h, args[2], args[3], 4 * k)));
                } else {
                    self.line(&format!("vm_st(vm_b, {}, {value});", self.plus("vm_o", 4 * k)));
                }
            }
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    /// `textureLoad` (66) of a 1D, 2D, 2D array or 3D view, SRV or UAV. Out of bounds reads 0.
    /// A UAV load that does not read `.w` is direct, as MSC emits it: out-of-bounds coordinates
    /// and slices (a negative coordinate is a huge `uint`) read 0 in hardware, and a D3D null
    /// view is a real zeroed 1x1 texture (`victory-gpu` `null_texture`). An SRV load (with
    /// `TexReadOpt::Off` or `lod != 0`) and a UAV load that reads `.w` keep every bound (see
    /// `tex_read.rs` for the `lod == 0` SRV fast paths).
    fn texture_load(&mut self, i: u32, t: Ty, args: &[V]) -> R<()> {
        if args.len() < 9 {
            return unsupported("a texture load with too few arguments");
        }
        let h = self.handle(args[1])?;
        let form = texel_form(h.kind)
            .ok_or_else(|| Unsupported(format!("textureLoad of resource kind {}", h.kind)))?;
        for &o in &args[6..9] {
            if !matches!(o, V::Const(_)) || self.m.int_value(o).is_some_and(|x| x != 0) {
                return unsupported("textureLoad with an offset");
            }
        }
        // A `read_write` texture is read at level 0 only: a UAV load naming another
        // level is refused instead of returning level-0 texels.
        if h.uav && !self.is_zero_or_undef(args[2]) {
            return unsupported("textureLoad of a UAV at a mip level");
        }
        let fields = self.fields(t)?;
        let (tex, scalar, index) = self.texture(h, form)?;
        let mip = self.val_or_zero(args[2])?;
        let reads_alpha = self.fields_read[i as usize] & (1 << 3) != 0;
        let srv_lod0_opt = !h.uav && self.tex_read.is_on() && self.is_zero_or_undef(args[2]);
        let uav_bounds_opt = h.uav && reads_alpha && self.tex_read.is_on();
        let (vm_t, opt_cond) = if srv_lod0_opt {
            let vm_t = self.tex_ref(h, &tex, &index);
            let cond = if self.tex_read.is_hw() && super::tex_read::tier3_kind(h.kind) {
                let meta_expr = format!("vm_tex_meta({index})");
                let meta = self.cached_tex_dim(meta_expr.clone()).unwrap_or(meta_expr);
                let fallback = texel_bounds(h.kind, "");
                super::tex_read::tier3_condition(&meta, reads_alpha, &fallback)
            } else {
                let bounds = super::tex_read::lod0_hoisted_bounds(h.kind, &vm_t, |expr| {
                    self.cached_tex_dim(expr.clone()).unwrap_or_else(|| {
                        expr.strip_prefix(&vm_t)
                            .map_or(expr.clone(), |tail| format!("vm_t{tail}"))
                    })
                });
                super::tex_read::branchless_bounds(&bounds)
            };
            (Some(vm_t), Some(cond))
        } else if uav_bounds_opt {
            let vm_t = self.tex_ref(h, &tex, &index);
            let bounds = super::tex_read::lod0_hoisted_bounds(h.kind, &vm_t, |expr| {
                self.cached_tex_dim(expr.clone()).unwrap_or_else(|| {
                    expr.strip_prefix(&vm_t)
                        .map_or(expr.clone(), |tail| format!("vm_t{tail}"))
                })
            });
            let cond = super::tex_read::branchless_bounds(&bounds);
            (Some(vm_t), Some(cond))
        } else {
            (None, None)
        };
        self.line("{");
        self.indent += 1;
        let vm_t = vm_t.unwrap_or_else(|| self.tex_ref(h, &tex, &index));
        self.line(&format!("auto vm_t = {vm_t};"));
        self.texel_coords(h.kind, &args[3..6])?;
        if !h.uav && opt_cond.is_none() {
            self.line(&format!("uint vm_l = {mip};"));
        }
        let read = match (h.kind, h.uav, opt_cond.is_some()) {
            (7, true, _) => "vm_t.read(vm_c, vm_a)",
            (7, false, true) => "vm_t.read(vm_c, vm_a, 0u)",
            (7, false, false) => "vm_t.read(vm_c, vm_a, vm_l)",
            (_, true, _) => "vm_t.read(vm_c)",
            (_, false, true) => "vm_t.read(vm_c, 0u)",
            (_, false, false) => "vm_t.read(vm_c, vm_l)",
        };
        if let Some(cond) = opt_cond {
            self.line(&format!("vec<{scalar}, 4> vm_r = {cond} ? {read} : vec<{scalar}, 4>(0);"));
        } else {
            // Metal reads an out-of-bounds texel of a format without alpha (`R32Float`, the null
            // view's 1x1 texture) as (0, 0, 0, 1); D3D reads (0, 0, 0, 0). An SRV's
            // `Shader4ComponentMapping` can route that alpha (or a constant 1) into `.x`, `.y` or
            // `.z`, so every SRV load keeps the software bounds. A UAV has no component mapping:
            // only a UAV load whose `.w` is read can see the difference.
            let mut inside = Vec::new();
            if !h.uav {
                inside.push("vm_l < vm_t.get_num_mip_levels()".to_string());
                inside.extend(texel_bounds(h.kind, "vm_l"));
            } else if reads_alpha {
                inside.extend(texel_bounds(h.kind, ""));
            }
            if inside.is_empty() {
                self.line(&format!("vec<{scalar}, 4> vm_r = {read};"));
            } else {
                self.line(&format!(
                    "vec<{scalar}, 4> vm_r = {} ? {read} : vec<{scalar}, 4>(0);",
                    inside.join(" && ")
                ));
            }
        }
        for (k, comp) in ["x", "y", "z", "w"].iter().enumerate() {
            let value = self.from_texel(&format!("vm_r.{comp}"), scalar, fields[k])?;
            self.line(&format!("v{i}_{k} = {value};"));
        }
        if fields.len() > 4 {
            self.line(&format!("v{i}_4 = 0u;"));
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    /// `textureStore` (67) to a 1D, 2D, 2D array or 3D UAV. The write is direct, as MSC
    /// emits it: hardware drops an out-of-bounds write.
    fn texture_store(&mut self, args: &[V]) -> R<()> {
        if args.len() < 10 {
            return unsupported("a texture store with too few arguments");
        }
        let h = self.handle(args[1])?;
        let form = texel_form(h.kind).filter(|_| h.uav).ok_or_else(|| {
            Unsupported(format!("textureStore to resource kind {}", h.kind))
        })?;
        let (tex, scalar, index) = self.texture(h, form)?;
        let texel = (5..9)
            .map(|k| self.to_texel(args[k], scalar))
            .collect::<R<Vec<_>>>()?
            .join(", ");
        self.line("{");
        self.indent += 1;
        let vm_t = self.tex_ref(h, &tex, &index);
        self.line(&format!("auto vm_t = {vm_t};"));
        self.texel_coords(h.kind, &args[2..5])?;
        let at = if h.kind == 7 { "vm_c, vm_a" } else { "vm_c" };
        self.line(&format!("vm_t.write(vec<{scalar}, 4>({texel}), {at});"));
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    /// Declares `vm_c` (and the slice `vm_a` of an array) from integer texel coordinates.
    fn texel_coords(&mut self, kind: u32, cs: &[V]) -> R<()> {
        let x = self.val(cs[0])?;
        if kind == 1 {
            // Row 0 of the height-one storage; D3D leaves the other coordinates undefined.
            self.line(&format!("uint2 vm_c = uint2({x}, 0u);"));
            return Ok(());
        }
        let y = self.val(cs[1])?;
        match kind {
            4 => {
                let z = self.val(cs[2])?;
                self.line(&format!("uint3 vm_c = uint3({x}, {y}, {z});"));
            }
            7 => {
                let z = self.val(cs[2])?;
                self.line(&format!("uint2 vm_c = uint2({x}, {y});"));
                self.line(&format!("uint vm_a = {z};"));
            }
            _ => self.line(&format!("uint2 vm_c = uint2({x}, {y});")),
        }
        Ok(())
    }

    /// `getDimensions` (72).
    fn dimensions(&mut self, i: u32, t: Ty, h: V, mip: V) -> R<()> {
        let h = self.handle(h)?;
        if self.fields(t)?.len() != 4 {
            return unsupported("dimensions of another shape");
        }
        let dims: [String; 4] = match (h.kind, h.src) {
            (11 | 12, Src::Heap(_)) => {
                let buffer = self.buffer(h)?;
                let width = match (h.kind, self.addr) {
                    (11, _) => format!("uint(({buffer}).size)"),
                    (_, Addr::Wide) => format!("uint(({buffer}).size / {}ul)", h.props1.max(1)),
                    (_, Addr::U32) => format!("(({buffer}).size / {}u)", h.props1.max(1)),
                };
                [width, "0u".into(), "0u".into(), "0u".into()]
            }
            (10, _) => {
                let (tex, _, at) = self.texture(h, "texture_buffer")?;
                let width = match self.typed_bounds(h, &tex, &at) {
                    Some((_, width)) => width,
                    None => {
                        let t = self.tex_ref(h, &tex, &at);
                        format!("{t}.get_width() - vm_skip({at})")
                    }
                };
                [width, "0u".into(), "0u".into(), "0u".into()]
            }
            (1 | 2 | 4 | 5 | 7, _) if !(h.uav && h.kind == 5) => {
                let form = match h.kind {
                    5 => "texturecube",
                    k => texel_form(k).unwrap_or("texture2d"),
                };
                let (tex, _, index) = self.texture(h, form)?;
                let t = self.tex_ref(h, &tex, &index);
                // A UAV has one level and no level argument.
                let l = if h.uav {
                    String::new()
                } else {
                    self.val_or_zero(mip)?
                };
                // A 1D view has a width alone: its storage's height (1) is no dimension.
                let second = if h.kind == 1 {
                    "0u".into()
                } else {
                    format!("{t}.get_height({l})")
                };
                let third = match h.kind {
                    4 => format!("{t}.get_depth({l})"),
                    7 => format!("{t}.get_array_size()"),
                    _ => "0u".into(),
                };
                let levels = if h.uav {
                    "1u".into()
                } else {
                    format!("{t}.get_num_mip_levels()")
                };
                [format!("{t}.get_width({l})"), second, third, levels]
            }
            (kind, src) => return unsupported(format!("dimensions of kind {kind} from {src:?}")),
        };
        for (k, d) in dims.iter().enumerate() {
            self.line(&format!("v{i}_{k} = {d};"));
        }
        Ok(())
    }

    /// `vm_tex<tex>(at)`: the texture handle of heap view `h` (`at`, its heap entry's helper
    /// arguments, [`P::entry_at`]), named by [`P::hoist`] when the index is a constant.
    fn tex_ref(&mut self, h: Handle, tex: &str, at: &str) -> String {
        let expr = format!("vm_tex<{tex}>({at})");
        if matches!(h.src, Src::Heap(V::Const(_))) {
            self.hoist(tex, expr)
        } else {
            expr
        }
    }

    /// A sampler handle as its `sampler` and its LOD bias (`float`) expressions. The sampler
    /// of a constant heap index or a static sampler is named by [`P::hoist`].
    fn sampler(&mut self, v: V) -> R<(String, String)> {
        let h = self.handle(v)?;
        let (at, constant) = match h.src {
            Src::SamplerHeap(index) => (self.entry_at("smp", index)?, matches!(index, V::Const(_))),
            Src::StaticSampler(n) => {
                self.roots.insert(Root::StaticSamplers);
                (format!("VM_STATIC_SMP, {n}u"), true)
            }
            other => return unsupported(format!("{other:?} used as a sampler")),
        };
        let sampler = format!("vm_smp({at})");
        let sampler = if constant { self.hoist("sampler", sampler) } else { sampler };
        Ok((sampler, format!("vm_smp_bias({at})")))
    }

    fn is_undef(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.m.view_const(c).1, ConstView::Undef))
    }

    /// `floatN(...)` of `vs`.
    fn floats(&self, vs: &[V]) -> R<String> {
        let xs = vs.iter().map(|&v| self.val(v)).collect::<R<Vec<_>>>()?;
        Ok(format!("float{}({})", xs.len(), xs.join(", ")))
    }

    /// Constant texel offsets in D3D's immediate range as an `intN`, with `pad` zeros after
    /// them (a 1D view's row); `None` when all are 0.
    fn texel_offset(&self, os: &[V], pad: usize) -> R<Option<String>> {
        let mut xs = Vec::with_capacity(os.len() + pad);
        for &o in os {
            let x = match o {
                _ if self.is_undef(o) => 0,
                V::Const(_) => self.int(o, "a texel offset")? as i32,
                _ => return unsupported("a computed texel offset"),
            };
            if !(-8..=7).contains(&x) {
                return unsupported(format!("texel offset {x} outside -8..=7"));
            }
            xs.push(x);
        }
        xs.extend(std::iter::repeat_n(0, pad));
        Ok(xs.iter().any(|&x| x != 0).then(|| {
            let list: Vec<String> = xs.iter().map(i32::to_string).collect();
            format!("int{}({})", xs.len(), list.join(", "))
        }))
    }

    /// `sample` (60), `sampleBias` (61) and `sampleCmp` (64) in a fragment, `sampleLevel`
    /// (62), `sampleGrad` (63), `sampleCmpLevelZero` (65), `textureGather` (73) and
    /// `textureGatherCmp` (74) of a heap `Texture1D`, `Texture2D`, `Texture2DArray`,
    /// `Texture3D` or `TextureCube` SRV with a heap or static sampler.
    ///
    /// A `Texture1D` is a height-one 2D texture on the host (see [`texel_form`]): it is
    /// sampled at `v = 0.5`, the centre of its one row, so no filter or address mode reaches
    /// another row, with a zero `v` gradient and offset. Every level of that storage is one
    /// row high, so the level chosen and the texels filtered are D3D's.
    fn sample(&mut self, i: u32, t: Ty, code: u32, args: &[V]) -> R<()> {
        let need = match code {
            63 => 17,
            73 => 10,
            61 | 64 => 12,
            _ => 11,
        };
        if args.len() < need {
            return unsupported(format!("opcode {code} with too few arguments"));
        }
        let h = self.handle(args[1])?;
        if h.uav {
            return unsupported("sampling a UAV");
        }
        let cmp = matches!(code, 64 | 65 | 74);
        let gather = matches!(code, 73 | 74);
        // `sample` (60), `sampleBias` (61) and `sampleCmp` (64): implicit LOD (fragments
        // only). MSC passes neither the sampler entry's bias nor the view's minimum LOD to
        // them (their AIR `sample_texture_*` calls take constant zeros), so neither does this.
        let implicit = matches!(code, 60 | 61 | 64);
        // Spatial coordinates; texel offsets.
        let (form, spatial, offsets) = match (h.kind, cmp) {
            (1, false) if !gather => ("texture2d", 1, 1),
            (1, true) if !gather => ("depth2d", 1, 1),
            (2, false) => ("texture2d", 2, 2),
            (2, true) => ("depth2d", 2, 2),
            (7, false) => ("texture2d_array", 2, 2),
            (7, true) => ("depth2d_array", 2, 2),
            (4, false) if !gather => ("texture3d", 3, 3),
            (5, false) => ("texturecube", 3, 0),
            (5, true) => ("depthcube", 3, 0),
            (kind, _) => {
                return unsupported(format!("opcode {code} on resource kind {kind}"));
            }
        };
        let (tex, scalar, index) = self.view(h, form, "access::sample")?;
        if scalar != "float" && !(gather && !cmp) {
            return unsupported(format!("opcode {code} on a {scalar} texture"));
        }
        let fields = self.fields(t)?;
        if fields.len() < 4 {
            return unsupported("a sample of another shape");
        }
        let (smp, bias) = self.sampler(args[2])?;
        let one_d = h.kind == 1;
        // The host coordinate: a 1D view's `u` on the centre of its one row.
        let host = |p: &Self, vs: &[V], row: &str| -> R<String> {
            if one_d {
                Ok(format!("float2({}, {row})", p.val(vs[0])?))
            } else {
                p.floats(vs)
            }
        };
        let coord = host(self, &args[3..3 + spatial], "0.5f")?;
        let layer = if h.kind == 7 {
            Some(self.val(args[5])?)
        } else {
            None
        };
        let os = if gather { &args[7..9] } else { &args[7..10] };
        let offset = self.texel_offset(&os[..offsets], usize::from(one_d))?;
        // Arguments after the coordinate (and slice).
        let mut rest: Vec<String> = Vec::new();
        let clamp = |p: &Self, at: usize| -> R<Option<String>> {
            if p.is_undef(args[at]) {
                Ok(None)
            } else {
                Ok(Some(format!("min_lod_clamp({})", p.val(args[at])?)))
            }
        };
        let call = match code {
            60 => {
                rest.extend(clamp(self, 10)?);
                "sample"
            }
            61 => {
                rest.push(format!("bias({})", self.val(args[10])?));
                rest.extend(clamp(self, 11)?);
                "sample"
            }
            62 => {
                rest.push(format!("level(fmax({} + {bias}, vm_ml))", self.val(args[10])?));
                "sample"
            }
            63 => {
                let (dx, dy) = (
                    host(self, &args[10..10 + spatial], "0.0f")?,
                    host(self, &args[13..13 + spatial], "0.0f")?,
                );
                let grad = match h.kind {
                    4 => "gradient3d",
                    5 => "gradientcube",
                    _ => "gradient2d",
                };
                rest.push(format!("{grad}({dx}, {dy})"));
                // fmax drops a NaN clamp, so the entry's minimum always holds.
                rest.push(if self.is_undef(args[16]) {
                    "min_lod_clamp(vm_ml)".into()
                } else {
                    format!("min_lod_clamp(fmax({}, vm_ml))", self.val(args[16])?)
                });
                "sample"
            }
            64 => {
                // Depth textures' `sample_compare` takes `min_lod_clamp` as its lod_options
                // on every OS since MSL 2.2 (before the offset), as `sample` does.
                rest.push(self.val(args[10])?);
                rest.extend(clamp(self, 11)?);
                "sample_compare"
            }
            65 => {
                rest.push(self.val(args[10])?);
                // Level 0 clamped up to the entry's minimum (macOS MSL 2.3+ takes any level).
                rest.push("level(vm_ml)".into());
                "sample_compare"
            }
            74 => {
                rest.push(self.val(args[10])?);
                "gather_compare"
            }
            _ => "gather",
        };
        let channel = if code == 73 {
            let c = self.int(args[9], "a gather channel")?;
            Some(
                *["x", "y", "z", "w"]
                    .get(c as usize)
                    .ok_or_else(|| Unsupported(format!("gather channel {c}")))?,
            )
        } else {
            None
        };
        match (offset, channel) {
            (Some(o), _) => rest.push(o),
            // A gather names its channel after the offset (none on a cube).
            (None, Some(c)) if c != "x" && offsets > 0 => rest.push(format!("int{offsets}(0)")),
            _ => {}
        }
        if let Some(c) = channel
            && c != "x"
        {
            rest.push(format!("component::{c}"));
        }
        self.line("{");
        self.indent += 1;
        let vm_t = self.tex_ref(h, &tex, &index);
        self.line(&format!("auto vm_t = {vm_t};"));
        self.line(&format!("sampler vm_s = {smp};"));
        // The descriptor's minimum LOD bounds every LOD-taking sample (MSC's
        // IRCompatibilityFlagTextureMinLODClamp); gathers read level 0 and take none.
        if !gather && !implicit {
            self.line(&format!("float vm_ml = vm_min_lod({index});"));
        }
        let mut all = vec!["vm_s".to_string(), coord];
        if let Some(layer) = layer {
            self.line(&format!("uint vm_a = vm_layer({layer}, vm_t.get_array_size());"));
            all.push("vm_a".into());
        }
        all.extend(rest);
        let result = format!("vm_t.{call}({})", all.join(", "));
        if matches!(code, 64 | 65) {
            self.line(&format!("float4 vm_r = float4({result});"));
        } else {
            self.line(&format!("vec<{scalar}, 4> vm_r = {result};"));
        }
        for (k, comp) in ["x", "y", "z", "w"].iter().enumerate() {
            let value = self.from_texel(&format!("vm_r.{comp}"), scalar, fields[k])?;
            self.line(&format!("v{i}_{k} = {value};"));
        }
        if fields.len() > 4 {
            self.line(&format!("v{i}_4 = 0u;"));
        }
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    /// `calculateLOD` (81, fragments only) of a heap `Texture1D`, `Texture2D`,
    /// `Texture2DArray`, `Texture3D` or `TextureCube` SRV: `calculate_clamped_lod` when
    /// argument 6 is true, `calculate_unclamped_lod` otherwise, of the spatial coordinates
    /// alone (an array's slice takes no part). A `Texture1D` is the row `v = 0.5` of its
    /// height-one host texture (see [`Self::sample`]), whose zero `v` derivative leaves
    /// D3D's level. Like the implicit samples whose level it reports, it takes neither the
    /// sampler entry's bias nor the view's minimum LOD.
    fn calculate_lod(&mut self, i: u32, args: &[V]) -> R<()> {
        if args.len() < 7 {
            return unsupported("calculateLOD with too few arguments");
        }
        let h = self.handle(args[1])?;
        if h.uav {
            return unsupported("the level of detail of a UAV");
        }
        let (form, spatial) = match h.kind {
            1 => ("texture2d", 1),
            2 => ("texture2d", 2),
            7 => ("texture2d_array", 2),
            4 => ("texture3d", 3),
            5 => ("texturecube", 3),
            kind => return unsupported(format!("calculateLOD on resource kind {kind}")),
        };
        let (tex, scalar, index) = self.view(h, form, "access::sample")?;
        if scalar != "float" {
            return unsupported(format!("calculateLOD on a {scalar} texture"));
        }
        let call = if self.int(args[6], "the calculateLOD clamp flag")? != 0 {
            "calculate_clamped_lod"
        } else {
            "calculate_unclamped_lod"
        };
        let (smp, _) = self.sampler(args[2])?;
        let coord = if h.kind == 1 {
            format!("float2({}, 0.5f)", self.val(args[3])?)
        } else {
            self.floats(&args[3..3 + spatial])?
        };
        self.line("{");
        self.indent += 1;
        let vm_t = self.tex_ref(h, &tex, &index);
        self.line(&format!("auto vm_t = {vm_t};"));
        self.line(&format!("sampler vm_s = {smp};"));
        self.line(&format!("v{i} = vm_t.{call}(vm_s, {coord});"));
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    /// The fragment slot a `loadInput`/`storeOutput` names, and its column.
    fn io_slot(&self, args: &[V], output: bool) -> R<(usize, Slot, u8)> {
        let Some(io) = self.io else {
            return unsupported("signature access outside a pixel program");
        };
        if args.len() < 4 {
            return unsupported("a signature access with too few arguments");
        }
        let id = self.int(args[1], "a signature element ID")?;
        if self.int(args[2], "a signature row")? != 0 {
            return unsupported("a signature row other than 0");
        }
        let col = self.int(args[3], "a signature column")?;
        let slots = if output { &io.outputs } else { &io.inputs };
        let slot = usize::try_from(id)
            .ok()
            .and_then(|id| slots.get(id))
            .ok_or_else(|| Unsupported(format!("signature element {id}")))?;
        let width = match slot {
            Slot::Varying { cols, .. } => i64::from(*cols),
            Slot::Position | Slot::Color { .. } => 4,
            Slot::Barycentrics => 3,
            Slot::ClipDistance => 4,
            Slot::FrontFace
            | Slot::SampleId
            | Slot::Depth
            | Slot::DepthLess
            | Slot::DepthGreater
            | Slot::Coverage => 1,
        };
        if !(0..width).contains(&col) {
            return unsupported(format!("column {col} of signature element {id}"));
        }
        Ok((id as usize, slot.clone(), col as u8))
    }

    /// `loadInput` (4): a channel of a varying or a system value, as the result type.
    fn load_input(&mut self, i: u32, t: Ty, args: &[V]) -> R<()> {
        let (id, slot, col) = self.io_slot(args, false)?;
        let (x, scalar) = match slot {
            Slot::Varying { cols: 1, scalar } => (format!("vm_vary.v{id}"), scalar),
            Slot::Varying { scalar, .. } => (format!("vm_vary.v{id}[{col}]"), scalar),
            Slot::Position => (format!("vm_pos[{col}]"), "float"),
            Slot::SampleId => ("vm_sid".to_string(), "uint"),
            Slot::Barycentrics => (format!("vm_bary[{col}]"), "float"),
            Slot::ClipDistance => {
                return unsupported(
                    "a read of SV_ClipDistance (MSC's mesh functions do not write user(sv_clipdistance<n>))",
                );
            }
            // The emitter declares the front face a uint and loads it as `loadInput.i32`
            // (the console code tests it against 0); a bool load (`.i1`) is DXC's form.
            Slot::FrontFace => {
                let rhs = match self.m.view_ty(t) {
                    TyView::Int(1) => "vm_ff",
                    TyView::Int(32) => "vm_ff ? 0xffffffffu : 0u",
                    other => return unsupported(format!("SV_IsFrontFace loaded as {other:?}")),
                };
                self.line(&format!("v{i} = {rhs};"));
                return Ok(());
            }
            other => return unsupported(format!("{other:?} as an input")),
        };
        let rhs = match (self.m.view_ty(t), scalar) {
            (TyView::Float, "float") | (TyView::Int(32), "uint") => x,
            (TyView::Float, _) => format!("as_type<float>({x})"),
            (TyView::Int(32), _) => format!("as_type<uint>({x})"),
            (other, _) => return unsupported(format!("loadInput of {other:?}")),
        };
        self.line(&format!("v{i} = {rhs};"));
        Ok(())
    }

    /// `storeOutput` (5): a channel of a colour target or the depth.
    fn store_output(&mut self, args: &[V]) -> R<()> {
        if args.len() < 5 {
            return unsupported("storeOutput with too few arguments");
        }
        let (_, slot, col) = self.io_slot(args, true)?;
        let bits = self.as_u32(args[4])?;
        let (lv, scalar) = match slot {
            Slot::Color { n, scalar } => (format!("vm_out.c{n}[{col}]"), scalar),
            Slot::Depth | Slot::DepthLess | Slot::DepthGreater => {
                ("vm_out.depth".to_string(), "float")
            }
            Slot::Coverage => ("vm_out.sample_mask".to_string(), "uint"),
            other => return unsupported(format!("{other:?} as an output")),
        };
        let rhs = match slot {
            // Metal 3.2 §5.7.1.2: writing > vm_pos.z to [[depth(less)]] or < vm_pos.z to
            // [[depth(greater)]] (or NaN) is UB; IEEE 754 fmin/fmax returns vm_pos.z on NaN too.
            Slot::DepthLess => format!("fmin(as_type<float>({bits}), vm_pos.z)"),
            Slot::DepthGreater => format!("fmax(as_type<float>({bits}), vm_pos.z)"),
            _ => match scalar {
                "uint" => bits,
                s => format!("as_type<{s}>({bits})"),
            },
        };
        self.line(&format!("{lv} = {rhs};"));
        Ok(())
    }

    /// `atomicBinOp` (78) and `atomicCompareExchange` (79) on a raw or structured UAV, or
    /// on a 1D, 2D, 2D array or 3D texture UAV ([`Self::texture_atomic`]).
    fn buffer_atomic(&mut self, i: u32, code: u32, args: &[V]) -> R<()> {
        if args.len() < 7 {
            return unsupported(format!("opcode {code} with too few arguments"));
        }
        let h = self.handle(args[1])?;
        let operands: &[V] = if code == 79 { &args[5..7] } else { &args[6..7] };
        let wide = operands
            .iter()
            .any(|&v| matches!(self.m.view_ty(self.m.view_type_of(v)), TyView::Int(64)));
        if wide && texel_form(h.kind).is_some() {
            return self.texture_atomic64(code, h, i, args);
        }
        for &v in operands {
            self.require_i32(v, "an atomic")?;
        }
        if texel_form(h.kind).is_some() {
            return self.texture_atomic(i, code, h, args);
        }
        if !matches!(h.kind, 11 | 12) {
            return unsupported(format!("an atomic on resource kind {}", h.kind));
        }
        let (c0, c1) = if code == 78 {
            (args[3], args[4])
        } else {
            (args[2], args[3])
        };
        let offset = self.offset(h, c0, c1)?;
        let buffer = self.buffer(h)?;
        if code == 78
            && self.agx_vec_ballot.atomic_on()
            && self.io.is_none()
            && self.int(args[2], "an atomic op")? == 0
        {
            let v = self.val(args[6])?;
            let buf_u = match h.src {
                Src::Root { .. } | Src::Heap(V::Const(_)) => "true".to_string(),
                Src::Heap(index) => {
                    let idx = self.val(index)?;
                    format!("simd_all({idx} == simd_broadcast_first({idx}))")
                }
                _ => "false".to_string(),
            };
            self.line("{");
            self.indent += 1;
            self.line(&format!("VBuf vm_b = {buffer};"));
            self.line(&format!("{} vm_o = {offset};", self.off_ty()));
            self.line(&format!("v{i} = vm_atomic_add(vm_b, vm_o, {v}, {buf_u});"));
            self.indent -= 1;
            self.line("}");
            return Ok(());
        }
        let p = "(device atomic_uint*)(vm_b.p + vm_o)";
        let pi = "(device atomic_int*)(vm_b.p + vm_o)";
        let rhs = if code == 79 {
            format!(
                "vm_cas({p}, {}, {})",
                self.val(args[5])?,
                self.val(args[6])?
            )
        } else {
            let v = self.val(args[6])?;
            match self.int(args[2], "an atomic op")? {
                0 => format!("atomic_fetch_add_explicit({p}, {v}, memory_order_relaxed)"),
                1 => format!("atomic_fetch_and_explicit({p}, {v}, memory_order_relaxed)"),
                2 => format!("atomic_fetch_or_explicit({p}, {v}, memory_order_relaxed)"),
                3 => format!("atomic_fetch_xor_explicit({p}, {v}, memory_order_relaxed)"),
                4 => format!(
                    "as_type<uint>(atomic_fetch_min_explicit({pi}, as_type<int>({v}), memory_order_relaxed))"
                ),
                5 => format!(
                    "as_type<uint>(atomic_fetch_max_explicit({pi}, as_type<int>({v}), memory_order_relaxed))"
                ),
                6 => format!("atomic_fetch_min_explicit({p}, {v}, memory_order_relaxed)"),
                7 => format!("atomic_fetch_max_explicit({p}, {v}, memory_order_relaxed)"),
                8 => format!("atomic_exchange_explicit({p}, {v}, memory_order_relaxed)"),
                op => return unsupported(format!("atomic op {op}")),
            }
        };
        self.line("{");
        self.indent += 1;
        self.line(&format!("VBuf vm_b = {buffer};"));
        self.line(&format!("{} vm_o = {offset};", self.off_ty()));
        let root_nw = (self.bounds_v2 || self.bounds_v3)
            && matches!(h.src, Src::Root { class: 0 | 1, .. })
            && h.kind == 11
            && if self.bounds_v3 {
                self.bv3.as_ref().is_some_and(|a| {
                    a.root_non_wrapping(self.m, &self.shape, self.cur, self.addr, c0, 0, 4)
                })
            } else {
                super::bounds_v2::root_non_wrapping(self.m, self.addr, c0, 0, 4)
            };
        let inside = if self.bounds_v3 && matches!(h.src, Src::Heap(_)) {
            "vm_in(vm_b.size, vm_o)"
        } else {
            match (self.addr, root_nw, self.bounds_v3) {
                (Addr::Wide, true, _) => "(vm_b.size == ~0ul || vm_in(vm_b.size, vm_o))",
                (Addr::Wide, false, _) => "vm_in(vm_b.size, vm_o)",
                (Addr::U32, true, _) => "(vm_b.full || vm_in(vm_b.size, vm_o))",
                (Addr::U32, false, true) => "(vm_b.full ? vm_o <= 0xfffffffcu : vm_in(vm_b.size, vm_o))",
                (Addr::U32, false, false) => "vm_bin(vm_b.full, vm_b.size, vm_o)",
            }
        };
        self.line(&format!("v{i} = {inside} ? {rhs} : 0u;"));
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    /// `atomicBinOp` (78) and `atomicCompareExchange` (79) on a typed texture UAV
    /// (`RWTexture1D/2D/2DArray/3D<uint|int>`): Metal's texture atomics (MSL 3.1, relaxed,
    /// as D3D's), on the `R32Uint`/`R32Sint` views `victory-gpu` gives `ShaderAtomic` usage.
    /// The result is the texel's old value; out of bounds does nothing and gives 0, as D3D.
    ///
    /// A signed min/max on a `uint` view (or an unsigned one on an `int` view) has no
    /// native form: it is a compare-exchange loop on the texel.
    fn texture_atomic(&mut self, i: u32, code: u32, h: Handle, args: &[V]) -> R<()> {
        let form = texel_form(h.kind).filter(|_| h.uav).ok_or_else(|| {
            Unsupported(format!(
                "an atomic on resource kind {} that is no UAV",
                h.kind
            ))
        })?;
        let (tex, scalar, index) = self.texture(h, form)?;
        if !matches!(scalar, "uint" | "int") {
            return unsupported(format!("an atomic on a {scalar} texture"));
        }
        let cs = if code == 78 { &args[3..6] } else { &args[2..5] };
        // The texel argument(s) before the operand: `vm_c` (and the slice `vm_a`).
        let at = if h.kind == 7 { "vm_c, vm_a" } else { "vm_c" };
        let vec = format!("vec<{scalar}, 4>");
        let operand = |p: &Self, v: V| -> R<String> {
            let x = p.val(v)?;
            Ok(if scalar == "uint" {
                x
            } else {
                format!("as_type<int>({x})")
            })
        };
        // `vm_x` ends as the old texel; the result is its `.x` as the module's `i32`.
        let mut body: Vec<String> = Vec::new();
        if code == 79 {
            let (cmp, new) = (operand(self, args[5])?, operand(self, args[6])?);
            // As `vm_cas`: retry a weak exchange only while it failed spuriously.
            body.push(format!("{vec} vm_x = {vec}({cmp});"));
            body.push(format!(
                "while (!vm_t.atomic_compare_exchange_weak({at}, &vm_x, {vec}({new})) && vm_x.x == {cmp}) {{ vm_x = {vec}({cmp}); }}"
            ));
        } else {
            let v = operand(self, args[6])?;
            let op = self.int(args[2], "an atomic op")?;
            // Min/max: whether the op compares signed, and its function.
            let minmax = match op {
                4 => Some((true, "min")),
                5 => Some((true, "max")),
                6 => Some((false, "min")),
                7 => Some((false, "max")),
                _ => None,
            };
            match minmax {
                Some((signed, f)) if signed != (scalar == "int") => {
                    let other = if signed { "int" } else { "uint" };
                    body.push(format!("{vec} vm_x = vm_t.atomic_load({at});"));
                    body.push(format!(
                        "while (!vm_t.atomic_compare_exchange_weak({at}, &vm_x, {vec}(as_type<{scalar}>({f}(as_type<{other}>(vm_x.x), as_type<{other}>({v})))))) {{}}"
                    ));
                }
                _ => {
                    let f = match op {
                        0 => "atomic_fetch_add",
                        1 => "atomic_fetch_and",
                        2 => "atomic_fetch_or",
                        3 => "atomic_fetch_xor",
                        4 | 6 => "atomic_fetch_min",
                        5 | 7 => "atomic_fetch_max",
                        8 => "atomic_exchange",
                        op => return unsupported(format!("atomic op {op}")),
                    };
                    body.push(format!("{vec} vm_x = vm_t.{f}({at}, {vec}({v}));"));
                }
            }
        }
        let result = if scalar == "uint" {
            "vm_x.x".to_string()
        } else {
            "as_type<uint>(vm_x.x)".to_string()
        };
        self.line("{");
        self.indent += 1;
        let vm_t = self.tex_ref(h, &tex, &index);
        self.line(&format!("auto vm_t = {vm_t};"));
        self.texel_coords(h.kind, cs)?;
        self.line(&format!("v{i} = 0u;"));
        self.line(&format!(
            "if ({}) {{",
            texel_bounds(h.kind, "").join(" && ")
        ));
        self.indent += 1;
        for l in &body {
            self.line(l);
        }
        self.line(&format!("v{i} = {result};"));
        self.indent -= 1;
        self.line("}");
        self.indent -= 1;
        self.line("}");
        Ok(())
    }

    /// `atomicBinOp.i64` (78) on `RWTexture2D<uint64_t>` / `RWTexture1D<uint64_t>`: one
    /// `uint64_t` per texel of an `R32G32_UINT` view (the lowering's component type 7), which
    /// `victory-gpu` stores `RG32Uint` with `ShaderAtomic` usage. MSL 3.1 has 64-bit texture
    /// atomics only as `atomic_max` / `atomic_min` of a `texture2d<ulong>` that return
    /// nothing, so only unsigned max/min print, and only where nothing reads the old value
    /// (the lowering's image atomic without GLC). Out of bounds does nothing, as D3D.
    fn texture_atomic64(&mut self, code: u32, h: Handle, i: u32, args: &[V]) -> R<()> {
        if !h.uav || !matches!(h.kind, 1 | 2) {
            return unsupported(format!("a 64-bit atomic on resource kind {}", h.kind));
        }
        if code != 78 {
            return unsupported("a 64-bit compare-exchange");
        }
        let f = match self.int(args[2], "an atomic op")? {
            6 => "atomic_min",
            7 => "atomic_max",
            op => return unsupported(format!("64-bit atomic op {op}")),
        };
        if h.props1 & 0xff != 7 {
            return unsupported(format!(
                "a 64-bit atomic on texture component type {}",
                h.props1 & 0xff
            ));
        }
        if self.m.view_is_read(i) {
            return unsupported("a 64-bit atomic whose old value is read");
        }
        let Src::Heap(index) = h.src else {
            return unsupported("a texture that is not in the heap");
        };
        let (index, v) = (self.entry_at("res", index)?, self.val(args[6])?);
        self.line("{");
        self.indent += 1;
        let vm_t = self.tex_ref(h, "texture2d<ulong, access::read_write>", &index);
        self.line(&format!("auto vm_t = {vm_t};"));
        self.texel_coords(h.kind, &args[3..6])?;
        self.line(&format!(
            "if ({}) {{ vm_t.{f}(vm_c, ulong4({v})); }}",
            texel_bounds(h.kind, "").join(" && ")
        ));
        self.indent -= 1;
        self.line("}");
        Ok(())
    }
}

/// The first `dx.op` call in a block of `m` reached from the entry (the blocks the printer
/// and the DXIL writer emit) whose result depends on the wave's width or on which lanes share
/// a wave, by name and opcode: the lane index and count, first-lane tests, votes, ballots,
/// reads of another lane, reductions, prefixes and bit counts (110..=121, 135, 136), and
/// match and multi-prefix ops (165..=167). Quad reads and swaps (122, 123), implicit-LOD
/// sampling and level queries (derivatives of the lane's quad) and helper-lane tests read the
/// quad alone, which is the same four lanes in a wave of 32 or 64. The instructions in `exempt`
/// (first-lane reads proven alike in both widths, [`super::fragment::wave_first`]) are passed over.
pub(super) fn wave_size_dependent(m: &Module, exempt: &crate::fxhash::FxHashSet<u32>) -> Option<String> {
    let reached = m.view_reached();
    for b in (0..m.view_block_count()).filter(|&b| reached[b]) {
        for &i in m.view_body(b) {
            if !exempt.contains(&i)
                && let OpView::Call(name, args) = m.view_inst(i).1
                && name.starts_with("dx.op.")
                && let Some(code) = args.first().and_then(|&a| m.int_value(a))
                && matches!(code, 110..=121 | 135 | 136 | 165..=167)
            {
                return Some(format!("{name} (opcode {code})"));
            }
        }
    }
    None
}

/// The opcode of the first `dx.op`, in a block reached from `from` (itself included) of the
/// pixel module `m`, whose result on a lane reads other lanes of its quad or SIMD group: sampling with
/// an implicit level (`Sample` 60, `SampleBias` 61, `SampleCmp` 64, `SampleCmpBias` 255) and
/// `CalculateLOD` (81), whose derivatives come from the quad; the derivatives themselves
/// (83..=86); quad reads, swaps and votes (122, 123, 222); and the wave ops of
/// [`wave_size_dependent`]. A lane that returned at a discard leaves those undefined for the
/// lanes that did not; explicit-level and gradient sampling (62, 63, 65), gathers (73, 74)
/// and everything else read the lane alone.
fn reads_neighbours_from(m: &Module, from: usize) -> Option<i64> {
    let mut seen = vec![false; m.view_block_count()];
    let mut stack = vec![from];
    while let Some(b) = stack.pop() {
        if std::mem::replace(&mut seen[b], true) {
            continue;
        }
        for &i in m.view_body(b) {
            if let OpView::Call(name, args) = m.view_inst(i).1
                && name.starts_with("dx.op.")
                && let Some(code) = args.first().and_then(|&a| m.int_value(a))
                && matches!(code, 60 | 61 | 64 | 81 | 83..=86 | 110..=123 | 135 | 136 | 165..=167 | 222 | 255)
            {
                return Some(code);
            }
        }
        stack.extend(cfg::successors(m.view_term(b)));
    }
    None
}

/// The statements of a parallel copy (each `target = source` reads the sources as they were
/// before any of them), one after another: a copy runs before any copy that overwrites what
/// it reads, so no temporary is needed unless the copies form a cycle (a swap); then one
/// target is kept in a `vm_p<n>` temporary first and its readers read that. A copy onto
/// itself is dropped. A source is `v<i>` or a literal, so it reads a target exactly when it is
/// that target's name. Also whether a temporary is declared (the statements then need a scope
/// of their own).
pub(super) fn sequential_copies(mut pending: Vec<(String, &'static str, String)>) -> (Vec<String>, bool) {
    pending.retain(|(target, _, source)| target != source);
    let mut lines = Vec::with_capacity(pending.len());
    let mut temps = 0usize;
    while !pending.is_empty() {
        let free = (0..pending.len()).find(|&k| {
            let target = &pending[k].0;
            !pending.iter().enumerate().any(|(j, c)| j != k && c.2 == *target)
        });
        match free {
            Some(k) => {
                let (target, _, source) = pending.remove(k);
                lines.push(format!("{target} = {source};"));
            }
            None => {
                let (target, ty) = (pending[0].0.clone(), pending[0].1);
                let temp = format!("vm_p{temps}");
                temps += 1;
                lines.push(format!("{ty} {temp} = {target};"));
                for copy in &mut pending {
                    if copy.2 == target {
                        copy.2.clone_from(&temp);
                    }
                }
            }
        }
    }
    (lines, temps > 0)
}

/// Whether lanes of the pixel module `m` may run on past an unconditional discard (see
/// `P::demotes`) and leave every other lane's results as they were: `m` has no atomic (78,
/// 79), whose result on a discarded lane is undefined and may steer a retry loop that never
/// ends, no op that reads which lanes are active ([`wave_size_dependent`]'s list), which
/// a discarded lane would join, and no texture or buffer store (`textureStore` 67,
/// `bufferStore` 69, `rawBufferStore` 140): Metal discards a discarded lane's later writes,
/// but a program that writes memory keeps its early return rather than lean on that. Quad
/// reads and derivatives are left: a lane that returned gave them an undefined value, one
/// that runs on gives a defined one.
/// Whether `b` is a returning leaf block that unconditionally discards (`dx.op.discard(true)`).
/// Shared by [`P::demotes`] and [`super::bounds_v2::Analysis::build`] so a fragment guard whose
/// false arm demotes never records a dominated guard fact on `true_bb`.
pub(super) fn is_demoting_discard_block(m: &Module, shape: &Shape, b: usize) -> bool {
    matches!(m.view_term(b), Some(Term::Ret))
        && shape.children[b].is_empty()
        && m.view_body(b).iter().any(|&i| {
            matches!(m.view_inst(i).1, OpView::Call(name, args)
                if name.starts_with("dx.op.")
                    && args.first().and_then(|&a| m.int_value(a)) == Some(82)
                    && args.get(1).and_then(|&a| m.int_value(a)).is_some_and(|c| c != 0))
        })
}

fn discard_falls_through(m: &Module) -> bool {
    let reached = m.view_reached();
    !(0..m.view_block_count()).filter(|&b| reached[b]).any(|b| {
        m.view_body(b).iter().any(|&i| {
            matches!(m.view_inst(i).1, OpView::Call(name, args)
                if name.starts_with("dx.op.")
                    && args.first().and_then(|&a| m.int_value(a))
                        .is_some_and(|code| matches!(code, 67 | 69 | 78 | 79 | 110..=121 | 135 | 136 | 140 | 165..=167)))
        })
    })
}

/// Per instruction, whether its value may be declared where it is computed: a body
/// instruction every read of which is printed after it inside its block's scope. That is a
/// later instruction of its block, its block's branch condition, or a phi copy on an edge out
/// of its block (the copies print with the block's terminator). A block's code and terminator
/// print in one scope, and nothing jumps into a scope past a declaration (`break` and
/// `continue` only leave). A read by a `getelementptr` or a handle prints where the pointer
/// or handle is used, maybe in another block: such a value stays declared at the top, as does
/// every value read from another block.
fn def_site_locals(m: &Module, n: usize) -> Vec<bool> {
    let mut block = vec![usize::MAX; n];
    let mut pos = vec![0usize; n];
    let mut local = vec![false; n];
    for b in 0..m.view_block_count() {
        for (k, &i) in m.view_body(b).iter().enumerate() {
            block[i as usize] = b;
            pos[i as usize] = k;
            local[i as usize] = true;
        }
    }
    for b in 0..m.view_block_count() {
        for (k, &j) in m.view_body(b).iter().enumerate() {
            let op = m.view_inst(j).1;
            let elsewhere = match op {
                OpView::Gep(..) => true,
                OpView::Call(name, _) => is_handle_call(name),
                _ => false,
            };
            for_each_operand(op, |v| {
                if let V::Inst(a) = v {
                    let a = a as usize;
                    if elsewhere || block[a] != b || pos[a] >= k {
                        local[a] = false;
                    }
                }
            });
        }
        for &phi in m.view_phis(b) {
            if let OpView::Phi(incoming) = m.view_inst(phi).1 {
                for &(v, from) in incoming {
                    if let V::Inst(a) = v
                        && block[a as usize] != from
                    {
                        local[a as usize] = false;
                    }
                }
            }
        }
        if let Some(Term::CondBr(V::Inst(a), ..)) = m.view_term(b)
            && block[a as usize] != b
        {
            local[a as usize] = false;
        }
    }
    local
}

/// Calls `f` with every value `op` reads.
fn for_each_operand(op: OpView<'_>, mut f: impl FnMut(V)) {
    match op {
        OpView::Bin(_, a, b)
        | OpView::Cmp(_, a, b)
        | OpView::Store(a, b)
        | OpView::AtomicRmw(_, a, b) => {
            f(a);
            f(b);
        }
        OpView::Cast(_, v) | OpView::Extract(v, _) | OpView::Alloca(_, v) | OpView::Load(v) => {
            f(v)
        }
        OpView::Select(a, b, c) | OpView::CmpXchg(a, b, c) => {
            f(a);
            f(b);
            f(c);
        }
        OpView::Call(_, args) => args.iter().copied().for_each(f),
        OpView::Phi(incoming) => incoming.iter().for_each(|&(v, _)| f(v)),
        OpView::Gep(_, p, idx) => {
            f(p);
            idx.iter().copied().for_each(f);
        }
    }
}

/// The MSL texture template read texel by texel for DXIL resource kind `kind`. A
/// `Texture1D` (kind 1) is a height-one 2D texture on the host, as MSC has it
/// (`victory-gpu` `texture_height`, `srv_view`, `uav_view`): row 0 of a `texture2d`.
fn texel_form(kind: u32) -> Option<&'static str> {
    match kind {
        1 | 2 => Some("texture2d"),
        4 => Some("texture3d"),
        7 => Some("texture2d_array"),
        _ => None,
    }
}

/// The bounds tests of `vm_c` (and `vm_a`) in a view of `kind` at level `lod` (empty: the
/// call without a level, as a UAV has), for texture atomics, SRV loads and UAV loads whose
/// `.w` is read.
fn texel_bounds(kind: u32, lod: &str) -> Vec<String> {
    let mut b = vec![format!("vm_c.x < vm_t.get_width({lod})")];
    // A 1D view reads row 0 of its one-row storage: no height test.
    if kind != 1 {
        b.push(format!("vm_c.y < vm_t.get_height({lod})"));
    }
    match kind {
        4 => b.push(format!("vm_c.z < vm_t.get_depth({lod})")),
        7 => b.push("vm_a < vm_t.get_array_size()".into()),
        _ => {}
    }
    b
}

fn is_handle_call(name: &str) -> bool {
    matches!(
        name,
        "dx.op.createHandle"
            | "dx.op.createHandleFromBinding"
            | "dx.op.createHandleFromHeap"
            | "dx.op.annotateHandle"
    )
}
