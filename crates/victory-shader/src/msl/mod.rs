//! Direct MSL for translated compute programs (M4 stages D1 and D2): the
//! [`crate::emit`] module that the DXIL path writes, printed as Metal Shading
//! Language instead, so Metal compiles it without DXIL and Metal Shader
//! Converter (MSC) in between.
//!
//! * **What is printed.** The same SSA module and CFG that `emit::lower` built from
//!   the RDNA2 program (`emit::bitcode::Module`). All guest semantics (EXEC
//!   guards, wave forms, legacy multiply, guest addressing) live above that
//!   module, so this printer inherits them unchanged and adds none of its own.
//! * **The ABI is MSC's.** The kernel declares exactly the three buffers MetalVI
//!   binds for a title compute dispatch: the view heap at `buffer(0)`, the
//!   sampler heap at `buffer(1)` and the top-level argument buffer at
//!   `buffer(2)`. A view is a 24-byte `IRDescriptorTableEntry`. Root parameters
//!   are read at the byte offsets MSC reported for the same root signature
//!   ([`Kernel::source`] takes them as [`Location`]s), so the submit and
//!   descriptor code binds a direct kernel exactly as an MSC one.
//! * **Constant buffers use the `constant` address space.** User data, root
//!   CBVs and heap CBVs are read through `constant` pointers; raw and
//!   structured views through `device` ones.
//! * **Fallback.** Anything outside the printed subset returns [`Unsupported`].
//!   Its caller then keeps the DXIL + MSC pipeline. The printer never changes
//!   the module, the DXIL or a cache key: it runs only inside [`capture`],
//!   which the GPU backend enables only under `VICTORY_SHADER_DIRECT_MSL=1`.
//! * **Math mode.** Safe by default ([`MathMode::Safe`]). The GPU backend asks for
//!   [`MathMode::Fast`] only under `VICTORY_SHADER_DIRECT_MSL_FAST_MATH=1`; the mode is in
//!   the source, so it is in the backend's `.vmsl` and archive keys, not the translator's.
//! * **16-bit floats stay `half`.** A module's `f16` values print as `half`, and their
//!   arithmetic, compares, `fma`, `fabs`/`saturate`/`fmin`/`fmax` and transcendentals take
//!   the `half` overloads (unprefixed; `metal::fast::*` is for `float`). Nothing widens to
//!   `float` but `legacyF16ToF32`, whose result is a `float`.
//!
//! Printed subset:
//! * 32-bit integer and float arithmetic, compares, selects, casts and
//!   bitcasts (16-bit `half`/`ushort` where the module has them);
//! * structured control flow from any reducible CFG (loops, multi-level exits
//!   and phis); a kernel nested too deep for that prints as a state machine that keeps the
//!   SIMD group's lanes together where the structured form joins them;
//! * group-shared memory (loads, stores and atomics) and barriers, and the memory fences of
//!   a barrier without a group sync as `atomic_thread_fence` (sequentially consistent; MSL
//!   3.2, or the builtin it wraps before 3.2);
//! * user data, root CBV/SRV/UAV and heap views: `cbufferLoadLegacy`,
//!   `rawBufferLoad`/`Store`, raw and typed `bufferLoad`/`Store`,
//!   `atomicBinOp`/`atomicCompareExchange` on raw buffers, `getDimensions`;
//! * heap `Texture1D`, `Texture2D`, `Texture2DArray` and `Texture3D` loads and stores (SRV
//!   and UAV), their `int`/`uint` UAVs' atomics as Metal texture atomics, and
//!   `getDimensions` of those and of `TextureCube`. A `Texture1D` is the height-one 2D
//!   texture the host makes of it (as for MSC): row 0 of a `texture2d`;
//! * sampling of heap `Texture1D`, `Texture2D`, `Texture2DArray`, `Texture3D` and
//!   `TextureCube` views
//!   with heap or static samplers: `sampleLevel`, `sampleGrad`, `sampleCmpLevelZero`,
//!   `textureGather` and `textureGatherCmp` (no 3D gathers, as in D3D). A sampler's LOD
//!   bias (its entry's metadata) is added where MSC adds it: to `sampleLevel`, not to
//!   `sampleGrad` or `sampleCmpLevelZero` (the module scales gradients itself where the
//!   host leaves the bias out). Texel offsets print when they are constants in D3D's
//!   immediate range (-8..=7);
//! * wave ops as `simd_*` and `quad_*`, and thread and group IDs;
//! * the `unary`/`binary`/`tertiary`/`dot` math and bit families.
//!
//! Not printed in a kernel (the program stays on MSC): implicit-LOD sampling, `sampleBias`,
//! `sampleCmp` and `calculateLOD` (pixel-only in the lowering), computed or out-of-range
//! texel offsets, 1D arrays, MSAA and cube-array textures, root (non-heap) texture views,
//! 64-bit math and doubles, ray queries, and the vertex, mesh, amplification and geometry
//! stages.
//!
//! Pixel programs ([`fragment`], `VICTORY_SHADER_DIRECT_MSL_PS=1` on the GPU side) print
//! the same subset as a `fragment` function, plus their signature (`loadInput`,
//! `storeOutput`), `discard`, `isHelperLane`, and `sample`/`sampleBias` with implicit LOD;
//! no group-shared memory, barriers or thread IDs. Linkage with MSC's vertex and mesh
//! functions is by Metal's `user(...)` names, checked per pair ([`Fragment::links_with`]).

mod abi;
mod agx_uniform;
mod agx_vec_ballot;
mod bounds_v2;
mod bounds_v3;
mod cfg;
mod fragment;
#[cfg(test)]
mod fragment_tests;
mod fast_bounds;
mod lean;
#[cfg(test)]
mod lean_tests;
mod ops;
pub mod rays;
mod tex_read;
#[cfg(test)]
mod rdna_tests;
#[cfg(test)]
mod tests;

use std::cell::{Cell, RefCell};
use std::fmt;

use crate::emit::bitcode::Module;

pub use fragment::{
    DiscardArms, Fragment, OfferedFragment, Varying, capture_fragments, fragment_for, producer_varyings,
    take_discard_arms, with_discard_return, with_fragment_addr, with_fragment_agx_fp16_sat,
    with_fragment_agx_uniform, with_fragment_agx_vec_ballot, with_fragment_bool_fold,
    with_fragment_bounds_v2, with_fragment_bounds_v3, with_fragment_fast_bounds,
    with_fragment_lean, with_fragment_ps_opt_v1, with_fragment_tex_read,
    with_fragment_typed_buf_cse,
    with_fragment_wave_first,
};
pub(crate) use crate::emit::printer_hook::reprint;
#[cfg(test)]
pub(crate) use crate::emit::printer_hook::{PixelStage, offer, offer_fragment};

/// The text of the 64-bit narrowing (`narrow.rs`, `crate::NARROW64_PATH`), which only the
/// `narrow64` form's keys hash (W12-201b).
pub const NARROW64_SOURCE: &str = include_str!("narrow.rs");

/// The text of the lean form (`lean.rs`, `crate::LEAN_PATH`), which only the lean form's keys
/// hash ([`Options::lean`], W12-227).
pub const LEAN_SOURCE: &str = include_str!("lean.rs");

pub use lean::lever_on as lean_lever_on;

/// The text of the fast-bounds form (`fast_bounds.rs`, `crate::FAST_BOUNDS_PATH`), which only the
/// fast-bounds form's keys hash ([`Options::fast_bounds`], W12-242).
pub const FAST_BOUNDS_SOURCE: &str = include_str!("fast_bounds.rs");

pub use fast_bounds::{lever_on as fast_bounds_lever_on, ragged as fast_bounds_ragged};

/// The text of the bounds-v2 pass (`bounds_v2.rs`, `crate::BOUNDS_V2_PATH`), which only the
/// bounds-v2 form's keys hash ([`Options::bounds_v2`], W12-250).
pub const BOUNDS_V2_SOURCE: &str = include_str!("bounds_v2.rs");

pub use bounds_v2::lever_on as bounds_v2_lever_on;

/// The text of the bounds-v3 pass (`bounds_v3.rs`, `crate::BOUNDS_V3_PATH`), which only the
/// bounds-v3 form's keys hash ([`Options::bounds_v3`], W12-316).
pub const BOUNDS_V3_SOURCE: &str = include_str!("bounds_v3.rs");

pub use bounds_v3::lever_on as bounds_v3_lever_on;

/// The text of the SRV `texture.read` optimization (`tex_read.rs`, `crate::TEX_READ_PATH`),
/// which only keys with `VICTORY_SHADER_DMSL_TEX_READ_OPT` enabled hash (W12-255).
pub const TEX_READ_SOURCE: &str = include_str!("tex_read.rs");

pub use tex_read::{
    TexReadOpt, VENTRY_TEX_OOB_SAFE_RGB, VENTRY_TEX_OOB_SAFE_RGBA, lever_mode as tex_read_opt_mode,
};

/// The text of the dead-bool / redundant copy folding pass (`bool_fold.rs`,
/// `crate::BOOL_FOLD_PATH`), which only the `bool_fold` form's keys hash
/// ([`Options::bool_fold`], W12-265).
pub const BOOL_FOLD_SOURCE: &str = include_str!("bool_fold.rs");

/// The text of the AGX uniform-base helpers (`agx_uniform.rs`, `crate::AGX_UNIFORM_PATH`),
/// which only the `agx_uniform` form's keys hash ([`Options::agx_uniform`], W12-284).
pub const AGX_UNIFORM_SOURCE: &str = include_str!("agx_uniform.rs");

/// The text of the AGX vector/ballot/atomic optimizations (`agx_vec_ballot.rs`,
/// `crate::AGX_VEC_BALLOT_PATH`), which only keys with [`Options::agx_vec_ballot`] on hash (W12-294).
pub const AGX_VEC_BALLOT_SOURCE: &str = include_str!("agx_vec_ballot.rs");

pub use agx_vec_ballot::{AgxVecBallotOpt, lever_key_for as agx_vec_ballot_key_for};

/// The kernel (or fragment) function's name in [`Kernel::source`] and [`Fragment::source`].
pub const ENTRY: &str = "vm_main";

/// The longest source Metal compiles from text in a run: `MTLCompilerService` was killed
/// (`XPC_ERROR_CONNECTION_INTERRUPTED`) on 50–171 MB sources, and a module this large compiles
/// for minutes even when it survives. A longer one runs only from a precompiled library.
pub const LIVE_SOURCE_BYTES: usize = 8 << 20;

/// The longest source the printer writes at all ([`Options::source_limit`] for compute): one
/// past [`LIVE_SOURCE_BYTES`] is kept for an offline compile to AIR (`.dmsl.metallib`).
pub const MAX_OFFLINE_SOURCE_BYTES: usize = 32 << 20;

/// The refusal of [`kernel_for`] when no reprint finished as the DXIL asked for. It says
/// nothing about the program (another translation's switches or budget form), so a host does
/// not keep it as the program's answer.
pub const NOT_WRITTEN: &str = "no compute module was written as this DXIL";

/// How a kernel addresses raw and structured buffer views.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Addr {
    /// Byte offsets are `ulong`: `index * stride + element + 4k` is exact.
    #[default]
    Wide,
    /// Byte offsets are `uint` (`VICTORY_SHADER_DIRECT_MSL_U32_ADDR=1` on the GPU side; AGX
    /// has no 64-bit integer ALU). A view's size is 32 bits, so an offset that does not fit 32
    /// bits is past it: the multiply (`mulhi`) and each addition (carry) turn such an offset
    /// into `0xffffffff`, which no bounds test passes. Heap and table views read exactly as
    /// [`Addr::Wide`]; an unbounded root view is addressed within its first 4 GiB.
    U32,
}

/// What a compute kernel is printed with ([`with_options`]). Pixel programs print with the
/// defaults but for their addressing, which [`with_fragment_addr`] sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    pub addr: Addr,
    /// The longest source [`print`] and [`Kernel::source`] write.
    pub source_limit: usize,
    /// Print a lifted traversal's ray query as a Metal `intersection_query` ([`rays`],
    /// `VICTORY_SHADER_RT_OPT=1`); off, a program with one is refused (it keeps MSC).
    pub rays: bool,
    /// Print a kernel's 64-bit integers built from 32-bit halves by those halves, and its
    /// ballots as one 32-lane word ([`narrow`](ops), `VICTORY_SHADER_DIRECT_MSL_CS=1`); off,
    /// every `i64` is a printed `ulong`.
    pub narrow64: bool,
    /// Print lean ([`lean`], `VICTORY_SHADER_DIRECT_MSL_LEAN=1` on the GPU side): variables
    /// declared in the scope they are live in, constant buffer reads without branches, one
    /// bounds branch per device vector read (texel loads are the plain form's). Off, the
    /// source is the plain printer's, byte for byte.
    pub lean: bool,
    /// Read constant buffer rows with fast bounds ([`fast_bounds`],
    /// `VICTORY_SHADER_DMSL_FAST_BOUNDS=1` on the GPU side): one test against the view's whole
    /// rows and one load per row, no per-dword tail. Off, the source is as without it, byte for
    /// byte.
    pub fast_bounds: bool,
    /// Lossless raw/root bounds collapse, single-`rem` vector helpers, base-offset coalescing and
    /// fragment descriptor caching ([`bounds_v2`], `VICTORY_SHADER_DMSL_BOUNDS_V2=1` on the GPU
    /// side). Off, the source is as without it, byte for byte.
    pub bounds_v2: bool,
    /// Lossless bounds v3: tail-free/aligned vector helpers, `KnownBits` + dominating guards +
    /// generalized VRL diamond collapse, loop-invariant/affine-IV range hoisting, and IEEE-safe
    /// `contract(on)` under `math_mode(safe)` ([`bounds_v3`], `VICTORY_SHADER_DMSL_BOUNDS_V3=1`,
    /// W12-316). Off, the source is byte for byte identical to before.
    pub bounds_v3: bool,
    /// Lossless SRV `texture.read` bounds-guard optimization ([`tex_read`],
    /// `VICTORY_SHADER_DMSL_TEX_READ_OPT` on the GPU side): `Hoist` (Tiers 1+2) or `Hw`
    /// (Tiers 1+2+3). Off, the source is as without it, byte for byte.
    pub tex_read: TexReadOpt,
    /// Fold dead/tautological `bool` masks, trivial copies, and single-use same-block `const bool`
    /// temps ([`bool_fold`], `VICTORY_SHADER_REMAT_V3=1|on|fold`, W12-265). Off, the source is as
    /// without it, byte for byte.
    pub bool_fold: bool,
    /// Typed-buffer block-local `(vm_t, vm_s, vm_w)` CSE and anticipatable diamond-head `vm_skip`
    /// caching (`VICTORY_SHADER_TYPED_BUF_CSE=1` or `on`, W12-266). Off, the source is as without
    /// it, byte for byte.
    pub typed_buf_cse: bool,
    /// Keep buffer base pointers in AGX `u0..u255` (`UReg64`) by replacing ternary pointer
    /// selects with value-guarded loads, folding constant CBV row offsets, and caching
    /// constant-index heap buffer reads in dominated blocks (`agx_uniform.rs`,
    /// `VICTORY_SHADER_AGX_SPILL_UNIFORM=1|uniform`, W12-284). Off, the source is byte for
    /// byte identical to before.
    pub agx_uniform: bool,
    /// Apple AGX G15 16-bit packing / exact `fma(half)` / free `.abs`/`.neg` (`fp16`) and
    /// free `.sat` clamp fold (`sat`) (`VICTORY_SHADER_AGX_FP16_SAT_OPT`). Off, the source is
    /// as without it, byte for byte.
    pub agx_fp16_sat: crate::emit::AgxFp16SatOpt,
    /// Apple AGX vector-load (`vm_ld3`/`vm_st3`), 32-bit ballot / `simd_prefix_exclusive_sum`,
    /// and runtime-guarded SIMD-coalesced uniform `atomic_fetch_add` (`agx_vec_ballot`,
    /// `VICTORY_SHADER_AGX_VEC_BALLOT_OPT`, W12-294). Off, the source is byte for byte as before.
    pub agx_vec_ballot: AgxVecBallotOpt,
}

impl Options {
    pub const DEFAULT: Self = Self {
        addr: Addr::Wide,
        source_limit: LIVE_SOURCE_BYTES,
        rays: false,
        narrow64: false,
        lean: false,
        fast_bounds: false,
        bounds_v2: false,
        bounds_v3: false,
        tex_read: TexReadOpt::Off,
        bool_fold: false,
        typed_buf_cse: false,
        agx_uniform: false,
        agx_fp16_sat: crate::emit::AgxFp16SatOpt::Off,
        agx_vec_ballot: AgxVecBallotOpt::Off,
    };
}

impl Default for Options {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Why a module has no direct MSL: the first construct outside the printed subset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unsupported(pub String);

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "direct MSL: {}", self.0)
    }
}

impl std::error::Error for Unsupported {}

pub(crate) fn unsupported<T>(why: impl Into<String>) -> Result<T, Unsupported> {
    Err(Unsupported(why.into()))
}

/// A root binding a kernel reads; [`Kernel::source`] resolves it to a top-level offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Root {
    /// The user-data root constants (`b0, space0`).
    UserData,
    /// Root parameter `n` as a CBV.
    Cbv(u8),
    /// Root parameter `n` as an SRV (a root descriptor or a one-entry table).
    Srv(u8),
    /// Root parameter `n` as a UAV (a root descriptor or a one-entry table).
    Uav(u8),
    /// The root signature's static samplers (`s<n>, space0`): a table of sampler entries.
    StaticSamplers,
}

/// What sits at one place of the top-level argument buffer. The GPU backend builds the list
/// from its own root layout and MSC's offsets (the root parameters' order).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Binding {
    /// The user-data dwords.
    UserData,
    /// A root descriptor: the buffer's GPU address, unbounded.
    RootCbv(u8),
    RootSrv(u8),
    RootUav(u8),
    /// A one-entry table: the GPU address of the view's descriptor entry.
    TableSrv(u8),
    TableUav(u8),
    /// The static samplers' table: the GPU address of its first sampler entry (the
    /// top-level entry right after the root parameters, `metal_static_samplers`).
    StaticSamplers,
}

/// A root parameter's byte offset in the top-level argument buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Location {
    pub binding: Binding,
    pub offset: u32,
}

/// A compute program printed as MSL, before its root parameters' offsets are known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Kernel {
    /// The thread group the program declares (what MSC reflects as its threadgroup).
    pub threads: [u32; 3],
    /// The root bindings it reads, sorted.
    roots: Vec<Root>,
    /// Everything after the ABI defines: constant tables and the kernel.
    body: String,
    /// What it was printed with: the addressing its body and prelude share, and the limit
    /// its whole source keeps.
    options: Options,
}

/// The floating-point mode a [`Kernel::source`] or [`Fragment::source`] asks Metal for, by pragma.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MathMode {
    /// Safe IEEE arithmetic, as MSC's AIR: `math_mode(safe)` with `contract(off)` by default (a
    /// guest `fma` is an explicit `fma`, and a multiply then an add stays two roundings). Under
    /// opt-in `Options::bounds_v3` ([`MathMode::pragmas_for(true)`], W12-316 Lever 2C), this mode
    /// keeps `math_mode(safe)` (preserving NaN, infinity, and signed-zero semantics) while enabling
    /// `contract(on)` so AGX can fuse multiply-add into `ffma`. The `math_mode` pragma is MSL 3.2;
    /// before it Metal ignores the pragma and compiles with its default fast math, so a safe source
    /// is an `#error` there ([`SAFE_NEEDS_MSL_3_2`]) and the program keeps MSC's pipeline.
    #[default]
    Safe,
    /// `math_mode(fast)` and `contract(on)`: Metal may fuse a multiply and an add, reassociate,
    /// and assume no NaN, infinity or signed zero. NOT EXACT: a guest program that produces or
    /// tests those (legacy `0 × inf`, NaN guards by compare) may change result. The NaN and
    /// class tests the printer emits read bits, so they survive; arithmetic around them may not.
    Fast,
}

macro_rules! safe_needs_msl_3_2 {
    () => {
        "#if __METAL_VERSION__ < 320\n#error \"math_mode(safe) needs MSL 3.2\"\n#endif\n"
    };
}

/// The guard that opens [`MathMode::Safe`]'s pragmas: a source compiled before MSL 3.2, whose
/// compiler ignores `math_mode(safe)` (Metal's default is fast math), does not compile.
pub const SAFE_NEEDS_MSL_3_2: &str = safe_needs_msl_3_2!();

impl MathMode {
    /// The `#pragma METAL fp` lines of this mode, each ending in a newline (a safe source
    /// first refuses MSL before 3.2, [`SAFE_NEEDS_MSL_3_2`]).
    pub fn pragmas(self) -> &'static str {
        self.pragmas_for(false)
    }

    /// The `#pragma METAL fp` lines of this mode; with `contract_on`, [`MathMode::Safe`]
    /// keeps `math_mode(safe)` (and the MSL 3.2 `#error` guard) while enabling `contract(on)`
    /// for AGX `ffma` fusion (W12-316 Lever 2C).
    pub fn pragmas_for(self, contract_on: bool) -> &'static str {
        match (self, contract_on) {
            (MathMode::Safe, false) => concat!(
                safe_needs_msl_3_2!(),
                "#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\n"
            ),
            (MathMode::Safe, true) => concat!(
                safe_needs_msl_3_2!(),
                "#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(on)\n"
            ),
            (MathMode::Fast, _) => "#pragma METAL fp math_mode(fast)\n#pragma METAL fp contract(on)\n",
        }
    }
}

impl Kernel {
    pub fn roots(&self) -> &[Root] {
        &self.roots
    }

    /// The complete MSL source in `math` mode, with the kernel [`ENTRY`]. `layout` gives the
    /// top-level offsets; `Err` if a root binding the kernel reads is not in it.
    pub fn source(&self, layout: &[Location], math: MathMode) -> Result<String, Unsupported> {
        abi::source_with(&self.roots, &self.body, layout, math, self.options)
    }

    /// What it was printed with ([`with_options`]).
    pub fn options(&self) -> Options {
        self.options
    }
}

/// Prints a finished compute module (see the module notes) with this thread's
/// [`with_options`]. `threads` is the thread group the host launches; `wave` the wave size
/// the module requires of the host, if any.
pub(crate) fn print(
    m: &Module,
    threads: [u32; 3],
    wave: Option<u32>,
) -> Result<Kernel, Unsupported> {
    if let Some(w) = wave
        && w != 32
    {
        return unsupported(format!("wave size {w} (Apple SIMD groups are 32 lanes)"));
    }
    let options = OPTIONS.get();
    let (roots, body) = ops::print(m, threads, options)?;
    Ok(Kernel {
        threads,
        roots,
        body,
        options,
    })
}

/// Runs `f` with compute kernels printed with `options` on this thread ([`print`], and so
/// [`capture`] and [`kernel_for`]).
pub fn with_options<R>(options: Options, f: impl FnOnce() -> R) -> R {
    struct Restore(Options);
    impl Drop for Restore {
        fn drop(&mut self) {
            OPTIONS.set(self.0);
        }
    }
    let _restore = Restore(OPTIONS.replace(options));
    f()
}

/// A compute module printed while [`capture`] ran: the DXIL container it was written as,
/// and the kernel (or why there is none).
pub type Offered = (Vec<u8>, Result<Kernel, Unsupported>);

thread_local! {
    static OFFERED: RefCell<Vec<Offered>> = const { RefCell::new(Vec::new()) };
    static OPTIONS: Cell<Options> = const { Cell::new(Options::DEFAULT) };
}

/// Prints a compute module the emitter finished while [`capture`] runs
/// ([`crate::emit::printer_hook::offer`]).
fn record(container: &[u8], m: &Module, threads: [u32; 3], wave: Option<u32>) {
    let kernel = print(m, threads, wave);
    OFFERED.with_borrow_mut(|o| o.push((container.to_vec(), kernel)));
}

/// Runs `f` (a translation) with the printer on for this thread. Gives `f`'s result and every
/// compute module finished meanwhile, in order (a translation may finish several forms).
pub fn capture<R>(f: impl FnOnce() -> R) -> (R, Vec<Offered>) {
    struct Restore(Vec<Offered>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let outer = std::mem::take(&mut self.0);
            OFFERED.with_borrow_mut(|o| *o = outer);
        }
    }
    let _restore = Restore(OFFERED.with_borrow_mut(std::mem::take));
    let result = crate::emit::printer_hook::with_compute_printer(record, f);
    let offered = OFFERED.with_borrow_mut(std::mem::take);
    (result, offered)
}

/// [`kernel_for_program`] parsing the container's program again.
pub fn kernel_for(container: &[u8], dxil: &[u8]) -> Result<Kernel, Unsupported> {
    kernel_for_program(container, None, dxil)
}

/// The direct kernel of the compute program in `container` whose DXIL translation is `dxil`
/// (the [`crate::emit::HostShader::dxil`] the MSC path converts). The container is
/// translated again with the printer on, as a reprint (counted by none of the translator's
/// diagnostics, see [`reprinting`]), as a host translates a compute program: from `native`
/// (its [`crate::emit::container_program`], when the caller has it) with no integer targets
/// and no pixel mask, under the caller's container settings.
///
/// A host may hold either form of the budget ([`crate::budget`]): a degraded translation
/// (its own ran past the budget) or a full one (made without a budget, offline) that a
/// reprint under the budget degrades. When the reprint does not finish as `dxil`, it runs
/// once more in the other form, with no deadline: the full one after a degraded or stopped
/// reprint, then (stopped) the degraded one too. `Err` when neither finished as exactly
/// that DXIL ([`NOT_WRITTEN`]) or the printer refused it.
pub fn kernel_for_program(
    container: &[u8],
    native: Option<&crate::NativeProgram>,
    dxil: &[u8],
) -> Result<Kernel, Unsupported> {
    let reprinted = || {
        let ((), offered) = capture(|| {
            reprint(|| {
                let _ = crate::emit::with_pixel_mask(false, || match native {
                    Some(native) => crate::emit::translate_program(container, native, 0),
                    None => crate::emit::translate(container),
                });
            })
        });
        offered.into_iter().rev().find(|(c, _)| c == dxil).map(|(_, k)| k)
    };
    let (found, seen) = crate::budget::observe(reprinted);
    if let Some(kernel) = found {
        return kernel;
    }
    // A reprint the budget degraded or stopped (past it twice) says nothing of a full one:
    // the full form first. A stopped reprint says nothing of a degraded one either.
    let forms: &[bool] = match (seen.stopped, seen.degraded) {
        (true, _) => &[false, true],
        (false, true) => &[false],
        (false, false) => &[true],
    };
    forms
        .iter()
        .find_map(|&degraded| crate::budget::with_form(degraded, reprinted))
        .unwrap_or_else(|| unsupported(NOT_WRITTEN))
}
