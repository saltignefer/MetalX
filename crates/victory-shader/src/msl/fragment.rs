//! Direct MSL for translated pixel programs (Veha 4 phase 2): the same printer as compute
//! ([`super::ops`]) with a `fragment` entry whose inputs and outputs link with the vertex
//! or mesh function Metal Shader Converter (MSC) made of the pipeline's other stage.
//!
//! **The linkage is Metal's, by name.** MSC names every non-system varying it writes
//! (`air.vertex_output`, `air.mesh_vertex_data`) and every one it reads
//! (`air.fragment_input`) `user(<semantic in lower case><semantic index>)`: `TEXCOORD3`
//! is `user(texcoord3)`. Its type is the element's component type with as many components
//! as the element's signature mask has (`float2`, `uint`, `float4`). Position is
//! `[[position]]` (`float4`, centre, no perspective), the front face `[[front_facing]]`.
//! Colour targets are `[[color(n)]]` of four components (`float4`/`uint4`/`int4`), depth
//! `[[depth(any)]]`. The three bound buffers are compute's: the view heap at `buffer(0)`,
//! the sampler heap at `buffer(1)`, the top-level argument buffer at `buffer(2)` (MSC's
//! `res_desc_heap_ab`, `smp_desc_heap_ab`, `top_level_global_ab`).
//!
//! MSC marks its own fragment functions `agx.allow_mismatched_component_counts`; a source
//! fragment function has no such flag, so Metal refuses a pipeline whose fragment input has
//! another type than the producer's output of that name, or that the producer does not
//! write. [`Fragment::links_with`] checks that before Metal sees the pair, against the
//! producer's output signature ([`producer_varyings`]).
//!
//! Printed inputs: arbitrary varyings (any DXIL interpolation mode Metal names, integers
//! flat), `SV_Position` (centre, no perspective), `SV_IsFrontFace` (bool, loaded as i1 or i32),
//! `SV_SampleIndex` and `SV_Barycentrics` of centre, perspective interpolation (MSC's
//! fragment reads it as `air.barycentric_coord, air.center, air.perspective`, channel for
//! channel; no producer writes it). It is printed as a bare `float3 [[barycentric_coord]]`
//! argument, whose default sampling is that centre perspective. Sampling qualifiers belong
//! to `[[stage_in]]` members: with `center_perspective` on the argument too, every
//! barycentric fragment of the wave9-3 seed failed `newLibraryWithSource`.
//! An `SV_ClipDistance` input is accepted only unread, and then not declared: MSC's mesh
//! functions declare a `user(sv_clipdistance<n>)` output but write only `[[clip_distance]]`, so what a read sees on MSC is undefined. Printed outputs:
//! `SV_Target0..7` and `SV_Depth`. Everything else (barycentrics of another interpolation
//! mode, primitive ID, cull distances, coverage, conservative depth, stencil reference,
//! attributes at a vertex) is refused, and so is dual-source blending:
//! the program stays on MSC. Conservative depth stays there because a depth past its bound
//! is undefined in Metal's `depth(less)`/`depth(greater)` and is not known to be in D3D;
//! an `SV_Coverage` output because `[[sample_mask]]` starts at zero in the output struct
//! (a path that writes none would kill the pixel). So are programs reading rasterizer-ordered
//! views (no `[[raster_order_group]]`), and console wave64 programs with a wave op whose
//! result depends on the wave's width (`ops::wave_size_dependent`: the printer's wave ops
//! are 32 lanes wide). A wave64 program without one (arithmetic, loads, samples, quad ops,
//! control flow) prints as a wave32 one does: its every value is the lane's own or its
//! quad's. The GPU backend asks for wave64 programs only under its own opt-in switch.
//!
//! A program the emitter marked `EARLY_DEPTH_STENCIL` gets `[[early_fragment_tests]]`, as
//! MSC's fragment does; with a depth output it stays on MSC (Metal refuses the pair).
//!
//! Buffer views are addressed with [`Addr::Wide`] offsets unless [`with_fragment_addr`] asks
//! for [`Addr::U32`] (the GPU backend's `VICTORY_SHADER_DIRECT_MSL_PS_U32_ADDR=1`): the
//! compute printer's 32-bit offsets, whose bounds tests and loads need no 64-bit integer ALU.

use std::cell::{Cell, RefCell};
use std::fmt::Write;

use super::{Addr, Location, Options, Root, Unsupported, unsupported};
use crate::emit::bitcode::Module;
use crate::emit::container::SigElement;
use crate::emit::printer_hook::PixelStage;

/// One input the fragment reads or one output it writes, as the printer addresses it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Slot {
    /// A varying: the member `v<id>` of the `[[stage_in]]` struct, `cols` `scalar`s.
    Varying { cols: u8, scalar: &'static str },
    /// `float4 vm_pos [[position]]`.
    Position,
    /// `bool vm_ff [[front_facing]]`.
    FrontFace,
    /// `uint vm_sid [[sample_id]]`.
    SampleId,
    /// `float3 vm_bary [[barycentric_coord]]` (centre perspective, Metal's default).
    Barycentrics,
    /// An `SV_ClipDistance` element: not declared, and refused when loaded.
    ClipDistance,
    /// `SV_Target<n>`: the member `c<n>` of the output struct, of four `scalar`s.
    Color { n: u32, scalar: &'static str },
    /// `SV_Depth`: the member `depth` (`[[depth(any)]]`).
    Depth,
    /// `SV_DepthLessEqual`: the member `depth` (`[[depth(less)]]`, Part 3C under `VICTORY_SHADER_PS_OPT_V1`).
    DepthLess,
    /// `SV_DepthGreaterEqual`: the member `depth` (`[[depth(greater)]]`, Part 3C under `VICTORY_SHADER_PS_OPT_V1`).
    DepthGreater,
    /// `SV_Coverage`: the member `sample_mask` (`[[sample_mask]]`, Part 3C under `VICTORY_SHADER_PS_OPT_V1`).
    Coverage,
}

/// The fragment's inputs and outputs by DXIL signature element ID.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Io {
    pub inputs: Vec<Slot>,
    pub outputs: Vec<Slot>,
    /// The `[[stage_in]]` members, in input order.
    stage_in: String,
    /// The output struct's members.
    out: String,
    /// The entry's extra arguments (system values).
    args: String,
    /// `[[early_fragment_tests]]` on the entry.
    early: bool,
}

impl Io {
    pub(super) fn has_outputs(&self) -> bool {
        !self.outputs.is_empty()
    }
}

/// A varying as both sides of the linkage name it: the `user(...)` name and its MSL type.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Varying {
    pub name: String,
    pub ty: String,
}

fn scalar(comp: u8) -> Option<&'static str> {
    match comp {
        9 => Some("float"),
        5 => Some("uint"),
        4 => Some("int"),
        _ => None,
    }
}

fn vector(scalar: &str, cols: u8) -> String {
    if cols == 1 {
        scalar.to_string()
    } else {
        format!("{scalar}{cols}")
    }
}

/// MSC's `user(...)` name of a varying: the semantic in lower case, then its index.
pub(super) fn user_name(e: &SigElement) -> Result<String, Unsupported> {
    if e.name.is_empty() || !e.name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return unsupported(format!("semantic name {:?}", e.name));
    }
    Ok(format!("{}{}", e.name.to_ascii_lowercase(), e.index))
}

/// The Metal sampling qualifier of a varying's DXIL interpolation mode.
pub(super) fn qualifier(interp: u8, comp: u8) -> Result<&'static str, Unsupported> {
    let q = match interp {
        1 => "flat",
        2 => "center_perspective",
        3 => "centroid_perspective",
        4 => "center_no_perspective",
        5 => "centroid_no_perspective",
        6 => "sample_perspective",
        7 => "sample_no_perspective",
        mode => return unsupported(format!("interpolation mode {mode}")),
    };
    if comp != 9 && q != "flat" {
        return unsupported("an interpolated integer input");
    }
    Ok(q)
}

/// The slots and declarations of a pixel program's signature (`inputs` and `outputs` in
/// their DXIL element order, as the emitter declared them).
pub(super) fn io(inputs: &[SigElement], outputs: &[SigElement]) -> Result<(Io, Vec<Varying>), Unsupported> {
    let mut io = Io::default();
    let mut varyings = Vec::new();
    let (mut pos, mut ff, mut sid, mut bary) = (false, false, false, false);
    let ext_outputs = FRAGMENT_PS_OPT_V1.get();
    let has_conservative_depth =
        ext_outputs && outputs.iter().any(|e| matches!(e.kind, 18 | 19));
    for (id, e) in inputs.iter().enumerate() {
        let slot = match e.kind {
            0 => {
                let Some(s) = scalar(e.comp) else {
                    return unsupported(format!("input {} of component type {}", e.name, e.comp));
                };
                if !(1..=4).contains(&e.cols) {
                    return unsupported(format!("input {} of {} components", e.name, e.cols));
                }
                let name = user_name(e)?;
                let ty = vector(s, e.cols);
                let q = qualifier(e.interp, e.comp)?;
                let _ = writeln!(io.stage_in, "    {ty} v{id} [[user({name}), {q}]];");
                varyings.push(Varying { name, ty });
                Slot::Varying { cols: e.cols, scalar: s }
            }
            3 => {
                if e.interp != 4 && !(has_conservative_depth && e.interp == 5) {
                    return unsupported(format!("SV_Position with interpolation mode {}", e.interp));
                }
                pos = true;
                Slot::Position
            }
            13 => {
                ff = true;
                Slot::FrontFace
            }
            12 => {
                sid = true;
                Slot::SampleId
            }
            // Only the mode of every console element and of MSC's AIR seen so far.
            28 if e.interp != 2 => {
                return unsupported(format!("SV_Barycentrics with interpolation mode {}", e.interp));
            }
            28 if bary => return unsupported("two SV_Barycentrics inputs"),
            28 if (e.comp, e.col, e.cols) != (9, 0, 3) => {
                return unsupported("SV_Barycentrics other than float3 at column 0");
            }
            28 => {
                bary = true;
                Slot::Barycentrics
            }
            6 => Slot::ClipDistance,
            kind => return unsupported(format!("pixel input {} of kind {kind}", e.name)),
        };
        io.inputs.push(slot);
    }
    let mut depth = false;
    let mut coverage = false;
    for e in outputs {
        let slot = match e.kind {
            16 => {
                let Some(s) = scalar(e.comp) else {
                    return unsupported(format!("SV_Target{} of component type {}", e.index, e.comp));
                };
                if e.index >= 8 {
                    return unsupported(format!("SV_Target{}", e.index));
                }
                let _ = writeln!(io.out, "    {s}4 c{} [[color({})]];", e.index, e.index);
                Slot::Color { n: e.index, scalar: s }
            }
            17 if !depth && e.comp == 9 => {
                depth = true;
                io.out.push_str("    float depth [[depth(any)]];\n");
                Slot::Depth
            }
            18 if ext_outputs && !depth && e.comp == 9 => {
                depth = true;
                io.out.push_str("    float depth [[depth(less)]];\n");
                Slot::DepthLess
            }
            19 if ext_outputs && !depth && e.comp == 9 => {
                depth = true;
                io.out.push_str("    float depth [[depth(greater)]];\n");
                Slot::DepthGreater
            }
            14 if ext_outputs && !coverage && e.comp == 5 => {
                coverage = true;
                io.out.push_str("    uint sample_mask [[sample_mask]];\n");
                Slot::Coverage
            }
            kind => return unsupported(format!("pixel output {} of kind {kind}", e.name)),
        };
        io.outputs.push(slot);
    }
    let conservative_depth = io
        .outputs
        .iter()
        .any(|o| matches!(o, Slot::DepthLess | Slot::DepthGreater));
    if pos || conservative_depth {
        io.args.push_str("    float4 vm_pos [[position]],\n");
    }
    if ff {
        io.args.push_str("    bool vm_ff [[front_facing]],\n");
    }
    if sid {
        io.args.push_str("    uint vm_sid [[sample_id]],\n");
    }
    if bary {
        io.args.push_str("    float3 vm_bary [[barycentric_coord]],\n");
    }
    varyings.sort();
    if varyings.windows(2).any(|w| w[0].name == w[1].name) {
        return unsupported("two inputs of one semantic");
    }
    Ok((io, varyings))
}

/// The `fragment` entry's head: structs, signature and output variable, after the program
/// scope tables. The body (declarations and code) follows; [`super::ops`] closes it.
pub(super) fn head(io: &Io) -> String {
    let mut s = String::new();
    let stage_in = !io.stage_in.is_empty();
    if stage_in {
        let _ = write!(s, "struct VmIn {{\n{}}};\n", io.stage_in);
    }
    if io.has_outputs() {
        let _ = write!(s, "struct VmOut {{\n{}}};\n", io.out);
    }
    let ret = if io.has_outputs() { "VmOut" } else { "void" };
    let early = if io.early { "[[early_fragment_tests]] " } else { "" };
    let _ = writeln!(s, "{early}fragment {ret} {}(", super::ENTRY);
    if stage_in {
        s.push_str("    VmIn vm_vary [[stage_in]],\n");
    }
    s.push_str(&io.args);
    s.push_str(concat!(
        "    constant uchar* res [[buffer(0)]],\n",
        "    constant uchar* smp [[buffer(1)]],\n",
        "    constant uchar* top [[buffer(2)]],\n",
        "    uint vm_lane [[thread_index_in_simdgroup]],\n",
        "    uint vm_lanes [[threads_per_simdgroup]])\n",
        "{\n",
    ));
    if io.has_outputs() {
        s.push_str("    VmOut vm_out = {};\n");
        if io.outputs.contains(&Slot::Coverage) {
            // Initialize to all-samples-covered so any path that does not write SV_Coverage
            // preserves rasterizer coverage instead of killing the pixel with 0.
            s.push_str("    vm_out.sample_mask = 0xffffffffu;\n");
        }
        if io
            .outputs
            .iter()
            .any(|o| matches!(o, Slot::DepthLess | Slot::DepthGreater))
        {
            // Initialize conservative depth to interpolated fragment depth so an unwritten path
            // never violates Metal 3.2 §5.7.1.2's [[depth(less)]]/[[depth(greater)]] bound.
            s.push_str("    vm_out.depth = vm_pos.z;\n");
        }
    }
    s
}

/// A pixel program printed as an MSL `fragment` function, before its root parameters'
/// offsets are known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fragment {
    /// The varyings it reads, sorted by name.
    varyings: Vec<Varying>,
    roots: Vec<Root>,
    body: String,
    /// How its buffer views are addressed: the prelude [`Fragment::source`] puts before `body`.
    addr: Addr,
    /// Printed lean ([`with_fragment_lean`]): the lean prelude goes before `body`.
    lean: bool,
    /// Printed with fast bounds ([`with_fragment_fast_bounds`]): the row helper goes before `body`.
    fast_bounds: bool,
    /// Printed with bounds v2 ([`with_fragment_bounds_v2`]): bounds-v2 helpers go before `body`.
    bounds_v2: bool,
    /// Printed with bounds v3 ([`with_fragment_bounds_v3`], W12-316).
    bounds_v3: bool,
    /// Printed with SRV `texture.read` optimization ([`with_fragment_tex_read`]).
    tex_read: super::TexReadOpt,
    /// Printed with bool/copy folding ([`with_fragment_bool_fold`], W12-265).
    bool_fold: bool,
    /// Printed with typed-buffer CSE ([`with_fragment_typed_buf_cse`], W12-266).
    typed_buf_cse: bool,
    /// Printed with AGX uniform-base helpers ([`with_fragment_agx_uniform`], W12-284).
    agx_uniform: bool,
    /// Printed with AGX vec/ballot/atomic optimizations ([`with_fragment_agx_vec_ballot`]).
    agx_vec_ballot: super::AgxVecBallotOpt,
}

impl Fragment {
    pub fn roots(&self) -> &[Root] {
        &self.roots
    }

    /// The varyings the fragment reads (what the producer must write, by name and type).
    pub fn varyings(&self) -> &[Varying] {
        &self.varyings
    }

    /// The complete MSL source in `math` mode, with the fragment function [`super::ENTRY`].
    /// As for [`super::Kernel::source`], the mode is in the source: the caller's archive key
    /// must hash it too.
    pub fn source(&self, layout: &[Location], math: super::MathMode) -> Result<String, Unsupported> {
        let options = Options {
            addr: self.addr,
            lean: self.lean,
            fast_bounds: self.fast_bounds,
            bounds_v2: self.bounds_v2,
            bounds_v3: self.bounds_v3,
            tex_read: self.tex_read,
            bool_fold: self.bool_fold,
            typed_buf_cse: self.typed_buf_cse,
            agx_uniform: self.agx_uniform,
            agx_vec_ballot: self.agx_vec_ballot,
            ..Options::DEFAULT
        };
        super::abi::source_with(&self.roots, &self.body, layout, math, options)
    }

    /// How its buffer views are addressed ([`with_fragment_addr`]).
    pub fn addr(&self) -> Addr {
        self.addr
    }

    /// `Ok` when every varying the fragment reads is one the producer writes, of the same
    /// type: the pair then links in Metal without MSC's mismatched-count allowance.
    pub fn links_with(&self, producer: &[Varying]) -> Result<(), Unsupported> {
        for v in &self.varyings {
            match producer.iter().find(|p| p.name == v.name) {
                Some(p) if p.ty == v.ty => {}
                Some(p) => {
                    return unsupported(format!(
                        "user({}) is {} in the fragment, {} in the producer",
                        v.name, v.ty, p.ty
                    ));
                }
                None => return unsupported(format!("user({}) is not written by the producer", v.name)),
            }
        }
        Ok(())
    }
}

/// The varyings a vertex or mesh program's DXIL container writes (its `OSG1` without the
/// system values), named and typed as MSC declares them.
pub fn producer_varyings(dxil: &[u8]) -> Result<Vec<Varying>, Unsupported> {
    use crate::dxbc::{Container, FourCC};
    let c = Container::parse(dxil).map_err(|e| Unsupported(format!("producer container: {e}")))?;
    let Some(part) = c.part(FourCC::OSG1) else {
        return Ok(Vec::new());
    };
    let elements = crate::emit::signature(part.data)
        .map_err(|e| Unsupported(format!("producer signature: {e}")))?;
    let mut out = Vec::new();
    for e in elements.iter().filter(|e| e.kind == 0) {
        let Some(s) = scalar(e.comp) else {
            return unsupported(format!("producer output {} of component type {}", e.name, e.comp));
        };
        out.push(Varying {
            name: user_name(e)?,
            ty: vector(s, e.cols),
        });
    }
    out.sort();
    Ok(out)
}

/// Prints a finished pixel module with its signature (see the module notes).
pub(crate) fn print(
    m: &Module,
    inputs: &[SigElement],
    outputs: &[SigElement],
    stage: PixelStage,
) -> Result<Fragment, Unsupported> {
    if let Some(w) = stage.wave
        && w != 32
    {
        return unsupported(format!("wave size {w} (Apple SIMD groups are 32 lanes)"));
    }
    if stage.guest_wave64 {
        let exempt = if FRAGMENT_WAVE_FIRST.get() {
            wave_first::uniform_first_reads(m)
        } else {
            Default::default()
        };
        if let Some(op) = super::ops::wave_size_dependent(m, &exempt) {
        return unsupported(format!(
            "a console wave64 pixel program with {op} (Apple SIMD groups are 32 lanes)"
            ));
        }
    }
    let (mut io, varyings) = io(inputs, outputs)?;
    if stage.early_depth {
        if io.outputs.iter().any(|o| matches!(o, Slot::Depth | Slot::DepthLess | Slot::DepthGreater)) {
            return unsupported("early depth and stencil tests with a depth output");
        }
        if io.outputs.contains(&Slot::Coverage) {
            return unsupported("early depth and stencil tests with a sample mask output");
        }
        io.early = true;
    }
    let addr = FRAGMENT_ADDR.get();
    let lean = FRAGMENT_LEAN.get();
    let fast_bounds = FRAGMENT_FAST_BOUNDS.get();
    let bounds_v2 = FRAGMENT_BOUNDS_V2.get();
    let bounds_v3 = FRAGMENT_BOUNDS_V3.get();
    let tex_read = FRAGMENT_TEX_READ.get();
    let bool_fold = FRAGMENT_BOOL_FOLD.get();
    let typed_buf_cse = FRAGMENT_TYPED_BUF_CSE.get();
    let agx_uniform = FRAGMENT_AGX_UNIFORM.get();
    let agx_fp16_sat = FRAGMENT_AGX_FP16_SAT.get();
    let agx_vec_ballot = FRAGMENT_AGX_VEC_BALLOT.get();
    let (roots, body) = super::ops::print_fragment(m, &io, addr, lean, fast_bounds, bounds_v2, bounds_v3, tex_read, bool_fold, typed_buf_cse, agx_uniform, agx_fp16_sat, agx_vec_ballot)?;
    Ok(Fragment {
        varyings,
        roots,
        body,
        addr,
        lean,
        fast_bounds,
        bounds_v2,
        bounds_v3,
        tex_read,
        bool_fold,
        typed_buf_cse,
        agx_uniform,
        agx_vec_ballot,
    })
}

/// A pixel module printed while [`capture_fragments`] ran: its DXIL container and the
/// fragment (or why there is none).
pub type OfferedFragment = (Vec<u8>, Result<Fragment, Unsupported>);

thread_local! {
    static OFFERED: RefCell<Vec<OfferedFragment>> = const { RefCell::new(Vec::new()) };
    static FRAGMENT_ADDR: Cell<Addr> = const { Cell::new(Addr::Wide) };
    static FRAGMENT_WAVE_FIRST: Cell<bool> = const { Cell::new(false) };
    static FRAGMENT_LEAN: Cell<bool> = const { Cell::new(false) };
    static FRAGMENT_FAST_BOUNDS: Cell<bool> = const { Cell::new(false) };
    static FRAGMENT_BOUNDS_V2: Cell<bool> = const { Cell::new(false) };
    static FRAGMENT_BOUNDS_V3: Cell<bool> = const { Cell::new(false) };
    static FRAGMENT_TEX_READ: Cell<super::TexReadOpt> = const { Cell::new(super::TexReadOpt::Off) };
    static FRAGMENT_BOOL_FOLD: Cell<bool> = const { Cell::new(false) };
    static FRAGMENT_TYPED_BUF_CSE: Cell<bool> = const { Cell::new(false) };
    static FRAGMENT_AGX_UNIFORM: Cell<bool> = const { Cell::new(false) };
    static FRAGMENT_AGX_FP16_SAT: Cell<crate::emit::AgxFp16SatOpt> =
        const { Cell::new(crate::emit::AgxFp16SatOpt::Off) };
    static FRAGMENT_AGX_VEC_BALLOT: Cell<super::AgxVecBallotOpt> = const { Cell::new(super::AgxVecBallotOpt::Off) };
    static FRAGMENT_PS_OPT_V1: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` with pixel programs accepting Part 3C conservative depth (`SV_DepthLessEqual`,
/// `SV_DepthGreaterEqual`) and `SV_Coverage` outputs on this thread when `on`
/// (`VICTORY_SHADER_PS_OPT_V1=1|on`, W12-317).
pub fn with_fragment_ps_opt_v1<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FRAGMENT_PS_OPT_V1.set(self.0);
        }
    }
    let _restore = Restore(FRAGMENT_PS_OPT_V1.replace(on));
    f()
}

/// Runs `f` with pixel programs printed with bounds v2 ([`Options::bounds_v2`]) on this thread
/// when `on` ([`print`], and so [`capture_fragments`] and [`fragment_for`]). The GPU backend's
/// `VICTORY_SHADER_DMSL_BOUNDS_V2=1`.
pub fn with_fragment_bounds_v2<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FRAGMENT_BOUNDS_V2.set(self.0);
        }
    }
    let _restore = Restore(FRAGMENT_BOUNDS_V2.replace(on));
    f()
}

/// Runs `f` with pixel programs printed with bounds v3 ([`Options::bounds_v3`], W12-316) on this
/// thread when `on` ([`print`], and so [`capture_fragments`] and [`fragment_for`]). The GPU
/// backend's `VICTORY_SHADER_DMSL_BOUNDS_V3=1`.
pub fn with_fragment_bounds_v3<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FRAGMENT_BOUNDS_V3.set(self.0);
        }
    }
    let _restore = Restore(FRAGMENT_BOUNDS_V3.replace(on));
    f()
}

/// Runs `f` with pixel programs using `mode` for SRV `texture.read` optimization
/// ([`Options::tex_read`]) on this thread ([`print`], [`capture_fragments`], [`fragment_for`]).
/// The GPU backend's `VICTORY_SHADER_DMSL_TEX_READ_OPT`.
pub fn with_fragment_tex_read<R>(mode: super::TexReadOpt, f: impl FnOnce() -> R) -> R {
    struct Restore(super::TexReadOpt);
    impl Drop for Restore {
        fn drop(&mut self) {
            FRAGMENT_TEX_READ.set(self.0);
        }
    }
    let _restore = Restore(FRAGMENT_TEX_READ.replace(mode));
    f()
}

/// Runs `f` with pixel programs folding dead bools and trivial copies ([`Options::bool_fold`])
/// on this thread when `on` ([`print`], and so [`capture_fragments`] and [`fragment_for`]).
/// The GPU backend's `VICTORY_SHADER_REMAT_V3=1|on|fold`.
pub fn with_fragment_bool_fold<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FRAGMENT_BOOL_FOLD.set(self.0);
        }
    }
    let _restore = Restore(FRAGMENT_BOOL_FOLD.replace(on));
    f()
}

/// Runs `f` with pixel programs using typed-buffer CSE ([`Options::typed_buf_cse`]) on this
/// thread when `on` (`VICTORY_SHADER_TYPED_BUF_CSE=1|on`, W12-266).
pub fn with_fragment_typed_buf_cse<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FRAGMENT_TYPED_BUF_CSE.set(self.0);
        }
    }
    let _restore = Restore(FRAGMENT_TYPED_BUF_CSE.replace(on));
    f()
}

/// Runs `f` with pixel programs using AGX uniform-base helpers ([`Options::agx_uniform`], W12-284)
/// on this thread when `on`.
pub fn with_fragment_agx_uniform<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FRAGMENT_AGX_UNIFORM.set(self.0);
        }
    }
    let _restore = Restore(FRAGMENT_AGX_UNIFORM.replace(on));
    f()
}

/// Runs `f` with pixel programs printed under `mode` ([`Options::agx_fp16_sat`]) on this thread.
pub fn with_fragment_agx_fp16_sat<R>(mode: crate::emit::AgxFp16SatOpt, f: impl FnOnce() -> R) -> R {
    struct Restore(crate::emit::AgxFp16SatOpt);
    impl Drop for Restore {
        fn drop(&mut self) {
            FRAGMENT_AGX_FP16_SAT.set(self.0);
        }
    }
    let _restore = Restore(FRAGMENT_AGX_FP16_SAT.replace(mode));
    f()
}

/// Runs `f` with pixel programs printed with [`Options::agx_vec_ballot`] set to `opt` on this
/// thread ([`print`], and so [`capture_fragments`] and [`fragment_for`]). The GPU backend's
/// `VICTORY_SHADER_AGX_VEC_BALLOT_OPT`.
pub fn with_fragment_agx_vec_ballot<R>(opt: super::AgxVecBallotOpt, f: impl FnOnce() -> R) -> R {
    struct Restore(super::AgxVecBallotOpt);
    impl Drop for Restore {
        fn drop(&mut self) {
            FRAGMENT_AGX_VEC_BALLOT.set(self.0);
        }
    }
    let _restore = Restore(FRAGMENT_AGX_VEC_BALLOT.replace(opt));
    f()
}

/// Runs `f` with pixel programs reading constant buffer rows with fast bounds
/// ([`Options::fast_bounds`]) on this thread when `on` ([`print`], and so [`capture_fragments`]
/// and [`fragment_for`]). The GPU backend's `VICTORY_SHADER_DMSL_FAST_BOUNDS=1`.
pub fn with_fragment_fast_bounds<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FRAGMENT_FAST_BOUNDS.set(self.0);
        }
    }
    let _restore = Restore(FRAGMENT_FAST_BOUNDS.replace(on));
    f()
}

/// Runs `f` with pixel programs printed lean ([`Options::lean`]) on this thread when `on`
/// ([`print`], and so [`capture_fragments`] and [`fragment_for`]). The GPU backend's
/// `VICTORY_SHADER_DIRECT_MSL_LEAN=1`.
pub fn with_fragment_lean<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FRAGMENT_LEAN.set(self.0);
        }
    }
    let _restore = Restore(FRAGMENT_LEAN.replace(on));
    f()
}

/// Runs `f` with console wave64 pixel programs printed on this thread despite first-lane reads
/// of operands proven the same in every lane ([`wave_first`]) when `on`; such a read
/// refuses the program otherwise. The GPU backend's `VICTORY_SHADER_DIRECT_MSL_PS_WF=1`.
pub fn with_fragment_wave_first<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FRAGMENT_WAVE_FIRST.set(self.0);
        }
    }
    let _restore = Restore(FRAGMENT_WAVE_FIRST.replace(on));
    f()
}

/// Runs `f` with pixel programs printed with `addr` buffer offsets on this thread ([`print`],
/// and so [`capture_fragments`] and [`fragment_for`]); [`Addr::Wide`] otherwise.
pub fn with_fragment_addr<R>(addr: Addr, f: impl FnOnce() -> R) -> R {
    struct Restore(Addr);
    impl Drop for Restore {
        fn drop(&mut self) {
            FRAGMENT_ADDR.set(self.0);
        }
    }
    let _restore = Restore(FRAGMENT_ADDR.replace(addr));
    f()
}

/// Prints a pixel module the emitter finished while [`capture_fragments`] runs
/// ([`crate::emit::printer_hook::offer_fragment`]).
fn record(container: &[u8], m: &Module, inputs: &[SigElement], outputs: &[SigElement], stage: PixelStage) {
    let fragment = print(m, inputs, outputs, stage);
    OFFERED.with_borrow_mut(|o| o.push((container.to_vec(), fragment)));
}

/// Runs `f` (a translation) with the fragment printer on for this thread: `f`'s result
/// and every pixel module finished meanwhile, in order.
pub fn capture_fragments<R>(f: impl FnOnce() -> R) -> (R, Vec<OfferedFragment>) {
    struct Restore(Vec<OfferedFragment>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let outer = std::mem::take(&mut self.0);
            OFFERED.with_borrow_mut(|o| *o = outer);
        }
    }
    let _restore = Restore(OFFERED.with_borrow_mut(std::mem::take));
    let result = crate::emit::printer_hook::with_pixel_printer(record, f);
    let offered = OFFERED.with_borrow_mut(std::mem::take);
    (result, offered)
}

/// The fragment of the pixel program whose DXIL is `dxil`: `translate` translates it again
/// (as the pipeline did: same container, variant and container settings) and runs as a
/// reprint ([`super::reprint`]). `Err` when no pixel module finished as exactly that DXIL
/// or the printer refused it.
pub fn fragment_for(dxil: &[u8], translate: impl FnOnce()) -> Result<Fragment, Unsupported> {
    let (_, offered) = capture_fragments(|| super::reprint(translate));
    offered
        .into_iter()
        .rev()
        .find(|(c, _)| c == dxil)
        .map_or_else(
            || unsupported("no pixel module was written as this DXIL"),
            |(_, f)| f,
        )
}

thread_local! {
    static DISCARD_RETURN: Cell<bool> = const { Cell::new(false) };
}

/// Whether the fragment printer on this thread keeps the `return` of a branch arm that
/// discards unconditionally, in a pixel program whose lanes would otherwise run on past it,
/// when no code the surviving lanes run next reads another lane (an implicit-level sample, a
/// level query, a derivative, a quad or wave op): inside [`with_discard_return`] only. The GPU
/// backend turns it on for `VICTORY_SHADER_DIRECT_MSL_PS_DISCARD_RETURN=1` and keys its
/// fragment `.vmsl` entries apart; off, every source is as before the switch.
pub(super) fn discard_return() -> bool {
    DISCARD_RETURN.get()
}

/// Runs `f` (a reprint) with [`discard_return`] `on` on this thread.
pub fn with_discard_return<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DISCARD_RETURN.set(self.0);
        }
    }
    let _restore = Restore(DISCARD_RETURN.replace(on));
    f()
}

/// Demoting arms printed under [`discard_return`] ([`take_discard_arms`]): with their `return`,
/// and without it because a later lane takes derivatives of its quad (an implicit-level
/// sample, a level query, a derivative), reads its quad (a quad read, swap or vote), or
/// joins a wave op.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiscardArms {
    pub returned: u64,
    pub derivative: u64,
    pub quad: u64,
    pub wave: u64,
}

thread_local! {
    static DISCARD_ARMS: Cell<DiscardArms> = const {
        Cell::new(DiscardArms { returned: 0, derivative: 0, quad: 0, wave: 0 })
    };
}

/// Counts one demoting arm printed under [`discard_return`]: `reads`, the opcode of the
/// first later op that reads another lane, or `None` when the arm returns.
pub(super) fn count_discard_arm(reads: Option<i64>) {
    let mut arms = DISCARD_ARMS.get();
    match reads {
        None => arms.returned += 1,
        Some(60 | 61 | 64 | 81 | 83..=86 | 255) => arms.derivative += 1,
        Some(122 | 123 | 222) => arms.quad += 1,
        Some(_) => arms.wave += 1,
    }
    DISCARD_ARMS.set(arms);
}

/// The demoting arms printed on this thread under [`discard_return`] since the last call.
pub fn take_discard_arms() -> DiscardArms {
    DISCARD_ARMS.take()
}

/// See the module notes.
pub(super) mod wave_first {
    //! First-lane reads (`dx.op.waveReadLaneFirst`, opcode 118) of a console wave64 pixel program
    //! whose result is the same in a wave of 32 lanes as in one of 64: the read's operand holds one
    //! value in every lane that runs the read together, so the first lane of any of them holds it.
    //!
    //! The console's compiler reads the first lane of a VGPR to move a value it knows is uniform
    //! into an SGPR (a loop bound, a loop counter or a heap index computed with vector float math
    //! from root constants, constant buffers and read-only buffers). [`uniform_first_reads`] proves
    //! that again on the translated module with a divergence analysis: every value starts uniform
    //! and divergence spreads from its sources until nothing changes. A value is divergent when:
    //!
    //! - it is no constant, arithmetic, cast, compare, select, field read or call [`uniform_call`]
    //!   admits: inputs, interpolation, position, coverage, helper tests, samples with implicit
    //!   LOD (the quad's derivatives), every other wave or quad op, memory (`alloca`, globals,
    //!   `getelementptr`, loads);
    //! - an operand is divergent where it is read, which also holds for a value made in a loop
    //!   some lanes may leave before others (a divergent branch in the loop) and read outside it:
    //!   each lane holds the value of the iteration it left in;
    //! - it is a phi with a divergent incoming value (read on its edge: in the predecessor and in
    //!   the phi's block, so a value of such a loop that reaches a phi past the loop by an exit
    //!   edge, of an inner loop into an outer one too, is divergent), or one of whose incoming
    //!   edges a divergent branch picks between: lanes split by the branch reach it by edges with
    //!   other values.
    //!
    //! The analysis is of the program the printer prints: every constant is one literal in every
    //! lane, `undef` included (`P::literal` prints it as zero).
    //!
    //! [`uniform_call`] admits the handle calls, constant buffer loads (58, 59), pure math
    //! ([`PURE_OPS`]), first-lane reads, and, in a program that writes no memory (no texture,
    //! buffer or atomic write: nothing a lane does can change what another reads), loads, explicit
    //! LOD samples and dimensions of a shader resource view (66, 68, 139, 62, 72), all of uniform
    //! arguments. A select of a value and its own first-lane read (the translator's helper-lane
    //! select, `select(isHelperLane, x, first(x))`) is the value whatever the condition.
    //!
    //! Lanes that run a block together in the same iteration of every loop around it hold one
    //! value of each uniform instruction there (induction over the program's steps; the phi and
    //! loop rules keep lanes in other iterations or on other paths apart). A first-lane read of
    //! such a value is that value in a wave of 32 or of 64, and its helper-lane select picks the
    //! same either way. An irreducible control flow graph (a cycle with two entries) has no such
    //! loops: nothing in it is proven. `scripts/formal/direct_msl_ps_wf/check.py` checks each rule
    //! against 32- and 64-lane waves with arbitrary active and helper masks, and that the reads it
    //! leaves out (a divergent operand, a phi of a divergent branch, a value read past a divergent
    //! loop exit) can differ between the widths.
    //!
    //! Only the fragment printer asks, and only under `with_fragment_wave_first` (the GPU
    //! backend's `VICTORY_SHADER_DIRECT_MSL_PS_WF=1`): the DXIL path never runs this file.

    use crate::fxhash::{FxHashMap, FxHashSet};

    use crate::emit::bitcode::view::{ConstView, OpView};
    use crate::emit::bitcode::{Module, Term, V};

    /// `dx.op` math whose result is a function of its arguments alone: unary and binary float and
    /// integer math, bit counts and fields, dot products (6..=56), and the legacy half conversions
    /// (130, 131).
    const PURE_OPS: &[std::ops::RangeInclusive<i64>] = &[6..=56, 130..=131];

    /// Constant buffer loads (58 `cbufferLoad`, 59 `cbufferLoadLegacy`).
    const CBUFFER_LOADS: [i64; 2] = [58, 59];

    /// Reads of a shader resource view: `sampleLevel` (62), `textureLoad` (66), `bufferLoad` (68),
    /// `getDimensions` (72), `rawBufferLoad` (139). Uniform only in a program without [`WRITES`].
    const VIEW_READS: [i64; 5] = [62, 66, 68, 72, 139];

    /// Memory writes: `textureStore` (67), `bufferStore` (69), atomics (78, 79), `rawBufferStore`
    /// (140), `textureStoreSample` (225).
    const WRITES: [i64; 6] = [67, 69, 78, 79, 140, 225];

    /// The first-lane read's opcode.
    const READ_FIRST: i64 = 118;

    /// The instructions of `m` (in blocks reached from the entry) that are first-lane reads of a
    /// value proven uniform (module notes).
    pub(super) fn uniform_first_reads(m: &Module) -> FxHashSet<u32> {
        let Some(cfg) = Cfg::new(m) else {
            return FxHashSet::default();
        };
        let div = divergence(m, &cfg);
        cfg.insts
            .iter()
            .copied()
            .filter(|&i| dx_op(m, i) == Some(READ_FIRST) && !div.values.contains(&i))
            .collect()
    }

    /// The reached blocks' edges, natural loops and instructions.
    struct Cfg {
        succs: Vec<Vec<usize>>,
        block_of: FxHashMap<u32, usize>,
        /// Phis and body instructions of reached blocks, in block order.
        insts: Vec<u32>,
        /// Each natural loop's blocks (header first).
        loops: Vec<Vec<bool>>,
    }

    impl Cfg {
        /// `None` for an irreducible graph.
        fn new(m: &Module) -> Option<Self> {
            let n = m.view_block_count();
            let reached = m.view_reached();
            let mut succs = vec![Vec::new(); n];
            let mut preds = vec![Vec::new(); n];
            for b in (0..n).filter(|&b| reached[b]) {
                let next: Vec<usize> = match m.view_term(b) {
                    Some(Term::Br(t)) => vec![t],
                    Some(Term::CondBr(_, t, f)) => vec![t, f],
                    Some(Term::Ret) | None => Vec::new(),
                };
                for &s in &next {
                    preds[s].push(b);
                }
                succs[b] = next;
            }
            let mut block_of = FxHashMap::default();
            let mut insts = Vec::new();
            for b in (0..n).filter(|&b| reached[b]) {
                for &i in m.view_phis(b).iter().chain(m.view_body(b)) {
                    block_of.insert(i, b);
                    insts.push(i);
                }
            }
            let idom = dominators(&succs, &preds, &reached);
            let dominates = |a: usize, mut b: usize| loop {
                if a == b {
                    return true;
                }
                match idom[b] {
                    Some(d) if d != b => b = d,
                    _ => return false,
                }
            };
            let mut loops = Vec::new();
            let mut back = FxHashSet::default();
            for t in (0..n).filter(|&b| reached[b]) {
                for &h in &succs[t] {
                    if dominates(h, t) {
                        back.insert((t, h));
                        let mut body = vec![false; n];
                        body[h] = true;
                        let mut stack = vec![t];
                        while let Some(x) = stack.pop() {
                            if !body[x] {
                                body[x] = true;
                                stack.extend(preds[x].iter().copied());
                            }
                        }
                        loops.push(body);
                    }
                }
            }
            // Reducible: without its back edges the graph has no cycle.
            let mut indegree = vec![0usize; n];
            for b in (0..n).filter(|&b| reached[b]) {
                for &s in &succs[b] {
                    if !back.contains(&(b, s)) {
                        indegree[s] += 1;
                    }
                }
            }
            let mut ready: Vec<usize> = (0..n).filter(|&b| reached[b] && indegree[b] == 0).collect();
            let mut seen = 0;
            while let Some(b) = ready.pop() {
                seen += 1;
                for &s in &succs[b] {
                    if !back.contains(&(b, s)) {
                        indegree[s] -= 1;
                        if indegree[s] == 0 {
                            ready.push(s);
                        }
                    }
                }
            }
            (seen == reached.iter().filter(|&&r| r).count()).then_some(Cfg { succs, block_of, insts, loops })
        }

        /// The predecessors of `p` lanes that leave `d` by `s` may enter `p` from, before they
        /// reach `p` (by any path that does not pass `p`).
        fn entries(&self, d: usize, s: usize, p: usize) -> FxHashSet<usize> {
            let mut out = FxHashSet::default();
            if s == p {
                out.insert(d);
                return out;
            }
            let mut seen = FxHashSet::default();
            let mut stack = vec![s];
            while let Some(x) = stack.pop() {
                if !seen.insert(x) {
                    continue;
                }
                for &y in &self.succs[x] {
                    if y == p {
                        out.insert(x);
                    } else {
                        stack.push(y);
                    }
                }
            }
            out
        }
    }

    /// Immediate dominators of the reached blocks (Cooper, Harvey and Kennedy), the entry its own.
    fn dominators(succs: &[Vec<usize>], preds: &[Vec<usize>], reached: &[bool]) -> Vec<Option<usize>> {
        let n = succs.len();
        let mut order = Vec::new();
        let mut seen = vec![false; n];
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some((b, k)) = stack.pop() {
            if let Some(&s) = succs[b].get(k) {
                stack.push((b, k + 1));
                if !seen[s] {
                    seen[s] = true;
                    stack.push((s, 0));
                }
            } else {
                order.push(b);
            }
        }
        order.reverse();
        let mut rpo = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            rpo[b] = k;
        }
        let mut idom: Vec<Option<usize>> = vec![None; n];
        idom[0] = Some(0);
        let mut changed = true;
        while changed {
            changed = false;
            for &b in order.iter().skip(1) {
                let mut new: Option<usize> = None;
                for &p in preds[b].iter().filter(|&&p| reached[p] && idom[p].is_some()) {
                    new = Some(match new {
                        None => p,
                        Some(mut a) => {
                            let mut c = p;
                            while a != c {
                                while rpo[a] > rpo[c] {
                                    a = idom[a].unwrap_or(0);
                                }
                                while rpo[c] > rpo[a] {
                                    c = idom[c].unwrap_or(0);
                                }
                            }
                            a
                        }
                    });
                }
                if new.is_some() && idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        idom
    }

    /// The divergent values and branches (by block) of `m`.
    struct Divergence {
        values: FxHashSet<u32>,
        branches: FxHashSet<usize>,
    }

    fn divergence(m: &Module, cfg: &Cfg) -> Divergence {
        let writes = cfg.insts.iter().any(|&i| {
            matches!(m.view_inst(i).1, OpView::AtomicRmw(..) | OpView::CmpXchg(..))
                || dx_op(m, i).is_some_and(|op| WRITES.contains(&op))
        });
        let mut d = Divergence { values: FxHashSet::default(), branches: FxHashSet::default() };
        // Whether a divergent branch splits lanes onto incoming edges of phi block `p` with other
        // values: (branch block, phi) -> answer, as the graph and the values never change.
        let mut split: FxHashMap<(usize, u32), bool> = FxHashMap::default();
        loop {
            let before = (d.values.len(), d.branches.len());
            let loops_apart: Vec<bool> = cfg
                .loops
                .iter()
                .map(|body| d.branches.iter().any(|&b| body[b]))
                .collect();
            // Value `v` as read in block `at`: divergent, or made in a loop lanes leave apart that
            // `at` is outside of.
            let read_divergent = |d: &Divergence, v: V, at: usize| match v {
                V::Inst(j) => {
                    d.values.contains(&j)
                        || cfg.block_of.get(&j).is_none_or(|&bj| {
                            cfg.loops.iter().zip(&loops_apart).any(|(body, &apart)| apart && body[bj] && !body[at])
                        })
                }
                V::Const(_) => false,
                V::Global(_) | V::Func(_) => true,
            };
            for &i in &cfg.insts {
                if d.values.contains(&i) {
                    continue;
                }
                let at = cfg.block_of[&i];
                let all = |d: &Divergence, vs: &[V]| vs.iter().all(|&v| !read_divergent(d, v, at));
                let uniform = match m.view_inst(i).1 {
                    OpView::Bin(_, x, y) | OpView::Cmp(_, x, y) => all(&d, &[x, y]),
                    OpView::Cast(_, x) | OpView::Extract(x, _) => all(&d, &[x]),
                    OpView::Select(c, t, f) => all(&d, &[t, f]) && (own_first(m, t, f) || all(&d, &[c])),
                    OpView::Call(name, args) => uniform_call(m, name, args, writes) && all(&d, &args[1..]),
                    // An incoming value is read on its edge: in `pred`, and past every loop the
                    // edge leaves, so as read in the phi's own block `at` too.
                    OpView::Phi(incoming) => {
                        incoming.iter().all(|&(v, pred)| !read_divergent(&d, v, pred) && !read_divergent(&d, v, at))
                            && !d.branches.iter().any(|&b| {
                                *split.entry((b, i)).or_insert_with(|| splits(cfg, b, at, incoming))
                            })
                    }
                    OpView::Gep(..)
                    | OpView::Alloca(..)
                    | OpView::Load(_)
                    | OpView::Store(..)
                    | OpView::AtomicRmw(..)
                    | OpView::CmpXchg(..) => false,
                };
                if !uniform {
                    d.values.insert(i);
                }
            }
            for (b, next) in cfg.succs.iter().enumerate() {
                if next.len() == 2
                    && let Some(Term::CondBr(c, ..)) = m.view_term(b)
                    && !d.branches.contains(&b)
                    && read_divergent(&d, c, b)
                {
                    d.branches.insert(b);
                }
            }
            if (d.values.len(), d.branches.len()) == before {
                return d;
            }
        }
    }

    /// Whether lanes the branch ending block `b` splits can enter phi block `p` by two edges whose
    /// incoming values differ.
    fn splits(cfg: &Cfg, b: usize, p: usize, incoming: &[(V, usize)]) -> bool {
        let [s, t] = cfg.succs[b][..] else {
            return false;
        };
        if s == t {
            return false;
        }
        let value = |pred: usize| incoming.iter().find(|&&(_, q)| q == pred).map(|&(v, _)| v);
        let (one, other) = (cfg.entries(b, s, p), cfg.entries(b, t, p));
        one.iter().any(|&x| other.iter().any(|&y| x != y && value(x) != value(y)))
    }

    /// Whether `t` and `f` are a value and its own first-lane read (either way round).
    fn own_first(m: &Module, t: V, f: V) -> bool {
        let reads = |r: V, x: V| match r {
            V::Inst(i) => matches!(m.view_inst(i).1, OpView::Call(name, args)
                if name.starts_with("dx.op.") && args.first().and_then(|&a| m.int_value(a)) == Some(READ_FIRST)
                    && args.get(1) == Some(&x)),
            _ => false,
        };
        reads(f, t) || reads(t, f)
    }

    /// Whether call `name` of `args` is uniform when its arguments are (module notes); `writes`:
    /// the program writes memory.
    fn uniform_call(m: &Module, name: &str, args: &[V], writes: bool) -> bool {
        if matches!(
            name,
            "dx.op.createHandle" | "dx.op.createHandleFromBinding" | "dx.op.createHandleFromHeap" | "dx.op.annotateHandle"
        ) {
            return true;
        }
        let Some(op) = name.strip_prefix("dx.op.").and(args.first()).and_then(|&a| m.int_value(a)) else {
            return false;
        };
        CBUFFER_LOADS.contains(&op)
            || op == READ_FIRST
            || PURE_OPS.iter().any(|r| r.contains(&op))
            || (VIEW_READS.contains(&op) && !writes && args.get(1).is_some_and(|&h| shader_resource_view(m, h)))
    }

    /// Whether handle `h` is annotated as a shader resource view: neither a UAV (bit 12 of the
    /// properties' first word) nor rasterizer-ordered (bit 13).
    fn shader_resource_view(m: &Module, h: V) -> bool {
        let V::Inst(i) = h else {
            return false;
        };
        let OpView::Call("dx.op.annotateHandle", args) = m.view_inst(i).1 else {
            return false;
        };
        let Some(&V::Const(props)) = args.get(2) else {
            return false;
        };
        let ConstView::Aggregate(fields) = m.view_const(props).1 else {
            return false;
        };
        matches!(fields.first().map(|&f| m.view_const(f).1), Some(ConstView::Int(p0)) if p0 & 0x3000 == 0)
    }

    /// The opcode of instruction `i` when it is a `dx.op` call.
    fn dx_op(m: &Module, i: u32) -> Option<i64> {
        match m.view_inst(i).1 {
            OpView::Call(name, args) if name.starts_with("dx.op.") => args.first().and_then(|&a| m.int_value(a)),
            _ => None,
        }
    }
}
