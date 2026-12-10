//! DXIL emission (decision 0003, step 3): a console vertex, pixel, compute
//! or mesh shader as a PC DXIL container (SM 6.6) that host D3D12 accepts.
//! Compute shaders keep the console's thread-group size. A kernel that
//! depends on the lane layout declares its required `WaveSize`. A Wave32
//! host can run a Wave64 kernel by pairing two SIMD groups per console wave.
//!
//! What the host binds for a translated shader ([`HostShader`]):
//!
//! * **User data** at `b0, space 0` (32-bit root constants or a constant
//!   buffer, per stage): dword `index` holds a root parameter's value, as
//!   [`UserData`] lists. A root-constant dword is the constant. A
//!   descriptor table is the byte offset of its first descriptor in its
//!   heap: the descriptor index times 32 for CBV/SRV/UAV tables, times 16
//!   for sampler tables (the console's descriptor sizes; the code adds
//!   offsets in those units). The heap bases of dynamic resources are 0
//!   and not listed.
//! * **Descriptors** through SM 6.6 `ResourceDescriptorHeap[]` and
//!   `SamplerDescriptorHeap[]`, at the index the console address gives, so
//!   the host heaps keep the title's descriptor order. The root signature
//!   needs `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and
//!   `SAMPLER_HEAP_DIRECTLY_INDEXED`.
//! * **Immediate samplers** as static samplers `s<n>, space 0`, `n` the
//!   position in [`HostShader::samplers`] (the console sampler words) and
//!   [`HostShader::static_samplers`] (the same decoded into a D3D12 static
//!   sampler description). Comparison sampling (added 2026-11-23): an
//!   immediate sampler it uses has a comparison filter there (bit 0x80);
//!   a heap sampler it uses must be a comparison sampler on the host.
//! * **Root CBVs and root SRVs** (raw buffers) as root descriptors
//!   `b<i>` / `t<i>` in [`ROOT_CBV_SPACE`], `i` the title's root parameter
//!   index ([`HostShader::root_cbvs`], [`HostShader::root_srvs`]); the
//!   address the title sets is the buffer's.
//! * **Vertex fetch** (added 2026-11-23). The title's mesh and
//!   vertex programs fetch vertices themselves with typed-format loads
//!   (`tbuffer_load_format_*`): the format (8_8_8_8 unorm, 16_16 snorm,
//!   2_10_10_10 unorm, 8_8_8_8 and 16_16_16_16 uint...) is in the
//!   instruction, so the translation reads raw bytes and converts them
//!   itself. Their descriptors are built around a root SRV (stride 1, no
//!   record limit): the host binds the root SRV `t<slot>` above with the
//!   address the title sets, nothing more. The vertex index, the stride
//!   and the attribute offset are the shader's own arithmetic on data in
//!   that buffer (per-stream headers), not descriptor fields.
//! * **Buffer views in the heap** are declared by how the shader reads
//!   them: raw (ByteAddressBuffer) for dword loads and stores, atomics and
//!   typed-format loads without an index; structured with the used-resource
//!   entry's stride when indexed; typed with four 32-bit float channels for
//!   `buffer_load_format_*` and `buffer_store_format_*`. The host's view at
//!   that index must be of that kind and start at the console descriptor's
//!   base address (raw: `R32_TYPELESS` with the raw flag), whatever kind the
//!   title's view description says. Typed-format loads from heap
//!   descriptors (1,024 world compute programs, ray-tracing material
//!   resolves) read raw views this way.
//!
//! * **Texture atomics** use a scalar integer UAV. The host binds R32_UINT
//!   for 32-bit operations and R32G32_UINT for 64-bit operations. The latter
//!   require SM 6.6 atomic support on typed and descriptor-heap resources.
//!
//! Entry points: [`translate`] (container bytes as the title passes them
//! at pipeline creation → [`HostShader`]), [`emit`] (the same with the
//! earlier stages already run). The root constants of each stage must
//! cover [`HostShader::user_data_dwords`]. Stability: these types and the
//! binding scheme are what pipeline creation builds on; changes are
//! announced.
//! * **Signatures** as the console container has them (same semantics,
//!   registers and masks), so the input layout and stage linking are the
//!   title's; pixel outputs are plain 32-bit values.
//! * **Mesh shaders** ([`HwStage::Ms`], `ms_6_6`): user data and
//!   descriptors as above (the root constants visible to the mesh stage);
//!   the pipeline is a mesh pipeline (pipeline-state stream, no input
//!   layout) with the title's pixel shader. The thread group is the
//!   console's in lanes (`[numthreads]` in the DXIL), the vertex and
//!   primitive maxima its own, triangles only, no wave size required. The
//!   console numbers groups in x only: the draw path passes the title's
//!   count as `DispatchMesh(x, 1, 1)`. Per-primitive outputs (`PSG1`) are
//!   the console's, including an explicitly exported `SV_PrimitiveID`.
//!   Culling is expressed by primitive indices.
//! * **Rectangle lists** ([`rect_list_gs`], `gs_6_6`): the console draws a
//!   rectangle from three vertices; the host has no such topology. A
//!   pipeline the title makes for rectangles (topology type 19) gets a
//!   geometry shader of ours between the translated vertex and pixel
//!   shaders and draws triangle lists with the title's own vertex counts.
//!   It binds nothing.

pub mod agx_fp16_sat;
#[cfg(test)]
mod agx_fp16_sat_tests;
pub(crate) mod bitcode;
pub mod const_window;
pub(crate) mod container;
mod exact_loop;
mod exact_loop_v3;
#[cfg(test)]
mod exact_loop_tests;
#[cfg(test)]
mod wave32_v2_tests;
#[cfg(all(test, windows))]
mod cube_lod_tests;
#[cfg(all(test, windows))]
mod quad_edge_tests;
#[cfg(all(test, windows))]
mod diff_tests;
#[cfg(all(test, windows))]
mod intersect_tests;
#[cfg(all(windows, any(test, feature = "host")))]
pub mod host;
mod lds;
mod lower;
mod mesh_size;
mod multi_wave;
mod wave32_lds_v2;
pub(crate) mod wave64_barrier_diet;
mod own_bits;
pub mod own_index_waterfall;
pub mod overrides;
mod paired_vgprs;
pub(crate) mod printer_hook;
#[cfg(test)]
mod paired_vgprs_tests;
mod rect;
mod sampler;
mod shader;
mod threading;
mod triangle_attributes;
#[cfg(windows)]
pub mod validator;
#[cfg(test)]
mod shader_gaps_tests;
#[cfg(all(test, windows))]
mod valu_tests;
#[cfg(all(test, windows))]
mod waterfall_tests;
mod water_tile_slots;
#[cfg(test)]
mod paired_tests;
#[cfg(test)]
mod rayquery_tests;
#[cfg(test)]
mod agx_exchange_slim_tests;
#[cfg(test)]
mod wave64_tests;
mod wave;
#[cfg(test)]
mod wave_schedule_tests;

use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootType};
use crate::{ShaderError, io, ir, resource, structure};

pub use agx_fp16_sat::{AgxFp16SatOpt, agx_fp16_sat_opt, agx_fp16_sat_opt_key, agx_fp16_sat_opt_key_for};
#[cfg(test)]
pub use agx_fp16_sat::with_agx_fp16_sat_opt;
pub use bitcode::census;
pub use sampler::StaticSampler;
pub use lower::{host_max_wave, native_f16_choice, native_f16_for, set_host_f64, set_host_max_wave, set_host_native_f16};
pub use rect::rect_list_gs;
pub use shader::{
    MEMORY_FAULTS, MEMORY_PAGES, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES,
    SLOT_STRIDES_COUNT, SLOT_VIEW_ADDRESSES, VIEW_MIN_LOD_STEPS, VIEW_NULL_TEXTURE, USER_DATA_SPACE, USER_DISPATCH_THREADS_X, USER_GROUP_BASE, USER_HALF_TWIN,
    USER_MEMORY_BASE, USER_PIXEL_MASK, USER_RT_BASE, USER_VIEW_ADDRESS, USER_VIEW_BIAS, USER_VIEW_COUNT,
    VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS, set_view_heap_limit, view_heap_limit,
    SAMPLER_BIAS_OFFSET, SAMPLER_ENTRY_BYTES, SLOT_SAMPLER_HEAP, host_sampler_bias, host_shared_size_queries, set_host_sampler_bias, set_host_shared_size_queries,
    SLOT_CONST_WINDOWS, SLOT_CONST_WINDOW_FAULTS, USER_CONST_WINDOW_HEAP, USER_CONST_WINDOW_ROWS,
};
pub use const_window::{ConstantWindow, WindowTerm, host_const_window, set_host_const_window};
pub use triangle_attributes::TriangleAttributeShaders;

/// The loop limit without an override: 2^20.
pub const DEFAULT_LOOP_LIMIT: u32 = lower::LOOP_LIMIT;

/// The iteration count after which a translated loop is left, per lane and
/// per entry into the loop: [`DEFAULT_LOOP_LIMIT`].
///
/// With the `diagnostics` feature, `VICTORY_SHADER_LOOP_LIMIT` (decimal or
/// `0x` hex, at least 1) sets it instead. A loop that hits the limit in
/// every lane of a full-screen pass still runs for seconds (2^20 times a
/// 4K screen is about 10^13 iterations); a much lower limit shows whether
/// such loops are what makes a frame slow. The value is part of the
/// translation, so the shader cache must key on it (`victory-gpu`'s does).
pub fn loop_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        if cfg!(feature = "diagnostics") {
            parse_loop_limit(std::env::var("VICTORY_SHADER_LOOP_LIMIT").ok().as_deref())
        } else {
            lower::LOOP_LIMIT
        }
    })
}

/// `VICTORY_EARLY_DEPTH=0` disables the console's requested early depth-stencil
/// test; `1` (the default) preserves it when the shader exports neither depth
/// nor stencil.
/// This setting is part of the shader cache fingerprint.
pub fn early_depth() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_EARLY_DEPTH.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EARLY_DEPTH").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    static TEST_EARLY_DEPTH: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_NAN_GUARD=0` turns off the guards that keep NaNs and infinities
/// out of what a program writes: a float a pixel program exports to a colour
/// target (every NaN becomes 0), and a typed image or buffer store (the NaN
/// the GPU makes, 0x7FC00000 of either sign, becomes 0; through a buffer view
/// the host marks integer, nothing changes). Infinities: a store keeps them,
/// as the console does; an export, see [`nan_guard_holds_inf`]. One bad
/// pixel then does not stay in a history the
/// title blends into each frame. On (`1`) by default; part of the shader
/// cache fingerprint.
pub fn nan_guard() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NAN_GUARD.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NAN_GUARD").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    static TEST_NAN_GUARD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether [`nan_guard`] holds an infinity a colour export writes at ±65504
/// (the largest finite 16-bit float, with its sign) instead of making it 0. On by default;
/// `VICTORY_NAN_GUARD_INF=0`: 0, as before. An infinity is the brightest a
/// colour can be; made 0, the sun's disc and the glints on water came out
/// black. Ported from ProjectLeonida/mandy 9c31718bc (`LEONIDA_NAN_SCRUB_INF`,
/// after felicienradio/cold-project-vi ec62312), GPL-3.0-or-later. Part of
/// the shader cache fingerprint.
pub fn nan_guard_holds_inf() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NAN_GUARD_INF.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NAN_GUARD_INF").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    static TEST_NAN_GUARD_INF: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the size fields a program reads from a texture descriptor count a view that shows
/// nothing (a null view: a texture not there yet, a view the host refused) as one texel and one
/// level, as the console's empty descriptor reads (on; `VICTORY_NULL_VIEW_SIZE=0`: the host's
/// zeros less one, as before: 65,536 texels each way, sixteen levels and a type of all ones).
/// Ported from ProjectLeonida/mandy f80377682 (after brcly/TuxBox 0a5ebfa), GPL-3.0-or-later.
/// Part of the shader cache fingerprint.
pub fn null_view_size() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NULL_VIEW_SIZE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NULL_VIEW_SIZE").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    static TEST_NULL_VIEW_SIZE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The largest colour [`hdr_clamp`] lets a pixel program write: R11G11B10_FLOAT's largest,
/// the smallest maximum of the console's HDR formats (R9G9B9E5 ends at 65408, a 16-bit float
/// at 65504).
pub(crate) const HDR_MAX: f32 = 65024.0;

/// Whether the float colours a pixel program writes are held to [-[`HDR_MAX`], `HDR_MAX`]
/// (on; `VICTORY_HDR_CLAMP=0`: written as they are, as before). The title renders light into
/// small-float HDR targets, which clamp on the console; in a host 16-bit float target a value
/// past 65504 is stored as an infinity, which the title's tonemap turns black (the black sun,
/// black glitter on water and bright sky). A NaN
/// becomes the maximum (with [`nan_guard`] on it is 0 before it gets here). The view's format
/// is not known to the translation, so every float colour output is held. Ported from
/// ProjectLeonida/mandy 1411b6ca3 (`LEONIDA_HDR_CLAMP`, from aki-gta6/aki-runtime 01f6f31),
/// GPL-3.0-or-later. Part of the shader cache fingerprint.
pub fn hdr_clamp() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HDR_CLAMP.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HDR_CLAMP").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    static TEST_HDR_CLAMP: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EarlyDepth {
    NotAsked,
    Given,
    Off,
    Exports,
}

fn early_depth_of(db_shader_control: u32, outputs: &[container::SigElement], on: bool) -> EarlyDepth {
    // DB_SHADER_CONTROL: DEPTH_BEFORE_SHADER and the three depth/stencil
    // export enable bits. The output signature also declares these exports.
    const DEPTH_BEFORE_SHADER: u32 = 1 << 12;
    const DEPTH_STENCIL_EXPORT: u32 = 0b111;
    if db_shader_control & DEPTH_BEFORE_SHADER == 0 {
        EarlyDepth::NotAsked
    } else if db_shader_control & DEPTH_STENCIL_EXPORT != 0
        || outputs.iter().any(|e| (17..=20).contains(&e.kind))
    {
        EarlyDepth::Exports
    } else if on {
        EarlyDepth::Given
    } else {
        EarlyDepth::Off
    }
}

static EARLY_DEPTH_COUNTS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Translated pixel programs requesting early depth: enabled, disabled by
/// the switch, or ineligible because they export depth or stencil.
pub fn early_depth_counts() -> [u64; 3] {
    EARLY_DEPTH_COUNTS.each_ref().map(|n| n.load(std::sync::atomic::Ordering::Relaxed))
}

/// Which of a translated program's group barriers wait for the whole
/// group (`GroupMemoryBarrierWithGroupSync`); the others keep their memory
/// fence and lose the wait. A wait that some thread of the group never
/// reaches is undefined on the host, and NVIDIA's wait is for every
/// thread: the group stands until Windows resets the card. (The console's
/// barrier is the wave's, whatever lanes are live, and a wave that ended
/// is not waited for.) `VICTORY_GROUP_SYNC`:
/// - unset or `2`: every barrier waits, as before.
/// - `1`: the title's `s_barrier` waits only in a block every lane runs,
///   in a program no lane can be cut out of at the iteration limit.
/// - `0`: no barrier waits, neither the title's nor the ones the
///   translation adds (wave64 programs in two host waves exchange through
///   them, so such programs compute wrong values). For one run that tells
///   whether a barrier is what stops the card: with it no run can stand in
///   a barrier.
///
/// Part of the translation: the shader cache keys on it (`victory-gpu`'s
/// does).
pub fn group_sync() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_GROUP_SYNC").ok().as_deref().map(str::trim) {
        Some("0") => 0,
        Some("1") => 1,
        _ => 2,
    })
}

/// Whether the buffer atomics of the ray-tracing structure builder (the
/// programs with a spilled user-data table, [`crate::spill::is_spilled`])
/// stand between two UAV fences (`VICTORY_BVH_FENCES=0`: they do not).
/// Matters only where the host runs the console's builder
/// (`VICTORY_BVH_BUILDER=1`). Part of the translation: the shader cache keys
/// on it (`victory-gpu`'s does).
pub fn builder_fences() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_FENCES").is_none_or(|v| v != "0"))
}

/// Reuse a dominating directory lookup when two title-memory loads use the same page.
pub fn memory_near() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MEMORY_NEAR").is_none_or(|v| v != "0"))
}

/// What `VICTORY_RT_LIFT` asks of the title's ray traversals ([`rt_lift`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtMode {
    /// Unset, `0` or anything else: every program translates as before.
    Off,
    /// `1`: the traversals walk the host's structures through a DXIL ray
    /// query where their node is a host structure image (C3), the console's
    /// node test everywhere else.
    On,
    /// `slim`: as [`RtMode::On`], without the console's node test in a
    /// lifted one (any node not an image misses). Right only where every
    /// structure the lifted programs read is the host's (`VICTORY_RT=native`,
    /// which the host checks).
    Slim,
}

impl RtMode {
    fn of(value: Option<&std::ffi::OsStr>) -> Self {
        match value.and_then(|v| v.to_str()) {
            Some("1") => RtMode::On,
            Some("slim") => RtMode::Slim,
            _ => RtMode::Off,
        }
    }
}

/// `VICTORY_RT_LIFT=1` (or `slim`): the title's ray traversals, per-lane
/// ("Mixed") and wave-coherent ("Shared"), walk the host's ray-tracing
/// structures through a DXIL ray query ([`crate::rays`]); a lifted program
/// needs the host's [`USER_RT_BASE`] word and the structure images of
/// contract C3 in title memory. Off by default (until the native structures
/// are proven on a run): every program translates as before. Part of the
/// translation: the shader cache keys on it (`victory-gpu`'s does).
pub fn rt_lift() -> RtMode {
    #[cfg(test)]
    if let Some(mode) = TEST_RT_LIFT.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<RtMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| RtMode::of(std::env::var_os("VICTORY_RT_LIFT").as_deref()))
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_RT_LIFT: std::cell::Cell<Option<RtMode>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_SHADER_RT_DYNAMIC_FLAGS=1` (off by default; anything else is
/// off), with [`rt_lift`]: a lifted traversal whose flag word the title makes
/// from the ray's flags in a register ([`crate::rays::flags::site_dynamic_flags`])
/// traces with run-time ray flags looked up from that register instead of
/// M1's query, and the lifted node tests keep the host image stubs and the
/// instance flags they read in the query's state instead of reading them for
/// every candidate. Part of the translation: the shader cache keys on it
/// (`victory-gpu`'s does).
pub fn rt_dynamic_flags() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RT_DYNAMIC_FLAGS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| rt_dynamic_flags_for(std::env::var("VICTORY_SHADER_RT_DYNAMIC_FLAGS").ok().as_deref()))
}

/// Whether `VICTORY_SHADER_RT_DYNAMIC_FLAGS` set to `value` is on: `1`
/// exactly; unset, empty, `0`, anything else (and a value that is not
/// UTF-8, which reads as unset) off. `victory-gpu`'s shader cache hashes the
/// switch as this.
pub fn rt_dynamic_flags_for(value: Option<&str>) -> bool {
    value == Some("1")
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_RT_DYNAMIC_FLAGS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The RT M2 switches the host set ([`set_rt_m2`]): bit 0
/// [`rt_m2_prove_v2`], bit 1 [`rt_m2_force`]. Off until set.
static RT_M2: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets the RT M2 switches from their values, `VICTORY_SHADER_RT_M2_PROVE_V2`
/// ([`rt_m2_prove_v2_for`]) and `VICTORY_SHADER_RT_M2_FORCE` ([`rt_m2_force_for`]),
/// as the host reads them (`victory-gpu`'s `set_metal_shader_target`, through
/// the switch registry; the census and corpus tests from their environment).
/// Part of the translation: the shader cache hashes both switches by these
/// readings (`victory-gpu`'s `effective_value`).
pub fn set_rt_m2(prove_v2: Option<&str>, force: Option<&str>) {
    let bits = u8::from(rt_m2_prove_v2_for(prove_v2)) | u8::from(rt_m2_force_for(force)) << 1;
    RT_M2.store(bits, std::sync::atomic::Ordering::Relaxed);
}

/// `VICTORY_SHADER_RT_M2_PROVE_V2=1` ([`set_rt_m2`]; off by default), with
/// [`rt_lift`]: the ray flag analysis ([`crate::rays::flags`]) proves the
/// instance's flags dword by the title's own node kind test instead of a node
/// pointer from the node tests on every path, follows the 32-bit traversal's
/// scalar loads, and takes a run-time or compared instance mask.
pub fn rt_m2_prove_v2() -> bool {
    if let Some(value) = overrides::get(overrides::Switch::RtM2ProveV2) { return rt_m2_prove_v2_for(value.as_deref()); }
    #[cfg(test)]
    if let Some(on) = TEST_RT_M2_PROVE_V2.get() {
        return on;
    }
    RT_M2.load(std::sync::atomic::Ordering::Relaxed) & 1 != 0
}

/// Whether `VICTORY_SHADER_RT_M2_PROVE_V2` set to `value` is on: `1` exactly,
/// as [`rt_dynamic_flags_for`].
pub fn rt_m2_prove_v2_for(value: Option<&str>) -> bool {
    value == Some("1")
}

/// `VICTORY_SHADER_RT_M2_FORCE=opaque` ([`set_rt_m2`]; off by default), with
/// [`rt_lift`]: a lifted node test whose flags the analysis does not prove
/// traces the opaque path anyway ([`crate::rays::flags::forced`]). A
/// measurement of the ceiling only: the hardware then accepts triangles for
/// the title without its judge, which may change the picture.
pub fn rt_m2_force() -> bool {
    if let Some(value) = overrides::get(overrides::Switch::RtM2Force) { return rt_m2_force_for(value.as_deref()); }
    #[cfg(test)]
    if let Some(on) = TEST_RT_M2_FORCE.get() {
        return on;
    }
    RT_M2.load(std::sync::atomic::Ordering::Relaxed) & 2 != 0
}

/// Whether `VICTORY_SHADER_RT_M2_FORCE` set to `value` is on: `opaque`
/// exactly; unset, empty and anything else off.
pub fn rt_m2_force_for(value: Option<&str>) -> bool {
    value == Some("opaque")
}

/// `VICTORY_SHADER_RT_FIRST_HIT` as the host set it ([`set_rt_first_hit`]).
static RT_FIRST_HIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Sets `VICTORY_SHADER_RT_FIRST_HIT` from its value ([`rt_first_hit_for`]),
/// as [`set_rt_m2`] its switches. Part of the translation: the shader cache
/// hashes it by this reading (`victory-gpu`'s `effective_value`).
pub fn set_rt_first_hit(value: Option<&str>) {
    RT_FIRST_HIT.store(rt_first_hit_for(value), std::sync::atomic::Ordering::Relaxed);
}

/// `VICTORY_SHADER_RT_FIRST_HIT=1` ([`set_rt_first_hit`]; off by default),
/// with [`rt_lift`]: a lifted node test whose title has no end state test
/// still traces with `ACCEPT_FIRST_HIT_AND_END_SEARCH` where the lane walk
/// proves that no lane tests another node once it has narrowed its extent
/// ([`crate::rays::flags`]'s `first_hit`).
pub fn rt_first_hit() -> bool {
    if let Some(value) = overrides::get(overrides::Switch::RtFirstHit) { return rt_first_hit_for(value.as_deref()); }
    #[cfg(test)]
    if let Some(on) = TEST_RT_FIRST_HIT.get() {
        return on;
    }
    RT_FIRST_HIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether `VICTORY_SHADER_RT_FIRST_HIT` set to `value` is on: `1` exactly.
pub fn rt_first_hit_for(value: Option<&str>) -> bool {
    value == Some("1")
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_RT_FIRST_HIT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_RT_M2_PROVE_V2: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_RT_M2_FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
#[test]
fn rt_lift_reads_one_and_slim_and_nothing_else() {
    use std::ffi::OsStr;
    let of = |v: Option<&str>| RtMode::of(v.map(OsStr::new));
    assert_eq!(of(None), RtMode::Off);
    for off in ["", "0", "2", "on", "true", "SLIM", " 1", "1 "] {
        assert_eq!(of(Some(off)), RtMode::Off, "{off:?}");
    }
    assert_eq!(of(Some("1")), RtMode::On);
    assert_eq!(of(Some("slim")), RtMode::Slim);
}

/// On by default (`VICTORY_METAL_HEAP_INDEX_CLAMP=0` turns it off): a view heap index the program
/// computes (an offset it adds to a descriptor load, or a descriptor each
/// lane reads for itself) is clamped to the host's [`USER_VIEW_COUNT`]
/// slot, an empty entry past the title's slots. Without it such an index
/// past the heap reads past the Metal heap's buffer (a Metal host sets no
/// [`view_heap_limit`]). Indices at a fixed place of a table and sampler
/// indices (already clamped to 2,047) translate as before. Off, every
/// program translates as without it. Part of the translation: the shader
/// cache keys on the switch's value (`victory-gpu`'s does), so unset and
/// `0` translate to different entries.
pub fn heap_index_clamp() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HEAP_INDEX_CLAMP.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_HEAP_INDEX_CLAMP").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_HEAP_INDEX_CLAMP: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// What [`rt_lift`] did to the node tests of a translated program.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RtLift {
    /// Node tests lowered to the ray query.
    pub lifted: u32,
    /// The others, by machine offset, with the reason
    /// ([`crate::rays::census`], or the lane form the program runs in).
    pub refused: Vec<(usize, &'static str)>,
    /// The query each lifted node test traces with, by machine offset
    /// (a census of the lift, read by no translation).
    pub traces: Vec<RtTrace>,
}

/// How a lifted node test traces ([`RtLift::traces`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RtTrace {
    pub offset: usize,
    /// The 32-bit, wave-coherent ("Shared") form.
    pub shared: bool,
    /// Its constant `RAY_FLAG_*` bits.
    pub ray_flags: u32,
    pub mask: u32,
    /// The mask is a run-time value's low byte (`VICTORY_SHADER_RT_M2_PROVE_V2`):
    /// `mask` is then `0xff`.
    pub mask_dynamic: bool,
    /// The hardware accepts opaque triangles itself (the opaque path).
    pub shows: bool,
    /// Ray flags looked up at run time.
    pub dynamic: bool,
    /// Why the static fold proved no flags ([`crate::rays::flags::Analysis::why`]):
    /// empty where it did.
    pub why: Vec<&'static str>,
    /// Why the lane walk proved no first hit (`VICTORY_SHADER_RT_FIRST_HIT`,
    /// [`crate::rays::flags::Analysis::first_hit_why`]): `None` where it did,
    /// where no flags are proven, or with the lever off.
    pub first_hit_why: Option<&'static str>,
}

impl RtLift {
    pub fn is_empty(&self) -> bool {
        self.lifted == 0 && self.refused.is_empty()
    }
}

thread_local! {
    /// The lift reports of the forms lowered for the program being
    /// translated, by their DXIL (only programs with node tests, with the
    /// lift on).
    static RT_BUILT: std::cell::RefCell<Vec<(Vec<u8>, RtLift)>> = const { std::cell::RefCell::new(Vec::new()) };
    static LAST_RT: std::cell::RefCell<RtLift> = const { std::cell::RefCell::new(RtLift { lifted: 0, refused: Vec::new(), traces: Vec::new() }) };
}

/// [`RtLift`] of the last shader translated on this thread: the form it was
/// translated in (empty with the lift off or no node tests).
pub fn last_rt_lift() -> RtLift {
    LAST_RT.with_borrow(Clone::clone)
}

/// Runs `f` (a translation) and gives [`last_wave`] and [`last_rt_lift`] back what they said
/// before it: the direct MSL printer translates a program again only to print it
/// ([`crate::msl::kernel_for`]), and the program's own translation stays the last one.
pub(crate) fn keeping_last_translation<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(Option<u32>, RtLift);
    impl Drop for Restore {
        fn drop(&mut self) {
            LAST_WAVE.set(self.0);
            LAST_RT.set(std::mem::take(&mut self.1));
        }
    }
    let _restore = Restore(LAST_WAVE.get(), last_rt_lift());
    f()
}

/// The clean-up passes that run over a translated program before it is
/// written (`bitcode::opt`): a set of that module's pass bits. Every pass
/// is exact, so the switch is for telling a translator fault from a
/// clean-up fault, and for measuring what the clean-up is worth.
/// `VICTORY_SHADER_OPT`:
/// - unset: the default passes (12351: the base passes 63 and 4096, 8192).
/// - `0`: none of its own (the module as the lowering made it once the four default-on pass
///   switches below are `0` too).
/// - a number (decimal or `0x` hex): those passes; 1 dead code, 2 constants
///   and identities, 4 one instruction for one value, 8 what a branch taken
///   says about its condition, 16 one read for one place within a block,
///   32 a first-lane read of two host waves without the round that asks
///   which half has a lane (where every lane has one),
///   128 extended algebraic/bitwise/shift/compare/select folds and canonical
///   comparison reuse/facts (not on unless asked),
///   256 alias-aware private-global forwarding, shared-memory load reuse, and
///   overwritten-store elimination (not on unless asked),
///   512 pure loop-invariant code motion for guaranteed loop blocks and
///   in-bounds constant-table loads (not on unless asked),
///   1024 adjacent and read-after-read redundant barrier elimination (not on
///   unless asked),
///   2048 speculative loop-invariant hoisting of non-trapping ALU and pure
///   math out of conditional loop blocks (not on unless asked),
///   4096 a value kept for the lanes a guard leaves out, read only where the
///   guard holds: its new value (ProjectLeonida/mandy GUARDS),
///   8192 conjunctions of lane conditions with their terms in the order they
///   were made (mandy CHAINS),
///   16384 4096 by implication and reader by reader, in its place (EXEC-SSA;
///   also by `VICTORY_SHADER_EXEC_SSA`, on unless `0`),
///   32768 hoisted values made again near their readers where register
///   pressure is high (REMAT; also by `VICTORY_SHADER_REMAT`, on unless
///   `0`). `65535` is every pass; `63` the passes of before GUARDS and
///   CHAINS; bit 64 is unused here.
///
/// `VICTORY_SHADER_EXEC_SSA_V2` (on unless `0`) adds 65536 (EXEC-SSA with shift and integer
/// division readers refused operand by operand, `bitcode::opt::EXEC_SSA_V2`, nothing without
/// 16384), a bit `VICTORY_SHADER_OPT` cannot set.
///
/// Bit 131072 (lane reads hoisted far ahead of their readers moved down to them where
/// register pressure is high: SINK_D) is never this switch's: only
/// `VICTORY_SHADER_SINK_D_LOADS` (on unless `0`) adds it. Bit 262144 (the same moves for a
/// pixel program's implicit-LOD samples, only where exactly the lanes that ran them run:
/// SINK_SAMPLES) is only `VICTORY_SHADER_SINK_SAMPLES=1`'s. Bit 524288 (pure operations
/// moved down to their readers where no point keeps more registers: SPILL_SHRINK) is only
/// `VICTORY_SHADER_SPILL_SHRINK=1`'s. Bit 1048576 (integer known-bits and shift-pair folds:
/// INT_OPT) is only `VICTORY_SHADER_INT_OPT=1`'s. Bit 2097152 (view-word reads of the host's
/// `SLOT_STRIDES` buffer one value across stores and, at low pressure, blocks: PURE_SLOT_STRIDES) is only
/// `VICTORY_SHADER_PURE_SLOT_STRIDES=1`'s. Bit 4194304 (split long live ranges within a
/// hot basic block: LOCAL_REMAT) is only `VICTORY_SHADER_LOCAL_REMAT=1`'s. Bit 8388608
/// (frequency-ordered conjunctions: CHAINS_FREQ) is only `VICTORY_SHADER_CHAINS_FREQ=1`'s. Bit
/// 16777216 (EXEC-SSA reading overwritten guarded writes through on a select's false arm, and
/// ignoring dead readers: EXEC_SSA_V3, nothing without 16384) is only
/// `VICTORY_SHADER_EXEC_SSA_V3=1`'s. Bit 33554432 (size queries reused and the spill diet's
/// folds: SPILL_DIET_V2) is only `VICTORY_SHADER_SPILL_DIET_V2=1`'s. Bit 67108864 (fewer
/// false poison sources for EXEC-SSA: POISON_EXACT, nothing without 16384, the Metal host only)
/// is only `VICTORY_SHADER_POISON_EXACT=1`'s. Bit 134217728 (32-bit halves of a ray-query
/// program's 64-bit address arithmetic behind a register guard: RT_DIET) is only
/// `VICTORY_SHADER_RT_DIET=1`'s. Bit 1073741824 (lane bounds for EXEC-SSA's poison analysis:
/// POISON_BOUNDS) is only `VICTORY_SHADER_POISON_BOUNDS=1`'s, which the host reads and hands
/// over ([`set_poison_bounds`]). Bit 2147483648 (proven float minimum and maximum zero fixups
/// left out: ZERO_SIGN) is only `VICTORY_SHADER_ZERO_SIGN=1`'s (or `on`), which the host reads
/// and hands over ([`set_zero_sign`]).
///
/// The four pass switches are on by default since Wave 8 (ABBA-proven in Wave 7): unset,
/// empty or `1` adds the pass, any other value (`0` say) turns it off, even where
/// `VICTORY_SHADER_OPT` sets its bit (16384 or 32768).
///
/// Part of the translation: the shader cache keys on it (`victory-gpu`'s
/// does).
pub fn shader_opt() -> u32 {
    #[cfg(test)]
    if let Some(passes) = TEST_SHADER_OPT.get() {
        return passes;
    }
    static PASSES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PASSES.get_or_init(|| {
        combine_passes(
            std::env::var("VICTORY_SHADER_OPT").ok().as_deref(),
            std::env::var("VICTORY_SHADER_EXEC_SSA").ok().as_deref(),
            std::env::var("VICTORY_SHADER_EXEC_SSA_V2").ok().as_deref(),
            std::env::var("VICTORY_SHADER_REMAT").ok().as_deref(),
            std::env::var("VICTORY_SHADER_SINK_D_LOADS").ok().as_deref(),
        ) | parse_sink_samples(std::env::var("VICTORY_SHADER_SINK_SAMPLES").ok().as_deref())
            | parse_spill_shrink(std::env::var("VICTORY_SHADER_SPILL_SHRINK").ok().as_deref())
            | parse_int_opt_pass(std::env::var("VICTORY_SHADER_INT_OPT").ok().as_deref())
            | parse_pure_slot_strides(
                std::env::var("VICTORY_SHADER_PURE_SLOT_STRIDES").ok().as_deref(),
            )
            | parse_local_remat(std::env::var("VICTORY_SHADER_LOCAL_REMAT").ok().as_deref())
            | parse_chains_freq(std::env::var("VICTORY_SHADER_CHAINS_FREQ").ok().as_deref())
            | parse_exec_ssa_v3(std::env::var("VICTORY_SHADER_EXEC_SSA_V3").ok().as_deref())
            | parse_spill_diet_v2(std::env::var("VICTORY_SHADER_SPILL_DIET_V2").ok().as_deref())
            | parse_rt_diet(std::env::var("VICTORY_SHADER_RT_DIET").ok().as_deref())
            | parse_poison_exact(std::env::var("VICTORY_SHADER_POISON_EXACT").ok().as_deref())
            | parse_typed_buf_cse(std::env::var("VICTORY_SHADER_TYPED_BUF_CSE").ok().as_deref())
            | parse_typed_buf_v2_pass(std::env::var("VICTORY_SHADER_TYPED_BUF_V2").ok().as_deref())
    }) | if poison_bounds() { bitcode::opt::POISON_BOUNDS } else { 0 }
        | if zero_sign() { bitcode::opt::ZERO_SIGN } else { 0 }
}

/// Whether a `VICTORY_SHADER_ZERO_SIGN` value (unset: `None`) adds the pass bit
/// `bitcode::opt::ZERO_SIGN` (default off): `1` or `on`, trimmed. Pure: the host reads the
/// switch (`victory-gpu` `dxil_warm::set_metal_shader_target`) and hands the answer to
/// [`set_zero_sign`].
pub fn zero_sign_for(value: Option<&str>) -> bool {
    bitcode::opt::zero_sign_pass_for(value) != 0
}

/// Whether [`shader_opt`] carries `bitcode::opt::ZERO_SIGN` ([`set_zero_sign`]).
static ZERO_SIGN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Sets [`zero_sign`] for the translations to come. Part of the translation through
/// [`shader_opt`], which the shader cache hashes.
pub fn set_zero_sign(on: bool) {
    ZERO_SIGN.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether proven float minimum and maximum zero fixups are left out
/// (`bitcode/opt/zero_sign.rs`, [`set_zero_sign`]; off by default).
pub fn zero_sign() -> bool {
    if let Some(value) = overrides::get(overrides::Switch::ZeroSign) { return zero_sign_for(value.as_deref()); }
    ZERO_SIGN.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether a `VICTORY_SHADER_TYPED_BUF_CSE` value (unset: `None`) turns on
/// `bitcode::opt::TYPED_BUF_CSE` and Direct MSL typed-buffer CSE (Wave 12 W12-266,
/// default off): `1` or `on`, trimmed, matching `OFF_UNLESS_ON_LEVERS`. Pure, for testing.
pub fn typed_buf_cse_for(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

/// The pass bit `VICTORY_SHADER_TYPED_BUF_CSE` adds ([`typed_buf_cse_for`]).
fn parse_typed_buf_cse(value: Option<&str>) -> u32 {
    if typed_buf_cse_for(value) { bitcode::opt::TYPED_BUF_CSE } else { 0 }
}

/// Whether [`shader_opt`] has `bitcode::opt::TYPED_BUF_CSE` (`VICTORY_SHADER_TYPED_BUF_CSE=1|on`).
pub fn typed_buf_cse() -> bool {
    shader_opt() & bitcode::opt::TYPED_BUF_CSE != 0
}

/// Whether a `VICTORY_SHADER_PS_OPT_V1` value (unset: `None`) turns on Wave 12 W12-317
/// lossless pixel shader optimizations (Part 3A static loop-bound elision, Part 3B
/// intra-block register-pressure sink, Part 3C Direct MSL conservative depth/coverage
/// outputs; default off): `1` or `on`, trimmed, matching `OFF_UNLESS_ON_LEVERS`.
pub fn ps_opt_v1_for(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

thread_local! {
    /// Per-thread override for [`ps_opt_v1`], used by tests and offline probes.
    static PS_OPT_V1_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with `VICTORY_SHADER_PS_OPT_V1` set to `on` on this thread.
pub fn with_ps_opt_v1<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PS_OPT_V1_OVERRIDE.set(self.0);
        }
    }
    let prev = PS_OPT_V1_OVERRIDE.replace(Some(on));
    let _restore = Restore(prev);
    f()
}

/// Whether `VICTORY_SHADER_PS_OPT_V1` is active (`1` or `on`, default off).
pub fn ps_opt_v1() -> bool {
    if let Some(on) = PS_OPT_V1_OVERRIDE.get() {
        return on;
    }
    if let Some(value) = overrides::get(overrides::Switch::PsOptV1) { return ps_opt_v1_for(value.as_deref()); }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| ps_opt_v1_for(std::env::var("VICTORY_SHADER_PS_OPT_V1").ok().as_deref()))
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_TYPED_BUF_V2: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Whether a `VICTORY_SHADER_TYPED_BUF_V2` value (unset: `None`) enables W12-318 lossless
/// typed-buffer v2 IR CSE (`1` or `on`, trimmed, default off, matching `OFF_UNLESS_ON_LEVERS`).
/// Pure, for testing.
pub fn typed_buf_v2_for(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

/// The pass bit `VICTORY_SHADER_TYPED_BUF_V2` adds ([`typed_buf_v2_for`]): runs
/// `bitcode::opt::TYPED_BUF_CSE` in v2 mode (MAX_GROUP_LOADS 64, loop-invariant
/// `SLOT_STRIDES`/`annotateHandle` hoisting, sibling LCA class CSE, and extended
/// diamond grouping).
pub(crate) fn parse_typed_buf_v2_pass(value: Option<&str>) -> u32 {
    if typed_buf_v2_for(value) { bitcode::opt::TYPED_BUF_CSE } else { 0 }
}

/// Whether `VICTORY_SHADER_TYPED_BUF_V2` is on (`1` or `on`, default off, W12-318).
pub fn typed_buf_v2() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_TYPED_BUF_V2.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| typed_buf_v2_for(std::env::var("VICTORY_SHADER_TYPED_BUF_V2").ok().as_deref()))
}

/// The effective value of `VICTORY_SHADER_LOCAL_REMAT` (default off), also used in the
/// shader-cache and Metal PSO fingerprints.
pub fn local_remat_for(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

fn parse_local_remat(value: Option<&str>) -> u32 {
    if local_remat_for(value) { bitcode::opt::LOCAL_REMAT } else { 0 }
}

/// Whether `VICTORY_SHADER_INT_OPT` is on (Wave 9-6, default off): `1` turns it on, unset,
/// empty, `0` or any other value leave it off, so unset translates (and keys) as before. On,
/// the lowering drops the bit tests for NaN of float compares and medians whose source
/// `VICTORY_FLOAT_LEAN=3` proves never NaN (`lower::float_lean`), and the clean-up runs
/// `bitcode::opt::INT_OPT` (integer known-bits and shift-pair folds, `bitcode/opt/int_opt.rs`).
/// Read once. Part of the translation: `victory-gpu`'s shader cache hashes the switch by name
/// (`TRANSLATION_SWITCHES`) and its pass bit through [`shader_opt`].
pub fn shader_int_opt() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_INT_OPT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_int_opt(std::env::var("VICTORY_SHADER_INT_OPT").ok().as_deref()))
}

/// `VICTORY_SHADER_INT_OPT`'s value ([`shader_int_opt`]): on for `1` only. Pure, for testing.
fn parse_int_opt(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// The pass bit `VICTORY_SHADER_INT_OPT` adds: `bitcode::opt::INT_OPT` for `1`, none
/// otherwise. Pure, for testing.
fn parse_int_opt_pass(value: Option<&str>) -> u32 {
    if parse_int_opt(value) { bitcode::opt::INT_OPT } else { 0 }
}

/// Whether a `VICTORY_SHADER_PURE_SLOT_STRIDES` value (unset: `None`) turns on
/// `bitcode::opt::PURE_SLOT_STRIDES` (Wave 10 W10-B1, default off): `1` only, so unset, empty
/// and `0` translate as before. The shader cache hashes it as this effective value
/// (`victory-gpu`'s `TRANSLATION_SWITCHES`). Pure, for testing.
pub fn pure_slot_strides_for(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// The pass bit `VICTORY_SHADER_PURE_SLOT_STRIDES` adds ([`pure_slot_strides_for`]).
fn parse_pure_slot_strides(value: Option<&str>) -> u32 {
    if pure_slot_strides_for(value) { bitcode::opt::PURE_SLOT_STRIDES } else { 0 }
}

/// Whether the opt-in frequency ordering of i1 conjunctions is requested. Shared with the
/// shader cache so equivalent off spellings hash alike.
pub fn chains_freq_for(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

fn parse_chains_freq(value: Option<&str>) -> u32 {
    if chains_freq_for(value) { bitcode::opt::CHAINS_FREQ } else { 0 }
}

/// Whether a `VICTORY_SHADER_EXEC_SSA_V3` value (unset: `None`) turns on
/// `bitcode::opt::EXEC_SSA_V3` (Wave 12 W12-17, default off): `1` only, so unset, empty and `0`
/// translate as before. The shader cache (and through it the Metal PSO identity) hashes it as
/// this effective value (`victory-gpu`'s `TRANSLATION_SWITCHES`). Pure, for testing.
pub fn exec_ssa_v3_for(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// The pass bit `VICTORY_SHADER_EXEC_SSA_V3` adds ([`exec_ssa_v3_for`]).
fn parse_exec_ssa_v3(value: Option<&str>) -> u32 {
    if exec_ssa_v3_for(value) { bitcode::opt::EXEC_SSA_V3 } else { 0 }
}

/// Whether a `VICTORY_SHADER_SPILL_DIET_V2` value (unset: `None`) turns on
/// `bitcode::opt::SPILL_DIET_V2` (Wave 12, default off): `1` only, so unset, empty and `0`
/// translate as before and [`shader_opt`] keeps its value. The shader cache hashes the switch
/// only when it is on (`victory-gpu`'s `shader_cache::build`). Pure, for testing.
pub fn spill_diet_v2_for(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// The pass bit `VICTORY_SHADER_SPILL_DIET_V2` adds ([`spill_diet_v2_for`]).
fn parse_spill_diet_v2(value: Option<&str>) -> u32 {
    if spill_diet_v2_for(value) { bitcode::opt::SPILL_DIET_V2 } else { 0 }
}

/// Whether a `VICTORY_SHADER_RT_DIET` value (unset: `None`) turns on `bitcode::opt::RT_DIET`
/// (Wave 12 W12-195, default off): `1` only, so unset, empty and `0` translate as before and
/// [`shader_opt`] keeps its value. The shader cache hashes the switch only when it is on.
/// Pure, for testing.
pub fn rt_diet_for(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// The pass bit `VICTORY_SHADER_RT_DIET` adds ([`rt_diet_for`]).
fn parse_rt_diet(value: Option<&str>) -> u32 {
    if rt_diet_for(value) { bitcode::opt::RT_DIET } else { 0 }
}

/// Whether a `VICTORY_SHADER_POISON_EXACT` value (unset: `None`) turns on
/// `bitcode::opt::POISON_EXACT` (Wave 12 W12-170, default off): `1` only, so unset, empty and
/// `0` translate as before. Pure, for testing.
pub fn poison_exact_for(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// The pass bit `VICTORY_SHADER_POISON_EXACT` adds ([`poison_exact_for`]).
fn parse_poison_exact(value: Option<&str>) -> u32 {
    if poison_exact_for(value) { bitcode::opt::POISON_EXACT } else { 0 }
}

/// Whether a `VICTORY_SHADER_CVT_LEAN` value (unset: `None`) turns on the six-instruction
/// `v_cvt_u32_f32` (`lower/cvt_lean.rs`; default off): `1` or `on`, trimmed. Pure: the host
/// reads the switch (`victory-gpu` `dxil_warm::set_metal_shader_target`) and hands the answer
/// to [`set_cvt_lean`].
pub fn cvt_lean_for(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

/// Whether the lowering writes `v_cvt_u32_f32` in six instructions ([`set_cvt_lean`]).
static CVT_LEAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Sets [`cvt_lean`] for the translations to come. Part of the translation: the shader cache
/// and the Metal PSO identity hash `VICTORY_SHADER_CVT_LEAN=1` when it is on.
pub fn set_cvt_lean(on: bool) {
    CVT_LEAN.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether a `VICTORY_SHADER_POISON_BOUNDS` value (unset: `None`) adds the pass bit
/// `bitcode::opt::POISON_BOUNDS` (default off): `1` or `on`, trimmed (an `OFF_UNLESS_ON_LEVERS`
/// lever of the launcher), so unset, empty and `0` translate (and key) as before. Pure: the host
/// reads the switch (`victory-gpu`
/// `dxil_warm::set_metal_shader_target`) and hands the answer to [`set_poison_bounds`].
pub fn poison_bounds_for(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

/// Whether [`shader_opt`] carries `bitcode::opt::POISON_BOUNDS` ([`set_poison_bounds`]).
static POISON_BOUNDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Sets [`poison_bounds`] for the translations to come. Part of the translation through
/// [`shader_opt`], which the shader cache hashes.
pub fn set_poison_bounds(on: bool) {
    POISON_BOUNDS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether EXEC-SSA's poison analysis takes lane bounds (`bitcode/opt/poison_bounds.rs`,
/// [`set_poison_bounds`]; off by default).
pub fn poison_bounds() -> bool {
    if let Some(value) = overrides::get(overrides::Switch::PoisonBounds) { return poison_bounds_for(value.as_deref()); }
    POISON_BOUNDS.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// [`shader_int_opt`] for this test thread, when set (the lowering side only: the pass bit
    /// is [`shader_opt`]'s, read once per process).
    pub(crate) static TEST_INT_OPT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// [`shader_opt`] for this test thread, when set: the passes the clean-up of a whole
    /// translation (`Shader::finish_with_module`) is asked for, as the switches would make them.
    pub(crate) static TEST_SHADER_OPT: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    /// [`cvt_lean`] for this test thread, when set.
    pub(crate) static TEST_CVT_LEAN: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// [`shader_opt`] of the switches' values: `VICTORY_SHADER_OPT`'s passes, each pass switch's
/// bit added when on and cleared when off. Pure, for testing.
fn combine_passes(
    opt: Option<&str>,
    exec_ssa: Option<&str>,
    exec_ssa_v2: Option<&str>,
    remat: Option<&str>,
    sink_d_loads: Option<&str>,
) -> u32 {
    use bitcode::opt::{EXEC_SSA, EXEC_SSA_V2, REMAT, SINK_D};
    let mut passes = parse_shader_opt(opt);
    for (bit, on) in [
        (EXEC_SSA, parse_exec_ssa(exec_ssa)),
        (EXEC_SSA_V2, parse_exec_ssa_v2(exec_ssa_v2)),
        (REMAT, parse_remat(remat)),
        (SINK_D, parse_sink_d_loads(sink_d_loads)),
    ] {
        passes = passes & !bit | on;
    }
    passes
}

/// The pass bit `VICTORY_SHADER_SINK_SAMPLES` adds (Wave 8, default off):
/// `bitcode::opt::SINK_SAMPLES` for `1`, none otherwise, so unset and `0` translate (and key)
/// as before. Hashed by the shader cache through [`shader_opt`]; the Metal PSO identity hashes
/// it when on ([`sink_samples`]). Pure, for testing.
fn parse_sink_samples(value: Option<&str>) -> u32 {
    if value.map(str::trim) == Some("1") { bitcode::opt::SINK_SAMPLES } else { 0 }
}

/// Whether a `VICTORY_SHADER_SPILL_SHRINK` value (unset: `None`) turns on
/// `bitcode::opt::SPILL_SHRINK` (Wave 9-5, default off): `1` only, so unset, empty and `0`
/// translate as before. The shader cache hashes it as this effective value
/// (`victory-gpu`'s `TRANSLATION_SWITCHES`). Pure, for testing.
pub fn spill_shrink_for(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// Whether a `VICTORY_SHADER_LEGACY_MUL_OPT` value (unset: `None`) turns on the one-compare
/// zero test of a legacy multiply's two factors (W11-10, `lower/float_lean.rs`
/// `min_zero_test`; default off): `1` only, so unset, empty and `0` translate as before. The
/// shader cache hashes it as this effective value (`victory-gpu`'s `TRANSLATION_SWITCHES`).
/// Pure, for testing.
pub fn legacy_mul_opt_for(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// Whether a `VICTORY_SHADER_SAMPLE_VIEW_MIN_LOD` value (unset: `None`) passes the view's
/// minimum LOD as the clamp operand of implicit and gradient samples (W12-160b,
/// `lower/sample.rs` `view_clamp`; default off): `1` only, so unset, empty and `0` translate
/// as before. The shader cache hashes it as this effective value (`victory-gpu`'s
/// `TRANSLATION_SWITCHES`). Pure, for testing.
pub fn sample_view_min_lod_for(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// Whether a `VICTORY_SHADER_NATIVE_FCMP` value (unset: `None`) asks for native IEEE float
/// predicates: `1` only. Asking is not enough: see [`native_fcmp_effective`]. Direct MSL is
/// disabled while the switch is in effect. Pure, for testing.
pub fn native_fcmp_for(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// `IRCompatibilityFlagDisableNanInfOptimization`: without it MSC may fold `fcmp uno x, x`.
const MSC_COMPAT_DISABLE_NAN_INF_OPT: u32 = 0x200;

/// Whether a `VICTORY_MSC_COMPAT_FLAGS` value (unset: `None`) gives the converter
/// `DisableNanInfOptimization`, read exactly as `msc_opts_read` (`msc_unix.c`) and
/// `victory-metal`'s `msc/options.rs` read it: unset, empty, `default` and any refused value
/// are the default `0xd`; `bounds` is `0x1`, `none` is `0`; otherwise `0x`/`0X` and hex digits
/// only, no bit past `0x7ff`, no trimming. Pure, for testing.
pub fn msc_preserves_nan_for(compat: Option<&str>) -> bool {
    const DEFAULT: u32 = 0xd;
    const KNOWN: u64 = 0x7FF;
    let flags = match compat {
        None | Some("" | "default") => DEFAULT,
        Some("bounds") => 0x1,
        Some("none") => 0,
        Some(v) => v
            .strip_prefix("0x")
            .or_else(|| v.strip_prefix("0X"))
            .filter(|d| !d.is_empty() && d.bytes().all(|c| c.is_ascii_hexdigit()))
            .and_then(|d| u64::from_str_radix(d, 16).ok())
            .filter(|mask| mask & !KNOWN == 0)
            .map_or(DEFAULT, |mask| mask as u32),
    };
    flags & MSC_COMPAT_DISABLE_NAN_INF_OPT != 0
}

/// Whether native IEEE float predicates are in effect for these `VICTORY_SHADER_NATIVE_FCMP`
/// and `VICTORY_MSC_COMPAT_FLAGS` values: asked for ([`native_fcmp_for`]) and with MSC keeping
/// NaN comparisons ([`msc_preserves_nan_for`], `0x20d`), so a NaN guard (`fcmp uno x, x`) is
/// never folded away. The shader cache hashes this effective value. Pure, for testing.
pub fn native_fcmp_effective(value: Option<&str>, compat: Option<&str>) -> bool {
    native_fcmp_for(value) && msc_preserves_nan_for(compat)
}

/// [`native_fcmp_effective`] of this process's environment (`victory-gpu` warns when the
/// switch is asked for without `0x200`).
pub fn native_fcmp() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NATIVE_FCMP.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("VICTORY_SHADER_NATIVE_FCMP").ok();
        // The MSC flags are hashed only through NATIVE_FCMP's effective value.
        let compat = |name: &str| std::env::var(name).ok();
        native_fcmp_effective(asked.as_deref(), compat("VICTORY_MSC_COMPAT_FLAGS").as_deref())
    })
}

#[cfg(test)]
thread_local! {
    static TEST_NATIVE_FCMP: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether a `VICTORY_SHADER_NAN_LATTICE` value (unset: `None`) turns on the never-NaN lattice
/// (W12-18, `lower/float_lean.rs` `nan_lattice`; default off): `1` only, so unset, empty and `0`
/// translate as before. The shader cache hashes it as this effective value (`victory-gpu`'s
/// `TRANSLATION_SWITCHES`). Pure, for testing.
pub fn nan_lattice_for(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// Whether a `VICTORY_SHADER_F16_NEAREST_NATIVE` value (unset: `None`) lowers the console's
/// round-to-nearest f32 to f16 conversion (`v_cvt_f16_f32` and the f16 arithmetic rounded
/// through it) as one `fptrunc float to half` (W12-40, `lower/round16.rs`; default off) where
/// native 16-bit operations are on and the 16-bit rounding is provably to nearest even with
/// denormals kept: `1` only, so unset, empty and `0` translate as before. The shader cache
/// hashes it as this effective value (`victory-gpu`'s `TRANSLATION_SWITCHES`). Pure, for
/// testing.
pub fn f16_nearest_native_for(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// Whether `VICTORY_SHADER_F16_NEAREST_NATIVE` is `1` (read once, [`f16_nearest_native_for`]):
/// the conversion reads the entry FLOAT_MODE, so a container made from pieces records it
/// under this switch as under [`f16_packed_on`] ([`crate::pieces::Draft::record_float_mode`]).
pub fn f16_nearest_native_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| f16_nearest_native_for(std::env::var("VICTORY_SHADER_F16_NEAREST_NATIVE").ok().as_deref()))
}

/// Whether a `VICTORY_SHADER_APPLE9_ATOMIC64_NO_ROV` value (unset: `None`) asks for the host's
/// native 64-bit texture max (Apple9: `atomic_max` on an `RG32Uint` texture) in place of the
/// raster-ordered read, compare and write (W12-35; `lower/image.rs` `native_umax64`): `1` only.
/// Asking is not enough: see [`apple9_atomic64_effective`]. Pure, for testing.
pub fn apple9_atomic64_no_rov_for(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// Whether `VICTORY_MSC_GPU_FAMILY` and `VICTORY_MSC_DEPLOY_TARGET` values (unset: `None`) give
/// the converter a family with 64-bit texture atomics, read exactly as `msc_opts_read`
/// (`msc_unix.c`) and `victory-metal`'s `msc/options.rs` read them: `apple9` or `apple10` (the
/// default is `apple7`; no trimming), and a deployment target of macOS 15 or later (Metal 3.2;
/// digits in one to three dot-separated groups, shorter than 16 characters; unset, empty,
/// `default`, `none` and any refused value mean none). Pure, for testing.
pub fn msc_atomic64_host_for(family: Option<&str>, deploy_target: Option<&str>) -> bool {
    let family = matches!(family, Some("apple9" | "apple10"));
    let digits = |group: &str| !group.is_empty() && group.bytes().all(|c| c.is_ascii_digit());
    let target = deploy_target
        .filter(|v| v.len() < 16 && v.split('.').count() <= 3 && v.split('.').all(digits))
        .and_then(|v| v.split('.').next()?.parse::<u64>().ok());
    family && target.is_some_and(|major| major >= 15)
}

/// Whether native 64-bit texture maxima are in effect for these
/// `VICTORY_SHADER_APPLE9_ATOMIC64_NO_ROV`, `VICTORY_MSC_GPU_FAMILY` and
/// `VICTORY_MSC_DEPLOY_TARGET` values: asked for ([`apple9_atomic64_no_rov_for`]) and on a
/// converter target that has them ([`msc_atomic64_host_for`]). The shader cache hashes this
/// effective value (`victory-gpu`'s `TRANSLATION_SWITCHES`), and `victory-gpu` stores
/// `R32G32_TYPELESS` UAV textures as atomic-capable `RG32Uint` only while it holds. Pure, for
/// testing.
pub fn apple9_atomic64_effective(value: Option<&str>, family: Option<&str>, deploy_target: Option<&str>) -> bool {
    apple9_atomic64_no_rov_for(value) && msc_atomic64_host_for(family, deploy_target)
}

/// [`apple9_atomic64_effective`] of this process's environment, read once.
pub fn apple9_atomic64_no_rov() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_APPLE9_ATOMIC64_NO_ROV.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("VICTORY_SHADER_APPLE9_ATOMIC64_NO_ROV").ok();
        // The MSC options are hashed only through this switch's effective value.
        let msc = |name: &str| std::env::var(name).ok();
        apple9_atomic64_effective(
            asked.as_deref(),
            msc("VICTORY_MSC_GPU_FAMILY").as_deref(),
            msc("VICTORY_MSC_DEPLOY_TARGET").as_deref(),
        )
    })
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_APPLE9_ATOMIC64_NO_ROV: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The pass bit `VICTORY_SHADER_SPILL_SHRINK` adds ([`spill_shrink_for`]).
fn parse_spill_shrink(value: Option<&str>) -> u32 {
    if spill_shrink_for(value) { bitcode::opt::SPILL_SHRINK } else { 0 }
}

/// Whether [`shader_opt`] runs `bitcode::opt::SPILL_SHRINK`.
pub fn spill_shrink() -> bool {
    shader_opt() & bitcode::opt::SPILL_SHRINK != 0
}

/// Whether [`shader_opt`] runs `bitcode::opt::SINK_SAMPLES`.
pub fn sink_samples() -> bool {
    shader_opt() & bitcode::opt::SINK_SAMPLES != 0
}

/// Whether [`shader_opt`] has `bitcode::opt::SPILL_DIET_V2` (`VICTORY_SHADER_SPILL_DIET_V2=1`).
pub fn spill_diet_v2() -> bool {
    shader_opt() & bitcode::opt::SPILL_DIET_V2 != 0
}

/// Whether [`shader_opt`] has `bitcode::opt::RT_DIET` (`VICTORY_SHADER_RT_DIET=1`).
pub fn rt_diet() -> bool {
    shader_opt() & bitcode::opt::RT_DIET != 0
}

/// Whether [`shader_opt`] has `bitcode::opt::POISON_EXACT` (`VICTORY_SHADER_POISON_EXACT=1`).
pub fn poison_exact() -> bool {
    shader_opt() & bitcode::opt::POISON_EXACT != 0
}

/// Whether the lowering writes `v_cvt_u32_f32` in six instructions (`lower/cvt_lean.rs`,
/// [`set_cvt_lean`]; off by default).
pub fn cvt_lean() -> bool {
    if let Some(value) = overrides::get(overrides::Switch::CvtLean) { return cvt_lean_for(value.as_deref()); }
    #[cfg(test)]
    if let Some(on) = TEST_CVT_LEAN.get() {
        return on;
    }
    CVT_LEAN.load(std::sync::atomic::Ordering::Relaxed)
}

/// REMAT's copy budget per program for a `VICTORY_SHADER_REMAT_CAP` value (unset: `None`):
/// what the pass reads, so the shader cache keys spellings of one budget alike.
pub fn remat_cap_for(value: Option<&str>) -> usize {
    bitcode::opt::parse_remat_cap(value)
}

/// What the shader cache hashes for a `VICTORY_SHADER_REMAT_V2` value (unset: `None`; Wave 12
/// W12-241, default off): `None` when off (unset, empty, `0` or any other value), so within
/// a build off spellings hash identically to unset; `wide` for `wide`, `1` or `on`; `cbuf` for
/// `cbuf` (trimmed, any case). Pure, for testing.
pub fn remat_v2_key_for(value: Option<&str>) -> Option<&'static str> {
    bitcode::opt::parse_remat_v2(value).key()
}

/// Effective `VICTORY_SHADER_REMAT_V2` key given `VICTORY_SHADER_REMAT` and
/// `VICTORY_SHADER_REMAT_V2`: `None` whenever the parent REMAT pass is disabled. Pure, for
/// testing and the shader cache.
pub fn remat_v2_key_effective(remat: Option<&str>, v2: Option<&str>) -> Option<&'static str> {
    if !pass_switch_on(remat) {
        return None;
    }
    remat_v2_key_for(v2)
}

/// [`remat_v2_key_for`] of this run's `VICTORY_SHADER_REMAT_V2` when REMAT itself is enabled
/// (`shader_opt() & bitcode::opt::REMAT != 0`); `None` when REMAT is disabled.
pub fn remat_v2_key() -> Option<&'static str> {
    if shader_opt() & bitcode::opt::REMAT == 0 {
        return None;
    }
    bitcode::opt::remat_v2().key()
}

/// REMAT's copy budget for a `VICTORY_SHADER_REMAT_CAP` value under a `VICTORY_SHADER_REMAT_V2`
/// value: [`remat_cap_for`]'s, or 4096 for an unset or empty cap with the mode on.
pub fn remat_cap_v2_for(cap: Option<&str>, mode: Option<&str>) -> usize {
    bitcode::opt::remat_cap_v2_for(cap, bitcode::opt::parse_remat_v2(mode))
}

/// REMAT's copy budget for `VICTORY_SHADER_REMAT_CAP` under both `VICTORY_SHADER_REMAT_V2` and
/// `VICTORY_SHADER_REMAT_V3`: 4096 when unset/empty and either `v2` or `v3` IR remat is active.
pub fn remat_cap_v2_v3_for(cap: Option<&str>, v2: Option<&str>, v3: Option<&str>) -> usize {
    let eff = bitcode::opt::remat_effective_v2(
        bitcode::opt::parse_remat_v2(v2),
        bitcode::opt::parse_remat_v3(v3),
    );
    bitcode::opt::remat_cap_v2_for(cap, eff)
}

/// What the shader cache hashes for a `VICTORY_SHADER_REMAT_V3` value (unset: `None`; Wave 12
/// W12-265, default off): `None` when off (unset, empty, `0`, `off`, or any other value),
/// `"on"` for `1` or `on`, `"remat"` for `remat`, `"fold"` for `fold` (trimmed, any case).
pub fn remat_v3_key_for(value: Option<&str>) -> Option<&'static str> {
    bitcode::opt::parse_remat_v3(value).key()
}

/// Effective IR `VICTORY_SHADER_REMAT_V3` key given `VICTORY_SHADER_REMAT` and
/// `VICTORY_SHADER_REMAT_V3`: `None` when the IR remat part of `REMAT_V3` is inactive (either
/// `REMAT=0` or `REMAT_V3` is `off`/`fold`). Pure, for testing and the DXIL shader cache.
pub fn remat_v3_ir_key_effective(remat: Option<&str>, v3: Option<&str>) -> Option<&'static str> {
    if !pass_switch_on(remat) {
        return None;
    }
    let parsed = bitcode::opt::parse_remat_v3(v3);
    if parsed.remat_on() { parsed.key() } else { None }
}

/// Effective IR `VICTORY_SHADER_REMAT_V3` key for this run's env (`None` when `REMAT=0` or
/// `REMAT_V3` IR remat is off).
pub fn remat_v3_ir_key() -> Option<&'static str> {
    if shader_opt() & bitcode::opt::REMAT == 0 {
        return None;
    }
    let parsed = bitcode::opt::remat_v3();
    if parsed.remat_on() { parsed.key() } else { None }
}

/// Whether `VICTORY_SHADER_REMAT_V3`'s Direct MSL bool/copy folding is active for `value`.
pub fn remat_v3_fold_for(value: Option<&str>) -> bool {
    bitcode::opt::parse_remat_v3(value).fold_on()
}

/// Whether `VICTORY_SHADER_REMAT_V3` is active in any mode (`on`, `remat`, or `fold`) for `value`.
pub fn remat_v3_any_for(value: Option<&str>) -> bool {
    bitcode::opt::parse_remat_v3(value) != bitcode::opt::RematV3::Off
}

/// `VICTORY_SHADER_AGX_SPILL_UNIFORM` mode (Wave 12 W12-284, default off):
/// - `off` / `0` / unset: 100% bit-identical DXIL and Direct MSL.
/// - `1` / `on` / `all`: Rank #1 (type-agnostic `i32`/`f32` spill coloring + selective hot-slot
///   SSA promotion) and Rank #2 (uniform-base `UReg64` bounds & constant-index descriptor caching).
/// - `spill`: Rank #1 only.
/// - `uniform`: Rank #2 only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AgxSpillUniform {
    #[default]
    Off,
    Spill,
    Uniform,
    All,
}

impl AgxSpillUniform {
    /// Parse a `VICTORY_SHADER_AGX_SPILL_UNIFORM` value (trimmed, ASCII case-insensitive).
    pub fn parse(value: Option<&str>) -> Self {
        match value.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "all") => Self::All,
            Some("spill") => Self::Spill,
            Some("uniform") => Self::Uniform,
            _ => Self::Off,
        }
    }

    /// Whether Rank #1 (type-agnostic `i32`/`f32` spill coloring + hot-slot promotion) is active.
    pub fn spill(self) -> bool {
        matches!(self, Self::Spill | Self::All)
    }

    /// Whether Rank #2 (uniform-base `UReg64` bounds + descriptor caching) is active.
    pub fn uniform(self) -> bool {
        matches!(self, Self::Uniform | Self::All)
    }

    /// Canonical mode key when active, `None` when off.
    pub fn key(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::Spill => Some("spill"),
            Self::Uniform => Some("uniform"),
            Self::All => Some("all"),
        }
    }

    /// DXIL cache key: only `spill` changes translated DXIL (`uniform` only affects Direct MSL).
    pub fn dxil_key(self) -> Option<&'static str> {
        self.spill().then_some("spill")
    }

    /// Direct MSL archive stem suffix (placed before `-air`); only `uniform` changes Direct MSL.
    pub fn archive_suffix(self) -> &'static str {
        if self.uniform() { "-agxun" } else { "" }
    }
}

/// [`AgxSpillUniform::parse`] for a `VICTORY_SHADER_AGX_SPILL_UNIFORM` value.
pub fn agx_spill_uniform_for(value: Option<&str>) -> AgxSpillUniform {
    AgxSpillUniform::parse(value)
}

/// This process's `VICTORY_SHADER_AGX_SPILL_UNIFORM` mode (default [`AgxSpillUniform::Off`]).
pub fn agx_spill_uniform() -> AgxSpillUniform {
    #[cfg(test)]
    if let Some(mode) = TEST_AGX_SPILL_UNIFORM.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<AgxSpillUniform> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        AgxSpillUniform::parse(std::env::var("VICTORY_SHADER_AGX_SPILL_UNIFORM").ok().as_deref())
    })
}

/// DXIL cache key for this run's `VICTORY_SHADER_AGX_SPILL_UNIFORM` (`Some("spill")` when Rank #1
/// is active, `None` when off or `uniform`-only).
pub fn agx_spill_uniform_dxil_key() -> Option<&'static str> {
    agx_spill_uniform().dxil_key()
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_AGX_SPILL_UNIFORM: std::cell::Cell<Option<AgxSpillUniform>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub fn with_agx_spill_uniform<R>(mode: AgxSpillUniform, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<AgxSpillUniform>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_AGX_SPILL_UNIFORM.set(self.0);
        }
    }
    let _restore = Restore(TEST_AGX_SPILL_UNIFORM.replace(Some(mode)));
    f()
}

/// Whether a default-on pass switch adds its pass: unset, empty or `1`; any other value (`0`,
/// `off`, `false`) turns it off.
fn pass_switch_on(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), None | Some("" | "1"))
}

/// The pass bit `VICTORY_SHADER_SINK_D_LOADS` adds: `bitcode::opt::SINK_D` unless turned off.
/// Pure, for testing.
fn parse_sink_d_loads(value: Option<&str>) -> u32 {
    if pass_switch_on(value) { bitcode::opt::SINK_D } else { 0 }
}

/// The pass bit `VICTORY_SHADER_REMAT` adds: `bitcode::opt::REMAT` unless turned off. Pure,
/// for testing.
fn parse_remat(value: Option<&str>) -> u32 {
    if pass_switch_on(value) { bitcode::opt::REMAT } else { 0 }
}

/// The pass bit `VICTORY_SHADER_EXEC_SSA` adds: `bitcode::opt::EXEC_SSA` unless turned off.
/// Pure, for testing.
fn parse_exec_ssa(value: Option<&str>) -> u32 {
    if pass_switch_on(value) { bitcode::opt::EXEC_SSA } else { 0 }
}

/// The pass bit `VICTORY_SHADER_EXEC_SSA_V2` adds (Wave 7 W7-EXEC): `bitcode::opt::EXEC_SSA_V2`
/// unless turned off. It refines `bitcode::opt::EXEC_SSA` (shift and integer division readers
/// refused operand by operand) and does nothing without it, so `VICTORY_SHADER_EXEC_SSA=0`
/// turns both off. Hashed by the shader cache through [`shader_opt`] and by name
/// (`victory-gpu`'s `TRANSLATION_SWITCHES`). Pure, for testing.
fn parse_exec_ssa_v2(value: Option<&str>) -> u32 {
    if pass_switch_on(value) { bitcode::opt::EXEC_SSA_V2 } else { 0 }
}

/// Whether [`shader_opt`] runs `bitcode::opt::EXEC_SSA`.
pub fn exec_ssa() -> bool {
    shader_opt() & bitcode::opt::EXEC_SSA != 0
}

/// `VICTORY_SHADER_OPT`'s value; the default passes when it is unset or
/// unreadable. Pure, for testing.
fn parse_shader_opt(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    parsed.map_or(bitcode::opt::DEFAULT, |n| n & bitcode::opt::ALL)
}

/// `VICTORY_SHADER_LOOP_LIMIT`'s value; the default when it is unset,
/// unreadable or 0. Pure, for testing.
fn parse_loop_limit(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    match parsed {
        Some(n) if n > 0 => n,
        _ => lower::LOOP_LIMIT,
    }
}

/// A translated shader and what the host binds for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    pub stage: HwStage,
    /// The DXIL container, hashed as D3D12 expects.
    pub dxil: Vec<u8>,
    /// The user-data dwords the shader reads.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same samplers decoded, `s<n>` at position n: the static sampler
    /// descriptions the host's root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// Root CBVs the shader reads: root parameter indices, each bound as
    /// `b<index>` in [`ROOT_CBV_SPACE`].
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the shader reads: `t<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the shader reads or writes: `u<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_uavs: Vec<u8>,
    /// Heap descriptors that can be selected from root state at bind time.
    pub root_indexed_views: Vec<crate::resource::RootIndexedView>,
    /// Table descriptors (root parameter, dword offset in the table) through
    /// which the shader moves a typed buffer's 16-bit channels as unsigned
    /// integers, in order (port of fxceless/victory-fork #927 by way of
    /// rorodev6/victory-nvidia-megafork 77e13a97): `buffer_*_format_d16_*`
    /// accesses, and whole-dword format loads the program reads only one
    /// half of as a half float. On the console the 16 bits of a channel
    /// move as they are through a 16-bit float view and through a 16-bit
    /// integer one alike (the title keeps half floats, and indices beside
    /// them, in `R16G16B16A16_UINT` and `R16_UINT` buffers); read as floats
    /// through such an integer view they came back as zeros (faces without
    /// their network's output). The DXIL moves them as unsigned integers,
    /// which an unsigned 16-bit view carries unchanged; the host shows the
    /// shader a 16-bit float or signed buffer view at these places as the
    /// unsigned format of the same layout (its "twin"), finding it through
    /// [`USER_HALF_TWIN`].
    /// shortcut: a view in a normalised 16-bit format, whose values the
    /// console would convert to halves, is read as its integers; a
    /// descriptor picked at run time keeps the float path (its slot, and so
    /// its format, is known only then).
    pub half_views: Vec<(u8, u32)>,
    /// Root CBVs `b<SLOT_CONST_WINDOWS + k>` the host fills with the buffer
    /// of the view at a heap slot it computes from the user data
    /// ([`const_window`], `VICTORY_SHADER_CONST_WINDOW`; empty when off).
    pub constant_windows: Vec<ConstantWindow>,
}

impl HostShader {
    /// Whether the same runtime resource data can bind both translations.
    pub fn same_bindings(&self, other: &Self) -> bool {
        self.stage == other.stage
            && self.user_data == other.user_data
            && self.static_samplers == other.static_samplers
            && self.root_cbvs == other.root_cbvs
            && self.root_srvs == other.root_srvs
            && self.root_uavs == other.root_uavs
            && self.root_indexed_views == other.root_indexed_views
            && self.half_views == other.half_views
            && self.constant_windows == other.constant_windows
    }

    /// Mask of the color targets this pixel shader writes, from its emitted signature.
    pub fn color_targets(&self) -> Option<u8> {
        if self.stage != HwStage::Ps {
            return None;
        }
        let container = Container::parse(&self.dxil).ok()?;
        let Some(part) = container.part(FourCC::OSG1) else { return Some(0) };
        container::color_targets(part.data)
    }

    /// Size of the user-data buffer the shader declares, in dwords (a
    /// multiple of 4; 0 when it reads none). Root constants must cover it.
    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }
}

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer (the console's user-data index).
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants` or `Table` (see the module notes for the value).
    pub root: RootType,
    /// Dword within the parameter.
    pub dword: u32,
}

thread_local! {
    static LAST_WAVE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The wave size declared by the last shader translated on this thread.
/// `None` means the shader did not declare a wave size.
pub fn last_wave() -> Option<u32> {
    LAST_WAVE.get()
}

/// The programs that address group-shared memory (LDS) past the size their header gives: the
/// face network's operations (matrix and dot products, reductions) and the two programs that
/// rebuild a face's normals from its blend shapes, by the first 16 hex digits of the BLAKE3 of
/// their container, as logs name shaders. Held to their header's size, their results came out
/// zero, and of a cutscene's faces only the eyes and teeth were drawn. All 25 are translated in
/// the FHD route, six of them run there (picfix-1, run picfvb1). The list is trustno1-coder's
/// VIctory-NVIDIA 9eb44fa6 (Victorywillbeours222), through Mandy 804280d80, GPL-3.0.
///
/// Mandy leaves their accesses unbounded. On Metal an access past the threadgroup array is
/// undefined, so here they get the host's whole 32 KiB and are bounded by it.
pub const LDS_PAST_HEADER: [&str; 25] = [
    "38a65783327c30b6", "60c4f9d76c3aed89", "3eed5349508763fb", "25c0eac2493ca478",
    "f8425d3c03df62a0", "44679bc29abcf17a", "d603b4c3b6505026", "3931481a3e2ff49f",
    "7031554d409c394f", "e72489e94f2e167a", "e52a6557e730c889", "c41ee78453b1eed8",
    "fcbb2e25040a325b", "24a83bd1f400880f", "6b1ec09dad51d662", "95efe597345a9e17",
    "e45172602f6280b6", "0709e8356abd9082", "e4576c6eca0f8ce3", "6831220e1ed5878f",
    "433e7b2c5496ceea", "7de0f9db96ddd295", "3d65925d7cd4a39a", "7ae4af7c4309b836",
    "e4a7e088c7780ce8",
];

/// Whether the container whose BLAKE3 hex digest is `hash` is one of [`LDS_PAST_HEADER`].
pub fn lds_past_header_for(hash: &str) -> bool {
    LDS_PAST_HEADER.iter().any(|name| hash.starts_with(name))
}

thread_local! {
    /// See [`with_lds_past_header`].
    static LDS_PAST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the program being translated on this thread addresses LDS past its header's size.
pub(super) fn lds_past_header() -> bool {
    LDS_PAST.get()
}

/// Runs `f` (a translation, on this thread) with its program taken as addressing LDS past its
/// header's size (`on`, [`lds_past_header_for`] of its container). The caller decides by the
/// container's hash; the shader cache keys on the container, and the list is part of the
/// translator's sources.
pub fn with_lds_past_header<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            LDS_PAST.set(self.0);
        }
    }
    let _restore = Restore(LDS_PAST.replace(on));
    f()
}

thread_local! {
    /// See [`with_entry_float_mode`].
    static ENTRY_FLOAT_MODE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// The FLOAT_MODE the program being translated on this thread starts in, where known.
pub(super) fn entry_float_mode() -> Option<u8> {
    ENTRY_FLOAT_MODE.get()
}

/// Runs `f` (a translation, on this thread) with its program's entry FLOAT_MODE known: bits
/// 12-19 of `COMPUTE_PGM_RSRC1` / `SPI_SHADER_PGM_RSRC1_*`, the MODE register's low byte at
/// wave start (bits 0-1 f32 rounding, 2-3 f16/f64 rounding, 4-5 f32 denormals, 6-7 f16/f64
/// denormals). Unset (the default) it is unknown, and translations that hold only under one
/// entry mode keep their general form (`VICTORY_SHADER_F16_PACKED`: `lower/f16_packed.rs`).
/// Every translation of a container made from pieces runs under the mode recorded in it
/// ([`crate::pieces::entry_float_mode`], recorded only under [`f16_packed_on`] or
/// [`f16_nearest_native_on`]), and of an
/// FSSM program under the one its stage record carries ([`NativeProgram::float_mode`]),
/// unless its caller set one here; the shader caches key on the container, so they key on
/// those too, and a caller that sets this keys on it as well.
pub fn with_entry_float_mode<R>(mode: Option<u8>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<u8>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ENTRY_FLOAT_MODE.set(self.0);
        }
    }
    let _restore = Restore(ENTRY_FLOAT_MODE.replace(mode));
    f()
}

/// Whether `VICTORY_SHADER_F16_PACKED` is `1` (read once): the console's f16 arithmetic on
/// `half` where the entry FLOAT_MODE allows it (`lower/f16_packed.rs`), and the switch under
/// which a container made from pieces records its stage's entry FLOAT_MODE
/// ([`crate::pieces::Draft::record_float_mode`]). The shader caches hash it.
pub fn f16_packed_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_F16_PACKED").is_some_and(|v| v == "1"))
}

/// Whether `VICTORY_SHADER_MESH_ALIKE=1` (W12-199, off by default): a wave64 mesh program's
/// run-once first-lane read of a value every lane of both host halves holds alike skips the
/// exchange between the halves (two group barriers). The shader cache and the Metal PSO
/// identity hash it only when on.
pub fn mesh_alike() -> bool {
    lower::mesh_alike::on()
}

/// What the shader cache hashes for `VICTORY_SHADER_WAVE32_PROVEN` (the exact wave32 form with
/// register-index waterfalls admitted): `None` while it is off, so the keys stay as they were.
pub fn wave32_proven_key() -> Option<String> {
    exact_loop::proven_key()
}

/// What the shader cache hashes for `VICTORY_SHADER_WAVE32_PROVEN_V2` (W12-183: descriptor
/// waterfalls in the exact form's loops, and groups of several console waves split with LDS):
/// `None` while it is off, so the keys stay as they were.
pub fn wave32_proven_v2_key() -> Option<String> {
    exact_loop::v2_key()
}

/// What the shader cache hashes for `VICTORY_SHADER_WAVE32_LDS_V2` (W12-220: the exchange
/// banks of scheduled waves in two dwords per exchange): `None` while it is off, so the keys
/// stay as they were.
pub fn wave32_lds_v2_key() -> Option<String> {
    wave32_lds_v2::key()
}

/// Whether a `VICTORY_SHADER_WAVE32_LDS_V2` value turns the switch on (`1` or `all`).
pub fn wave32_lds_v2_for(value: Option<&str>) -> bool {
    wave32_lds_v2::parse(value)
}

/// Canonical shader-cache key for `VICTORY_SHADER_WAVE64_BARRIER_DIET` (W12-264):
/// `None` when off, else `Some("1")`, `Some("sync")`, or `Some("atomic")`.
pub fn wave64_barrier_diet_key() -> Option<&'static str> {
    wave64_barrier_diet::key()
}

/// Whether a `VICTORY_SHADER_WAVE64_BARRIER_DIET` value turns any submode on.
pub fn wave64_barrier_diet_for(value: Option<&str>) -> bool {
    wave64_barrier_diet::parse(value).any()
}

/// What the shader cache hashes for `VICTORY_SHADER_WAVE32_PROVEN_V3` (W12-219: the exact
/// form's proof admits more exact-loop patterns): `None` while it is off, so the keys stay as
/// they were.
pub fn wave32_proven_v3_key() -> Option<String> {
    exact_loop_v3::key()
}

/// Whether a `VICTORY_SHADER_WAVE64_OPT_V2` value turns Front 1 Wave64 optimizations on
/// (`1` or `on`, trimmed; off by default).
pub fn wave64_opt_v2_for(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

/// `VICTORY_SHADER_WAVE64_OPT_V2=1` (W12-315, off by default): enables lossless Front 1 Wave64
/// emulator optimizations (active-lane disjoint/single-lane/commuting-atomic LDS proofs,
/// widened `own_bits` & `exact_loop_v3` whole-wave proofs, private-alloca exchange batching,
/// and up to 6 compact exchange banks with DSATUR colouring). Part of the shader cache key.
pub fn wave64_opt_v2() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_WAVE64_OPT_V2.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        wave64_opt_v2_for(std::env::var("VICTORY_SHADER_WAVE64_OPT_V2").ok().as_deref())
    })
}

#[cfg(test)]
thread_local! {
    static TEST_WAVE64_OPT_V2: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with `VICTORY_SHADER_WAVE64_OPT_V2` read as `on` on this thread (tests).
#[cfg(test)]
pub(super) fn with_wave64_opt_v2<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_WAVE64_OPT_V2.replace(Some(on));
    let out = f();
    TEST_WAVE64_OPT_V2.set(prev);
    out
}

/// What `VICTORY_SHADER_WAVE32_EXACT_LOOP` unset or empty means (`sky`).
pub const WAVE32_EXACT_LOOP_DEFAULT: &str = exact_loop::DEFAULT;

/// Whether the container whose BLAKE3 hex digest is `hash` takes the exact wave32 loop-exit
/// form under `VICTORY_SHADER_WAVE32_EXACT_LOOP` (`1`: all; `sky` or a list of 16-hex-digit
/// hashes: those; unset or empty: `sky`; `0` or `off`: none) or `VICTORY_SHADER_WAVE32_PROVEN`
/// (the same values, but unset or empty: none).
pub fn wave32_exact_loop_for(hash: &str) -> bool {
    exact_loop::selected_for(hash)
}

/// Runs `f` (a translation, on this thread) with the exact wave32 loop-exit form on or off
/// for its container ([`wave32_exact_loop_for`]).
pub fn with_wave32_exact_loop<R>(on: bool, f: impl FnOnce() -> R) -> R {
    exact_loop::with_selected(on, f)
}

/// The pixels of each 2x2 quad that the title's `OMSetSampleMaskX(mask)` keeps, as
/// [`USER_PIXEL_MASK`] takes them, or `None` when it keeps every pixel. The mask has 16 bits a
/// pixel (the console's `PA_SC_AA_MASK_X0Y0_X1Y0` and `_X0Y1_X1Y1`: pixel `n` at bits `16 * n`,
/// `n` = x & 1 | (y & 1) << 1); the host's targets have one sample, so a pixel is kept by its
/// sample 0 bit. The title fades between an object's levels of detail with it: the two levels
/// draw with complementary masks. After trustno1-coder/VIctory-NVIDIA 0938dd9 through Mandy
/// 0807f9cba, GPL-3.0-or-later.
pub fn quad_pixels(mask: u64) -> Option<u32> {
    let kept = (0..4).fold(0, |kept, pixel| kept | ((mask >> (16 * pixel) & 1) as u32) << pixel);
    (kept != 0xf).then_some(kept)
}

thread_local! {
    /// See [`with_pixel_mask`].
    static PIXEL_MASK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the pixel program being translated on this thread discards the pixels
/// [`USER_PIXEL_MASK`] leaves out.
pub(super) fn pixel_mask() -> bool {
    PIXEL_MASK.get()
}

/// Runs `f` (a translation of a pixel program, on this thread) in the form a draw under the
/// title's sample mask takes: at entry each pixel whose quad bit in [`USER_PIXEL_MASK`] is clear
/// is discarded, and the early depth test is dropped (a discarded pixel must not write depth).
/// The program reads its position for it ([`io::Input::FixedPosition`]'s signature row). The
/// caller keys its cache on the choice (`victory-gpu`'s `PixelVariant::quad_mask`).
pub fn with_pixel_mask<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            PIXEL_MASK.set(self.0);
        }
    }
    let _restore = Restore(PIXEL_MASK.replace(on));
    f()
}

/// Translates the vertex, pixel, compute or mesh program of a console
/// shader container.
pub fn translate(container: &[u8]) -> Result<HostShader, ShaderError> {
    contain_translation(|| translate_container(container, GraphicsLinkage::Default))
}

/// Translates a pixel shader for the bound integer render targets. Bit `n`
/// declares `SV_Target<n>` as uint and stores the export's raw dwords.
pub fn translate_pixel_with_integer_targets(
    container: &[u8],
    integer_targets: u8,
) -> Result<HostShader, ShaderError> {
    contain_translation(|| translate_container(container, GraphicsLinkage::Pixel(integer_targets)))
}

/// Whether the emitted fragment declares the vertex attribute intrinsic.
/// The symbol is present in the translated DXIL, including disk-cache hits.
pub fn pixel_needs_triangle_attributes(shader: &HostShader) -> bool {
    if shader.stage != HwStage::Ps {
        return false;
    }
    let Ok(container) = Container::parse(&shader.dxil) else { return false };
    let barycentrics = container.part(FourCC::SFI0).is_some_and(|part| {
        part.data.get(..8).is_some_and(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()) & 0x2_0000 != 0)
    });
    barycentrics && container.part(FourCC::DXIL)
        .and_then(|part| crate::DxilProgram::parse(part.data).ok())
        .is_some_and(|program| bitcode::has_vertex_attribute_symbol(program.bitcode))
}

/// Lowers the fragment library for triangle attribute linkage. Its flat
/// vertex inputs require the geometry stage from [`translate_triangle_attribute_shaders`].
/// The integer target mask has the same meaning as in [`translate_pixel_with_integer_targets`].
pub fn translate_triangle_attribute_fragment(
    pixel: &[u8],
    integer_targets: u8,
) -> Result<HostShader, ShaderError> {
    contain_translation(|| translate_container(pixel, GraphicsLinkage::TriangleAttributes(integer_targets)))
}

/// Lowers per-vertex fragment inputs through a geometry stage that copies
/// values from the three vertices. Compile the returned stages together with
/// the supplied vertex shader. The geometry stage uses no root parameters.
///
/// Use a triangle PSO with strip cuts disabled and a triangle-list draw
/// topology for direct, indexed, and indirect draws.
pub fn translate_triangle_attribute_shaders(
    vertex: &HostShader,
    pixel: &[u8],
    integer_targets: u8,
) -> Result<TriangleAttributeShaders, ShaderError> {
    contain_translation(|| {
        if vertex.stage != HwStage::Vs {
            return Err(ShaderError::Malformed("expected a vertex shader"));
        }
        let fragment = translate_triangle_attribute_fragment(pixel, integer_targets)?;
        triangle_attributes::link(vertex, fragment)
    })
}

/// Translates a Metal mesh pipeline's stages with matching compacted
/// signatures. Use the two returned shaders together.
pub fn translate_mesh_pair(
    mesh: &[u8],
    pixel: &[u8],
) -> Result<(HostShader, HostShader), ShaderError> {
    translate_mesh_pair_with_integer_targets(mesh, pixel, 0)
}

/// Compacts mesh linkage while retaining the pixel shader's unsigned outputs.
pub fn translate_mesh_pair_with_integer_targets(
    mesh: &[u8],
    pixel: &[u8],
    integer_targets: u8,
) -> Result<(HostShader, HostShader), ShaderError> {
    contain_translation(|| translate_mesh_pair_inner(mesh, pixel, integer_targets))
}

fn translate_mesh_pair_inner(
    mesh: &[u8],
    pixel: &[u8],
    integer_targets: u8,
) -> Result<(HostShader, HostShader), ShaderError> {
    let mut fragment = translate_container(
        pixel,
        if integer_targets == 0 {
            GraphicsLinkage::Default
        } else {
            GraphicsLinkage::Pixel(integer_targets)
        },
    )?;
    if fragment.stage != HwStage::Ps {
        return Err(ShaderError::Malformed("expected a pixel shader"));
    }
    let dxil = Container::parse(&fragment.dxil)?;
    let pixel_reads = dxil
        .part(FourCC::ISG1)
        .map(|part| read_pixel_inputs(part.data))
        .transpose()?
        .unwrap_or_default();
    let producer = Container::parse(mesh)?;
    let consumer = Container::parse(pixel)?;
    let signature_of = |c: &Container, part| {
        c.part(part)
            .map(|p| signature(p.data))
            .transpose()
            .map(Option::unwrap_or_default)
    };
    let outputs = signature_of(&producer, FourCC::OSG1)?;
    let inputs = signature_of(&consumer, FourCC::ISG1)?;
    let prims = signature_of(&producer, FourCC::PSG1)?;

    let planned = contain_translation(|| {
        let (primary, keep) = with_container_program(&producer, |native, p, st, io, res| {
            if native.stage != HwStage::Ms {
                return Err(ShaderError::Malformed("expected a mesh shader"));
            }
            let keep = lower::KeptOutputs::plan(&outputs, &inputs, &prims, &pixel_reads, p, io)
                .ok_or(ShaderError::Malformed(
                    "mesh and pixel signatures do not share a layout",
                ))?;
            let primary = emit_linkage(
                &producer,
                native,
                p,
                st,
                io,
                res,
                GraphicsLinkage::PlannedMesh {
                    keep: &keep,
                    pixel_reads: &pixel_reads,
                },
            )?;
            Ok((primary, keep))
        })?;
        let linked_pixel = translate_container(
            pixel,
            GraphicsLinkage::PlannedPixel {
                keep: &keep,
                integer_targets,
            },
        )?;
        if !linked_pixel.same_bindings(&fragment) {
            return Err(ShaderError::Malformed(
                "mesh layout changed pixel shader bindings",
            ));
        }
        Ok((primary, linked_pixel))
    });
    if let Ok(pair) = planned {
        return Ok(pair);
    }

    // Retry with the existing channel compaction if the planned signature
    // cannot link or still exceeds the mesh output budget.
    let trims = container::mesh_channel_trims(&[outputs, prims].concat(), &pixel_reads);
    let primary = translate_container(
        mesh,
        GraphicsLinkage::CompactMesh {
            inputs: &pixel_reads,
            trims: &trims,
        },
    )?;
    if !trims.is_empty() {
        fragment = translate_container(
            pixel,
            GraphicsLinkage::CompactPixel {
                trims: &trims,
                integer_targets,
            },
        )?;
    }
    Ok((primary, fragment))
}

#[derive(Clone, Copy)]
enum GraphicsLinkage<'a> {
    Default,
    Mesh(&'a [container::SigElement]),
    CompactMesh {
        inputs: &'a [container::SigElement],
        trims: &'a [container::ChannelTrim],
    },
    CompactPixel {
        trims: &'a [container::ChannelTrim],
        integer_targets: u8,
    },
    PlannedMesh {
        keep: &'a lower::KeptOutputs,
        pixel_reads: &'a [container::SigElement],
    },
    PlannedPixel {
        keep: &'a lower::KeptOutputs,
        integer_targets: u8,
    },
    Pixel(u8),
    RectanglePixel(u8),
    TriangleAttributes(u8),
}

/// Translates a mesh pipeline without a fragment shader. Its arbitrary
/// outputs have no consumer, while system values still feed rasterization.
pub fn translate_mesh_without_pixel(container: &[u8]) -> Result<HostShader, ShaderError> {
    contain_translation(|| translate_container(container, GraphicsLinkage::Mesh(&[])))
}

/// Translates a mesh program for a specific translated pixel shader. User
/// outputs absent from its signature can be left out without changing linkage.
/// This variant is specific to that pixel shader.
pub fn translate_mesh_for_pixel(
    container: &[u8],
    pixel: &HostShader,
) -> Result<HostShader, ShaderError> {
    contain_translation(|| {
        if pixel.stage != HwStage::Ps {
            return Err(ShaderError::Malformed("expected a pixel shader"));
        }
        let dxil = Container::parse(&pixel.dxil)?;
        let inputs = dxil
            .part(FourCC::ISG1)
            .ok_or(ShaderError::Malformed("no pixel input signature"))?;
        let mut inputs = signature(inputs.data)?;
        // The single-stage API keeps all varyings present in the fragment signature.
        for input in &mut inputs {
            input.usage = (1u8 << input.cols) - 1;
        }
        translate_container(container, GraphicsLinkage::Mesh(&inputs))
    })
}

/// Translates the fragment stage for MSC rectangle-list geometry emulation.
/// Pair it with [`rect_list_gs`] so the flat input carries the rectangle ID.
pub fn translate_rectangle_pixel(container: &[u8]) -> Result<HostShader, ShaderError> {
    translate_rectangle_pixel_with_integer_targets(container, 0)
}

/// Translates a rectangle-list pixel shader for the bound integer render targets.
/// The mask has the same meaning as in [`translate_pixel_with_integer_targets`].
pub fn translate_rectangle_pixel_with_integer_targets(
    container: &[u8],
    integer_targets: u8,
) -> Result<HostShader, ShaderError> {
    contain_translation(|| {
        translate_container(container, GraphicsLinkage::RectanglePixel(integer_targets))
    })
}

/// Whether rectangle pixel linkage expects a primitive ID from the geometry stage.
pub fn rectangle_pixel_needs_geometry(shader: &HostShader) -> bool {
    Container::parse(&shader.dxil)
        .and_then(|container| {
            container
                .part(FourCC::ISG1)
                .ok_or(ShaderError::Malformed("no pixel input signature"))
                .and_then(|part| signature(part.data))
        })
        .map_or(true, |inputs| inputs.iter().any(|input| input.name == rect::PRIMITIVE_VARYING))
}

/// [`contain_translation`] for a tool that runs the translator's steps itself
/// (the offline `translate` command): under `VICTORY_SHADER_BUDGET_MS` they
/// are stopped, made again degraded and given up as in the Metal backend.
/// What `step` reads must stay usable after it unwinds (its inputs are only
/// read).
pub fn contain_step<T>(step: impl Fn() -> Result<T, ShaderError>) -> Result<T, ShaderError> {
    let step = std::panic::AssertUnwindSafe(step);
    contain_translation(move || (*step)())
}

/// Runs a translation: a panic is an error, and under the host's budget a
/// runaway is stopped and translated again with the optional passes off
/// ([`crate::budget`]).
fn contain_translation<T>(
    translate: impl Fn() -> Result<T, ShaderError> + std::panic::RefUnwindSafe,
) -> Result<T, ShaderError> {
    /// Empties [`RT_BUILT`] when the outermost translation ends, however it
    /// ends (a budget unwind, a cancellation, an early error): no copy of a
    /// stopped attempt's DXIL stays in the thread's storage.
    struct ForgetRtBuilt;
    impl Drop for ForgetRtBuilt {
        fn drop(&mut self) {
            RT_BUILT.with_borrow_mut(Vec::clear);
        }
    }
    let outermost = !crate::budget::nested();
    // (lazily: a nested entry must not build one, whose drop would clear the outer forms)
    let _forget = outermost.then(|| ForgetRtBuilt);
    let translate = move || {
        // (each attempt, the degraded one too, starts without the last one's forms)
        if outermost {
            RT_BUILT.with_borrow_mut(Vec::clear);
        }
        translate()
    };
    match crate::budget::guarded(translate) {
        crate::budget::Outcome::Done(result) => result,
        crate::budget::Outcome::Exceeded => Err(ShaderError::Budget),
        crate::budget::Outcome::Panicked(panic) => {
            let message = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or("unknown panic");
            Err(ShaderError::TranslationPanic(message.to_owned()))
        }
    }
}

fn read_pixel_inputs(data: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let mut inputs = signature(data)?;
    let base = u32_at(data, 4)? as usize;
    for (i, input) in inputs.iter_mut().enumerate() {
        let used = data[base + 32 * i + 25];
        input.usage = (used >> input.col) & ((1u8 << input.cols) - 1);
    }
    Ok(inputs)
}

/// Adapts the water tile lists to a host with 32-lane waves. Returns whether
/// the bytecode changed. Call this before building IR from a parsed program.
pub fn host_form(c: &Container, native: &mut NativeProgram) -> bool {
    lower::host_max_wave() == 32
        && c.digest == water_tile_slots::CONTAINER
        && water_tile_slots::on()
        && water_tile_slots::rewrite(native)
}

fn translate_container(
    container: &[u8],
    linkage: GraphicsLinkage<'_>,
) -> Result<HostShader, ShaderError> {
    let c = Container::parse(container)?;
    with_container_program(&c, |native, p, st, io, res| {
        emit_linkage(&c, native, p, st, io, res, linkage)
    })
}

/// The program of `c` the translator emits: its first vertex, pixel, compute
/// or mesh program. Other hardware stages in a container do not run in a
/// host pipeline.
pub fn container_program(c: &Container) -> Result<NativeProgram, ShaderError> {
    let dxil = c
        .native_part()
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    crate::native_programs(dxil.data)?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            )
        })
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, pixel, compute or mesh program",
        })
}

/// [`translate`] (`integer_targets` 0) or
/// [`translate_pixel_with_integer_targets`] of `native`, the program
/// [`container_program`] found in `container`, for a caller that keeps it:
/// the native code is not parsed and inflated again.
pub fn translate_program(
    container: &[u8],
    native: &NativeProgram,
    integer_targets: u8,
) -> Result<HostShader, ShaderError> {
    let linkage = match integer_targets {
        0 => GraphicsLinkage::Default,
        mask => GraphicsLinkage::Pixel(mask),
    };
    translate_program_linkage(container, native, linkage)
}

/// [`translate_rectangle_pixel_with_integer_targets`] of `native`, the
/// program [`container_program`] found in `container`, without parsing the
/// native code again.
pub fn translate_rectangle_pixel_program(
    container: &[u8],
    native: &NativeProgram,
    integer_targets: u8,
) -> Result<HostShader, ShaderError> {
    translate_program_linkage(container, native, GraphicsLinkage::RectanglePixel(integer_targets))
}

/// [`translate_triangle_attribute_fragment`] of `native`, the program
/// [`container_program`] found in `pixel`, without parsing the native code
/// again.
pub fn translate_triangle_attribute_fragment_program(
    pixel: &[u8],
    native: &NativeProgram,
    integer_targets: u8,
) -> Result<HostShader, ShaderError> {
    translate_program_linkage(pixel, native, GraphicsLinkage::TriangleAttributes(integer_targets))
}

fn translate_program_linkage(
    container: &[u8],
    native: &NativeProgram,
    linkage: GraphicsLinkage<'_>,
) -> Result<HostShader, ShaderError> {
    let native = std::panic::AssertUnwindSafe(native);
    contain_translation(|| {
        let c = Container::parse(container)?;
        with_program(&c, (*native).clone(), |native, p, st, io, res| {
            emit_linkage(&c, native, p, st, io, res, linkage)
        })
    })
}

fn with_container_program<T>(
    c: &Container,
    emit: impl FnOnce(
        &NativeProgram,
        &ir::Program,
        &structure::Structured,
        &io::Io,
        &resource::Resources,
    ) -> Result<T, ShaderError>,
) -> Result<T, ShaderError> {
    with_program(c, container_program(c)?, emit)
}

fn with_program<T>(
    c: &Container,
    native: NativeProgram,
    emit: impl FnOnce(
        &NativeProgram,
        &ir::Program,
        &structure::Structured,
        &io::Io,
        &resource::Resources,
    ) -> Result<T, ShaderError>,
) -> Result<T, ShaderError> {
    let mode = entry_float_mode_of(c, native.float_mode);
    with_entry_float_mode(mode, || with_program_in_mode(c, native, emit))
}

/// The entry FLOAT_MODE a program of `c` translates under: the one a caller set
/// ([`with_entry_float_mode`]), else the one a container made from pieces records, else
/// `fssm`, the one its FSSM stage record carries ([`NativeProgram::float_mode`]). Both of
/// the latter are bytes of `c`, which the shader caches key on.
fn entry_float_mode_of(c: &Container, fssm: Option<u8>) -> Option<u8> {
    entry_float_mode()
        .or_else(|| crate::pieces::entry_float_mode(c))
        .or(fssm)
}

/// [`with_program`] under the entry FLOAT_MODE already set.
fn with_program_in_mode<T>(
    c: &Container,
    mut native: NativeProgram,
    emit: impl FnOnce(
        &NativeProgram,
        &ir::Program,
        &structure::Structured,
        &io::Io,
        &resource::Resources,
    ) -> Result<T, ShaderError>,
) -> Result<T, ShaderError> {
    host_form(c, &mut native);
    let p = crate::spill::build(&native)?;
    // Structurisation first: tracing per-lane descriptors needs it (its
    // failure is reported after the earlier stages').
    let st = structure::structure(&p);
    let mut res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok());
    // A program made from pieces that does not trace may have its heap's
    // base one SGPR lower than guessed: try the code's placement, and keep
    // the first error when that does not trace either. A program that traces
    // is never touched.
    if res.is_err()
        && crate::pieces::place_heap(&mut native, &p)
        && let Ok(moved) = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())
    {
        res = Ok(moved);
    }
    let res = res?;
    let io = io::raise_with_structure(&p, &native, st.as_ref().ok())?;
    emit(&native, &p, &st?, &io, &res)
}

/// Runs `f` as on a host whose widest wave has `lanes` lanes, on this
/// thread only (tests outside this module that translate for both kinds of
/// host).
#[cfg(test)]
pub(crate) fn with_test_host_wave<R>(lanes: u32, f: impl FnOnce() -> R) -> R {
    let was = lower::TEST_HOST_WAVE.replace(Some(lanes));
    let r = f();
    lower::TEST_HOST_WAVE.set(was);
    r
}

/// A compute program lowered as [`translate`] would (decode, structure, resources, lowering),
/// for the direct MSL printer's tests: the finished module and the wave size it requires.
#[cfg(test)]
pub(crate) fn lower_compute_module(native: &NativeProgram) -> Result<(bitcode::Module, Option<u32>), ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, native)?;
    let l = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })?;
    Ok((l.module, l.wave_size))
}

/// Emits a program whose earlier stages already ran.
pub fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    emit_linkage(c, native, p, st, io, res, GraphicsLinkage::Default)
}

fn emit_linkage(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    linkage: GraphicsLinkage<'_>,
) -> Result<HostShader, ShaderError> {
    let emit_form = |st: &structure::Structured, res: &resource::Resources| match linkage {
        GraphicsLinkage::Default => emit_pixel_targets(c, native, p, st, io, res, 0),
        GraphicsLinkage::Mesh(inputs) if native.stage == HwStage::Ms => {
            emit_program_with(c, native, p, st, io, res, |parts| {
                lower::lower_mesh_for_pixel(parts, inputs)
            })
            .and_then(shader_for_host)
        }
        GraphicsLinkage::CompactMesh { inputs, trims } if native.stage == HwStage::Ms => {
            emit_program_with(c, native, p, st, io, res, |parts| {
                lower::lower_compact_mesh(parts, inputs, trims)
            })
            .and_then(shader_for_host)
        }
        GraphicsLinkage::PlannedMesh { keep, pixel_reads } if native.stage == HwStage::Ms => {
            emit_program_with(c, native, p, st, io, res, |parts| {
                lower::lower_planned_mesh(parts, keep, pixel_reads)
            })
            .and_then(shader_for_host)
        }
        GraphicsLinkage::CompactPixel { integer_targets, .. }
        | GraphicsLinkage::PlannedPixel { integer_targets, .. }
            if native.stage == HwStage::Ps =>
        {
            let emit = |p: &ir::Program,
                        st: &structure::Structured,
                        io: &io::Io,
                        res: &resource::Resources| {
                emit_program_with(c, native, p, st, io, res, |parts| {
                    specialize_pixel_targets(&mut parts.outputs, integer_targets);
                    match linkage {
                        GraphicsLinkage::CompactPixel { trims, .. } => {
                            lower::lower_pixel_for_mesh(parts, trims)
                        }
                        GraphicsLinkage::PlannedPixel { keep, .. } => {
                            lower::lower_planned_pixel(parts, keep)
                        }
                        _ => unreachable!(),
                    }
                })
            };
            retry_with_threaded_edges(native, p, st, emit(p, st, io, res), emit)
                .and_then(shader_for_host)
        }
        GraphicsLinkage::Pixel(integer_targets) if native.stage == HwStage::Ps => {
            emit_pixel_targets(c, native, p, st, io, res, integer_targets)
        }
        GraphicsLinkage::TriangleAttributes(integer_targets) if native.stage == HwStage::Ps => {
            emit_program_with(c, native, p, st, io, res, |parts| {
                specialize_pixel_targets(&mut parts.outputs, integer_targets);
                lower::lower_triangle_attributes(parts)
            })
            .and_then(shader_for_host)
        }
        GraphicsLinkage::RectanglePixel(integer_targets) if native.stage == HwStage::Ps => {
            emit_program_with(c, native, p, st, io, res, |parts| {
                specialize_pixel_targets(&mut parts.outputs, integer_targets);
                let free = parts.inputs.iter()
                    .filter_map(|input| input.row)
                    .max()
                    .map_or(0, |row| row + 1);
                for input in parts.inputs.iter_mut().filter(|input| input.kind == 10) {
                    input.name = rect::PRIMITIVE_VARYING.into();
                    input.kind = 0;
                    input.interp = 1;
                    input.row.get_or_insert(free);
                }
                lower::lower(parts)
            })
            .and_then(shader_for_host)
        }
        GraphicsLinkage::Mesh(_) | GraphicsLinkage::CompactMesh { .. } | GraphicsLinkage::PlannedMesh { .. } => {
            Err(ShaderError::Malformed("expected a mesh shader"))
        }
        GraphicsLinkage::Pixel(_) | GraphicsLinkage::CompactPixel { .. } | GraphicsLinkage::PlannedPixel { .. }
        | GraphicsLinkage::RectanglePixel(_) | GraphicsLinkage::TriangleAttributes(_) => {
            Err(ShaderError::Malformed("expected a pixel shader"))
        }
    };
    let exact = emit_form(st, res);
    if st.wave_scc.is_empty()
        || !matches!(
            &exact,
            Err(ShaderError::Unsupported {
                what: "a wave-wide branch where not every lane runs",
                ..
            })
        )
    {
        return exact;
    }

    // Restore the per-lane split used before wave-wide SCC lowering for
    // shaders no exact form can emit. The two forms may take different arms.
    let retry = structure::with_split_mask_scc(|| {
        let st = structure::structure_wide_with_limit(p, &Default::default(), st.limited)?;
        let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
        emit_form(&st, &res)
    });
    if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
        match &retry {
            Ok(_) => eprintln!("WAVE64-RETRY per-lane SCC branch (APPROXIMATE): emitted"),
            Err(e) => eprintln!("WAVE64-RETRY per-lane SCC branch (APPROXIMATE): {e}"),
        }
    }
    retry.or(exact)
}

fn specialize_pixel_targets(outputs: &mut [container::SigElement], integer_targets: u8) {
    for output in outputs.iter_mut().filter(|output| {
        output.kind == 16
            && output.index < 8
            && integer_targets & (1 << output.index) != 0
    }) {
        output.comp = 5;
    }
}

const HOST_WAVE_TOO_WIDE: &str = "a compute shader requiring a wave wider than the host supports";
const PACKED_TOO_BIG: &str = "packed wave64 output over the byte limit";

#[derive(Default)]
struct Refusals(std::cell::Cell<Option<(usize, &'static str)>>);

impl Refusals {
    fn of_the_form(what: &str) -> bool {
        lower::needs_every_lane(what)
            || matches!(
                what,
                lower::LANE_MASK
                    | HOST_WAVE_TOO_WIDE
                    | lower::PACKED_UNSUPPORTED
                    | PACKED_TOO_BIG
                    | "a split-wave branch without a scalar decision"
                    | "wave-wide branches in a thread group of several console waves"
            )
    }

    fn retried<T>(&self, result: &Result<T, ShaderError>) {
        if let Err(ShaderError::Unsupported { offset, what }) = result
            && !Self::of_the_form(what)
        {
            self.0.set(Some((*offset, *what)));
        }
    }

    fn reported<T>(&self, result: Result<T, ShaderError>) -> Result<T, ShaderError> {
        match (result, self.0.get()) {
            (Err(ShaderError::Unsupported { what, .. }), Some((offset, other)))
                if Self::of_the_form(what) =>
            {
                Err(ShaderError::Unsupported { offset, what: other })
            }
            (result, _) => result,
        }
    }
}

fn pack_wave64(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    cap: usize,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let wide = st.wave_any.iter().enumerate()
        .filter_map(|(b, k)| k.is_some().then_some(b)).collect();
    let st = structure::structure_wide_with_limit(p, &wide, st.limited)?;
    // The packed form preserves guest EXEC on each lane. Keep the descriptor
    // sources that the normal binding proved under those masks.
    let result = emit_program_with(c, native, p, &st, io, res, |parts| lower::lower_packed(parts))?;
    if cap != 0 && result.0.dxil.len() >= cap {
        return Err(ShaderError::Unsupported { offset: 0, what: PACKED_TOO_BIG });
    }
    Ok(result)
}

fn emit_pixel_targets(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    integer_targets: u8,
) -> Result<HostShader, ShaderError> {
    if !st.limited
        && lower::dispatch_counts_threads(native)
        && !lower::can_leave_past_dispatch_count(native, p)
    {
        let limited = structure::structure_limited(p).and_then(|st| {
            let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
            emit_pixel_targets_as_structured(c, native, p, &st, io, &res, integer_targets)
        });
        if limited.is_ok() {
            return limited;
        }
    }
    emit_pixel_targets_as_structured(c, native, p, st, io, res, integer_targets)
}

fn emit_pixel_targets_as_structured(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    integer_targets: u8,
) -> Result<HostShader, ShaderError> {
    lower::alike::with_more_alike(lower::alike::selected(&c.digest), || {
        emit_structured_forms(c, native, p, st, io, res, integer_targets)
    })
}

/// [`emit_pixel_targets_as_structured`] with the switches of [`lower::alike`] set.
fn emit_structured_forms(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    integer_targets: u8,
) -> Result<HostShader, ShaderError> {
    // (what an earlier program's lowering on this thread left behind)
    lower::take_needs();
    let original = emit_program_for_targets(c, native, p, st, io, res, integer_targets);
    let refusals = Refusals::default();
    let packed_on = std::env::var_os("VICTORY_WAVE_PACKED").is_some_and(|v| v == "1");
    // A console wave64 compute program on a host of 32-lane waves that
    // still needs 64 lanes, or whose cross-lane code sits where not every
    // lane runs: once more with its early-outs left out
    // ([`ir::without_early_outs`]), which is what usually keeps the whole
    // body from being a block every lane runs.
    let stuck = match &original {
        Ok((_, wave)) => *wave == Some(64),
        // (a form whose threadgroup memory Metal would refuse leaves the choice to the others)
        Err(ShaderError::Unsupported { what, .. }) => {
            lower::needs_every_lane(what)
                || packed_on && *what == lower::LANE_MASK
                || *what == lower::THREADGROUP_PAST_HOST
        }
        Err(_) => false,
    };
    // (a mask with lanes elsewhere is only helped by the exact forms: not by each half-wave
    // on its own)
    let exact_only = matches!(&original, Err(ShaderError::Unsupported { what, .. }) if *what == lower::MASK_ELSEWHERE);
    if stuck && native.stage == HwStage::Cs && native.wave64 && lower::host_max_wave() == 32 {
        let why = std::env::var_os("VICTORY_WAVE_WHY").is_some();
        let report = |what: &str, r: &Result<(HostShader, Option<u32>), ShaderError>| {
            refusals.retried(r);
            if why {
                match r {
                    Ok((_, wave)) => eprintln!("WAVE64-RETRY {what}: wave {wave:?}"),
                    Err(e) => eprintln!("WAVE64-RETRY {what}: {e}"),
                }
            }
        };
        let done = |r: &Result<(HostShader, Option<u32>), ShaderError>| matches!(r, Ok((_, wave)) if *wave != Some(64));
        // `VICTORY_SHADER_WAVE32_EXACT_LOOP` (`1`, or `sky`/hashes naming this container):
        // wave-wide SCC branches proven to be loop exits each host wave may take alone
        // ([`exact_loop`]), before every other form.
        if exact_loop::on() && !st.wave_scc.is_empty() {
            let exact = exact_loop_form(c, native, p, st, io, res, integer_targets);
            // (not among `refusals`: a refused proof leaves the other forms' errors as they were)
            if why {
                match &exact {
                    Ok((_, wave)) => eprintln!("WAVE64-RETRY exact loop exits: wave {wave:?}"),
                    Err(e) => eprintln!("WAVE64-RETRY exact loop exits: {e}"),
                }
            }
            if done(&exact) {
                return exact.and_then(shader_for_host);
            }
        }
        // `VICTORY_SHADER_WAVE64_OPT_V2=1` (Lever 1A): when a compute shader has zero cross-lane
        // ops and failed native Wave32 solely because an early-out made its LDS region `!all`,
        // try `without_early_outs` BEFORE falling back to `schedule_wave64`.
        if wave64_opt_v2()
            && !exact_only
            && matches!(&original, Ok((_, Some(64))))
            && st.wave_scc.is_empty()
            && st.wide.len() == st.host_wide.len()
            && !p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                let n = i.name();
                n.starts_with("v_mbcnt")
                    || matches!(n, "v_readlane_b32" | "v_writelane_b32" | "v_readfirstlane_b32")
                    || n.starts_with("ds_swizzle")
                    || n.contains("permute")
                    || matches!(&i.fields, crate::gfx10::Fields::Valu(v) if v.dpp.is_some())
            })
            && let Some(p_no_eo) = ir::without_early_outs(p, &never_taken(st))
            && let Ok(st_no_eo) = structure::structure_wide_with_limit(&p_no_eo, &Default::default(), st.limited)
            && let Ok(io_no_eo) = io::raise(&p_no_eo, native)
            && let Ok(res_no_eo) = resource::track(&p_no_eo, &native.layout, native.stage, Some(&st_no_eo))
        {
            let again = emit_program_for_targets(c, native, &p_no_eo, &st_no_eo, &io_no_eo, &res_no_eo, integer_targets);
            if why {
                match &again {
                    Ok((_, wave)) => eprintln!("WAVE64-RETRY without early-outs (lds-v2): wave {wave:?}"),
                    Err(e) => eprintln!("WAVE64-RETRY without early-outs (lds-v2): {e}"),
                }
            }
            if done(&again) {
                return again.and_then(shader_for_host);
            }
        }
        // Each host lane as two console lanes ([`emit_paired`]), tried once at most.
        // (`VICTORY_WAVE64_PAIRED_COST`: a container chosen by digest is paired first only
        // while twice its registers fit the host's; `2`: an explicitly listed one always)
        let cost = paired_cost();
        // `VICTORY_WAVE64_PAIRED_VGPR_CAP`: the preferences below read the console's live
        // VGPRs and need twice them to fit the cap ([`paired_vgprs`]); unset, the declared
        // count and no cap. Only auto mode has preferences: the estimate is made once, when
        // the first of them asks.
        let mode = paired_mode();
        let estimate = std::cell::OnceCell::new();
        let budget = || {
            *estimate.get_or_init(|| match paired_vgprs::cap().filter(|_| mode == Paired::Auto) {
                Some(cap) => {
                    let live = paired_vgprs::live(p, st, &paired_vgprs::initialized(p, native));
                    let under = paired_vgprs::under_cap(cap, live);
                    if why {
                        eprintln!(
                            "WAVE64-PAIRED-VGPRS declared {} live {live} paired {} cap {cap}: {}",
                            native.vgprs,
                            2 * u32::from(live),
                            if under { "fits" } else { "over" },
                        );
                    }
                    (live, under)
                }
                None => (native.vgprs, true),
            })
        };
        let choice = paired_choice(&c.digest);
        let forbid_spill = cost == PairedCost::V3 && paired_no_loop_spill() && ir::has_loop(p);
        let first_by_digest = choice.is_some() && {
            let (regs, under_cap) = budget();
            under_cap && paired_auto_first_by_digest(cost, choice, regs, paired_vgprs::cap(), forbid_spill)
        };
        let paired = if first_by_digest {
            Paired::First
        } else {
            mode
        };
        let mut paired_left = paired != Paired::Off;
        let mut try_paired = || {
            if !std::mem::take(&mut paired_left) {
                return None;
            }
            let r = emit_paired(c, native, p, st, res);
            report("paired lanes", &r);
            done(&r).then_some(r)
        };
        if paired == Paired::First
            && let Some(r) = try_paired()
        {
            return r.and_then(shader_for_host);
        }
        if group_sync() != 0 {
            let mut scheduled = schedule_wave64(c, native, p, st, res);
            let mut scheduled_form = bitcode::census::last_form();
            // (only in place of a scheduled form: no other program changes its form)
            if done(&scheduled)
                && scheduled_lean().skips
                && let Some((p, st, res)) = lean_schedule_form(native, p, st.limited)
                && let lean = schedule_wave64(c, native, &p, &st, &res)
                && done(&lean)
            {
                scheduled = lean;
                scheduled_form = bitcode::census::last_form();
            }
            report("scheduled waves", &scheduled);
            if done(&scheduled) {
                // Prefer paired lanes when the full dispatcher would run out of LDS
                // (`VICTORY_WAVE64_PAIRED_COST`: only under §S2's register ceiling).
                let dispatch_fits = lower::scheduled_dispatch_fits(native);
                if !dispatch_fits
                    && let (regs, true) = budget()
                    && paired_for_lds(cost != PairedCost::Off, regs, dispatch_fits)
                    && let Some(r) = try_paired()
                {
                    return r.and_then(shader_for_host);
                }
                // `VICTORY_WAVE64_PAIRED_COST`: paired lanes where DESIGN-M1C §S2's rule says
                // they pay, if they add at most twice the scheduled form's group barriers
                // ([`paired_barriers_pay`]).
                // `3`: the register ceiling traded against the scheduled form's slots
                // ([`paired_spill_pays`], against the cap when one is set).
                let s2_pays = |regs: u16, under_cap: bool| {
                    if cost != PairedCost::V3 {
                        return under_cap && paired_pays(regs, scheduled_form);
                    }
                    let cap = paired_vgprs::cap().unwrap_or(HOST_GPRS);
                    let pays = paired_spill_pays(regs, cap, scheduled_form, forbid_spill);
                    if why {
                        eprintln!(
                            "WAVE64-PAIRED-COST 3 vgprs {regs} excess {} slots {} barriers {}: {}",
                            paired_excess(regs, cap),
                            scheduled_form.slots,
                            scheduled_form.barriers,
                            if pays { "paired" } else { "scheduled" },
                        );
                    }
                    pays
                };
                if cost != PairedCost::Off
                    && paired == Paired::Auto
                    && let (regs, under_cap) = budget()
                    && s2_pays(regs, under_cap)
                    && let Some(r) = try_paired()
                    && paired_barriers_pay(cost, bitcode::census::last_form(), scheduled_form)
                {
                    return r.and_then(shader_for_host);
                }
                return scheduled.and_then(shader_for_host);
            }
        }
        // Each host wave as a wave of its own (`lower::with_local_waves`),
        // for programs still stopped where not every lane runs.
        let local_on = std::env::var_os("VICTORY_WAVE_LOCAL").is_none_or(|v| v != "0");
        // Where the wave operations are the allocation idiom
        // ([`lower::wave_local`]) that is exact. Other programs are taken
        // the same way last of all, each half-wave giving its own results
        // (approximate: a tile-wide result becomes two half-tile ones);
        // `VICTORY_WAVE_LOCAL=idiom` refuses those instead.
        let strict = std::env::var_os("VICTORY_WAVE_LOCAL").is_some_and(|v| v == "idiom");
        let idiom = |p: &ir::Program, st: &structure::Structured| match lower::wave_local(p, st) {
            Ok(()) => true,
            Err((offset, what)) => {
                if why {
                    eprintln!("WAVE64-RETRY local waves: not the allocation idiom at {offset:#x}: {what}");
                }
                false
            }
        };
        // The program in two other forms: without its early-outs, and
        // without any branch that only skips code no lane is left for.
        let form = |p: Option<ir::Program>| {
            p.and_then(|p| {
                let st = structure::structure_wide_with_limit(&p, &Default::default(), st.limited)
                    .inspect_err(|e| if why { eprintln!("WAVE64-FORM structure: {e}") })
                    .ok()?;
                let io = io::raise(&p, native)
                    .inspect_err(|e| if why { eprintln!("WAVE64-FORM io: {e}") })
                    .ok()?;
                let res = resource::track(&p, &native.layout, native.stage, Some(&st))
                    .inspect_err(|e| if why { eprintln!("WAVE64-FORM resources: {e}") })
                    .ok()?;
                Some((p, st, io, res))
            })
        };
        let forms = [
            ("without early-outs", form(ir::without_early_outs(p, &never_taken(st)))),
            ("without skips", form(ir::without_skips(p, false, false))),
        ];
        for (name, f) in &forms {
            if let Some((p, st, io, res)) = f {
                let again = emit_program(c, native, p, st, io, res);
                report(name, &again);
                if done(&again) {
                    return again.and_then(shader_for_host);
                }
            }
        }
        // Off unless asked for (`VICTORY_WAVE_WIDE=1`), for a console wave run as two host
        // waves: this form puts group barriers inside branches and loops, and runs 121-124
        // lost the card in a submission of two programs that had just moved to it
        // (`ptfx_CS_lightAtlas_Sprite` and `_Trail`). The 32-lane programs' form below, which
        // has no barrier, stays on.
        let wide_on = std::env::var_os("VICTORY_WAVE_WIDE").is_some_and(|v| v == "1");
        // exact first: each host wave on its own where that is exact (the idiom, every
        // form; no barriers), then the other exact forms; then approximate
        for exact in [true, false] {
            if !exact {
                // Before anything approximate, the exact forms that cost group barriers.
                // Every skip left out that the code after it cannot see
                // ([`ir::without_skips`], `deep`): most of the body is then code every
                // lane runs, where the two host waves can exchange.
                // (`VICTORY_WAVE_DEEP_SKIPS=0` and `VICTORY_WAVE_WIDE=0` turn the two off.)
                let deep_on = std::env::var_os("VICTORY_WAVE_DEEP_SKIPS").is_none_or(|v| v != "0");
                let deep = if deep_on { form(ir::without_skips(p, true, false)) } else { None };
                if let Some((p, st, io, res)) = &deep {
                    let again = emit_program(c, native, p, st, io, res);
                    report("without skips, scalars followed", &again);
                    if done(&again) {
                        return again.and_then(shader_for_host);
                    }
                }
                // Still stopped where not every lane runs: the per-lane branches around
                // those places taken as the console takes them, by the whole wave at once
                // ([`widen`]), at two group barriers per such branch.
                if wide_on {
                    let keep_loops = deep_on
                        && std::env::var_os("VICTORY_WAVE_LOOP_SKIPS").is_none_or(|v| v != "0");
                    let kept = keep_loops.then(|| ir::without_skips(p, true, true)).flatten();
                    // With no removable skip, the original already has the required branches.
                    let preferred = keep_loops.then(|| kept.as_ref().unwrap_or(p));
                    let bases = [
                        deep.as_ref().map(|f| &f.0),
                        forms[1].1.as_ref().map(|f| &f.0),
                        forms[0].1.as_ref().map(|f| &f.0),
                        Some(p),
                    ];
                    let fallback = bases.into_iter().flatten().next();
                    for base in preferred.into_iter().chain(fallback.filter(|&base| Some(base) != preferred)) {
                        let again = widen(c, native, base, st.limited, why);
                        report("wave-wide branches", &again);
                        if done(&again) {
                            return again.and_then(shader_for_host);
                        }
                    }
                }
                // The last exact form: the paired one, before anything approximate.
                if let Some(r) = try_paired() {
                    return r.and_then(shader_for_host);
                }
                if packed_on {
                    let cap = std::env::var("VICTORY_WAVE_PACKED_MAX_BYTES")
                        .ok()
                        .and_then(|v| v.trim().parse().ok())
                        .unwrap_or(1 << 20);
                    let packed = pack_wave64(c, native, p, st, io, res, cap);
                    report("packed wave64", &packed);
                    if done(&packed) {
                        return packed.and_then(shader_for_host);
                    }
                }
                if strict {
                    break;
                }
            }
            if !local_on || exact_only {
                continue;
            }
            for (name, f) in &forms {
                if let Some((p, st, io, res)) = f
                    && idiom(p, st) == exact
                {
                    let local = lower::with_local_waves(exact, || emit_program(c, native, p, st, io, res));
                    report(&format!("local waves ({}), {name}", if exact { "idiom" } else { "APPROXIMATE" }), &local);
                    if done(&local) {
                        return local.and_then(shader_for_host);
                    }
                }
            }
            if idiom(p, st) == exact {
                let local = lower::with_local_waves(exact, || emit_program(c, native, p, st, io, res));
                report(if exact { "local waves (idiom)" } else { "local waves (APPROXIMATE)" }, &local);
                if done(&local) {
                    return local.and_then(shader_for_host);
                }
            }
        }
        if local_on && !exact_only {
            // Last: every mask and lane read per host wave.
            if !strict {
                for (name, f) in &forms {
                    if let Some((p, st, io, res)) = f {
                        let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                        report(&format!("local waves (APPROXIMATE, any mask), {name}"), &local);
                        if done(&local) {
                            return local.and_then(shader_for_host);
                        }
                    }
                }
                let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                report("local waves (APPROXIMATE, any mask)", &local);
                if done(&local) {
                    return local.and_then(shader_for_host);
                }
            }
        }
    }
    // SCC of a mask operation joined with a scalar test behind a per-lane skip (the 32-lane
    // trace programs): right once the wave takes that skip together ([`widen`]; the
    // lowering has named the skipped blocks).
    let original = match original {
        Err(ShaderError::Unsupported { what, .. })
            if native.stage == HwStage::Cs
                && what == lower::LANE_MASK
                && std::env::var_os("VICTORY_WAVE_WIDE").is_none_or(|v| v != "0") =>
        {
            let again = widen(c, native, p, st.limited, std::env::var_os("VICTORY_WAVE_WHY").is_some());
            match again {
                Ok(_) => again,
                Err(_) => {
                    refusals.retried(&again);
                    original
                }
            }
        }
        other => other,
    };
    refusals.reported(
        retry_with_threaded_edges(native, p, st, original, |p, st, io, res| {
            emit_program_for_targets(c, native, p, st, io, res, integer_targets)
        })
        .and_then(shader_for_host),
    )
}

/// The per-lane form of the wave-wide SCC branches ([`structure::with_split_mask_scc`]) once
/// [`exact_loop::proof`] shows each is a loop exit a host wave of 32 lanes may take alone.
fn exact_loop_form(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    integer_targets: u8,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    const MOVED: ShaderError = ShaderError::Unsupported {
        offset: 0,
        what: "a branch that changed kind with the wave-wide SCC branches split",
    };
    exact_loop::proof(p, st, exact_loop::Memory { native, res })
        .map_err(|(offset, what)| ShaderError::Unsupported { offset, what })?;
    structure::with_split_mask_scc(|| {
        let split = structure::structure_wide_with_limit(p, &Default::default(), st.limited)?;
        // only those branches may change: every other one decides as before, per lane or by
        // a scalar
        let lane = |st: &structure::Structured, b: usize| match st.exits[b] {
            structure::LaneExit::Branch { when, .. } => {
                Some(st.bools.support(when).iter().all(|a| matches!(a, structure::Atom::Uniform(_))))
            }
            _ => None,
        };
        if (0..p.blocks.len()).any(|b| {
            !st.wave_scc.contains(&b) && (lane(st, b) != lane(&split, b) || st.wide.contains(&b) != split.wide.contains(&b))
        }) || !split.wave_scc.is_empty()
        {
            return Err(MOVED);
        }
        let split_res = resource::track(p, &native.layout, native.stage, Some(&split))?;
        lower::with_exact_loop(|| emit_program_for_targets(c, native, p, &split, io, &split_res, integer_targets))
    })
}

/// Thread proven branch edges, then lower with the same signature specialization.
fn retry_with_threaded_edges(
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    original: Result<(HostShader, Option<u32>), ShaderError>,
    emit: impl FnOnce(
        &ir::Program,
        &structure::Structured,
        &io::Io,
        &resource::Resources,
    ) -> Result<(HostShader, Option<u32>), ShaderError>,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    if !matches!(original, Err(ShaderError::Unsupported { .. })) {
        return original;
    }
    let edges = threading::constant_edges(p, st);
    if edges.is_empty() {
        return original;
    }
    let p = ir::thread_edges(p, &edges)?;
    let st = structure::structure_wide_with_limit(&p, &Default::default(), st.limited)?;
    let io = io::raise(&p, native)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    emit(&p, &st, &io, &res)
}

fn never_taken(st: &structure::Structured) -> Vec<bool> {
    st.exits.iter()
        .map(|exit| matches!(exit, structure::LaneExit::Branch { when, .. } if *when == structure::Bool::FALSE))
        .collect()
}

/// The initial lowering can still require the console's wave size. Keep that
/// result for the retries, but stop before handing an incompatible shader to
/// a host pipeline compiler.
fn shader_for_host((shader, wave): (HostShader, Option<u32>)) -> Result<HostShader, ShaderError> {
    let max = lower::host_max_wave();
    if max != 0 && wave.is_some_and(|lanes| lanes > max) {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: HOST_WAVE_TOO_WIDE,
        });
    }
    LAST_WAVE.set(wave);
    let rt = RT_BUILT.with_borrow_mut(|built| {
        let found = built.iter().position(|(dxil, _)| *dxil == shader.dxil).map(|k| built.swap_remove(k).1);
        built.clear();
        found.unwrap_or_default()
    });
    LAST_RT.set(rt);
    Ok(shader)
}

/// `p` (a console wave64 compute program on a host of 32-lane waves) with the per-lane
/// branches around its cross-lane code taken wave-wide ([`structure::structure_wide`]): the
/// lowering names the blocks where the two host waves must meet and could not
/// (`lower::take_needs`), the branches whose regions hold them are widened, and so on until
/// it translates or a branch cannot be widened. Only where a thread group is one console
/// wave: with several, the waves of a group would decide differently and a barrier inside
/// such a branch would wait for threads that never come.
fn widen(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    limited: bool,
    why: bool,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    const NOT: ShaderError = ShaderError::Unsupported {
        offset: 0,
        what: "wave-wide branches in a thread group of several console waves",
    };
    match native.io {
        // (a program whose waves are the host's meets no one: no barrier, any group)
        crate::native::StageIo::Cs(_) if !(native.wave64 && lower::host_max_wave() == 32) => {}
        crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() == 64 => {}
        crate::native::StageIo::Cs(cs) => {
            if why {
                eprintln!("WAVE64-WIDE not tried: thread groups of {:?}", cs.threads);
            }
            return Err(NOT);
        }
        _ => return Err(NOT),
    }
    let mut wide = crate::fxhash::FxHashSet::default();
    loop {
        let st = structure::structure_wide_with_limit(p, &wide, limited)?;
        let io = io::raise(p, native)?;
        let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
        lower::take_needs();
        let r = emit_program(c, native, p, &st, &io, &res);
        let needs = lower::take_needs();
        // (or translated for 64-lane waves still: shared memory read and written where not
        // every lane runs, whose blocks the lowering names too)
        let stuck = matches!(&r, Err(ShaderError::Unsupported { what, .. })
                if lower::needs_every_lane(what) || *what == lower::LANE_MASK && !needs.is_empty())
            || matches!(&r, Ok((_, Some(64)))) && !needs.is_empty();
        if !stuck {
            if why {
                eprintln!("WAVE64-WIDE {} branches taken wave-wide", wide.len());
            }
            return r;
        }
        let more: Vec<usize> = lower::branches_around(&st, &needs)
            .unwrap_or_default()
            .into_iter()
            .filter(|b| !wide.contains(b))
            .collect();
        if more.is_empty() {
            if why {
                eprintln!("WAVE64-WIDE stopped with {} branches wave-wide: a branch around it cannot be", wide.len());
            }
            return r;
        }
        wide.extend(more);
    }
}

/// `p` without the EXEC skips the code after it cannot see, for the scheduled form
/// ([`ScheduledLean::skips`]); `None` if no skip goes or the new form does not structure.
fn lean_schedule_form(
    native: &NativeProgram,
    p: &ir::Program,
    limited: bool,
) -> Option<(ir::Program, structure::Structured, resource::Resources)> {
    let p = ir::without_skips(p, true, true)?;
    let st = structure::structure_wide_with_limit(&p, &Default::default(), limited).ok()?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
    Some((p, st, res))
}

/// Keep the console's scalar control flow while the group meets between
/// pieces of independently scheduled waves. Both halves participate in
/// ballots inside divergent EXEC regions, even when one has no live lanes.
fn schedule_wave64(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    res: &resource::Resources,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let crate::native::StageIo::Cs(cs) = native.io else { unreachable!() };
    let group = cs.threads.iter().product::<u32>();
    if group == 0 {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "scheduled wave64 requires a nonempty thread group",
        });
    }
    let wide = st.wave_any.iter().enumerate()
        .filter_map(|(b, k)| k.is_some().then_some(b)).collect();
    let st = structure::structure_wide_with_limit(p, &wide, st.limited)?;
    for (b, exit) in st.exits.iter().enumerate() {
        if let structure::LaneExit::Branch { when, .. } = *exit
            && !wide.contains(&b)
            && st.bools.support(when).iter().any(|a| !matches!(a, structure::Atom::Uniform(_)))
        {
            return Err(ShaderError::Unsupported {
                offset: p.blocks[b].offset,
                what: "a split-wave branch without a scalar decision",
            });
        }
    }
    let io = io::raise(p, native)?;
    // The schedule changes which threads take a control edge, while resource
    // instructions still execute under the original console lane masks.
    // Keep the descriptor sources proven under those masks.
    let plain = emit_program_with(c, native, p, &st, &io, res, |parts| lower::lower_scheduled(parts));
    if !wave64_barrier_diet::mode().any() || plain.is_err() {
        return plain;
    }
    let plain_barriers = bitcode::region_sync::last_barriers();
    let mut plan = wave64_barrier_diet::plan(p, &st, &wide, group, true);
    if plan.is_empty() {
        return plain;
    }
    let (form, needs) = (bitcode::census::last_form(), lower::take_needs());
    let mut result = Err(ShaderError::Unsupported { offset: 0, what: "barrier diet retry" });
    for _ in 0..3 {
        let mut diet_st = st.clone();
        diet_st.host_wide.extend(&plan.host_wide);
        let _ = lower::take_barrier_diet_failed();
        result = lower::with_barrier_diet_plan(plan.clone(), || {
            emit_program_with(c, native, p, &diet_st, &io, res, |parts| lower::lower_scheduled(parts))
        });
        if result.is_ok() {
            break;
        }
        let failed = lower::take_barrier_diet_failed();
        if failed.is_empty() {
            break;
        }
        if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
            eprintln!("WAVE64-BARRIER-DIET pruning {} barrier-violating branches", failed.len());
        }
        if !prune_failed_barrier_diet(&mut plan, p, &failed) {
            break;
        }
    }
    let diet_barriers = bitcode::region_sync::last_barriers();
    bitcode::census::set_last_form(form);
    lower::set_needs(needs);
    match (result, &plain) {
        (Ok(r), Ok((_, wave))) if r.1 == *wave && diet_barriers < plain_barriers => Ok(r),
        (Err(e), _) => {
            if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                eprintln!("WAVE64-BARRIER-DIET fallback: {e}");
            }
            plain
        }
        _ => plain,
    }
}

/// Prunes post-verification-rejected branches/loops from `plan` and rebuilds
/// `local_loop_headers` strictly from the surviving accepted shapes.
/// Returns `true` when at least one branch was pruned and `plan` remains non-empty.
pub(crate) fn prune_failed_barrier_diet(
    plan: &mut wave64_barrier_diet::DietPlan,
    p: &ir::Program,
    failed: &crate::fxhash::FxHashSet<usize>,
) -> bool {
    let before = plan.host_wide.len();
    plan.host_wide.retain(|b| !failed.contains(b));
    plan.forward_joins.retain(|(b, _)| !failed.contains(b));
    plan.loop_exits.retain(|(_, latch, _)| !failed.contains(latch));
    plan.rebuild_local_loop_headers(p);
    plan.host_wide.len() < before && !plan.is_empty()
}

/// When console wave64 compute programs that need 64 lanes on a host of 32-lane waves take
/// the paired form ([`emit_paired`]); `VICTORY_WAVE64_PAIRED`. Part of the shader cache key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Paired {
    /// `0`: never.
    Off,
    /// Unset: where no other exact form translates, and where the scheduled form's exchange
    /// area would take the group past the host's 32 KiB of LDS.
    Auto,
    /// `1`: before every other form.
    First,
}

/// In auto mode, prefer the paired form for the comma-separated DXBC header digests in
/// `VICTORY_WAVE64_PAIRED_DIGESTS`. With `VICTORY_WAVE64_PAIRED_WIDE=2` (unset: `2`; `0`
/// off), also select the additional digests in `VICTORY_WAVE64_PAIRED_WIDE_DIGESTS` (unset:
/// [`WIDE_DIGESTS`]).
/// Ignore the all-zero digest used by synthesized containers.
/// The existing global off/first modes and paired exclusions still apply.
/// Part of the per-container shader cache key.
pub fn prefer_paired_for(digest: &[u8; 16]) -> bool {
    paired_choice(digest).is_some()
}

/// Which digest list selects a container for the paired form ([`prefer_paired_for`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairedChoice {
    /// `VICTORY_WAVE64_PAIRED_DIGESTS`.
    Explicit,
    /// `VICTORY_WAVE64_PAIRED_WIDE_DIGESTS` (unset: [`WIDE_DIGESTS`]) and not explicit.
    Wide,
}

/// See [`PairedChoice`].
pub fn paired_choice(digest: &[u8; 16]) -> Option<PairedChoice> {
    if *digest == [0; 16] || paired_mode() != Paired::Auto {
        return None;
    }
    #[cfg(test)]
    if let Some(selected) = TEST_PAIRED_DIGESTS.with(|list| list.borrow().as_ref().map(|list| list.contains(digest))) {
        return selected.then_some(PairedChoice::Explicit);
    }
    static LISTS: std::sync::OnceLock<(Vec<[u8; 16]>, Vec<[u8; 16]>)> = std::sync::OnceLock::new();
    let (explicit, wide) = LISTS.get_or_init(|| {
        paired_lists(
            &std::env::var("VICTORY_WAVE64_PAIRED_DIGESTS").unwrap_or_default(),
            std::env::var("VICTORY_WAVE64_PAIRED_WIDE").ok().as_deref(),
            std::env::var("VICTORY_WAVE64_PAIRED_WIDE_DIGESTS").ok().as_deref(),
        )
    });
    choice_in(explicit, wide, digest)
}

fn choice_in(explicit: &[[u8; 16]], wide: &[[u8; 16]], digest: &[u8; 16]) -> Option<PairedChoice> {
    if explicit.binary_search(digest).is_ok() {
        Some(PairedChoice::Explicit)
    } else if wide.binary_search(digest).is_ok() {
        Some(PairedChoice::Wide)
    } else {
        None
    }
}

/// The wide paired selection measured in d-gpu-speed-2 (gs2-leanwide-abba): the SSS
/// prefilter, MaterialTilesInitial and ShadowMasks_HairOnly.
pub const WIDE_DIGESTS: &str =
    "ba31885d78ed710c552561498461f687,6086e1067597ff986789dcc0d2b73a0c,ee48bcb1aac85b7a51a61c237a4e104b";

/// The explicit and the wide digest lists (the wide one empty unless
/// `VICTORY_WAVE64_PAIRED_WIDE` is `2` or unset), each sorted.
fn paired_lists(
    digests: &str,
    wide: Option<&str>,
    wide_digests: Option<&str>,
) -> (Vec<[u8; 16]>, Vec<[u8; 16]>) {
    let explicit = parse_paired_digests(digests);
    let wide = if wide.is_none_or(|wide| wide.trim() == "2") {
        parse_paired_digests(wide_digests.unwrap_or(WIDE_DIGESTS))
    } else {
        Vec::new()
    };
    (explicit, wide)
}

#[cfg(test)]
fn paired_selection(digests: &str, wide: Option<&str>, wide_digests: Option<&str>) -> Vec<[u8; 16]> {
    let (mut selected, wide) = paired_lists(digests, wide, wide_digests);
    selected.extend(wide);
    selected.sort_unstable();
    selected.dedup();
    selected
}

fn parse_paired_digests(value: &str) -> Vec<[u8; 16]> {
    let mut digests: Vec<_> = value.split(',')
        .map(str::trim)
        .filter(|s| s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .filter_map(|s| u128::from_str_radix(s, 16).ok().map(u128::to_be_bytes))
        .filter(|digest| *digest != [0; 16])
        .collect();
    digests.sort_unstable();
    digests.dedup();
    digests
}

/// `VICTORY_WAVE64_PAIRED_COST`: the form of a split console wave64 program by
/// DESIGN-M1C-STACK-L1-KILL §S2's rule on top of the digest lists ([`paired_pays`],
/// [`paired_fits`]), so the ML graph ops (VecMatMul, TransposeVecMatMul) can go paired and
/// ShadowMasks_HairOnly (74 VGPRs, 148 paired) scheduled. [`PairedCost::V2`] by default since
/// Wave 8; `0` turns the rule off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairedCost {
    /// `0` or any value but the others.
    Off,
    /// `1`.
    V1,
    /// `2`, also unset or empty: as `1`, but an S2 dispatcher's paired form is not refused for
    /// its barriers
    /// ([`paired_barriers_pay`]), and `VICTORY_WAVE64_PAIRED_DIGESTS` is paired first
    /// whatever its registers ([`paired_first_by_digest`]).
    V2,
    /// `3` (opt-in): as `2`, and §S2's register ceiling gives way to the scheduled form's own
    /// spills ([`paired_spill_pays`]): a program whose paired registers go past the host's
    /// is paired where the scheduled dispatcher already keeps at least as many private slots
    /// per thread as pairing would spill (CS_ShadowRenderTiledCascadesCB: 72 VGPRs).
    V3,
}

/// `VICTORY_WAVE64_PAIRED_VGPR_CAP` as the emitter reads the setting `value` (`None` unset):
/// the cap, or `None` where the rules are as before. The shader cache hashes this, so the
/// spellings of one cap (`1`, `on`, `128`) share entries, as do unset, `0` and invalid.
pub fn paired_vgpr_cap_of(value: Option<&str>) -> Option<u32> {
    value.and_then(paired_vgprs::parse)
}

/// `VICTORY_WAVE64_PAIRED_NO_LOOP_SPILL=1`: V3 keeps the scheduled form when pairing
/// would spill in a program with a loop. As in V3, `VICTORY_WAVE64_PAIRED_VGPR_CAP` selects
/// the live VGPR estimate; otherwise the declared count is used. The shader cache hashes
/// the effective boolean.
pub fn paired_no_loop_spill_for(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

fn paired_no_loop_spill() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        paired_no_loop_spill_for(std::env::var("VICTORY_WAVE64_PAIRED_NO_LOOP_SPILL").ok().as_deref())
    })
}

/// See [`PairedCost`]. Part of the shader cache key.
pub fn paired_cost() -> PairedCost {
    #[cfg(test)]
    if let Some(cost) = TEST_PAIRED_COST.get() {
        return cost;
    }
    static COST: std::sync::OnceLock<PairedCost> = std::sync::OnceLock::new();
    *COST.get_or_init(|| {
        parse_paired_cost(std::env::var("VICTORY_WAVE64_PAIRED_COST").ok().as_deref())
    })
}

/// `VICTORY_WAVE64_PAIRED_COST`'s value ([`paired_cost`]). Pure, for testing.
fn parse_paired_cost(value: Option<&str>) -> PairedCost {
    match value.map(str::trim) {
        Some("1") => PairedCost::V1,
        None | Some("" | "2") => PairedCost::V2,
        Some("3") => PairedCost::V3,
        _ => PairedCost::Off,
    }
}

/// Whether a container a digest list chose is paired first: with the cost rule, only while
/// twice its `vgprs` fit the host ([`paired_fits`]); under [`PairedCost::V2`] an explicitly
/// listed one always (an A/B asks for exactly that form).
pub fn paired_first_by_digest(cost: PairedCost, choice: Option<PairedChoice>, vgprs: u16) -> bool {
    match (cost, choice) {
        (_, None) => false,
        (PairedCost::Off, Some(_))
        | (PairedCost::V2 | PairedCost::V3, Some(PairedChoice::Explicit)) => true,
        (PairedCost::V1 | PairedCost::V2 | PairedCost::V3, Some(_)) => paired_fits(vgprs),
    }
}

/// An automatic digest preference also respects V3's loop spill guard.
fn paired_auto_first_by_digest(
    cost: PairedCost,
    choice: Option<PairedChoice>,
    vgprs: u16,
    cap: Option<u32>,
    forbid_spill: bool,
) -> bool {
    !(forbid_spill && paired_excess(vgprs, cap.unwrap_or(HOST_GPRS)) > 0)
        && paired_first_by_digest(cost, choice, vgprs)
}

/// Whether the paired form's group barriers let it replace the scheduled form: at most
/// twice the scheduled form's. Under [`PairedCost::V2`] (and `V3`) an S2 dispatcher (at least
/// 16 slots) always: its 4 barriers stand for a loop over all of the console's, and the paired
/// form drops the dispatcher and its slots.
pub fn paired_barriers_pay(
    cost: PairedCost,
    paired: bitcode::census::FormStats,
    scheduled: bitcode::census::FormStats,
) -> bool {
    (matches!(cost, PairedCost::V2 | PairedCost::V3) && scheduled.slots >= 16)
        || paired.barriers <= 2 * scheduled.barriers
}

/// The registers a host has per thread (AGX: r0-r127).
const HOST_GPRS: u32 = 128;
/// What the paired form may use of them, leaving headroom for the translation's own values.
const PAIRED_GPRS: u32 = 112;

/// §S2: paired lanes hold every lane-dependent console value twice. They pay where twice the
/// console's `vgprs` stays under the host's registers with headroom, and the scheduled form
/// carries many slots (at least 16: an S2 dispatcher's spills) or group barriers (at least
/// 32: an S1 program's exchanges).
pub fn paired_pays(vgprs: u16, scheduled: bitcode::census::FormStats) -> bool {
    2 * u32::from(vgprs) <= PAIRED_GPRS && (scheduled.slots >= 16 || scheduled.barriers >= 32)
}

/// The host registers per thread the paired form of a program with `vgprs` console VGPRs
/// would spill under `cap` (the host's [`HOST_GPRS`], or `VICTORY_WAVE64_PAIRED_VGPR_CAP`):
/// twice the VGPRs and the paired headroom (`paired_vgprs::HEADROOM`) past the cap. `0` is
/// §S2's ceiling (`2 * vgprs <= PAIRED_GPRS` with the host's cap).
pub fn paired_excess(vgprs: u16, cap: u32) -> u32 {
    (2 * u32::from(vgprs) + paired_vgprs::HEADROOM).saturating_sub(cap)
}

/// [`PairedCost::V3`]: §S2's rule ([`paired_pays`]) with the register ceiling traded against
/// the scheduled form's spills. The paired form pays where the scheduled form is an S2
/// dispatcher or an S1 program of many exchanges, and the registers it would spill per host
/// thread ([`paired_excess`]) are no more than the scheduled form's private slots per
/// thread. Both are per-thread private memory, and the paired form runs half the threads
/// (two console lanes each), so this bound is conservative by two. With no excess it is
/// [`paired_pays`] exactly, whatever the cap (one above [`HOST_GPRS`] leaves no excess where
/// §S2's ceiling does not fit); an S1 program, with no slots, still needs to fit.
/// `forbid_spill` restores the ceiling for a loop: each spilled register can be read on
/// every iteration, even when the scheduled form has as many private slots.
pub fn paired_spill_pays(
    vgprs: u16,
    cap: u32,
    scheduled: bitcode::census::FormStats,
    forbid_spill: bool,
) -> bool {
    match paired_excess(vgprs, cap) {
        0 => paired_pays(vgprs, scheduled),
        excess => {
            !forbid_spill && (scheduled.slots >= 16 || scheduled.barriers >= 32) && excess <= scheduled.slots
        }
    }
}

/// Whether paired lanes are tried first because the scheduled dispatcher would not fit
/// threadgroup memory (`dispatch_fits` false). With the paired `cost` rule on, not where
/// twice the console's `vgprs` is above [`PAIRED_GPRS`]: running out of LDS does not make
/// the registers fit.
pub fn paired_for_lds(cost: bool, vgprs: u16, dispatch_fits: bool) -> bool {
    !dispatch_fits && (!cost || 2 * u32::from(vgprs) <= PAIRED_GPRS)
}

/// §S2: never paired where twice the console's `vgprs` is more than the host has.
pub fn paired_fits(vgprs: u16) -> bool {
    2 * u32::from(vgprs) <= HOST_GPRS
}

/// See [`Paired`].
pub fn paired_mode() -> Paired {
    #[cfg(test)]
    if let Some(mode) = TEST_PAIRED.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<Paired> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_WAVE64_PAIRED").ok().as_deref().map(str::trim) {
        Some("0") => Paired::Off,
        Some("1") => Paired::First,
        _ => Paired::Auto,
    })
}

/// `VICTORY_SHADER_FAULT_STORE_MISS` (on unless `0`): a title-memory access stores its page number into
/// `SLOT_FAULTS` only where the page has no host copy, under a branch, instead of every lane
/// storing (present pages into the shared sink dword). Part of the shader cache key.
pub fn fault_store_miss() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_FAULT_STORE_MISS").is_none_or(|v| v == "1"))
}

/// The parts of the leaner scheduled-wave form ([`schedule_wave64`]) that
/// `VICTORY_WAVE64_SCHEDULED_LEAN` turns on: `1` or `all` for every part, else a comma list of
/// the part names; `0` none, the scheduled form before d-gpu-speed-2. Unset: every part.
/// Part of the shader cache key.
/// The two host waves of a console wave stay in step by exchanging values through LDS, two
/// group barriers each (a dispatcher round each where the group has several console waves);
/// each part leaves out exchanges the console's semantics do not need.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScheduledLean {
    /// `smem`: no exchange for a scalar load from memory the dispatch cannot change
    /// (`lower::sched_lean`): a read-only view, or any memory of a program that writes none.
    pub smem: bool,
    /// `skips`: schedule the program without the EXEC skips the code after cannot see
    /// ([`ir::without_skips`], deep, skips around scalar loops kept), so those branches need
    /// no wave-wide decision; the lanes walk the region with their EXEC bit clear.
    pub skips: bool,
    /// `pieces`: where a group has several console waves, the dispatcher's pieces run from
    /// one group meeting to the next instead of one console block each (`bitcode::wave_schedule`),
    /// so a wave pays one round, two group barriers and its spills per meeting, not per block.
    pub pieces: bool,
}

/// See [`ScheduledLean`].
pub fn scheduled_lean() -> ScheduledLean {
    #[cfg(test)]
    if let Some(lean) = TEST_SCHEDULED_LEAN.get() {
        return lean;
    }
    static LEAN: std::sync::OnceLock<ScheduledLean> = std::sync::OnceLock::new();
    *LEAN.get_or_init(|| {
        // Unset: every part (d-gpu-speed-2); `0` none.
        parse_scheduled_lean(std::env::var("VICTORY_WAVE64_SCHEDULED_LEAN").as_deref().unwrap_or("1"))
    })
}

pub use bitcode::wave_xcl::{XclWaveOpt, xcl_wave_opt};

/// The parts of the slot diet of the scheduled wave64 dispatcher (`bitcode::wave_schedule`,
/// DESIGN-M1C-STACK-L1-KILL §S1) that `VICTORY_WAVE64_SLOT_DIET` turns on: `1` or `all` (also
/// unset or empty, the default since Wave 8) for every part, else a comma list of the part
/// names. `0`: none, the slots as before.
/// Every part is exact: the dispatcher computes the same values; only where a value from an
/// earlier piece is kept and read again changes. Part of the shader cache key.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlotDiet {
    /// `load` (S1.1): a block reads a value of another piece from its slot once, not once
    /// per operand that names it.
    pub load: bool,
    /// `colour` (S1.2): slots are coloured whatever their number, and kept from the driver's
    /// promotion to SSA only where more than `wave_schedule::PROMOTE_MAX` (32) colours
    /// remain (below that, a few join values instead of private memory).
    pub colour: bool,
    /// `exit` (S1.3): a value its piece defines on every way through the piece is saved on
    /// the piece's exit edges into the pieces that read it, not after every definition.
    pub exit: bool,
    /// `remat` (S1.4): a value made only of constants, values of the entry block, pure
    /// operations and reads of memory the dispatch cannot change (a constant buffer, a
    /// read-only view, or any memory of a program that writes none) is made again where it
    /// is used instead of being kept in a slot.
    pub remat: bool,
}

/// See [`SlotDiet`].
pub fn slot_diet() -> SlotDiet {
    #[cfg(test)]
    if let Some(diet) = TEST_SLOT_DIET.get() {
        return diet;
    }
    static DIET: std::sync::OnceLock<SlotDiet> = std::sync::OnceLock::new();
    *DIET.get_or_init(|| slot_diet_for(std::env::var("VICTORY_WAVE64_SLOT_DIET").ok().as_deref()))
}

/// The [`SlotDiet`] of a `VICTORY_WAVE64_SLOT_DIET` value (unset: `None`): unset or empty is
/// every part (ABBA-proven in Wave 7); `0` none. The shader cache keys on it, so spellings of
/// one diet share entries.
pub fn slot_diet_for(value: Option<&str>) -> SlotDiet {
    parse_slot_diet(value.unwrap_or("all"))
}

fn parse_slot_diet(value: &str) -> SlotDiet {
    if value.trim().is_empty() {
        return parse_slot_diet("all");
    }
    let mut diet = SlotDiet::default();
    for part in value.split(',').map(str::trim) {
        match part {
            "1" | "all" => diet = SlotDiet { load: true, colour: true, exit: true, remat: true },
            "load" => diet.load = true,
            "colour" => diet.colour = true,
            "exit" => diet.exit = true,
            "remat" => diet.remat = true,
            _ => {}
        }
    }
    diet
}

fn parse_scheduled_lean(value: &str) -> ScheduledLean {
    let mut lean = ScheduledLean::default();
    for part in value.split(',').map(str::trim) {
        match part {
            "1" | "all" => lean = ScheduledLean { smem: true, skips: true, pieces: true },
            "smem" => lean.smem = true,
            "skips" => lean.skips = true,
            "pieces" => lean.pieces = true,
            _ => {}
        }
    }
    lean
}

#[cfg(test)]
thread_local! {
    /// A test's [`paired_mode`], for its thread only.
    static TEST_PAIRED: std::cell::Cell<Option<Paired>> = const { std::cell::Cell::new(None) };
    static TEST_PAIRED_DIGESTS: std::cell::RefCell<Option<Vec<[u8; 16]>>> = const { std::cell::RefCell::new(None) };
    /// A test's [`scheduled_lean`], for its thread only.
    pub(super) static TEST_SCHEDULED_LEAN: std::cell::Cell<Option<ScheduledLean>> = const { std::cell::Cell::new(None) };
    /// A test's [`slot_diet`], for its thread only.
    pub(super) static TEST_SLOT_DIET: std::cell::Cell<Option<SlotDiet>> = const { std::cell::Cell::new(None) };
    /// A test's [`paired_cost`], for its thread only.
    pub(super) static TEST_PAIRED_COST: std::cell::Cell<Option<PairedCost>> =
        const { std::cell::Cell::new(None) };
}

/// `p` (a console wave64 compute program on a host of 32-lane waves) with each host lane
/// running two console lanes (`bitcode::paired`; after Keel62155/VIctoryUnified@551e6b5a):
/// exact, without the exchange area or the barriers between halves of the other forms. As
/// for scheduled waves, the branches the wave takes together are taken wave-wide, every
/// other branch must be a scalar decision, and the descriptor sources stay those proven
/// under the console's lane masks. The thread group has half the threads.
fn emit_paired(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    res: &resource::Resources,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    if paired_excluded(c) {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "paired form excluded by name (VICTORY_PAIRED_EXCLUDE)",
        });
    }
    let wide = st.wave_any.iter().enumerate()
        .filter_map(|(b, k)| k.is_some().then_some(b)).collect();
    let st = structure::structure_wide_with_limit(p, &wide, st.limited)?;
    for (b, exit) in st.exits.iter().enumerate() {
        if let structure::LaneExit::Branch { when, .. } = *exit
            && !wide.contains(&b)
            && st.bools.support(when).iter().any(|a| !matches!(a, structure::Atom::Uniform(_)))
        {
            return Err(ShaderError::Unsupported {
                offset: p.blocks[b].offset,
                what: "a paired-lane branch without a scalar decision",
            });
        }
    }
    let io = io::raise(p, native)?;
    lower::with_paired(|| emit_program(c, native, p, &st, &io, res))
}

/// `VICTORY_PAIRED_EXCLUDE=<name>,<name>` (diagnostics): programs whose container holds one
/// of these names do not take the paired form. Part of the shader cache key.
fn paired_excluded(c: &Container) -> bool {
    static NAMES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let names = NAMES.get_or_init(|| {
        std::env::var("VICTORY_PAIRED_EXCLUDE")
            .unwrap_or_default()
            .split(',')
            .map(|n| n.trim().to_owned())
            .filter(|n| !n.is_empty())
            .collect()
    });
    c.parts.iter().any(|part| {
        names.iter().any(|n| part.data.windows(n.len()).any(|w| w == n.as_bytes()))
    })
}

/// The translated program, and the wave size it requires of the host.
fn emit_program(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    emit_program_for_targets(c, native, p, st, io, res, 0)
}

fn emit_program_for_targets(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    integer_targets: u8,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let emit = |st: &structure::Structured, res: &resource::Resources| {
        emit_program_with(c, native, p, st, io, res, |parts| {
            specialize_pixel_targets(&mut parts.outputs, integer_targets);
            lower::lower(parts)
        })
    };
    let first = emit(st, res);
    let Ok((_, Some(wave))) = &first else { return first };
    if native.stage != HwStage::Cs || lower::is_paired() || !loops_wave(native) {
        return first;
    }
    let loops = lower::loop_branches(p, st);
    if loops.is_empty() {
        return first;
    }
    let needs = lower::take_needs();
    let again = structure::structure_wide_host(p, &st.wide, &loops, st.limited).and_then(|st| {
        let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
        emit(&st, &res)
    });
    if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
        eprintln!("WAVE-LOOPS tried {} branches: {:?}", loops.len(), again.as_ref().map(|(_, w)| w));
    }
    match again {
        Ok((shader, Some(width)))
            if width <= *wave && (lower::host_max_wave() == 0 || width <= lower::host_max_wave()) =>
        {
            lower::take_needs();
            Ok((shader, Some(width)))
        }
        _ => {
            lower::set_needs(needs);
            first
        }
    }
}

/// On Wave64 compute for SIMD32 by default, or every compute program with `=2`.
fn loops_wave(native: &NativeProgram) -> bool {
    match std::env::var("VICTORY_LOOPS_WAVE").ok().as_deref().map(str::trim) {
        Some("0") => false,
        Some("2") => true,
        _ => native.wave64 && lower::host_max_wave() == 32,
    }
}

fn emit_program_with(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    lower: impl FnOnce(&mut lower::Parts<'_>) -> Result<lower::Lowered, ShaderError>,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let sig = |fourcc| -> Result<Vec<container::SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    let mut outputs = sig(FourCC::OSG1)?;
    // (also the masked form, which reads the pixel's place in its quad: [`with_pixel_mask`])
    if pixel && (pixel_mask() || io.inputs.iter().any(|&(_, input)| input == io::Input::FixedPosition)) {
        // The guest can request packed XY without declaring float position.
        if let Some(position) = inputs.iter_mut().find(|input| input.kind == 3) {
            position.cols = (position.col + position.cols).max(2);
            position.usage <<= position.col;
            position.col = 0;
        } else {
            let row = inputs.iter().filter_map(|input| input.row).max().map_or(0, |row| row + 1);
            inputs.push(container::SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(row),
                col: 0,
                cols: 2,
                usage: 0,
                half: false,
            });
        }
    }
    // Interpolation as DXC declares it by default; pixel inputs that are
    // read get the mode their barycentrics say.
    let interpolated = if pixel { &mut inputs } else { &mut outputs };
    for e in interpolated {
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            // Constant, as DXC declares it (the AMD compiler crashed on a
            // front face without a mode).
            (13, _) => 1,
            // Until a read says which mode (`lower`).
            (28, _) => 2,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
    }
    // (DexNom/VIctory 5f4c3df4.)
    if native.stage == HwStage::Vs
        && let Some(psv) = c.part(FourCC::PSV0)
    {
        vertex_output_interpolation(psv.data, &mut outputs)?;
    }
    // With a conservative depth output (SV_DepthLessEqual, GreaterEqual) DXIL
    // wants the position centroid (or per sample), as DXC declares it then.
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            e.interp = 5;
        }
    }
    // Per-primitive outputs are constant. Culling uses the primitive
    // export. Keep primitive ID when it has an explicit parameter export.
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| match e.kind {
        30 => false,
        10 => io.exports.iter().any(|export| {
            matches!(export.target, io::Target::PrimitiveParam { row, .. } if e.row == Some(u32::from(row)))
                && export.values.iter().enumerate().any(|(channel, value)| {
                    (usize::from(e.col)..usize::from(e.col + e.cols)).contains(&channel) && value.is_some()
                })
        }),
        _ => true,
    });
    for e in &mut prims {
        e.interp = 1;
    }
    // A mesh group's id arrives multiplied by max(threads, vertices,
    // primitives) (the code divides by that); the thread count is in PSV0
    // from runtime info version 2 on.
    // shortcut: older containers fall back to the group's lane count, right
    // when the HLSL group fills its waves (the title's do).
    let mesh_stride = match &native.io {
        crate::native::StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|p| p.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };
    if native.stage == HwStage::Ms {
        container::order_mesh_outputs(&mut outputs);
        container::order_mesh_outputs(&mut prims);
    }
    let early = match &native.io {
        crate::native::StageIo::Ps { db_shader_control, .. } => {
            early_depth_of(*db_shader_control, &outputs, early_depth())
        }
        _ => EarlyDepth::NotAsked,
    };
    let time = crate::phases::Timer::start(crate::phases::Phase::Lower);
    let l = lower(&mut lower::Parts {
        native,
        p,
        st,
        io,
        res,
        inputs,
        outputs,
        prims,
        mesh_stride,
    })?;
    drop(time);
    let counted = match early {
        EarlyDepth::NotAsked => None,
        EarlyDepth::Given => Some(0),
        EarlyDepth::Off => Some(1),
        EarlyDepth::Exports => Some(2),
    };
    if let Some(n) = counted
        && !printer_hook::reprinting()
    {
        EARLY_DEPTH_COUNTS[n].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    if !l.rt.is_empty() {
        RT_BUILT.with_borrow_mut(|built| built.push((l.dxil.clone(), l.rt.clone())));
    }
    let wave_size = l.wave_size;
    let shader = HostShader {
        stage: native.stage,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: l
            .samplers
            .iter()
            .enumerate()
            .map(|(n, &w)| {
                let mut s = StaticSampler::from_words(w);
                if l.cmp_samplers >> n & 1 != 0 {
                    s.make_comparison();
                }
                s
            })
            .collect(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        half_views: l.half_views,
        constant_windows: l.constant_windows,
    };
    Ok((shader, wave_size))
}

/// The title's vertex output interpolation lives in PSV0. A float packed
/// beside an integer can be explicitly constant, as can a float on its own.
/// OSG1 supplies the physical rows and columns used to match both tables.
fn vertex_output_interpolation(
    mut data: &[u8],
    outputs: &mut [container::SigElement],
) -> Result<(), ShaderError> {
    const TRUNCATED: ShaderError =
        ShaderError::Malformed("truncated vertex pipeline validation data");
    fn take<'a>(data: &mut &'a [u8], len: usize) -> Result<&'a [u8], ShaderError> {
        let (head, tail) = data.split_at_checked(len).ok_or(TRUNCATED)?;
        *data = tail;
        Ok(head)
    }
    fn size(data: &mut &[u8]) -> Result<usize, ShaderError> {
        Ok(u32::from_le_bytes(take(data, 4)?.try_into().unwrap()) as usize)
    }
    let info_size = size(&mut data)?;
    let info = take(&mut data, info_size)?;
    // PSVRuntimeInfo0 has no signature. PSVRuntimeInfo1 and later share
    // these stage and signature count fields.
    if info.len() < 36 || info[24] != 1 || info[29] == 0 {
        return Ok(());
    }
    let resources = size(&mut data)?;
    if resources != 0 {
        let stride = size(&mut data)?;
        take(&mut data, resources.checked_mul(stride).ok_or(TRUNCATED)?)?;
    }
    let strings = size(&mut data)?;
    take(&mut data, strings)?;
    let indices = size(&mut data)?;
    take(&mut data, indices.checked_mul(4).ok_or(TRUNCATED)?)?;
    let stride = size(&mut data)?;
    if stride < 16 {
        return Err(TRUNCATED);
    }
    let count = usize::from(info[28]) + usize::from(info[29]);
    let elements = take(&mut data, count.checked_mul(stride).ok_or(TRUNCATED)?)?;
    for record in elements.chunks_exact(stride).skip(usize::from(info[28])) {
        let packed = record[10];
        if packed & 0x40 == 0 {
            continue;
        }
        if record[13] > 7 {
            return Err(ShaderError::Malformed("invalid vertex output interpolation"));
        }
        let first = u32::from(record[9]);
        let rows = first..first + u32::from(record[8]);
        for output in outputs.iter_mut().filter(|e| {
            e.row.is_some_and(|r| rows.contains(&r))
                && e.col == ((packed >> 4) & 3)
                && e.cols == (packed & 15)
                && e.kind == record[11]
        }) {
            output.interp = record[13];
        }
    }
    Ok(())
}

/// The rows of an `ISG1`/`OSG1` part.
pub(crate) fn signature(part: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    if base > part.len() || count > (part.len() - base) / 32 {
        return Err(ShaderError::Malformed("truncated signature"));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(part, at + 4)? as usize;
        let name = part
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let mask = *part
            .get(at + 24)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if u32_at(part, at + 28)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a minimum-precision signature element",
            });
        }
        if u32_at(part, at)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a signature element of another stream",
            });
        }
        let kind = match u32_at(part, at + 12)? {
            0 => 0,
            1 => 3,
            2 => 6,
            3 => 7,
            4 => 4,
            5 => 5,
            6 => 1,
            7 => 10,
            8 => 2,
            9 => 13,
            10 => 12,
            64 => 16,
            65 => 17,
            66 => 14,
            67 => 19,
            68 => 18,
            69 => 20,
            70 => 15,
            23 => 28, // barycentrics
            25 => 30, // cull primitive
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a system value in the signature",
                });
            }
        };
        // 16-bit elements are declared 32-bit; reading or writing one
        // converts (16-bit values travel packed on the console).
        let raw = u32_at(part, at + 16)?;
        let comp = match (kind, raw) {
            // DXIL declares the front face a uint (the validator insists).
            (13, _) => 5,
            (_, 1 | 4) => 5,
            (_, 2 | 5) => 4,
            (_, 3 | 6) => 9,
            (_, c) => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: match c {
                        0 => "a signature element of unknown type",
                        _ => "a 64-bit signature element",
                    },
                });
            }
        };
        let register = u32_at(part, at + 20)?;
        out.push(container::SigElement {
            name: String::from_utf8_lossy(name).into_owned(),
            index: u32_at(part, at + 8)?,
            kind,
            comp,
            interp: 0,
            row: (register != u32::MAX).then_some(register),
            col: mask.trailing_zeros().min(3) as u8,
            cols: mask.count_ones().max(1) as u8,
            usage: 0,
            half: (4..=6).contains(&raw),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    #[test]
    fn f16_nearest_native_reads_one_only() {
        assert!(super::f16_nearest_native_for(Some("1")));
        assert!(super::f16_nearest_native_for(Some(" 1 ")));
        for off in [None, Some(""), Some("0"), Some("on"), Some("true"), Some("2")] {
            assert!(!super::f16_nearest_native_for(off), "{off:?}");
        }
    }

    #[test]
    fn a_container_made_from_pieces_brings_its_entry_float_mode() {
        // a compute packet: 8x8x1 threads, COMPUTE_PGM_RSRC1 with FLOAT_MODE 0xC0
        let mut packet = [0u8; crate::pieces::COMPUTE_PACKET];
        packet[0x0c..0x12].copy_from_slice(&[8, 0, 8, 0, 1, 0]);
        packet[0x14..0x18].copy_from_slice(&(1u32 | 0xC0 << 12).to_le_bytes());
        let container = |record: bool| {
            let mut d = crate::pieces::compute(&packet, 4, 0x18 + 32).unwrap();
            if record {
                d.record_float_mode();
            }
            d.bytes
        };
        let (plain, recorded) = (container(false), container(true));
        let mode_with = |bytes: &[u8], fssm: Option<u8>| {
            super::entry_float_mode_of(&super::Container::parse(bytes).unwrap(), fssm)
        };
        let mode = |bytes: &[u8]| mode_with(bytes, None);
        assert_eq!(mode(&plain), None);
        assert_eq!(mode(&recorded), Some(0xC0));
        // a caller's own entry mode wins over the container's
        assert_eq!(super::with_entry_float_mode(Some(0x0C), || mode(&recorded)), Some(0x0C));
        assert_eq!(super::with_entry_float_mode(Some(0xC0), || mode(&plain)), Some(0xC0));
        assert_eq!(mode(&plain), None);
        // an FSSM record's mode comes last: after the caller's and the pieces' own
        assert_eq!(mode_with(&plain, Some(0xCC)), Some(0xCC));
        assert_eq!(mode_with(&recorded, Some(0xCC)), Some(0xC0));
        assert_eq!(super::with_entry_float_mode(Some(0x0C), || mode_with(&plain, Some(0xCC))), Some(0x0C));
    }

    #[test]
    fn a_translation_panic_returns_an_error_to_the_caller() {
        let err = super::contain_translation::<()>(|| panic!("synthetic translator panic")).unwrap_err();
        assert_eq!(err, crate::ShaderError::TranslationPanic("synthetic translator panic".into()));
    }

    /// A translation past the host's budget (b538852f58c99307 ran for minutes and
    /// grew past 4 GB) is stopped and made again with the optional passes off;
    /// one that runs away even so fails with `Budget` in bounded time.
    #[test]
    fn a_runaway_translation_is_stopped_and_made_again_degraded() {
        use crate::budget::{Attempt, last_attempt, with_test_limit};
        with_test_limit(Some(std::time::Duration::from_millis(20)), || {
            let start = std::time::Instant::now();
            let made = super::contain_translation(|| {
                if crate::budget::degraded() {
                    return Ok(1u32);
                }
                loop {
                    crate::budget::tick();
                }
            });
            assert_eq!(made, Ok(1));
            assert_eq!(last_attempt(), Attempt::Degraded);
            let (failed, seen) = crate::budget::observe(|| {
                super::contain_translation::<u32>(|| loop {
                    crate::budget::tick();
                })
            });
            assert_eq!(failed, Err(crate::ShaderError::Budget));
            assert_eq!(last_attempt(), Attempt::Exceeded);
            // (a host keeps nothing of it for good: `pipeline::pieces` does not list it)
            assert!(seen.stopped && !seen.full());
            assert!(start.elapsed() < std::time::Duration::from_secs(5));
            // (an ordinary panic is still reported as one)
            let err = super::contain_translation::<()>(|| panic!("ordinary")).unwrap_err();
            assert_eq!(err, crate::ShaderError::TranslationPanic("ordinary".into()));
        });
    }

    /// An RT-lift form of a translation stopped by its budget (or cancelled)
    /// leaves no DXIL copy in the worker's thread storage.
    #[test]
    fn a_stopped_translation_leaves_no_rt_forms_behind() {
        crate::budget::with_test_limit(Some(std::time::Duration::from_millis(20)), || {
            let failed = super::contain_translation::<u32>(|| {
                super::RT_BUILT.with_borrow_mut(|built| built.push((vec![0xd1; 64], Default::default())));
                loop {
                    crate::budget::tick();
                }
            });
            assert_eq!(failed, Err(crate::ShaderError::Budget));
            assert!(super::RT_BUILT.with_borrow(Vec::is_empty));
            let early = super::contain_translation::<u32>(|| {
                super::RT_BUILT.with_borrow_mut(|built| built.push((vec![0xd1; 64], Default::default())));
                Err(crate::ShaderError::Malformed("early"))
            });
            assert!(early.is_err());
            assert!(super::RT_BUILT.with_borrow(Vec::is_empty));
        });
    }

    use super::bitcode::Attr;
    use super::lower::LOOP_LIMIT;
    use super::parse_loop_limit;

    #[test]
    fn the_clean_up_switch_parses_or_runs_every_pass() {
        let (all, usual) = (super::bitcode::opt::ALL, super::bitcode::opt::DEFAULT);
        assert_eq!(usual, 63 | 4096 | 8192, "the passes of before, GUARDS and CHAINS");
        assert_eq!(parse_shader_opt(None), usual);
        assert_eq!(parse_shader_opt(Some("0")), 0);
        assert_eq!(parse_shader_opt(Some(" 1 ")), 1);
        assert_eq!(parse_shader_opt(Some("0x1")), 1);
        assert_eq!(parse_shader_opt(Some("128")), super::bitcode::opt::EXT_FOLD);
        assert_eq!(parse_shader_opt(Some("256")), super::bitcode::opt::MEM_FWD);
        assert_eq!(parse_shader_opt(Some("512")), super::bitcode::opt::LICM);
        assert_eq!(parse_shader_opt(Some("1024")), super::bitcode::opt::BARRIERS);
        assert_eq!(parse_shader_opt(Some("2048")), super::bitcode::opt::SPEC_LICM);
        assert_eq!(parse_shader_opt(Some("4096")), super::bitcode::opt::GUARDS);
        assert_eq!(parse_shader_opt(Some("8192")), super::bitcode::opt::CHAINS);
        assert_eq!(parse_shader_opt(Some("63")), 63, "the passes of before GUARDS and CHAINS");
        assert_eq!(parse_shader_opt(Some("16384")), super::bitcode::opt::EXEC_SSA);
        assert_eq!(parse_shader_opt(Some("32768")), super::bitcode::opt::REMAT);
        assert_eq!(
            parse_shader_opt(Some("16383")),
            all & !super::bitcode::opt::EXEC_SSA & !super::bitcode::opt::REMAT
        );
        assert_eq!(parse_shader_opt(Some("65535")), all);
        assert_eq!(parse_shader_opt(Some("0xffffffff")), all);
        assert_eq!(parse_shader_opt(Some("on")), usual);
    }

    /// The default-on pass switches (Wave 8): unset, empty and `1` add the pass; `0`, `off`,
    /// `false` and any other value do not.
    const PASS_ON: [Option<&str>; 4] = [None, Some(""), Some("1"), Some(" 1 ")];
    const PASS_OFF: [Option<&str>; 5] =
        [Some("0"), Some(" 0 "), Some("off"), Some("false"), Some("yes")];

    #[test]
    fn the_exec_ssa_switch_adds_its_pass_unless_turned_off() {
        use super::parse_exec_ssa;
        let ssa = super::bitcode::opt::EXEC_SSA;
        for on in PASS_ON {
            assert_eq!(parse_exec_ssa(on), ssa, "{on:?}");
        }
        for off in PASS_OFF {
            assert_eq!(parse_exec_ssa(off), 0, "{off:?}");
        }
        assert_eq!(super::bitcode::opt::DEFAULT & ssa, 0, "its own switch, not the OPT default");
    }

    #[test]
    fn the_exec_ssa_v2_switch_adds_its_pass_unless_turned_off() {
        use super::bitcode::opt::{ALL, DEFAULT, EXEC_SSA, EXEC_SSA_V2};
        use super::parse_exec_ssa_v2;
        for on in PASS_ON {
            assert_eq!(parse_exec_ssa_v2(on), EXEC_SSA_V2, "{on:?}");
        }
        for off in PASS_OFF.into_iter().chain([Some("2")]) {
            assert_eq!(parse_exec_ssa_v2(off), 0, "{off:?}");
        }
        // (EXEC_SSA is its own switch's: `VICTORY_SHADER_EXEC_SSA=0` turns both off)
        assert_eq!(parse_exec_ssa_v2(Some("1")) & EXEC_SSA, 0);
        assert_eq!(DEFAULT & EXEC_SSA_V2, 0, "its own switch, not the OPT default");
        assert_eq!(ALL & EXEC_SSA_V2, 0, "not a bit VICTORY_SHADER_OPT can set");
        assert_eq!(super::parse_shader_opt(Some("0xffffffff")) & EXEC_SSA_V2, 0);
    }

    /// Wave 9-6: `VICTORY_SHADER_INT_OPT` is off unless `1`, and its pass bit is its own: no
    /// `VICTORY_SHADER_OPT` value and no default sets it.
    #[test]
    fn the_int_opt_switch_is_off_unless_one() {
        use super::bitcode::opt::{ALL, DEFAULT, INT_OPT, MODULE};
        use super::{parse_int_opt, parse_int_opt_pass};
        for on in [Some("1"), Some(" 1 ")] {
            assert!(parse_int_opt(on), "{on:?}");
            assert_eq!(parse_int_opt_pass(on), INT_OPT, "{on:?}");
        }
        for off in [None, Some(""), Some("0"), Some("off"), Some("true"), Some("2")] {
            assert!(!parse_int_opt(off), "{off:?}");
            assert_eq!(parse_int_opt_pass(off), 0, "{off:?}");
        }
        assert_eq!((DEFAULT | MODULE | ALL) & INT_OPT, 0, "its own switch only");
        assert_eq!(super::parse_shader_opt(Some("0xffffffff")) & INT_OPT, 0);
        assert_eq!(super::combine_passes(None, None, None, None, None) & INT_OPT, 0, "off by default");
    }

    #[test]
    fn local_remat_is_opt_in() {
        use super::bitcode::opt::{ALL, DEFAULT, LOCAL_REMAT, MODULE};
        use super::parse_local_remat;
        for value in [None, Some(""), Some("0"), Some("off"), Some("2")] {
            assert_eq!(parse_local_remat(value), 0);
        }
        assert_eq!(parse_local_remat(Some(" 1 ")), LOCAL_REMAT);
        assert_eq!((ALL | DEFAULT | MODULE) & LOCAL_REMAT, 0);
        assert_eq!(super::parse_shader_opt(Some("0xffffffff")) & LOCAL_REMAT, 0);
        assert_eq!(super::shader::FINISH_PASSES & LOCAL_REMAT, LOCAL_REMAT);
    }

    /// W12-170: `VICTORY_SHADER_POISON_EXACT` is off unless `1`, its pass bit its own, run by the
    /// clean-up of a finished shader on the Metal host only.
    #[test]
    fn poison_exact_is_opt_in_and_metal_only() {
        use super::bitcode::opt::{ALL, DEFAULT, EXEC_SSA, MODULE, POISON_EXACT, host_passes};
        use super::parse_poison_exact;
        for value in [None, Some(""), Some("0"), Some("off"), Some("true"), Some("2")] {
            assert_eq!(parse_poison_exact(value), 0, "{value:?}");
        }
        assert_eq!(parse_poison_exact(Some(" 1 ")), POISON_EXACT);
        assert_eq!((ALL | DEFAULT | MODULE) & POISON_EXACT, 0);
        assert_eq!(super::parse_shader_opt(Some("0xffffffff")) & POISON_EXACT, 0);
        assert_eq!(super::shader::FINISH_PASSES & POISON_EXACT, POISON_EXACT);
        assert_eq!(host_passes(EXEC_SSA | POISON_EXACT, false), EXEC_SSA);
        assert_eq!(host_passes(EXEC_SSA | POISON_EXACT, true), EXEC_SSA | POISON_EXACT);
    }

    /// W10-B1: `VICTORY_SHADER_PURE_SLOT_STRIDES` is off unless `1`, its pass bit its own, and
    /// the clean-up of a finished shader runs it.
    #[test]
    fn the_pure_slot_strides_switch_is_off_unless_one() {
        use super::bitcode::opt::{ALL, DEFAULT, MODULE, PURE_SLOT_STRIDES};
        use super::{parse_pure_slot_strides, pure_slot_strides_for};
        for on in [Some("1"), Some(" 1 ")] {
            assert_eq!(parse_pure_slot_strides(on), PURE_SLOT_STRIDES, "{on:?}");
            assert!(pure_slot_strides_for(on), "{on:?}");
        }
        for off in [None, Some(""), Some("0"), Some(" 0 "), Some("off"), Some("true"), Some("2")] {
            assert_eq!(parse_pure_slot_strides(off), 0, "{off:?}");
            assert!(!pure_slot_strides_for(off), "{off:?}");
        }
        assert_eq!((DEFAULT | MODULE | ALL) & PURE_SLOT_STRIDES, 0, "its own switch only");
        assert_eq!(super::parse_shader_opt(Some("0xffffffff")) & PURE_SLOT_STRIDES, 0);
        let none = super::combine_passes(None, None, None, None, None);
        assert_eq!(none & PURE_SLOT_STRIDES, 0, "off by default");
        assert_eq!(super::shader::FINISH_PASSES & PURE_SLOT_STRIDES, PURE_SLOT_STRIDES);
    }

    #[test]
    fn the_chains_freq_switch_is_off_unless_one() {
        use super::bitcode::opt::{ALL, CHAINS_FREQ, DEFAULT, LOCAL_REMAT, MODULE};
        use super::{chains_freq_for, parse_chains_freq};
        for on in [Some("1"), Some(" 1 ")] {
            assert_eq!(parse_chains_freq(on), CHAINS_FREQ, "{on:?}");
            assert!(chains_freq_for(on));
        }
        for off in [None, Some(""), Some("0"), Some(" 0 "), Some("off"), Some("true"), Some("2")] {
            assert_eq!(parse_chains_freq(off), 0, "{off:?}");
            assert!(!chains_freq_for(off));
        }
        assert_eq!(CHAINS_FREQ, LOCAL_REMAT << 1);
        assert_eq!((DEFAULT | MODULE | ALL) & CHAINS_FREQ, 0);
        assert_eq!(super::parse_shader_opt(Some("0xffffffff")) & CHAINS_FREQ, 0);
        assert_eq!(super::shader::FINISH_PASSES & CHAINS_FREQ, CHAINS_FREQ);
    }

    #[test]
    fn the_exec_ssa_v3_switch_is_off_unless_one() {
        use super::bitcode::opt::{ALL, CHAINS_FREQ, DEFAULT, EXEC_SSA_V3, MODULE};
        use super::{exec_ssa_v3_for, parse_exec_ssa_v3};
        for on in [Some("1"), Some(" 1 ")] {
            assert_eq!(parse_exec_ssa_v3(on), EXEC_SSA_V3, "{on:?}");
            assert!(exec_ssa_v3_for(on));
        }
        for off in [None, Some(""), Some("0"), Some(" 0 "), Some("off"), Some("true"), Some("2")] {
            assert_eq!(parse_exec_ssa_v3(off), 0, "{off:?}");
            assert!(!exec_ssa_v3_for(off));
        }
        assert_eq!(EXEC_SSA_V3, CHAINS_FREQ << 1);
        assert_eq!(EXEC_SSA_V3, 1 << 24);
        assert_eq!((DEFAULT | MODULE | ALL) & EXEC_SSA_V3, 0);
        assert_eq!(super::parse_shader_opt(Some("0xffffffff")) & EXEC_SSA_V3, 0);
        let none = super::combine_passes(None, None, None, None, None);
        assert_eq!(none & EXEC_SSA_V3, 0, "off by default");
        assert_eq!(super::shader::FINISH_PASSES & EXEC_SSA_V3, EXEC_SSA_V3);
    }

    /// `VICTORY_SHADER_SPILL_DIET_V2` adds its own bit for `1` only; any other value leaves
    /// [`shader_opt`]'s passes (and so the cache key's `shader_opt` word) as they were.
    #[test]
    fn the_spill_diet_v2_switch_is_off_unless_one() {
        use super::bitcode::opt::{ALL, DEFAULT, EXEC_SSA_V3, MODULE, SPILL_DIET_V2};
        use super::{parse_spill_diet_v2, spill_diet_v2_for};
        for on in [Some("1"), Some(" 1 ")] {
            assert_eq!(parse_spill_diet_v2(on), SPILL_DIET_V2, "{on:?}");
            assert!(spill_diet_v2_for(on));
        }
        for off in [None, Some(""), Some("0"), Some(" 0 "), Some("off"), Some("true"), Some("2")] {
            assert_eq!(parse_spill_diet_v2(off), 0, "{off:?}");
            assert!(!spill_diet_v2_for(off));
        }
        assert_eq!(SPILL_DIET_V2, EXEC_SSA_V3 << 1);
        assert_eq!((DEFAULT | MODULE | ALL) & SPILL_DIET_V2, 0);
        assert_eq!(super::parse_shader_opt(Some("0xffffffff")) & SPILL_DIET_V2, 0);
        let none = super::combine_passes(None, None, None, None, None);
        assert_eq!(none & SPILL_DIET_V2, 0, "off by default");
        assert_eq!(super::shader::FINISH_PASSES & SPILL_DIET_V2, SPILL_DIET_V2);
    }

    /// W12-195: `VICTORY_SHADER_RT_DIET` adds its own bit for `1` only, run by the clean-up of a
    /// finished shader; no `VICTORY_SHADER_OPT` value sets it.
    #[test]
    fn the_rt_diet_switch_is_off_unless_one() {
        use super::bitcode::opt::{ALL, DEFAULT, MODULE, RT_DIET, SPILL_DIET_V2};
        use super::{parse_rt_diet, rt_diet_for};
        for on in [Some("1"), Some(" 1 ")] {
            assert_eq!(parse_rt_diet(on), RT_DIET, "{on:?}");
            assert!(rt_diet_for(on));
        }
        for off in [None, Some(""), Some("0"), Some(" 0 "), Some("off"), Some("true"), Some("2")] {
            assert_eq!(parse_rt_diet(off), 0, "{off:?}");
            assert!(!rt_diet_for(off));
        }
        // (W12-170's POISON_EXACT holds the bit between)
        assert_eq!(RT_DIET, SPILL_DIET_V2 << 2);
        assert_eq!((DEFAULT | MODULE | ALL) & RT_DIET, 0);
        assert_eq!(super::parse_shader_opt(Some("0xffffffff")) & RT_DIET, 0);
        let none = super::combine_passes(None, None, None, None, None);
        assert_eq!(none & RT_DIET, 0, "off by default");
        assert_eq!(super::shader::FINISH_PASSES & RT_DIET, RT_DIET);
    }

    /// An explicit `0` on `VICTORY_SHADER_EXEC_SSA` or `VICTORY_SHADER_REMAT` turns the pass off
    /// even where `VICTORY_SHADER_OPT` sets its bit, so `shader_opt()` (and the cache key) differs.
    #[test]
    fn a_pass_switch_turned_off_clears_the_bit_the_clean_up_switch_sets() {
        use super::bitcode::opt::{EXEC_SSA, EXEC_SSA_V2, REMAT, SINK_D};
        use super::combine_passes;
        let defaults = EXEC_SSA_V2 | SINK_D;
        assert_eq!(combine_passes(Some("16384"), None, None, Some("0"), None), EXEC_SSA | defaults);
        for off in PASS_OFF {
            assert_eq!(combine_passes(Some("16384"), off, None, Some("0"), None), defaults, "{off:?}");
            assert_eq!(combine_passes(Some("32768"), Some("0"), None, off, None), defaults, "{off:?}");
        }
        assert_eq!(combine_passes(Some("32768"), Some("0"), None, None, None), REMAT | defaults);
        assert_ne!(
            combine_passes(Some("16384"), Some("0"), None, None, None),
            combine_passes(Some("16384"), Some("1"), None, None, None),
        );
        assert_ne!(
            combine_passes(Some("32768"), None, None, Some("0"), None),
            combine_passes(Some("32768"), None, None, Some("1"), None),
        );
        // unset: the OPT default and every pass switch on
        let all_on = super::bitcode::opt::DEFAULT | EXEC_SSA | REMAT | defaults;
        assert_eq!(combine_passes(None, None, None, None, None), all_on);
        assert_eq!(combine_passes(Some("0"), None, None, None, None), all_on & !super::bitcode::opt::DEFAULT);
    }

    #[test]
    fn the_paired_cost_switch_is_2_unless_set() {
        use super::{PairedCost, parse_paired_cost};
        for v2 in [None, Some(""), Some("2"), Some(" 2 ")] {
            assert_eq!(parse_paired_cost(v2), PairedCost::V2, "{v2:?}");
        }
        assert_eq!(parse_paired_cost(Some("1")), PairedCost::V1);
        // `3` opt-in only: never what unset or the default spelling gives
        assert_eq!(parse_paired_cost(Some("3")), PairedCost::V3);
        assert_eq!(parse_paired_cost(Some(" 3 ")), PairedCost::V3);
        for off in [Some("0"), Some("off"), Some("false"), Some("4"), Some("v3")] {
            assert_eq!(parse_paired_cost(off), PairedCost::Off, "{off:?}");
        }
    }

    #[test]
    fn the_slot_diet_switch_is_every_part_unless_set() {
        use super::{SlotDiet, parse_slot_diet};
        let all = SlotDiet { load: true, colour: true, exit: true, remat: true };
        for every in ["", " ", "all", "1", " all "] {
            assert_eq!(parse_slot_diet(every), all, "{every:?}");
        }
        for none in ["0", "off", "false"] {
            assert_eq!(parse_slot_diet(none), SlotDiet::default(), "{none:?}");
        }
        let some = SlotDiet { load: true, exit: true, ..Default::default() };
        assert_eq!(parse_slot_diet("load, exit"), some);
        assert_eq!(super::slot_diet_for(None), all, "unset");
        assert_eq!(super::slot_diet_for(Some("exit,load")), some);
    }

    #[test]
    fn the_remat_switch_adds_its_pass_unless_turned_off() {
        use super::parse_remat;
        let remat = super::bitcode::opt::REMAT;
        for on in PASS_ON {
            assert_eq!(parse_remat(on), remat, "{on:?}");
        }
        for off in PASS_OFF {
            assert_eq!(parse_remat(off), 0, "{off:?}");
        }
        assert_eq!(super::bitcode::opt::DEFAULT & remat, 0, "its own switch, not the OPT default");
    }

    #[test]
    fn the_sink_d_loads_switch_adds_its_pass_unless_turned_off() {
        use super::parse_sink_d_loads;
        let sink = super::bitcode::opt::SINK_D;
        for on in PASS_ON {
            assert_eq!(parse_sink_d_loads(on), sink, "{on:?}");
        }
        for off in PASS_OFF {
            assert_eq!(parse_sink_d_loads(off), 0, "{off:?}");
        }
        assert_eq!(super::bitcode::opt::DEFAULT & sink, 0, "its own switch, not the OPT default");
        // (no `VICTORY_SHADER_OPT` value turns it on)
        assert_eq!(super::parse_shader_opt(Some("0xffffffff")) & sink, 0);
    }

    #[test]
    fn the_sink_samples_switch_adds_its_pass_for_1_only() {
        use super::bitcode::opt::{ALL, DEFAULT, MODULE, SINK_D, SINK_SAMPLES};
        use super::parse_sink_samples;
        for off in [None, Some(""), Some("0"), Some("yes"), Some("2")] {
            assert_eq!(parse_sink_samples(off), 0, "{off:?}");
        }
        assert_eq!(parse_sink_samples(Some("1")), SINK_SAMPLES);
        assert_eq!(parse_sink_samples(Some(" 1 ")), SINK_SAMPLES);
        assert_eq!(DEFAULT & SINK_SAMPLES, 0, "not on unless asked");
        assert_eq!(MODULE & SINK_SAMPLES, 0);
        assert_eq!(ALL & SINK_SAMPLES, 0, "not a bit VICTORY_SHADER_OPT can set");
        assert_eq!(super::parse_shader_opt(Some("0xffffffff")) & SINK_SAMPLES, 0);
        // (its own bit: SINK_D's switch neither sets it nor is set by it)
        assert_eq!(SINK_D & SINK_SAMPLES, 0);
        assert_eq!(super::parse_sink_d_loads(Some("1")) & SINK_SAMPLES, 0);
    }

    #[test]
    fn the_spill_shrink_switch_adds_its_pass_for_1_only() {
        use super::bitcode::opt::{
            ALL, DEFAULT, INT_OPT, MODULE, REMAT, SINK_D, SINK_SAMPLES, SPILL_SHRINK,
        };
        use super::{parse_spill_shrink, spill_shrink_for};
        for off in [None, Some(""), Some("0"), Some("yes"), Some("2"), Some("off")] {
            assert_eq!(parse_spill_shrink(off), 0, "{off:?}");
            assert!(!spill_shrink_for(off), "{off:?}");
        }
        assert_eq!(parse_spill_shrink(Some("1")), SPILL_SHRINK);
        assert_eq!(parse_spill_shrink(Some(" 1 ")), SPILL_SHRINK);
        assert_eq!(DEFAULT & SPILL_SHRINK, 0, "not on unless asked");
        assert_eq!(MODULE & SPILL_SHRINK, 0);
        assert_eq!(ALL & SPILL_SHRINK, 0, "not a bit VICTORY_SHADER_OPT can set");
        assert_eq!(super::parse_shader_opt(Some("0xffffffff")) & SPILL_SHRINK, 0);
        // (a bit of its own: no other pass switch sets it)
        assert_eq!((REMAT | SINK_D | SINK_SAMPLES | INT_OPT) & SPILL_SHRINK, 0);
        assert_eq!(super::parse_sink_samples(Some("1")) & SPILL_SHRINK, 0);
        assert_eq!(super::parse_int_opt_pass(Some("1")) & SPILL_SHRINK, 0, "not INT_OPT's bit");
        assert_eq!(parse_spill_shrink(Some("1")) & INT_OPT, 0, "INT_OPT's bit is not its");
        let both = SPILL_SHRINK | INT_OPT;
        assert_eq!(super::shader::FINISH_PASSES & both, both, "the clean-up runs both");
        assert_eq!(super::combine_passes(None, None, None, None, None) & SPILL_SHRINK, 0);
    }

    #[test]
    fn the_loop_limit_switch_parses_or_falls_back() {
        assert_eq!(parse_loop_limit(None), LOOP_LIMIT);
        assert_eq!(parse_loop_limit(Some("4096")), 4096);
        assert_eq!(parse_loop_limit(Some(" 0x1000 ")), 4096);
        assert_eq!(parse_loop_limit(Some("1")), 1);
        for bad in ["", "0", "-5", "lots", "0x", "4294967296"] {
            assert_eq!(parse_loop_limit(Some(bad)), LOOP_LIMIT, "{bad:?}");
        }
    }
    use super::container::SigElement;
    use super::shader::Shader;
    use super::*;
    use crate::native::{ComputeIo, StageIo};

    #[test]
    fn only_shaders_with_a_supported_wave_size_reach_the_host_compiler() {
        let make = |wave_size| {
            let mut s = Shader::new(false);
            s.threads = Some([128, 1, 1]);
            s.wave_size = wave_size;
            s.m.terminate(s.entry, bitcode::Term::Ret);
            let dxil = s.finish();
            HostShader {
                stage: HwStage::Cs,
                dxil,
                user_data: vec![],
                samplers: vec![],
                static_samplers: vec![],
                root_cbvs: vec![],
                root_srvs: vec![],
                root_uavs: vec![],
                root_indexed_views: vec![],
                half_views: Vec::new(),
                constant_windows: Vec::new(),
            }
        };
        let was = lower::TEST_HOST_WAVE.replace(Some(32));
        let rejected = shader_for_host((make(Some(64)), Some(64)));
        let native = shader_for_host((make(Some(32)), Some(32)));
        let flexible = shader_for_host((make(None), None));
        lower::TEST_HOST_WAVE.set(Some(64));
        let wider_host = shader_for_host((make(Some(64)), Some(64)));
        lower::TEST_HOST_WAVE.set(was);

        assert!(matches!(rejected, Err(ShaderError::Unsupported { .. })));
        assert!(native.is_ok());
        assert!(flexible.is_ok());
        assert!(wider_host.is_ok());
    }

    /// A pixel shader writing SV_StencilRef (channel y of `exp mrtz`).
    /// DXC sets ShaderFlags.StencilRef (bit 11) for a pixel shader whose
    /// output signature has SV_StencilRef, and the feature bit
    /// D3D_SHADER_FEATURE_STENCIL_REF (0x200) in SFI0; the validator checks
    /// both against the module.
    #[test]
    fn a_stencil_export_declares_the_stencil_ref_feature() {
        let words = [
            0x7E00_02F2u32, // v_mov_b32 v0, 1.0
            0x7E02_0285,    // v_mov_b32 v1, 5
            0xF800_1883,
            0x0000_0100, // exp mrtz v0, v1, off, off done vm
            0xBF81_0000,
        ];
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            float_mode: None,
        };
        let el = |name: &str, kind, comp| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp: 0,
            row: None,
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let osg1 =
            container::signature(&[el("SV_Depth", 17, 9), el("SV_StencilRef", 20, 5)], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let out = emit(&c, &native, &p, &st, &io, &res).unwrap();
        // dxil.dll, where there is one, checks the flags against the module.
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut out.dxil.clone()).unwrap();
        }
        let host = Container::parse(&out.dxil).unwrap();
        let sfi0 = host.part(FourCC::SFI0).unwrap().data;
        let features = u64::from_le_bytes(sfi0.try_into().unwrap());
        assert_ne!(features & 0x200, 0, "SFI0 {features:#x}: no StencilRef");
    }

    /// A wave64 compute program that writes only EXEC's high dword
    /// (`s_mov_b32 exec_hi, 0`) before a vector instruction. The new mask was
    /// opaque and keyed by the unchanged low dword, so building its lane bit
    /// needed the mask's own value: lowering recursed until the stack
    /// overflowed, which takes the whole process down (found by
    /// random-input testing). Now that low dword, seen with two high
    /// dwords, has no mask, and the instruction fails like any other that
    /// cannot be expressed: its result is missing, and only a side effect
    /// that uses it would stop the translation.
    #[test]
    fn an_exec_high_write_does_not_overflow_the_stack() {
        // s_mov_b32 exec_hi, 0; v_mov_b32 v1, v0; s_endpgm
        let words = [0xBEFF_0380u32, 0x7E02_0300, 0xBF81_0000];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            float_mode: None,
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let container = crate::dxbc::build(&[]);
        let c = Container::parse(&container).unwrap();
        if let Err(e) = emit(&c, &native, &p, &st, &io, &res) {
            assert!(e.to_string().contains("its own value"), "{e}");
        }
    }

    /// A wave64 compute program: `body`, then a store of v1 to a UAV.
    fn stores_v1(body: &[u32]) -> Result<(), ShaderError> {
        use crate::native::RootParam;
        use crate::{ResourceType, RootType, UsedResource};
        // s_mov_b32 s1, 0; s_load_dwordx4 s[8:11], s[0:1], 0
        let mut words = vec![0xBE81_0380, 0xF408_0200, 0xFA00_0000];
        words.extend_from_slice(body);
        // v_lshlrev_b32 v3, 2, v0; buffer_store_dword v1, v3, s[8:11], 0 offen;
        // s_endpgm
        words.extend_from_slice(&[0x3406_0082, 0xE070_1000, 0x8002_0103, 0xBF81_0000]);
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            float_mode: None,
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let st = structure::structure(&p).unwrap();
        let container = crate::dxbc::build(&[]);
        let c = Container::parse(&container).unwrap();
        emit(&c, &native, &p, &st, &io, &res).map(|_| ())
    }

    /// The high dword of a wave64 mask rewritten alone (`s_mov_b32 vcc_hi`
    /// or `exec_hi`): lanes 32-63 took the mask the low dword was first
    /// written with (the compare's, EXEC's on entry). Now the store refuses;
    /// without the write it translates.
    #[test]
    fn a_mask_whose_high_dword_is_rewritten_is_refused() {
        // v_cmp_eq_u32 vcc, 0, v0; v_mov_b32 v2, 11; v_cndmask_b32 v1, 0, v2, vcc
        let select = [0x7D84_0080, 0x7E04_028B, 0x0202_0480];
        // The same with v_add_co_ci_u32 v1, vcc, 0, v2, vcc.
        let carry = [0x7D84_0080, 0x7E04_028B, 0x5002_0480];
        // v_mov_b32 v1, 7
        let mov = [0x7E02_0287];
        for body in [&select[..], &carry, &mov] {
            stores_v1(body).unwrap();
        }
        // s_mov_b32 vcc_hi, 0 after the compare.
        let select_hi = [0x7D84_0080, 0xBEEB_0380, 0x7E04_028B, 0x0202_0480];
        let carry_hi = [0x7D84_0080, 0xBEEB_0380, 0x7E04_028B, 0x5002_0480];
        // s_mov_b32 exec_hi, 0; v_mov_b32 v1, 7, then the same after
        // s_mov_b64 s[2:3], exec.
        let exec_hi = [0xBEFF_0380, 0x7E02_0287];
        let exec_hi_saved = [0xBE82_047E, 0xBEFF_0380, 0x7E02_0287];
        for body in [&select_hi[..], &carry_hi, &exec_hi, &exec_hi_saved] {
            assert!(stores_v1(body).is_err(), "{body:x?}");
        }
    }

    /// `ds_bpermute_b32` stores nothing: each lane reads the lane its address
    /// names. It stopped as "LDS the program does not allocate" (sticky lips)
    /// or "an LDS operation" (the checkerboard shadow masks).
    #[test]
    fn a_backward_permute_reads_the_lane_its_address_names() {
        // v_mov_b32 v2, 11; ds_bpermute_b32 v1, v0, v2
        stores_v1(&[0x7E04_028B, 0xDACC_0000, 0x0100_0200]).unwrap();
    }

    /// A carry-in reading a join of compares after a divergent branch. A
    /// lane that skipped the inner compare has VCC clear there (VOPC clears
    /// inactive lanes), not the first compare's bit, so the join is no
    /// per-lane phi: lowering refuses it.
    #[test]
    fn a_carry_in_from_a_divergent_join_is_refused() {
        let body = [
            0x7E04_028B, // v_mov_b32 v2, 11
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0xBE82_376A, // s_andn1_saveexec_b64 s[2:3], vcc
            0xBF88_0001, // s_cbranch_execz 1
            0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
            0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
            0x5002_0480, // v_add_co_ci_u32 v1, vcc, 0, v2, vcc
        ];
        let e = stores_v1(&body).unwrap_err().to_string();
        assert!(e.contains("a carry-in from an untracked mask"), "{e}");
    }

    /// A pixel shader writing a constant colour.
    #[cfg(windows)]
    fn constant_color() -> Vec<u8> {
        let mut s = Shader::new(true);
        s.outputs.push(SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        });
        let b = s.entry;
        for (c, v) in [1.0f32, 0.5, 0.25, 1.0].into_iter().enumerate() {
            let args = [
                s.m.i32(0),
                s.m.i32(0),
                s.m.i8(c as u8),
                s.m.f32(v.to_bits()),
            ];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.m.terminate(b, super::bitcode::Term::Ret);
        s.finish()
    }

    #[test]
    #[cfg(windows)]
    fn stub_pipeline_is_created() {
        let Ok(host) = super::host::Host::new(false) else {
            eprintln!("no SM 6.6 device; skipped");
            return;
        };
        let ps = super::HostShader {
            stage: crate::HwStage::Ps,
            dxil: constant_color(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            constant_windows: Vec::new(),
        };
        let file = |var: &str, stage| {
            std::env::var(var).ok().map(|p| super::HostShader {
                stage,
                dxil: std::fs::read(p).unwrap(),
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                root_indexed_views: Vec::new(),
                half_views: Vec::new(),
                constant_windows: Vec::new(),
            })
        };
        let ps = file("VICTORY_REF_PS", crate::HwStage::Ps).unwrap_or(ps);
        let vs = file("VICTORY_REF_VS", crate::HwStage::Vs)
            .unwrap_or_else(|| super::host::stub_vs(&ps).unwrap());
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut vs.dxil.clone()).unwrap();
        }
        host.pipeline(&vs, &ps).unwrap();
        // The runtime checks the container hash: no hash or a wrong one is
        // refused. (Recent runtimes also take sixteen 0x01 bytes, a bypass
        // value; ours works with older ones too.)
        let mut wrong = ps.dxil[4..20].to_vec();
        wrong[0] ^= 1;
        for digest in [&[0u8; 16][..], &wrong] {
            let mut other = ps.clone();
            other.dxil[4..20].copy_from_slice(digest);
            assert!(
                host.pipeline(&vs, &other).is_err(),
                "digest {digest:02x?} accepted"
            );
        }
    }

    #[test]
    #[cfg(windows)]
    fn constant_color_validates() {
        let mut c = constant_color();
        let path = super::validator::Validator::default_path();
        let Ok(mut v) = super::validator::Validator::load(path.as_deref()) else {
            eprintln!("no dxil.dll; skipped");
            return;
        };
        let ours = c[4..20].to_vec();
        v.validate(&mut c).unwrap();
        assert_eq!(c[4..20], ours[..], "our hash differs from the validator's");
    }

    #[test]
    fn early_depth_switch_preserves_only_eligible_pixel_programs() {
        let output = |kind| SigElement {
            name: "SV_Target".into(), index: 0, kind, comp: 9, interp: 0,
            row: Some(0), col: 0, cols: 4, usage: 15, half: false,
        };
        for (control, on, expected) in [
            (0x1450, true, EarlyDepth::Given),
            (0x1450, false, EarlyDepth::Off),
            (0x50, true, EarlyDepth::NotAsked),
            (0x1451, true, EarlyDepth::Exports),
            (0x1452, true, EarlyDepth::Exports),
            (0x1454, true, EarlyDepth::Exports),
        ] {
            assert_eq!(early_depth_of(control, &[output(16)], on), expected);
        }
        for kind in 17..=20 {
            assert_eq!(early_depth_of(0x1450, &[output(kind)], true), EarlyDepth::Exports);
        }
        for (control, on, expected) in [(0x1450, true, true), (0x1450, false, false), (0, true, false)] {
            let native = NativeProgram {
                stage: HwStage::Ps, wave64: false, vgprs: 1, layout: vec![], used: vec![],
                io: StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: control, patches: vec![] },
                code: [0x7E00_02F2u32, 0xF800_180F, 0, 0xBF81_0000].into_iter().flat_map(u32::to_le_bytes).collect(),
                float_mode: None,
            };
            let p = ir::build(&native.code, false, 1).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            let previous = TEST_EARLY_DEPTH.replace(Some(on));
            let lowered = lower::lower(&lower::Parts {
                native: &native, p: &p, st: &st, io: &io, res: &res,
                inputs: vec![], outputs: vec![output(16)], prims: vec![], mesh_stride: 0,
            });
            TEST_EARLY_DEPTH.set(previous);
            let lowered = lowered.unwrap();
            assert_eq!(lowered.early_depth, expected);
            #[cfg(windows)]
            if let Ok(mut validator) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
                validator.validate(&mut lowered.dxil.clone()).unwrap();
            }
        }
    }

    #[test]
    fn masked_pixel_exports_keep_both_targets_when_done_discards_the_same_lanes() {
        let translate = |before_done: &[u32]| {
            let mut words = vec![
                0xBE80_037Eu32, // s_mov_b32 s0, exec_lo
                0x7C22_0080, // v_cmpx_lt_f32 exec, 0, v0
                0xF800_000F, 0x0000_0000, // exp mrt0, v0, v0, v0, v0
            ];
            words.extend_from_slice(before_done);
            words.extend([
                0xF800_181F, 0x0000_0000, // exp mrt1, v0, v0, v0, v0 done vm
                0xBF81_0000, // s_endpgm
            ]);
            let native = NativeProgram {
                stage: HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: crate::native::StageIo::Ps {
                    inputs: vec![],
                    input_addr: 1 << 8,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
                float_mode: None,
            };
            let el = |name: &str, row, kind, usage| SigElement {
                name: name.into(),
                index: row,
                kind,
                comp: 9,
                interp: 0,
                row: Some(row),
                col: 0,
                cols: 4,
                usage,
                half: false,
            };
            let isg1 = container::signature(&[el("SV_Position", 0, 3, 1)], true);
            let osg1 = container::signature(&[
                el("SV_Target", 0, 16, 15),
                el("SV_Target", 1, 16, 15),
            ], false);
            let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
            let container = Container::parse(&bytes).unwrap();
            let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise_with_structure(&p, &native, Some(&st)).unwrap();
            super::emit_program_with(&container, &native, &p, &st, &io, &res, |parts| {
                let lowered = lower::lower(parts)?;
                let calls = lowered.module.unconditional_calls();
                let exports: Vec<_> = calls.iter().filter_map(|(name, args)| match *name {
                    "dx.op.storeOutput.f32" => Some(lowered.module.int_value(args[1]).unwrap()),
                    "dx.op.discard" => {
                        assert!(lowered.module.int_value(args[1]).is_none(), "discard must depend on EXEC");
                        Some(-1)
                    }
                    _ => None,
                }).collect();
                assert_eq!(exports, [0, 0, 0, 0, -1, 1, 1, 1, 1]);
                Ok(lowered)
            }).map(|(shader, _)| shader)
        };
        for before_done in [&[][..], &[0x7C22_00F2][..]] {
            // The second case narrows EXEC further to v0 > 1.0.
            let shader = translate(before_done).unwrap();
            let output = Container::parse(&shader.dxil).unwrap();
            let signature = signature(output.part(FourCC::OSG1).unwrap().data).unwrap();
            assert_eq!(signature.iter().map(|e| (e.row, e.cols)).collect::<Vec<_>>(),
                [(Some(0), 4), (Some(1), 4)]);
        }
        // Restoring EXEC lets lanes that missed MRT0 survive DONE.
        assert!(matches!(
            translate(&[0xBEFE_0300]),
            Err(ShaderError::Unsupported { what: "a conditional export", .. })
        ));
    }

    /// A pixel shader interpolating at sample positions (PERSP_SAMPLE
    /// barycentrics, `SPI_PS_INPUT_ADDR` bit 0) runs at sample frequency:
    /// DXC's PSV0 says so in PSInfo.SampleFrequency (runtime info byte 1)
    /// whenever an input is interpolated per sample.
    #[test]
    fn sample_interpolated_inputs_set_psv_sample_frequency() {
        let words = [
            0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,    // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            0xBF81_0000,
        ];
        let psv_of = |input_addr: u32| {
            let native = super::NativeProgram {
                stage: super::HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: crate::native::StageIo::Ps {
                    inputs: vec![crate::native::PsInput {
                        usage: crate::native::Usage::Generic,
                        row: 0,
                        mask: 0b1111,
                        attr: 0,
                        flat: false,
                        fp16: false,
                        pack2: false,
                        row2: 0,
                    }],
                    input_addr,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
                float_mode: None,
            };
            let el = |name: &str, kind, usage| SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage,
                half: false,
            };
            let isg1 = super::container::signature(&[el("TEXCOORD", 0, 0)], true);
            let osg1 = super::container::signature(&[el("SV_Target", 16, 15)], false);
            let bytes =
                crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
            let c = super::Container::parse(&bytes).unwrap();
            let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let res =
                crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = crate::io::raise(&p, &native).unwrap();
            let out = super::emit(&c, &native, &p, &st, &io, &res).unwrap();
            // dxil.dll, where there is one, checks PSV0 against the module.
            #[cfg(windows)]
            if let Ok(mut v) = super::validator::Validator::load(
                super::validator::Validator::default_path().as_deref(),
            ) {
                v.validate(&mut out.dxil.clone()).unwrap();
            }
            let host = super::Container::parse(&out.dxil).unwrap();
            host.part(super::FourCC::PSV0).unwrap().data.to_vec()
        };
        // Runtime info starts after its size; PSInfo is {DepthOutput, SampleFrequency}.
        let center = psv_of(1 << 1);
        assert_eq!(center[4 + 1], 0, "center interpolation is per pixel");
        let sample = psv_of(1 << 0);
        assert_eq!(sample[4 + 1], 1, "PSInfo.SampleFrequency");
    }

    /// `OMSetSampleMaskX`: a pixel is kept by its sample 0 bit, 16 bits a pixel of the quad; a
    /// mask that keeps every pixel is none.
    #[test]
    fn the_sample_mask_keeps_pixels_by_their_place_in_the_quad() {
        // The fade's complementary pairs.
        assert_eq!(super::quad_pixels(0x0000_ffff_ffff_0000), Some(0b0110));
        assert_eq!(super::quad_pixels(0xffff_0000_0000_ffff), Some(0b1001));
        assert_eq!(super::quad_pixels(0x0000_0000_0000_ffff), Some(0b0001));
        assert_eq!(super::quad_pixels(0), Some(0));
        assert_eq!(super::quad_pixels(0x0001_0001_0001_0001), None);
        assert_eq!(super::quad_pixels(u64::MAX), None);
    }

    /// The masked form of a pixel program reads the host's mask dword and its position; the
    /// plain form reads neither.
    #[test]
    fn a_masked_pixel_program_reads_the_mask_and_its_position() {
        let words = [
            0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,    // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            0xBF81_0000,
        ];
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs: vec![crate::native::PsInput {
                    usage: crate::native::Usage::Generic,
                    row: 0,
                    mask: 0b1111,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr: 1 << 1,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            float_mode: None,
        };
        let el = |name: &str, kind, usage| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage,
            half: false,
        };
        let isg1 = super::container::signature(&[el("TEXCOORD", 0, 0)], true);
        let osg1 = super::container::signature(&[el("SV_Target", 16, 15)], false);
        let bytes = crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
        let c = super::Container::parse(&bytes).unwrap();
        let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let reads = |masked| {
            let out = super::with_pixel_mask(masked, || super::emit(&c, &native, &p, &st, &io, &res)).unwrap();
            let mask = out.user_data.iter().any(|u| u.root == crate::native::RootType::Other(super::USER_PIXEL_MASK));
            let host = super::Container::parse(&out.dxil).unwrap();
            let inputs = super::signature(host.part(super::FourCC::ISG1).unwrap().data).unwrap();
            (mask, inputs.iter().any(|e| e.kind == 3))
        };
        assert_eq!(reads(false), (false, false));
        assert_eq!(reads(true), (true, true));
        assert!(!super::pixel_mask(), "the thread's choice is put back");
    }

    /// A pixel shader reading channel z of an input whose element starts at
    /// w. Looking the channel up subtracted the element's first channel
    /// before checking the channel lies in it, so in a build with overflow
    /// checks (tests, debug) any read below an element that starts at z or
    /// w panicked, whichever row it was in (found by random-input testing).
    #[test]
    fn reading_a_channel_below_an_input_element_does_not_underflow() {
        // v_interp_mov_f32 v3, p0, attr0.z; s_endpgm
        let words = [0xC80E_0202u32, 0xBF81_0000];
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs: vec![crate::native::PsInput {
                    usage: crate::native::Usage::Generic,
                    row: 0,
                    mask: 0b1000,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            float_mode: None,
        };
        let w_only = SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 3,
            cols: 1,
            usage: 0,
            half: false,
        };
        let isg1 = super::container::signature(&[w_only], true);
        let bytes = crate::dxbc::build(&[(super::FourCC::ISG1, &isg1)]);
        let c = super::Container::parse(&bytes).unwrap();
        let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        // Translated or refused with a reason; it must not panic.
        let _ = super::emit(&c, &native, &p, &st, &io, &res);
    }

    fn div_fixup_corner_fixture() -> super::lower::Lowered {
        let words: &[u32] = &[
            0xBE85_0380,
            0xF408_0202,
            0xFA00_0000,
            0xF408_0302,
            0xFA00_0020,
            0x340E_0084, // v7 = 16 * lane
            0xE038_1000,
            0x8002_0107, // load v1..v4 (q, denominator, numerator, pad)
            0xD55F_0001,
            0x040E_0501, // fixup v1, v1, v2, v3
            0x340E_0082,
            0xE070_1000,
            0x8003_0107,
            0xBF81_0000,
        ];
        let native = super::NativeProgram {
            stage: super::HwStage::Cs,
            wave64: false,
            vgprs: 9,
            layout: vec![
                crate::RootParam {
                    root: crate::RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                crate::RootParam {
                    root: crate::RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![
                crate::UsedResource {
                    kind: crate::ResourceType::Srv,
                    root: crate::RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 4,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
                crate::UsedResource {
                    kind: crate::ResourceType::Uav,
                    root: crate::RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 4,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
            ],
            io: crate::native::StageIo::Cs(crate::native::ComputeIo {
                rsrc2: 5 << 1,
                threads: [12, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            float_mode: None,
        };
        let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        super::lower::lower(&super::lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .unwrap()
    }

    #[test]
    fn div_fixup_corner_program_lowers_without_gpu() {
        let l = div_fixup_corner_fixture();
        assert!(!l.dxil.is_empty());
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires an explicitly available D3D12 adapter"]
    fn div_fixup_corner_program_executes_on_gpu() {
        let l = div_fixup_corner_fixture();
        let dxil = l.dxil;
        let host = super::host::Host::new(false).expect("D3D12 adapter required for this test");
        let cs = super::HostShader {
            stage: super::HwStage::Cs,
            dxil,
            user_data: l.user_data,
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_indexed_views: Vec::new(),
            half_views: l.half_views,
            constant_windows: l.constant_windows,
        };
        let (root, pso) = host.compute_pipeline(&cs).unwrap();
        let cases: [(u32, u32, u32, u32); 12] = [
            (0x7fc00000, 0x3f800000, 0x00000000, 0x00000000),
            (0x7fc00000, 0xbf800000, 0x00000000, 0x80000000),
            (0x7fc00000, 0xbf800000, 0x80000000, 0x00000000),
            (0x7fc00000, 0x7f800000, 0x3f800000, 0x00000000),
            (0x7fc00000, 0xff800000, 0x40400000, 0x80000000),
            (0x7fc00000, 0x00000000, 0x3f800000, 0x7f800000),
            (0x7fc00000, 0x3f800000, 0x7f800000, 0x7f800000),
            (0x7fc00000, 0x3f800000, 0x3f800000, 0x7f800000),
            (0x7fc00000, 0x00000000, 0x00000000, 0xffc00000),
            (0x7fc00000, 0x7f800000, 0x7f800000, 0xffc00000),
            (0x40000000, 0x3f800000, 0x7fa00000, 0x7fe00000),
            (0x40000000, 0xffa00000, 0x3f800000, 0xffe00000),
        ];
        let inputs: Vec<u32> = cases
            .iter()
            .flat_map(|&(q, d, n, _)| [q, d, n, 0])
            .collect();
        let out = host
            .dispatch(
                &root,
                &pso,
                &super::host::Dispatch {
                    roots: vec![(0, super::host::Root::Constants(vec![0, 0, 0, 0, 0]))],
                    views: &[
                        super::host::View::Buffer {
                            data: &inputs,
                            stride: super::host::Stride::Raw,
                        },
                        super::host::View::RawUav(64),
                    ],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap();
        for (i, case) in cases.iter().enumerate() {
            assert_eq!(
                out[0][i], case.3,
                "q={:#010x} den={:#010x} num={:#010x}",
                case.0, case.1, case.2
            );
        }
    }

    #[test]
    fn valu_div_f32_sequence_executes_on_gpu() {
        let words: &[u32] = &[
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
            0xF408_0302,
            0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
            0x340E_0083, // v_lshlrev_b32 v7, 3, v0
            0xE034_1000,
            0x8002_0107, // buffer_load_dwordx2 v[1:2], v7, s[8:11], 0 offen
            0xD56D_6A03,
            0x0406_0502, // v_div_scale_f32 v3, vcc_lo, v2, v2, v1
            0xD56D_1008,
            0x0406_0501, // v_div_scale_f32 v8, s16, v1, v2, v1
            0x7E08_5503, // v_rcp_f32 v4, v3
            0xD54B_0005,
            0x23CA_0903, // v_fma_f32 v5, -v3, v4, 1.0
            0xD54B_0004,
            0x0412_0905, // v_fma_f32 v4, v5, v4, v4
            0x100A_0908, // v_mul_f32 v5, v8, v4
            0xD54B_0006,
            0x2422_0B03, // v_fma_f32 v6, -v3, v5, v8
            0xD56F_0004,
            0x0416_0906, // v_div_fmas_f32 v4, v6, v4, v5
            0xD55F_0001,
            0x0406_0504, // v_div_fixup_f32 v1, v4, v2, v1
            0x340E_0082, // v_lshlrev_b32 v7, 2, v0
            0xE070_1000,
            0x8003_0107, // buffer_store_dword v1, v7, s[12:15], 0 offen
            0xBF81_0000, // s_endpgm
        ];
        let native = super::NativeProgram {
            stage: super::HwStage::Cs,
            wave64: false,
            vgprs: 9,
            layout: vec![
                crate::RootParam {
                    root: crate::RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                crate::RootParam {
                    root: crate::RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![
                crate::UsedResource {
                    kind: crate::ResourceType::Srv,
                    root: crate::RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 4,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
                crate::UsedResource {
                    kind: crate::ResourceType::Uav,
                    root: crate::RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 4,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
            ],
            io: crate::native::StageIo::Cs(crate::native::ComputeIo {
                rsrc2: 5 << 1,
                threads: [7, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            float_mode: None,
        };
        let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let l = super::lower::lower(&super::lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .unwrap();
        let mut dxil = l.dxil;
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut dxil).unwrap();
        }
        #[cfg(windows)]
        if let Ok(host) = super::host::Host::new(false) {
            let cs = super::HostShader {
                stage: super::HwStage::Cs,
                dxil,
                user_data: l.user_data,
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: l.root_cbvs,
                root_srvs: l.root_srvs,
                root_uavs: l.root_uavs,
                root_indexed_views: Vec::new(),
                half_views: Vec::new(),
                constant_windows: Vec::new(),
            };
            let (root, pso) = host.compute_pipeline(&cs).unwrap();
            let inputs: Vec<u32> = [
                7.0f32, 3.0, -1.0, 1e-40, 1.0, 1e35, 1e-35, 1e-36, 0.0, 0.0, -1.0, 0.0, -1e35, 1e35,
            ]
            .into_iter()
            .map(f32::to_bits)
            .collect();
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &super::host::Dispatch {
                        roots: vec![(0, super::host::Root::Constants(vec![0, 0, 0, 0, 0]))],
                        views: &[
                            super::host::View::Buffer {
                                data: &inputs,
                                stride: super::host::Stride::Raw,
                            },
                            super::host::View::RawUav(64),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap();
            let got: Vec<f32> = out[0][..7].iter().copied().map(f32::from_bits).collect();
            assert!((got[0] - (7.0f32 / 3.0)).abs() < 1e-6, "got {:?}", got);
            assert_eq!(out[0][1], (-1.0f32 / 1e-40).to_bits());
            assert!(
                (got[2] - 1e-35).abs() <= 1e-40,
                "lane 2 got {:?} ({:#x})",
                got[2],
                out[0][2]
            );
            assert!(
                (got[3] - 10.0).abs() < 1e-5,
                "lane 3 got {:?} ({:#x})",
                got[3],
                out[0][3]
            );
            assert_eq!(out[0][4], 0xFFC0_0000);
            assert_eq!(out[0][5], (-1.0f32 / 0.0).to_bits());
            assert!(
                (got[6] - (-1.0)).abs() < 1e-6,
                "lane 6 got {:?} ({:#x})",
                got[6],
                out[0][6]
            );
        }
    }
}

#[cfg(test)]
mod atomic_tests {
    use super::*;
    use crate::native::{ComputeIo, RootParam, StageIo};

    #[test]
    fn only_screen_texel_unsigned_max_uses_raster_ordering() {
        for (y, ordered) in [(1, true), (0, false)] {
            let words: [u32; 12] = [
                0xBE81_0380,             // s_mov_b32 s1, 0
                0xF40C_0200, 0xFA00_0000, // s_load_dwordx8 s[8:15], s[0:1]
                0x7E00_0F00,             // v_cvt_u32_f32 v0, v0 (position X)
                0x7E02_0F00 | y,         // v_cvt_u32_f32 v1, v1 or v0
                0x7E04_0281, 0x7E06_0282, // v2/v3 = 1/2
                0xF05C_2308, 0x0002_0200, // image_atomic_umax v[2:3], v[0:1], s[8:15], glc
                0xF800_180F, 0x0302_0302, // exp mrt0 using the returned bits
                0xBF81_0000,
            ];
            let native = NativeProgram {
                stage: HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                }],
                used: vec![],
                io: StageIo::Ps {
                    inputs: vec![],
                    input_addr: (1 << 8) | (1 << 9),
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
                float_mode: None,
            };
            let sig = |name: &str, kind, cols| container::SigElement {
                name: name.into(), index: 0, kind, comp: 9, interp: 0,
                row: Some(0), col: 0, cols, usage: 0, half: false,
            };
            let isg1 = container::signature(&[sig("SV_Position", 3, 4)], true);
            let osg1 = container::signature(&[sig("SV_Target", 16, 4)], false);
            let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
            let p = ir::build(&native.code, false, native.vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let shader = emit(
                &Container::parse(&bytes).unwrap(), &native, &p, &st,
                &io::raise(&p, &native).unwrap(),
                &resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap(),
            ).unwrap();
            let c = Container::parse(&shader.dxil).unwrap();
            let features = u64::from_le_bytes(c.part(FourCC::SFI0).unwrap().data.try_into().unwrap());
            assert_eq!(features & 0x1000 != 0, ordered);
            assert_eq!(features & 0x1040_0000 != 0, !ordered);
        }
    }

    /// The program [`screen_texel_umax64_features`] translates (W12-35).
    #[derive(Clone, Copy, Debug, Default)]
    struct Umax64Case {
        /// The max returns its old bits (and the program exports them).
        glc: bool,
        /// A plain read of the same view into `v[4:5]` comes first (and is exported).
        load: bool,
        /// A second, returning (glc) max of `v[4:5]` into the screen texel of a view from the
        /// next table entry follows (and its old bits are exported).
        aliased_glc: bool,
        /// The program is a POPS one (`DB_SHADER_CONTROL` bit 19).
        pops: bool,
        /// A read of an unrelated view from table entry 2 into `v[4:5]` comes first (and is
        /// exported): `Some(true)` samples it with a sampler from a second table, `Some(false)`
        /// loads it.
        other_read: Option<bool>,
        /// Two more maxima follow into the texel right of the pixel, `(x + 1, y)`: one of
        /// `v[2:3]` returning nothing, and one of `v[8:9]` returning its old bits (`Some(true)`)
        /// or nothing.
        shifted: Option<bool>,
    }

    /// W12-35: the SFI0 features of a pixel program that maxes `v[2:3]` into the screen texel
    /// of a 2D view from table entry 0 as `case` says, translated with native 64-bit texture
    /// maxima in effect or not (`switch`, `None`: as the environment says).
    fn screen_texel_umax64_features(case: Umax64Case, switch: Option<bool>) -> u64 {
        let mut words: Vec<u32> = vec![
            0xBE81_0380,             // s_mov_b32 s1, 0
            0xF40C_0200, 0xFA00_0000, // s_load_dwordx8 s[8:15], s[0:1], 0
            0x7E00_0F00,             // v_cvt_u32_f32 v0, v0 (position X)
            0x7E02_0F01,             // v_cvt_u32_f32 v1, v1 (position Y)
            0x7E04_0281, 0x7E06_0282, // v2/v3 = 1/2
        ];
        if case.aliased_glc {
            words.extend([0xF40C_0400, 0xFA00_0020]); // s_load_dwordx8 s[16:23], s[0:1], 0x20
            words.extend([0x7E08_0281, 0x7E0A_0282]); // v4/v5 = 1/2
        }
        if case.load {
            words.extend([0xF000_0308, 0x0002_0400]); // image_load v[4:5], v[0:1], s[8:15]
        }
        if let Some(sample) = case.other_read {
            words.extend([0xF40C_0600, 0xFA00_0040]); // s_load_dwordx8 s[24:31], s[0:1], 0x40
            if sample {
                words.push(0xBE83_0380); // s_mov_b32 s3, 0
                words.extend([0xF408_0801, 0xFA00_0000]); // s_load_dwordx4 s[32:35], s[2:3], 0
                words.extend([0xF080_0308, 0x0106_0400]); // image_sample v[4:5], v[0:1], s[24:31], s[32:35]
            } else {
                words.extend([0xF000_0308, 0x0006_0400]); // image_load v[4:5], v[0:1], s[24:31]
            }
        }
        let umax = if case.glc { 0xF05C_2308 } else { 0xF05C_0308 };
        words.extend([umax, 0x0002_0200]); // image_atomic_umax v[2:3], v[0:1], s[8:15]
        if case.aliased_glc {
            words.extend([0xF05C_2308, 0x0004_0400]); // image_atomic_umax v[4:5], v[0:1], s[16:23] glc
        }
        if let Some(glc) = case.shifted {
            words.extend([0x4A0C_0081, 0x7E0E_0301]); // v_add_nc_u32 v6, 1, v0; v_mov_b32 v7, v1
            words.extend([0x7E10_0281, 0x7E12_0282]); // v8/v9 = 1/2
            words.extend([0xF05C_0308, 0x0002_0206]); // image_atomic_umax v[2:3], v[6:7], s[8:15]
            let umax = if glc { 0xF05C_2308 } else { 0xF05C_0308 };
            words.extend([umax, 0x0002_0806]); // image_atomic_umax v[8:9], v[6:7], s[8:15]
        }
        let read = case.load || case.aliased_glc || case.other_read.is_some();
        let bits = if read { 0x0504_0504 } else { 0x0302_0302 };
        words.extend([0xF800_180F, bits, 0xBF81_0000]); // exp mrt0 v2,v3 (or v4,v5)
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 10,
            layout: [(0, 0), (2, 1)].map(|(user_data, slot)| RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data,
                slot,
            }).to_vec(),
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: (1 << 8) | (1 << 9),
                db_shader_control: if case.pops { 1 << 19 } else { 0 },
                patches: vec![],
            },
            code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
            float_mode: None,
        };
        let sig = |name: &str, kind, cols| container::SigElement {
            name: name.into(), index: 0, kind, comp: 9, interp: 0,
            row: Some(0), col: 0, cols, usage: 0, half: false,
        };
        let isg1 = container::signature(&[sig("SV_Position", 3, 4)], true);
        let osg1 = container::signature(&[sig("SV_Target", 16, 4)], false);
        let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
        let p = ir::build(&native.code, false, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let previous = TEST_APPLE9_ATOMIC64_NO_ROV.replace(switch);
        let shader = emit(
            &Container::parse(&bytes).unwrap(), &native, &p, &st,
            &io::raise(&p, &native).unwrap(),
            &resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap(),
        );
        TEST_APPLE9_ATOMIC64_NO_ROV.set(previous);
        let shader = shader.unwrap();
        let c = Container::parse(&shader.dxil).unwrap();
        u64::from_le_bytes(c.part(FourCC::SFI0).unwrap().data.try_into().unwrap())
    }

    /// W12-35: with native 64-bit texture maxima in effect, every 64-bit max of a program leaves
    /// raster ordering (ROVs, 0x1000) for the native 64-bit atomic (Int64 typed and heap
    /// atomics, 0x1040_0000) unless a screen-texel max returns its old bits (also through
    /// another table entry, which may name the same texture) or the program is a POPS one; then
    /// every screen-texel max stays raster-ordered. Plain or unrelated reads and samples, and
    /// maxima into the neighbouring texel (always native, returning or not), never split the
    /// two forms: no ordered read, compare and write shares a program with a native atomic.
    /// Off, screen-texel maxima stay raster-ordered as before (and a neighbouring one native).
    #[test]
    fn apple9_native_umax64_never_mixes_with_raster_order() {
        let plain = Umax64Case::default();
        let shifted = Umax64Case { shifted: Some(false), ..plain };
        let cases = [
            (plain, true),
            (Umax64Case { glc: true, ..plain }, false),
            (Umax64Case { load: true, ..plain }, true),
            (Umax64Case { glc: true, load: true, ..plain }, false),
            (Umax64Case { aliased_glc: true, ..plain }, false),
            (Umax64Case { pops: true, ..plain }, false),
            (Umax64Case { pops: true, aliased_glc: true, ..plain }, false),
            (Umax64Case { other_read: Some(false), ..plain }, true),
            (Umax64Case { other_read: Some(true), ..plain }, true),
            (shifted, true),
            (Umax64Case { other_read: Some(false), ..shifted }, true),
            (Umax64Case { other_read: Some(true), ..shifted }, true),
            (Umax64Case { load: true, ..shifted }, true),
            (Umax64Case { shifted: Some(true), ..plain }, true),
        ];
        for (case, native_on) in cases {
            for switch in [true, false] {
                let features = screen_texel_umax64_features(case, Some(switch));
                let native = native_on && switch;
                let at = format!("{case:?}, switch {switch}");
                assert_eq!(features & 0x1000 != 0, !native, "ROVs: {at}");
                let atomics = native || case.shifted.is_some();
                assert_eq!(features & 0x1040_0000 != 0, atomics, "64-bit atomics: {at}");
                if switch {
                    assert!(features & 0x1000 == 0 || features & 0x1040_0000 == 0, "mixed: {at}");
                }
            }
        }
    }

    /// W12-35: native 64-bit texture maxima act only when asked for (`1`) and when the converter
    /// targets a family that has them (Apple9 or later, macOS 15 or later), read as
    /// `msc_opts_read` reads `VICTORY_MSC_GPU_FAMILY` and `VICTORY_MSC_DEPLOY_TARGET`: the
    /// default Apple7, a missing or refused deployment target, or an earlier one keep the
    /// raster-ordered form.
    #[test]
    fn apple9_atomic64_needs_the_switch_an_apple9_family_and_macos_15() {
        assert!(apple9_atomic64_no_rov_for(Some(" 1 ")));
        for off in [None, Some(""), Some("0"), Some("true"), Some("2")] {
            assert!(!apple9_atomic64_no_rov_for(off), "{off:?}");
        }
        let on = |family, target| apple9_atomic64_effective(Some("1"), family, target);
        for (family, target) in [
            (Some("apple9"), Some("15.0")),
            (Some("apple9"), Some("15")),
            (Some("apple9"), Some("26.1.2")),
            (Some("apple10"), Some("15.0")),
        ] {
            assert!(on(family, target), "{family:?} {target:?}");
            assert!(!apple9_atomic64_effective(None, family, target), "unasked {family:?} {target:?}");
            assert!(!apple9_atomic64_effective(Some("0"), family, target), "off {family:?} {target:?}");
        }
        for (family, target) in [
            // Apple7 (the converter's default) or another family.
            (None, Some("15.0")),
            (Some(""), Some("15.0")),
            (Some("default"), Some("15.0")),
            (Some("apple7"), Some("15.0")),
            (Some("apple8"), Some("15.0")),
            (Some("metal3"), Some("15.0")),
            (Some("Apple9"), Some("15.0")),
            (Some(" apple9"), Some("15.0")),
            // No deployment target, a refused one, or one before macOS 15.
            (Some("apple9"), None),
            (Some("apple9"), Some("")),
            (Some("apple9"), Some("none")),
            (Some("apple9"), Some("default")),
            (Some("apple9"), Some("14.6")),
            (Some("apple9"), Some("15.")),
            (Some("apple9"), Some(".15")),
            (Some("apple9"), Some("15.0.0.0")),
            (Some("apple9"), Some("15.0 ")),
            (Some("apple9"), Some("1500000000000000")), // 16 characters
        ] {
            assert!(!on(family, target), "{family:?} {target:?}");
        }
        assert!(on(Some("apple9"), Some("150000000000000")), "15 characters is a valid target");
    }

    #[test]
    fn heap_texture_atomic_widths() {
        // A synthetic compute shader loads a 2D UAV from a root table,
        // compares or adds at (0, 0), then uses the returned register(s).
        for (opcode, mask, wide) in [
            (16u32, 3, false),
            (16, 15, true),
            (17, 1, false),
            (17, 3, true),
        ] {
            let words = [
                0xBE81_0380, // s_mov_b32 s1, 0 (table address high)
                0xF40C_0200,
                0xFA00_0000, // s_load_dwordx8 s[8:15], s[0:1], 0
                0x7E00_0280,
                0x7E02_0280, // v0, v1 = coordinates
                0x7E04_0281,
                0x7E06_0282,
                0x7E08_0283,
                0x7E0A_0284, // v2..v5 = 1..4
                0xF000_2008 | opcode << 18 | mask << 8,
                0x0002_0200,
                // Use the old value in a second atomic at the same location.
                0xF044_0008 | (if wide { 3 } else { 1 }) << 8,
                0x0002_0200,
                0xBF81_0000,
            ];
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 6,
                layout: vec![RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                }],
                used: vec![],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 2,
                    threads: [32, 1, 1],
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
                float_mode: None,
            };
            let p = ir::build(&native.code, false, native.vgprs).unwrap();
            let bytes = crate::dxbc::build(&[]);
            let shader = emit(
                &Container::parse(&bytes).unwrap(),
                &native,
                &p,
                &structure::structure(&p).unwrap(),
                &io::raise(&p, &native).unwrap(),
                &resource::track(&p, &native.layout, native.stage, None).unwrap(),
            )
            .unwrap();
            let container = Container::parse(&shader.dxil).unwrap();
            let features = u64::from_le_bytes(
                container
                    .part(FourCC::SFI0)
                    .unwrap()
                    .data
                    .try_into()
                    .unwrap(),
            );
            let required = 0x1040_8000; // heap atomics, typed atomics, Int64Ops
            assert_eq!(features & required, if wide { required } else { 0 });
            #[cfg(windows)]
            if let Ok(mut v) =
                validator::Validator::load(validator::Validator::default_path().as_deref())
            {
                v.validate(&mut shader.dxil.clone()).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod barycentric_tests {
    use super::container::SigElement;
    use super::*;
    use crate::native::{PsInput, StageIo, Usage};

    /// `SPI_PS_INPUT_ADDR` bits: PERSP_CENTER, LINEAR_CENTER.
    const PERSP_CENTER: u32 = 1 << 1;
    const LINEAR_CENTER: u32 = 1 << 5;

    /// `exp mrt0, v<r>, v<r>, v<r>, v<r> done vm`.
    fn exp_mrt0(r: u32) -> [u32; 2] {
        [0xF800_180F, r * 0x0101_0101]
    }

    /// VOP2 `v_add_f32 v<dst>, v<a>, v<b>`.
    fn v_add_f32(dst: u32, a: u32, b: u32) -> u32 {
        3 << 25 | dst << 17 | b << 9 | (256 + a)
    }

    fn element(name: &str, kind: u8, row: u32) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp: 0,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        }
    }

    /// Translates a pixel program with the input VGPRs `input_addr`
    /// enables and one float4 TEXCOORD0 attribute (attr 0, row 0).
    fn pixel(words: &[u32], input_addr: u32) -> Result<HostShader, ShaderError> {
        pixel_with_inputs(words, input_addr, &[element("TEXCOORD", 0, 0)])
    }

    fn pixel_with_inputs(words: &[u32], input_addr: u32, inputs: &[container::SigElement]) -> Result<HostShader, ShaderError> {
        pixel_with_linkage(words, input_addr, inputs, false, GraphicsLinkage::Default)
    }

    fn pixel_with_linkage(
        words: &[u32],
        input_addr: u32,
        inputs: &[container::SigElement],
        wave64: bool,
        linkage: GraphicsLinkage<'_>,
    ) -> Result<HostShader, ShaderError> {
        pixel_in(words, input_addr, inputs, wave64, linkage, vec![])
    }

    /// The marker a program made from pieces carries in its layout.
    fn pieces_mark() -> crate::native::RootParam {
        crate::native::RootParam {
            root: crate::native::RootType::Other(crate::native::PIXEL_PIECES),
            table_offset_dwords: 0,
            sgprs: 0,
            base_register: 0,
            user_data: 0,
            slot: u8::MAX,
        }
    }

    /// [`pixel_with_linkage`] with the root parameters `layout`.
    fn pixel_in(
        words: &[u32],
        input_addr: u32,
        inputs: &[container::SigElement],
        wave64: bool,
        linkage: GraphicsLinkage<'_>,
        layout: Vec<crate::native::RootParam>,
    ) -> Result<HostShader, ShaderError> {
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64,
            vgprs: 8,
            layout,
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![PsInput {
                    usage: Usage::Generic,
                    row: 0,
                    mask: 0b1111,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            float_mode: None,
        };
        let mut target = element("SV_Target", 16, 0);
        target.usage = 15;
        let isg1 = container::signature(inputs, true);
        let osg1 = container::signature(&[target], false);
        let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
        let res = resource::track(&p, &native.layout, native.stage, None)?;
        let io = io::raise(&p, &native)?;
        let st = structure::structure(&p)?;
        emit_linkage(&c, &native, &p, &st, &io, &res, linkage)
    }

    #[test]
    fn compact_mesh_and_pixel_lower_sparse_channels_with_matching_semantics() {
        use crate::native::{MeshIo, VsOutput};
        let words = [
            0x7e02_0281u32, // v_mov_b32 v1, 1
            0x7e04_0282, // v_mov_b32 v2, 2
            0x7e06_0283, // v_mov_b32 v3, 3
            0x7e08_0284, // v_mov_b32 v4, 4
            0xf800_08cf, 0x0403_0201, // exp pos0, v1-v4
            0xf800_020f, 0x0403_0201, // exp param0, v1-v4
            0xf800_021f, 0x0403_0201, // exp param1, v1-v4 (per primitive)
            0xf800_0221, 0x0000_0001, // exp param2, v1 (primitive ID)
            0xbf81_0000,
        ];
        let output = |row, param| VsOutput { usage: Usage::Generic, row, param, fp16: false, pack2: false };
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(MeshIo {
                outputs: vec![output(1, 0), output(0, 0x81), output(1, 0x82)],
                clip_cntl: 0,
                threads: 128,
                max_vertices: 128,
                max_primitives: 128,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
            float_mode: None,
        };
        let mut outputs = vec![element("SV_Position", 3, 0), element("TEXCOORD", 0, 1)];
        outputs.extend((2..16).map(|row| SigElement { index: row - 1, ..element("TEXCOORD", 0, row) }));
        let prims = [element("COLOR", 0, 0), SigElement { cols: 1, comp: 5, ..element("SV_PrimitiveID", 10, 1) }];
        let osg1 = container::signature(&outputs, false);
        let psg1 = container::signature(&prims, false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1), (FourCC::PSG1, &psg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let st = structure::structure(&p).unwrap();
        assert!(matches!(emit_linkage(&c, &native, &p, &st, &io, &res, GraphicsLinkage::Default),
            Err(ShaderError::Unsupported { what: "a mesh shader whose outputs pass the host's 32 KiB", .. })));

        let [e0, e1] = exp_mrt0(4);
        let words = [
            0xc80e_0002, // v_interp_mov_f32 v3, p0, attr0.x
            0xc812_0202, // v_interp_mov_f32 v4, p0, attr0.z
            v_add_f32(4, 3, 4),
            e0, e1, 0xbf81_0000,
        ];
        outputs.extend(prims);
        for (semantic, per_primitive) in [("TEXCOORD", false), ("COLOR", true)] {
            let inputs = [element(semantic, 0, 0)];
            let original = pixel_with_inputs(&words, PERSP_CENTER, &inputs).unwrap();
            let ps = Container::parse(&original.dxil).unwrap();
            let reads = read_pixel_inputs(ps.part(FourCC::ISG1).unwrap().data).unwrap();
            assert_eq!(reads[0].usage, 0b0101);
            let trims = container::mesh_channel_trims(&outputs, &reads);
            let mesh = emit_linkage(&c, &native, &p, &st, &io, &res,
                GraphicsLinkage::CompactMesh { inputs: &reads, trims: &trims }).unwrap();
            let fragment = pixel_with_linkage(&words, PERSP_CENTER, &inputs, false,
                GraphicsLinkage::CompactPixel { trims: &trims, integer_targets: 0 }).unwrap();
            let ms = Container::parse(&mesh.dxil).unwrap();
            let ps = Container::parse(&fragment.dxil).unwrap();
            let vertex = signature(ms.part(FourCC::OSG1).unwrap().data).unwrap();
            let primitive = signature(ms.part(FourCC::PSG1).unwrap().data).unwrap();
            let inputs = read_pixel_inputs(ps.part(FourCC::ISG1).unwrap().data).unwrap();
            assert_eq!((vertex[0].kind, vertex[0].cols), (3, 4));
            assert_eq!((primitive.last().unwrap().kind, primitive.last().unwrap().cols), (10, 1));
            assert_eq!(vertex.len(), if per_primitive { 1 } else { 3 });
            assert_eq!(primitive.len(), if per_primitive { 3 } else { 1 });
            let outputs = if per_primitive { &primitive[..2] } else { &vertex[1..] };
            assert_eq!(inputs.len(), 2);
            for (output, input) in outputs.iter().zip(&inputs) {
                assert_eq!((output.name.as_str(), output.index, output.col, output.cols),
                           (input.name.as_str(), input.index, input.col, input.cols));
                assert_eq!(input.usage, 1);
            }
            assert_eq!(inputs.iter().map(|e| e.col).collect::<Vec<_>>(), [0, 2]);
            let output_part = ms.part(if per_primitive { FourCC::PSG1 } else { FourCC::OSG1 }).unwrap();
            let start = crate::dxbc::u32_at(output_part.data, 4).unwrap() as usize;
            let count = crate::dxbc::u32_at(output_part.data, 0).unwrap() as usize;
            for row in output_part.data[start..start + count * 32].chunks_exact(32) {
                assert_eq!(row[24] & !row[25], row[24]);
            }
            validate(&mesh);
            validate(&fragment);
        }
        let mesh = emit_linkage(&c, &native, &p, &st, &io, &res, GraphicsLinkage::Mesh(&[])).unwrap();
        let ms = Container::parse(&mesh.dxil).unwrap();
        let vertex = signature(ms.part(FourCC::OSG1).unwrap().data).unwrap();
        let primitive = signature(ms.part(FourCC::PSG1).unwrap().data).unwrap();
        assert_eq!(vertex.iter().map(|e| e.kind).collect::<Vec<_>>(), [3]);
        assert_eq!(primitive.iter().map(|e| e.kind).collect::<Vec<_>>(), [10]);
        validate(&mesh);
    }

    #[test]
    fn mixed_fma_replaces_both_halves_of_an_unavailable_pixel_input() {
        let low = [0xCC21_0001, 0x0201_E4F2]; // v_fma_mixlo_f16 v1, 1.0, 1.0, 0
        let high = [0xCC22_0001, 0x0201_E4F0]; // v_fma_mixhi_f16 v1, 0.5, 1.0, 0
        let [first_word, second_word] = exp_mrt0(1);
        let export = [first_word, second_word, 0xBF81_0000];
        let pull_model = 1 << 3;
        for (first, second) in [(low, high), (high, low)] {
            let body = [&first[..], &second, &export].concat();
            pixel(&body, pull_model).expect("both halves are defined before export");

            let incomplete = [&first[..], &export].concat();
            assert!(matches!(
                pixel(&incomplete, pull_model),
                Err(ShaderError::Unsupported { what: "pull-model barycentrics", .. })
            ));
        }
    }

    #[test]
    fn a_pixel_mask_scc_branch_retries_and_keeps_the_integer_target() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xc80e_0202, // v_interp_mov_f32 v3, p0, attr0.z
            0x7d84_0680, // v_cmp_eq_u32 vcc, 0, v3
            0x8792_7e6a, // s_and_b64 s[18:19], vcc, exec
            0xbf84_0002, // s_cbranch_scc0 to the value 1
            0x7e04_0282, // v_mov_b32 v2, 2
            0xbf82_0001, // s_branch to the export
            0x7e04_0281, // v_mov_b32 v2, 1
            e0, e1, 0xbf81_0000,
        ];
        let inputs = [element("TEXCOORD", 0, 0)];
        for linkage in [GraphicsLinkage::Pixel(1), GraphicsLinkage::RectanglePixel(1)] {
            let shader = pixel_with_linkage(&words, PERSP_CENTER, &inputs, true, linkage).unwrap();
            let dxil = Container::parse(&shader.dxil).unwrap();
            let outputs = signature(dxil.part(FourCC::OSG1).unwrap().data).unwrap();
            assert_eq!(outputs[0].comp, 5, "SV_Target0 must still be uint");
            validate(&shader);
        }
    }

    #[test]
    fn linked_pixel_threads_the_branch_without_restoring_unused_channels() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xbe88_0381, // s_mov_b32 s8, 1 (a constant lane mask)
            0x7e02_0280, // v_mov_b32 v1, 0
            0xc80e_0202, // v_interp_mov_f32 v3, p0, attr0.z
            0xbf06_8000, // s_cmp_eq_u32 s0, 0
            0xbf85_0003, // s_cbranch_scc1 to the join
            0xd4c2_0008, 0x0002_0680, // v_cmp_eq_u32 s8, 0, v3
            0x7e02_0281, // v_mov_b32 v1, 1
            0x7d84_0280, // join: v_cmp_eq_u32 vcc, 0, v1
            0xbf87_0003, // s_cbranch_vccnz past the select
            0xd501_0002, 0x0022_0681, // v_cndmask_b32 v2, 1, v3, s8
            0xbf82_0001, // s_branch to the export
            0x7e04_0303, // v_mov_b32 v2, v3
            e0, e1, 0xbf81_0000,
        ];
        let constant = crate::native::RootParam {
            root: crate::native::RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        };
        let inputs = [element("TEXCOORD", 0, 0)];
        let translate = |linkage| {
            pixel_in(&words, PERSP_CENTER, &inputs, false, linkage, vec![constant])
        };
        let original = translate(GraphicsLinkage::Pixel(1)).unwrap();
        let dxil = Container::parse(&original.dxil).unwrap();
        let reads = read_pixel_inputs(dxil.part(FourCC::ISG1).unwrap().data).unwrap();
        let trims = container::mesh_channel_trims(&inputs, &reads);
        let program = ir::build(
            &words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>(),
            false,
            8,
        )
        .unwrap();
        let keep = lower::KeptOutputs::plan(
            &inputs,
            &inputs,
            &[],
            &reads,
            &program,
            &io::Io::default(),
        )
        .unwrap();
        for linkage in [
            GraphicsLinkage::CompactPixel {
                trims: &trims,
                integer_targets: 1,
            },
            GraphicsLinkage::PlannedPixel {
                keep: &keep,
                integer_targets: 1,
            },
        ] {
            let shader = translate(linkage).unwrap();
            assert!(shader.same_bindings(&original));
            let dxil = Container::parse(&shader.dxil).unwrap();
            let inputs = read_pixel_inputs(dxil.part(FourCC::ISG1).unwrap().data).unwrap();
            assert_eq!(inputs.len(), 1);
            assert_eq!((inputs[0].col, inputs[0].cols, inputs[0].usage), (2, 1, 1));
            let outputs = signature(dxil.part(FourCC::OSG1).unwrap().data).unwrap();
            assert_eq!(outputs[0].comp, 5);
            validate(&shader);
        }
    }

    #[test]
    fn an_unused_packed_input_matches_its_provoking_vertex_sibling() {
        let [e0, e1] = exp_mrt0(3);
        // v_interp_mov_f32 v3, p0, attr0.z followed by exp mrt0.
        let words = [0xC80E_0202, e0, e1, 0xBF81_0000];
        let xy = container::SigElement { cols: 2, ..element("TEXCOORD", 0, 0) };
        let zw = container::SigElement { col: 2, cols: 2, ..element("NORMAL", 0, 0) };
        let shader = pixel_with_inputs(&words, PERSP_CENTER, &[xy, zw]).unwrap();
        let c = Container::parse(&shader.dxil).unwrap();
        let psv = c.part(FourCC::PSV0).unwrap().data;
        for columns in [0x42, 0x62] {
            let record = [1, 0, columns, 0, 3, 1];
            assert!(psv.windows(record.len()).any(|w| w == record));
        }
        let inputs = c.part(FourCC::ISG1).unwrap().data;
        assert_eq!((inputs[8 + 25], inputs[8 + 32 + 25]), (0, 4));
        validate(&shader);
    }

    /// The translation's `SFI0` features and `ISG1` rows.
    fn parts(shader: &HostShader) -> (u64, Vec<SigElement>) {
        let c = Container::parse(&shader.dxil).unwrap();
        let sfi0 = c.part(FourCC::SFI0).unwrap().data.try_into().unwrap();
        (
            u64::from_le_bytes(sfi0),
            signature(c.part(FourCC::ISG1).unwrap().data).unwrap(),
        )
    }

    fn validate(shader: &HostShader) {
        #[cfg(windows)]
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            v.validate(&mut shader.dxil.clone()).unwrap();
        }
        let _ = shader;
    }

    /// A select by a mask of all lanes or none, set from a scalar test, is that test in
    /// every lane, in waves of either size; a title's program is decided as before.
    #[test]
    fn a_select_by_an_all_or_no_lanes_mask_is_the_scalar_test() {
        let [e0, e1] = exp_mrt0(1);
        for (wave64, cselect) in [(false, 0x856A_80C1u32), (true, 0x85EA_80C1)] {
            let words = [
                0xBF06_8000, // s_cmp_eq_u32 s0, 0
                cselect,     // s_cselect_b32 vcc_lo, -1, 0 (b64: vcc)
                0x7E04_02F2, // v_mov_b32 v2, 1.0
                0x7E06_02F4, // v_mov_b32 v3, 2.0
                0x0202_0702, // v_cndmask_b32 v1, v2, v3, vcc
                e0,
                e1,
                0xBF81_0000,
            ];
            let inputs = [element("TEXCOORD", 0, 0)];
            // a root constant in s0 for the test to read
            let constant = crate::native::RootParam {
                root: crate::native::RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            };
            let shader = pixel_in(
                &words,
                0,
                &inputs,
                wave64,
                GraphicsLinkage::Default,
                vec![constant, pieces_mark()],
            )
            .unwrap();
            validate(&shader);
            let refused =
                pixel_in(&words, 0, &inputs, wave64, GraphicsLinkage::Default, vec![constant])
                    .unwrap_err();
            assert!(
                matches!(refused, ShaderError::Unsupported { what: "a select on an untracked mask", .. }),
                "{refused:?}"
            );
        }
    }

    #[test]
    fn pixel_first_lane_reads_select_the_helper_lanes_value() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0x7E00_0500, // v_readfirstlane_b32 s0, v0
            0x7E04_0200, // v_mov_b32 v2, s0
            e0, e1, 0xBF81_0000,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let c = Container::parse(&shader.dxil).unwrap();
        let part = c.part(FourCC::DXIL).unwrap();
        // The writer uses VBR6 for each ASCII operand in the symbol record.
        let bits: Vec<_> = part.data.iter().flat_map(|&b| (0..8).map(move |k| (b >> k) & 1)).collect();
        for op in ["dx.op.isHelperLane.i1", "dx.op.waveReadLaneFirst.i32"] {
            let name: Vec<_> = op.bytes().flat_map(|b| {
                let word = u16::from(b & 31) | 32 | (u16::from(b >> 5) << 6);
                (0..12).map(move |k| ((word >> k) & 1) as u8)
            }).collect();
            assert!(bits.windows(name.len()).any(|s| s == name), "{op}");
        }
        validate(&shader);
    }

    /// Custom interpolation reads I and J (v0, v1 with PERSP_CENTER) as
    /// plain floats: they are channels y and z of `SV_Barycentrics`, the
    /// weights of vertices 1 and 2.
    #[test]
    fn barycentrics_read_as_values_are_sv_barycentrics() {
        let [e0, e1] = exp_mrt0(2);
        let words = [v_add_f32(2, 0, 1), e0, e1, 0xBF81_0000];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        assert!(!super::pixel_needs_triangle_attributes(&shader));
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
        let bary: Vec<_> = inputs.iter().filter(|e| e.kind == 28).collect();
        assert_eq!(bary.len(), 1, "{inputs:?}");
        assert_eq!((bary[0].index, bary[0].col, bary[0].cols), (0, 0, 3));
        // Not packed: the validator wants packing location -1.
        assert_eq!(bary[0].row, None);
        // Only y and z (I and J) are read.
        let isg1 = Container::parse(&shader.dxil).unwrap();
        let isg1 = isg1.part(FourCC::ISG1).unwrap().data;
        let rw: Vec<u8> = (0..2).map(|k| isg1[8 + 32 * k + 25]).collect();
        assert!(rw.contains(&0b110), "{rw:?}");
        validate(&shader);
    }

    /// Two kinds of barycentrics read directly: one element per mode.
    #[test]
    fn two_barycentric_modes_get_two_elements() {
        // v0-v1 perspective i, j; v2-v3 linear i, j.
        let [e0, e1] = exp_mrt0(4);
        let words = [v_add_f32(4, 0, 3), e0, e1, 0xBF81_0000];
        let shader = pixel(&words, PERSP_CENTER | LINEAR_CENTER).unwrap();
        let (_, inputs) = parts(&shader);
        let mut indices: Vec<u32> = inputs
            .iter()
            .filter(|e| e.kind == 28)
            .map(|e| e.index)
            .collect();
        indices.sort();
        assert_eq!(indices, [0, 1], "{inputs:?}");
        validate(&shader);
    }

    /// I and J only fed to `v_interp_*` stay host interpolation: no
    /// barycentrics are declared.
    #[test]
    fn interpolation_alone_declares_no_barycentrics() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            e0,
            e1,
            0xBF81_0000,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_eq!(features & 0x2_0000, 0);
        assert!(inputs.iter().all(|e| e.kind != 28), "{inputs:?}");
        validate(&shader);
    }

    /// Both: the attribute is interpolated and J is used as a value.
    #[test]
    fn interpolation_and_a_barycentric_value_together() {
        let [e0, e1] = exp_mrt0(3);
        let words = [
            0xC808_0000,        // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,        // v_interp_p2_f32 v2, v1, attr0.x
            v_add_f32(3, 2, 1), // v3 = attribute + j
            e0,
            e1,
            0xBF81_0000,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0);
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        validate(&shader);
    }
    /// The `PSV0` interpolation mode of TEXCOORD0 (row 0, x-w, float).
    fn texcoord_mode(shader: &HostShader) -> u8 {
        let c = Container::parse(&shader.dxil).unwrap();
        let psv = c.part(FourCC::PSV0).unwrap().data;
        let row = [1, 0, 0x44, 0, 3];
        let at = psv.windows(5).position(|w| w == row).unwrap();
        psv[at + 5]
    }

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// An interpolation whose i is computed (`v_mul_f32 v3, 0.5, v0`) reads
    /// the attribute's vertices: TEXCOORD0 becomes constant, read with
    /// `attributeAtVertex`; i and j are `SV_Barycentrics` values.
    #[test]
    fn computed_barycentrics_read_the_vertices() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0x1006_00F0, // v_mul_f32 v3, 0.5, v0
            0xC808_0003, // v_interp_p1_f32 v2, v3, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        assert!(super::pixel_needs_triangle_attributes(&shader));
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
    }

    #[test]
    fn triangle_attribute_stages_share_three_flat_inputs() {
        let [e0, e1] = exp_mrt0(2);
        let words = [0x1006_00F0, 0xC808_0003, 0xC809_0001, e0, e1, S_ENDPGM];
        let texcoord = element("TEXCOORD", 0, 0);
        let fragment = pixel_with_linkage(
            &words, PERSP_CENTER, std::slice::from_ref(&texcoord), false,
            GraphicsLinkage::TriangleAttributes(0),
        ).unwrap();
        let standalone = pixel(&words, PERSP_CENTER).unwrap();
        assert!(!super::pixel_needs_triangle_attributes(&fragment));
        assert!(super::pixel_needs_triangle_attributes(&standalone));
        assert!(fragment.same_bindings(&standalone));
        assert_eq!(fragment.color_targets(), standalone.color_targets());
        assert!(!parts(&standalone).1.iter().any(|e| triangle_attributes::is_linked_semantic(&e.name)));

        let (_, inputs) = parts(&fragment);
        let linked: Vec<_> = inputs.iter().filter(|e| triangle_attributes::is_linked_semantic(&e.name)).collect();
        assert_eq!(linked.iter().map(|e| e.index).collect::<Vec<_>>(), [0, 1, 2]);
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        let position = element("SV_Position", 3, 1);
        let vertex = |outputs: &[SigElement]| HostShader {
            stage: HwStage::Vs,
            dxil: crate::dxbc::build(&[(FourCC::OSG1, &container::signature(outputs, false))]),
            ..standalone.clone()
        };
        assert!(triangle_attributes::link(&vertex(std::slice::from_ref(&position)), fragment.clone()).is_err());
        let producer = vertex(&[texcoord, position]);
        assert!(triangle_attributes::link(&producer, standalone).is_err());
        let paired = triangle_attributes::link(&producer, fragment).unwrap();
        let geometry = Container::parse(&paired.geometry_dxil).unwrap();
        let outputs = signature(geometry.part(FourCC::OSG1).unwrap().data).unwrap();
        for (index, output) in outputs.iter().filter(|e| triangle_attributes::is_linked_semantic(&e.name)).enumerate() {
            assert_eq!((output.name.as_str(), output.index, output.comp, output.cols),
                ("VICTORYAVV_TEXCOORD", index as u32, 9, 4));
        }
        assert_eq!(outputs.len(), 5);
        validate(&paired.fragment);
    }

    #[test]
    fn triangle_attribute_pair_requires_a_vertex_shader() {
        let [e0, e1] = exp_mrt0(0);
        let fragment = pixel(&[0x7E00_02F2, e0, e1, S_ENDPGM], 0).unwrap();
        assert!(matches!(
            translate_triangle_attribute_shaders(&fragment, &[], 0),
            Err(ShaderError::Malformed("expected a vertex shader"))
        ));
    }

    /// Weights from constants alone: the vertices, no `SV_Barycentrics`.
    #[test]
    fn constant_weights_need_no_barycentrics() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0x7E06_02F0, // v_mov_b32 v3, 0.5
            0xC808_0003, // v_interp_p1_f32 v2, v3, attr0.x
            0xC809_0003, // v_interp_p2_f32 v2, v3, attr0.x
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
        assert!(inputs.iter().all(|e| e.kind != 28), "{inputs:?}");
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
    }

    /// The same attribute interpolated with the loaded i and j and with a
    /// computed j: both from its vertices, the first weighed with
    /// `SV_Barycentrics`.
    #[test]
    fn computed_and_loaded_barycentrics_on_one_attribute() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC810_0100, // v_interp_p1_f32 v4, v0, attr0.y
            0xC811_0101, // v_interp_p2_f32 v4, v1, attr0.y
            0x1006_02F0, // v_mul_f32 v3, 0.5, v1
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0003, // v_interp_p2_f32 v2, v3, attr0.x
            v_add_f32(2, 2, 4),
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (_, inputs) = parts(&shader);
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
    }

    #[test]
    fn pixel_dpp8_reads_helper_lanes_within_its_quad() {
        let [e0, e1] = exp_mrt0(3);
        let selections = [3u32, 0, 2, 1, 4, 6, 5, 7];
        let sel = selections.into_iter().enumerate().fold(0, |bits, (i, n)| bits | n << (3 * i));
        let read = |sel: u32| {
            let words = [
                0xC808_0000, 0xC809_0001, // interpolate attr0.x into v2
                0x7E06_02E9, (sel << 8) | 2, // v_mov_b32 v3, v2 dpp8
                e0, e1, S_ENDPGM,
            ];
            pixel(&words, PERSP_CENTER)
        };
        validate(&read(sel).unwrap());
        assert!(read(sel ^ 4).is_err(), "lane 0 would read lane 7");
    }

    /// P0 of an attribute the program also interpolates (other channels of
    /// one row): the element is constant, the interpolation weighs its vertices.
    #[test]
    fn p0_beside_an_interpolation_of_the_same_row() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            0xC812_0102, // v_interp_mov_f32 v4, p0, attr0.y
            v_add_f32(2, 2, 4),
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
    }

    /// P10 of an attribute the program interpolates is P1 - P0.
    #[test]
    fn p10_of_an_interpolated_attribute() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            0xC812_0000, // v_interp_mov_f32 v4, p10, attr0.x
            v_add_f32(2, 2, 4),
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
        // Alone, what the hardware holds is not known.
        let [e0, e1] = exp_mrt0(4);
        let words = [0xC812_0000, e0, e1, S_ENDPGM];
        assert!(pixel(&words, PERSP_CENTER).is_err());
    }
}

#[cfg(test)]
mod reprint_tests {
    use super::{LAST_RT, LAST_WAVE, RtLift, last_rt_lift, last_wave};
    use super::printer_hook::{reprint, reprinting};

    fn first_translation() -> RtLift {
        RtLift { lifted: 3, refused: vec![(8, "first")], traces: Vec::new() }
    }

    #[test]
    fn a_reprint_is_uncounted_and_keeps_the_last_translation() {
        LAST_WAVE.set(Some(64));
        LAST_RT.set(first_translation());
        assert!(!reprinting());
        let made = reprint(|| {
            assert!(reprinting());
            // What the second translation of the program leaves behind.
            LAST_WAVE.set(None);
            LAST_RT.set(RtLift::default());
            reprint(|| assert!(reprinting()));
            assert!(reprinting(), "a nested reprint gives the outer one back");
            7
        });
        assert_eq!(made, 7);
        assert!(!reprinting());
        assert_eq!(last_wave(), Some(64));
        assert_eq!(last_rt_lift(), first_translation());
    }

    #[test]
    fn a_failed_reprint_still_gives_everything_back() {
        LAST_WAVE.set(Some(32));
        LAST_RT.set(first_translation());
        let failed = std::panic::catch_unwind(|| {
            reprint(|| {
                LAST_WAVE.set(Some(64));
                panic!("translation failed");
            })
        });
        assert!(failed.is_err());
        assert!(!reprinting());
        assert_eq!(last_wave(), Some(32));
        assert_eq!(last_rt_lift(), first_translation());
    }

    #[test]
    fn agx_spill_uniform_modes_and_keys() {
        use super::{AgxSpillUniform, agx_spill_uniform_for};
        for off in [None, Some(""), Some("0"), Some("off"), Some(" 0 "), Some("2"), Some("no")] {
            let m = agx_spill_uniform_for(off);
            assert_eq!(m, AgxSpillUniform::Off, "{off:?}");
            assert!(!m.spill() && !m.uniform());
            assert_eq!(m.key(), None);
            assert_eq!(m.dxil_key(), None);
            assert_eq!(m.archive_suffix(), "");
        }
        for all in [Some("1"), Some("on"), Some("all"), Some(" ALL "), Some("On\n")] {
            let m = agx_spill_uniform_for(all);
            assert_eq!(m, AgxSpillUniform::All, "{all:?}");
            assert!(m.spill() && m.uniform());
            assert_eq!(m.key(), Some("all"));
            assert_eq!(m.dxil_key(), Some("spill"));
            assert_eq!(m.archive_suffix(), "-agxun");
        }
        let sp = agx_spill_uniform_for(Some(" SPILL "));
        assert_eq!(sp, AgxSpillUniform::Spill);
        assert!(sp.spill() && !sp.uniform());
        assert_eq!(sp.key(), Some("spill"));
        assert_eq!(sp.dxil_key(), Some("spill"));
        assert_eq!(sp.archive_suffix(), "");

        let un = agx_spill_uniform_for(Some(" Uniform "));
        assert_eq!(un, AgxSpillUniform::Uniform);
        assert!(!un.spill() && un.uniform());
        assert_eq!(un.key(), Some("uniform"));
        assert_eq!(un.dxil_key(), None);
        assert_eq!(un.archive_suffix(), "-agxun");
    }
}
