//! A DXIL vertex, pixel, compute or mesh shader under construction: the module,
//! the `dx.op` declarations it calls, its signatures and bound resources,
//! and the metadata and container that wrap it up (SM 6.6, validator 1.6).

use crate::fxhash::FxHashMap;

use super::bitcode::{Attr, Md, Module, Ty, V};
use super::container::{self, Binding, Psv, SigElement};

/// The passes of [`super::shader_opt`] the clean-up of a finished shader runs: the module's,
/// and those only their own switches turn on (REMAT, EXEC_SSA_V2, SINK_D, SINK_SAMPLES,
/// `VICTORY_SHADER_SPILL_SHRINK=1`'s SPILL_SHRINK, `VICTORY_SHADER_INT_OPT=1`'s INT_OPT and
/// `VICTORY_SHADER_PURE_SLOT_STRIDES=1`'s PURE_SLOT_STRIDES,
/// `VICTORY_SHADER_LOCAL_REMAT=1`'s LOCAL_REMAT, CHAINS_FREQ and
/// `VICTORY_SHADER_EXEC_SSA_V3=1`'s EXEC_SSA_V3, `VICTORY_SHADER_SPILL_DIET_V2=1`'s
/// SPILL_DIET_V2, `VICTORY_SHADER_RT_DIET=1`'s RT_DIET and `VICTORY_SHADER_POISON_EXACT=1`'s POISON_EXACT).
pub(super) const FINISH_PASSES: u32 = super::bitcode::opt::MODULE
    | super::bitcode::opt::REMAT
    | super::bitcode::opt::EXEC_SSA_V2
    | super::bitcode::opt::SINK_D
    | super::bitcode::opt::SINK_SAMPLES
    | super::bitcode::opt::SPILL_SHRINK
    | super::bitcode::opt::INT_OPT
    | super::bitcode::opt::PURE_SLOT_STRIDES
    | super::bitcode::opt::LOCAL_REMAT
    | super::bitcode::opt::CHAINS_FREQ
    | super::bitcode::opt::EXEC_SSA_V3
    | super::bitcode::opt::SPILL_DIET_V2
    | super::bitcode::opt::RT_DIET
    | super::bitcode::opt::POISON_EXACT
    | super::bitcode::opt::TYPED_BUF_CSE
    | super::bitcode::opt::POISON_BOUNDS
    | super::bitcode::opt::ZERO_SIGN;

/// Where the shader reads its user data: `b0` in this space.
pub const USER_DATA_SPACE: u32 = 0;
/// Where immediate samplers are bound: `s<n>` in this space.
pub const SAMPLER_SPACE: u32 = 0;
/// Where root CBVs and SRVs are bound: `b<root parameter index>` and
/// `t<root parameter index>` in this space.
pub const ROOT_CBV_SPACE: u32 = 1;

/// The root SRV `t<SLOT_STRIDES>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads buffers through descriptors it picks from the view heap at an
/// index it computes (SM 6.6 dynamic resources): a raw buffer of
/// twice [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the bytes per
/// element of the buffer view at heap slot `i` (0: none or not a buffer).
/// A null texture backed by a dummy view has [`VIEW_NULL_TEXTURE`] there.
/// Dword `SLOT_STRIDES_COUNT + i` is the view's minimum LOD in 256ths of a mip.
/// The console's descriptor holds that stride and its hardware multiplies
/// the element index by it; the program's code does not say it, and the
/// used-resource list only names what tables hold. A shader that has this
/// root SRV also tells the host that the buffer views of the whole heap
/// must be ready when it runs, not only those its tables name.
pub const SLOT_STRIDES: u8 = 255;
/// The bits of a [`SLOT_STRIDES`] dword that hold the stride.
pub const VIEW_STRIDE_BITS: u32 = (1 << 28) - 1;
/// In a [`SLOT_STRIDES`] dword: a view of an integer format (`UINT` or `SINT`,
/// typed buffers and texture SRVs/UAVs alike).
/// (After VIctory 4243a96a.)
pub const VIEW_INTEGER: u32 = 1 << 31;
/// With [`VIEW_INTEGER`]: a signed (`SINT`) format.
pub const VIEW_SIGNED: u32 = 1 << 30;
// Bit 29 is reserved for `VIEW_CUBE_ARRAY`.
/// A null texture backed by a dummy view (orthogonal to [`VIEW_INTEGER`] and
/// [`VIEW_SIGNED`]).
pub const VIEW_NULL_TEXTURE: u32 = 1 << 28;
/// Number of entries in each half of the [`SLOT_STRIDES`] buffer.
pub const SLOT_STRIDES_COUNT: u32 = 1 << 21;
/// Fixed-point steps per mip level in the view table.
pub const VIEW_MIN_LOD_STEPS: u32 = 256;

/// Title memory by address (`resource::MEMORY`): console code reads and
/// writes through raw 40-bit addresses it takes from root constants,
/// descriptors and other memory (the ray-tracing structure builder and the
/// programs that walk its structures). The host keeps copies of the title
/// memory shaders use; a shader with such an access finds the copy by the
/// address:
///
/// - the root SRV `t<SLOT_MEMORY>` in [`ROOT_CBV_SPACE`] is a directory of
///   [`MEMORY_PAGES`] entries of two dwords, one per 64 KiB of title
///   address space: the number of the host copy holding that page (0: none
///   yet) and the page's byte offset in that copy;
/// - copy `n` is the raw buffer view at view-heap slot `base + n`, `base`
///   the user-data dword of kind [`USER_MEMORY_BASE`]; slot `base` itself
///   reads zeros and drops writes;
/// - the root UAV `u<SLOT_FAULTS>` takes the page numbers of accesses that
///   found no copy ([`MEMORY_FAULTS`] dwords, dword 0 a sink), which the
///   host reads afterwards to make those copies for the frames to come.
pub const SLOT_MEMORY: u8 = 254;
/// See [`SLOT_MEMORY`].
pub const SLOT_FAULTS: u8 = 253;
/// The root SRV `t<SLOT_VIEW_ADDRESSES>` in [`ROOT_CBV_SPACE`] of a shader
/// that takes the address of a buffer view it picks from the view heap at
/// an index it computes (to walk the memory behind it by address): two
/// dwords per heap slot, the title address of the buffer view there (0:
/// none or not a buffer), indices clamped to the [`USER_VIEW_COUNT`] entry,
/// which is 0.
///
/// Root slots 248 to 255 are taken by this crate and by MetalVI-upstream
/// (`SLOT_PRIM_IBO` 252 to `SLOT_DIAG` 248 there); this one lies below
/// them, past any root parameter a title has.
pub const SLOT_VIEW_ADDRESSES: u8 = 240;
/// The root SRV `t<SLOT_SAMPLER_HEAP>` in [`ROOT_CBV_SPACE`] of a shader
/// that takes the LOD bias of a sampler it picks from the sampler heap
/// ([`set_host_sampler_bias`]): the host's sampler heap itself, entries of
/// [`SAMPLER_ENTRY_BYTES`] (Metal Shader Converter's descriptor entries),
/// the bias an `f32` at [`SAMPLER_BIAS_OFFSET`] of an entry.
pub const SLOT_SAMPLER_HEAP: u8 = 241;
/// The first of the root CBVs `b<SLOT_CONST_WINDOWS + k>` in [`ROOT_CBV_SPACE`] of a
/// shader with constant windows (`VICTORY_SHADER_CONST_WINDOW`,
/// [`super::HostShader::constant_windows`]), `k` below
/// [`super::const_window::MAX_WINDOWS`]: the buffer of the view at the heap slot window
/// `k` names, which the host finds when it binds. Below [`SLOT_VIEW_ADDRESSES`].
pub const SLOT_CONST_WINDOWS: u8 = 232;
/// The root UAV `u<SLOT_CONST_WINDOW_FAULTS>` in [`ROOT_CBV_SPACE`] of a shader in the
/// constant windows' shadow mode: dword 0 counts the scalar loads whose window read
/// differed from the heap read, dword 1 has bit `k` set for window `k`.
pub const SLOT_CONST_WINDOW_FAULTS: u8 = 231;
/// Bytes of an entry of the [`SLOT_SAMPLER_HEAP`] buffer.
pub const SAMPLER_ENTRY_BYTES: u32 = 24;
/// Where an entry of the [`SLOT_SAMPLER_HEAP`] buffer keeps its LOD bias.
pub const SAMPLER_BIAS_OFFSET: u32 = 16;
/// Entries of the [`SLOT_MEMORY`] directory: title addresses below 128 GiB.
pub const MEMORY_PAGES: u32 = 1 << 21;
/// Dwords of the [`SLOT_FAULTS`] buffer.
pub const MEMORY_FAULTS: u32 = 4096;
/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot of the memory copies' views ([`SLOT_MEMORY`]).
pub const USER_MEMORY_BASE: u32 = 0x100;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address of the buffer view at dword `dword` of the
/// descriptor table of root parameter `slot`; [`USER_VIEW_ADDRESS`] + 1:
/// its bits from 32 up. (Console code reads the address out of a buffer
/// descriptor and uses it as a pointer.)
pub const USER_VIEW_ADDRESS: u32 = 0x101;
/// `RootType::Other` code of a user-data dword the host computes: the
/// bytes (0 to 15) by which the raw view the host binds for the root view
/// of root parameter `slot` begins before the title's address. A raw view
/// begins on 16 bytes of its host buffer; the console's root views begin
/// anywhere (the structure builder's counters sit at addresses ending in
/// 4 and c). The shader adds the dword to every byte offset through that
/// view. Asked for every root UAV, and for the root SRVs of programs with
/// a spilled user-data table.
pub const USER_VIEW_BIAS: u32 = 0x103;
/// `RootType::Other` code of a user-data dword the host sets: the number of
/// the first thread group in x. The console dispatches any number of groups
/// in one dimension; the host at most 65,535, so a larger dispatch runs in
/// parts, each with the groups before it here. Asked for by compute programs
/// that are told the x number alone (the one-dimensional ones).
pub const USER_GROUP_BASE: u32 = 0x104;

/// `RootType::Other` code of a user-data dword the host sets at a dispatch
/// counted in threads (the console's `DispatchX`): how many of the threads
/// numbered along X run (0: all of every group). The metadata's `dword` is
/// the group's width. Asked for by the structure builder's programs
/// ([`crate::spill::is_spilled`]). Where lanes must meet at barriers or
/// exchange across half-waves, the count sets EXEC on entry.
pub const USER_DISPATCH_THREADS_X: u32 = 0x106;

/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot that title view indices are clamped to, past the title's own
/// slots (a view that reads zeros and drops writes). Asked for by shaders
/// with title memory by address ([`SLOT_MEMORY`]), whose memory views lie
/// after the title's slots, and by those with [`SLOT_VIEW_ADDRESSES`].
///
/// Codes 0x100 to 0x108 are taken by this crate and by MetalVI-upstream
/// (`USER_GROUP_COUNT_X` 0x107 and `_Y` 0x108 there); this one lies past
/// them.
pub const USER_VIEW_COUNT: u32 = 0x120;

/// `RootType::Other` code of a user-data dword the host computes: what the
/// shader adds to the view heap slot of the descriptor at dword `dword` of
/// the table of root parameter `slot` where it moves a buffer's 16-bit
/// channels as unsigned integers ([`super::HostShader::half_views`]). The
/// host that shows the shader that place's unsigned twin in another slot
/// (Metal: one twin slot per title slot, past the title's) gives the
/// distance to it; a host that makes the table afresh with the twin in
/// place (D3D12), or whose title view already is unsigned, gives 0.
///
/// Lies past [`USER_VIEW_COUNT`], clear of MetalVI-upstream's 0x100 to 0x108.
pub const USER_HALF_TWIN: u32 = 0x121;

/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot of the first of the host's nine ray-tracing structure slots
/// (Native Metal RT contract C4). Slot `k` (0..=8) is the descriptor table
/// entry of the `k`-th `IRRaytracingAccelerationStructureGPUHeader`; slot 0
/// an empty top level. A program whose node tests are lifted to a ray query
/// (`VICTORY_RT_LIFT`, [`crate::rays`]) takes its top level from slot
/// `user[USER_RT_BASE] + [image + 0x44]`.
///
/// Lies past [`USER_HALF_TWIN`]; 0x122 to 0x12f are free on every branch.
pub const USER_RT_BASE: u32 = 0x122;

/// `RootType::Other` code of a user-data dword the host sets for a pixel program translated
/// under the title's sample mask (`emit::with_pixel_mask`): bit `n` keeps pixel `n` of each 2x2
/// quad (`n` = x & 1 | (y & 1) << 1); the others are discarded at entry
/// (`emit::quad_pixels`).
pub const USER_PIXEL_MASK: u32 = 0x123;

/// `RootType::Other` code of a user-data dword the host computes for a program with
/// constant windows ([`super::HostShader::constant_windows`]): bit `k` set, window
/// `k`'s loads take the view heap path, as with the windows off; clear, its root CBV
/// `b<SLOT_CONST_WINDOWS + k>`. The root CBV is read either way, so the host binds
/// a buffer at least the window's bytes long there whatever the bit. The Metal host
/// sets the bit where the slot's view is shorter than the window's reads or is a
/// typed buffer view (and then binds its zero buffer at the root CBV); a host that
/// binds no windows gives all ones.
///
/// Lies past [`USER_PIXEL_MASK`].
pub const USER_CONST_WINDOW_HEAP: u32 = 0x124;

/// `RootType::Other` code of a user-data dword the host computes for a bounded
/// constant window (`VICTORY_SHADER_CONST_WINDOW_BOUNDED`, `super::const_window`),
/// slot `k` for window `k`: the 16-byte rows its root CBV holds. A row at or past
/// it reads 0 and the load reads row 0 instead, so the host binds a buffer at least
/// one row long whatever the count (its zero buffer where the count is 0). A host
/// that binds no windows gives 0.
///
/// Lies past [`USER_CONST_WINDOW_HEAP`].
pub const USER_CONST_WINDOW_ROWS: u32 = 0x125;

/// A program's ray query and the dwords of its lifted node test's state
/// ([`crate::rays`]), made in the entry block before the program's code.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RayQuery {
    /// The thread's query (`AllocateRayQuery`): every triangle a candidate.
    pub query: V,
    /// The low dword of the state: 0 nothing traced or the query is done, 1
    /// a candidate waits for its bottom level, else the low dword of the
    /// candidate's triangle node's address (given to the title's loop).
    pub state: V,
    /// The high dword of that address.
    pub state_high: V,
}

/// `AllocateRayQuery`'s flags: every triangle a candidate the program
/// judges (`RAY_FLAG_FORCE_NON_OPAQUE`), triangles alone
/// (`RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES`).
pub const RAY_QUERY_FLAGS: u32 = 0x2 | 0x200;

/// `ShaderFlags` bits (metadata) and their `SFI0` feature bits.
pub(crate) mod flags {
    /// ForceEarlyDepthStencil (no SFI0 bit).
    pub const EARLY_DEPTH_STENCIL: u64 = 1 << 3;
    pub const RAW_BUFFERS: u64 = 1 << 4;
    pub const LOW_PRECISION: u64 = 1 << 5;
    pub const NATIVE_LOW_PRECISION: u64 = 1 << 23;
    pub const DOUBLES: u64 = 1 << 2;
    pub const STENCIL_REF: u64 = 1 << 11;
    pub const TYPED_UAV_LOADS: u64 = 1 << 13;
    /// Unordered views in a vertex, geometry or mesh program.
    pub const UAVS_EVERY_STAGE: u64 = 1 << 16;
    pub const ROVS: u64 = 1 << 18;
    pub const WAVE_OPS: u64 = 1 << 19;
    pub const BARYCENTRICS: u64 = 1 << 22;
    pub const INT64: u64 = 1 << 20;
    pub const ATOMIC_TYPED64: u64 = 1 << 27;
    pub const ATOMIC_HEAP64: u64 = 1 << 32;
    pub const RESOURCE_HEAP: u64 = 1 << 30;
    pub const SAMPLER_HEAP: u64 = 1 << 31;
    /// Inline ray queries (`RaytracingTier1_1`).
    pub const RAYTRACING_1_1: u64 = 1 << 25;
}

pub(crate) struct Types {
    pub void: Ty,
    pub i1: Ty,
    pub i32: Ty,
    pub f32: Ty,
    pub handle: Ty,
    pub props: Ty,
    pub bind: Ty,
    pub cbuf_ret: Ty,
    pub res_ret: Ty,
}

/// What a mesh shader declares beyond its thread-group size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mesh {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
}

/// What a geometry shader declares: triangles in, triangle strips out on
/// stream 0, one instance.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Geometry {
    pub max_vertices: u32,
}

/// The null slot every host view heap keeps at its end (0: no limit). Shaders translated while
/// it is set read that slot for any view index at or past it. A read past a heap's end is
/// undefined: a host that caps its heap (NVIDIA at 1 000 000 views; a retail game's heap is
/// larger) hung its GPU (GPU-based validation: "descriptor heap index out of bounds"), and AMD
/// RDNA3 took a page fault and removed the device.
static VIEW_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// See [`VIEW_LIMIT`]: `null_slot` is the last slot of the host's view heap, kept null.
pub fn set_view_heap_limit(null_slot: u32) {
    VIEW_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`VIEW_LIMIT`]: the null slot shaders translated now clamp view indices to (0: none).
pub fn view_heap_limit() -> u32 {
    VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the host leaves a sampler's LOD bias out of the samples with
/// explicit gradients, so that the shader must apply it there. Metal Shader
/// Converter adds the bias of the sampler's descriptor to every sample but
/// SampleGrad (and SampleCmpLevelZero); a D3D12 host adds it to all.
static HOST_SAMPLER_BIAS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// See [`HOST_SAMPLER_BIAS`].
pub fn set_host_sampler_bias(on: bool) {
    HOST_SAMPLER_BIAS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// See [`HOST_SAMPLER_BIAS`].
pub fn host_sampler_bias() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HOST_SAMPLER_BIAS.get() {
        return on;
    }
    HOST_SAMPLER_BIAS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the host's compiler takes one `getDimensions` serving the size queries below it
/// (`VICTORY_SHADER_SPILL_DIET_V2`'s reuse, `bitcode::opt::host_passes`). Metal Shader
/// Converter does; AMD's D3D12 compiler (amdxc64, RDNA4) crashes making some such pipelines, so
/// a D3D12 host (the default) keeps every query.
static HOST_SHARED_SIZE_QUERIES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// See [`HOST_SHARED_SIZE_QUERIES`].
pub fn set_host_shared_size_queries(on: bool) {
    HOST_SHARED_SIZE_QUERIES.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// See [`HOST_SHARED_SIZE_QUERIES`].
pub fn host_shared_size_queries() -> bool {
    HOST_SHARED_SIZE_QUERIES.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_HOST_SAMPLER_BIAS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub(crate) struct Shader {
    pub m: Module,
    pub t: Types,
    pub pixel: bool,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    /// A mesh shader's per-primitive outputs.
    pub prims: Vec<SigElement>,
    /// A mesh shader (`threads` is its thread-group size).
    pub mesh: Option<Mesh>,
    /// A geometry shader (the rectangle stage, `rect.rs`); `pixel` is false.
    pub geometry: Option<Geometry>,
    /// Dwords of user data the shader reads (0: no user-data buffer).
    pub user_data: u32,
    /// Immediate samplers, bound as `s0..` in [`SAMPLER_SPACE`].
    pub samplers: u32,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    /// Root CBVs read, by root parameter index, with their handles.
    pub root_cbvs: Vec<(u8, V)>,
    /// Root SRVs (raw buffers) read, likewise.
    pub root_srvs: Vec<(u8, V)>,
    /// Root UAVs (raw buffers) read or written, likewise.
    pub root_uavs: Vec<(u8, V)>,
    pub flags: u64,
    /// Heap handles made with a non-uniform index.
    pub nonuniform_handles: u32,
    /// The view heap index of each heap handle of a texture or typed buffer
    /// view (resource kinds 1 to 10), for the reads of the host's view word.
    pub texture_index: FxHashMap<V, V>,
    /// The sampler heap index (clamped) of each heap handle of a sampler,
    /// for the reads of its LOD bias ([`SLOT_SAMPLER_HEAP`]).
    pub sampler_index: FxHashMap<V, V>,
    /// Those reads, by block and sampler handle.
    pub sampler_bias: FxHashMap<(usize, V), V>,
    /// A compute shader with this thread-group size.
    pub threads: Option<[u32; 3]>,
    /// Host launch dimensions when they differ from the guest dimensions.
    pub host_threads: Option<[u32; 3]>,
    /// The wave size a compute shader requires (`WaveSize`).
    pub wave_size: Option<u32>,
    /// The console program runs in 64-lane waves. Not in the DXIL: only the direct MSL
    /// fragment printer reads it (a wave64 pixel program stays on MSC).
    pub guest_wave64: bool,
    /// Thread-group shared memory, in dwords.
    pub lds_dwords: u32,
    /// The least the shared memory array holds when it is made ([`Shader::lds`]): the
    /// programs that address it past their header's size get the host's whole 32 KiB
    /// (`lower`'s [`super::lds_past_header`]). 0: `lds_dwords` as it is.
    pub lds_floor: u32,
    lds: Option<V>,
    main: V,
    pub entry: usize,
}

impl Shader {
    pub fn new(pixel: bool) -> Self {
        let mut m = Module::default();
        let void = m.void();
        let i1 = m.int(1);
        let i8 = m.int(8);
        let i32 = m.int(32);
        let f32 = m.float();
        let i8p = m.ptr(i8);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32, i32]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32, i32, i32, i8]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32, f32, f32, f32, i32]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let main = m.function("main", main_ty, None, true);
        let entry = m.new_block();
        Shader {
            m,
            t: Types {
                void,
                i1,
                i32,
                f32,
                handle,
                props,
                bind,
                cbuf_ret,
                res_ret,
            },
            pixel,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh: None,
            geometry: None,
            user_data: 0,
            samplers: 0,
            cmp_samplers: 0,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            flags: 0,
            nonuniform_handles: 0,
            texture_index: FxHashMap::default(),
            sampler_index: FxHashMap::default(),
            sampler_bias: FxHashMap::default(),
            threads: None,
            host_threads: None,
            wave_size: None,
            guest_wave64: false,
            lds_dwords: 0,
            lds_floor: 0,
            lds: None,
            main,
            entry,
        }
    }

    /// The thread-group shared memory: `[lds_dwords x i32]` in address
    /// space 3.
    pub fn lds(&mut self) -> V {
        if let Some(g) = self.lds {
            return g;
        }
        self.lds_dwords = self.lds_dwords.max(self.lds_floor);
        let arr = self.m.array(self.lds_dwords, self.t.i32);
        let g = self.m.global("lds", arr, 3);
        self.lds = Some(g);
        g
    }

    /// Calls `dx.op.<name>` (class and overload) with `opcode` and `args`.
    pub fn op(
        &mut self,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        let mut params = vec![self.t.i32];
        params.extend(args.iter().map(|&a| self.m.type_of(a)));
        let fty = self.m.func_ty(ret, params);
        self.m.ptr(fty);
        let f = self
            .m
            .function(&format!("dx.op.{name}"), fty, Some(attr), false);
        let mut all = vec![self.m.i32(opcode)];
        all.extend(args);
        self.m.call(block, f, all)
    }

    /// The handle of the user-data constant buffer, made in the entry block.
    pub fn user_data_handle(&mut self) -> V {
        let bind = [
            self.m.i32(0),
            self.m.i32(0),
            self.m.i32(USER_DATA_SPACE),
            self.m.i8(2), // CBV
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let block = self.entry;
        let (i, f) = (self.m.i32(0), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        // The size is known in `finish`, which fixes this placeholder.
        self.annotate(block, h, 13, u32::MAX)
    }

    /// The handle of the root CBV of root parameter `slot`, made in the
    /// entry block.
    pub fn root_cbv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_cbvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(2)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 13, 65536);
        self.root_cbvs.push((slot, h));
        h
    }

    /// The handle of the root SRV (a raw buffer) of root parameter `slot`.
    pub fn root_srv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_srvs.push((slot, h));
        h
    }

    /// The handle of the root UAV (a raw buffer) of root parameter `slot`:
    /// `u<slot>` in [`ROOT_CBV_SPACE`].
    pub fn root_uav_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_uavs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_uavs.push((slot, h));
        h
    }

    /// The handle of immediate sampler `n` (a comparison sampler when its
    /// bit in `cmp_samplers` is set).
    pub fn sampler_handle(&mut self, block: usize, n: u32) -> V {
        let bind = [
            self.m.i32(n),
            self.m.i32(n),
            self.m.i32(SAMPLER_SPACE),
            self.m.i8(3), // sampler
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let (i, f) = (self.m.i32(n), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        let cmp = if self.cmp_samplers >> n & 1 != 0 {
            0x8000
        } else {
            0
        };
        self.annotate(block, h, 14 | cmp, 0)
    }

    pub fn annotate(&mut self, block: usize, h: V, props0: u32, props1: u32) -> V {
        let p = [self.m.i32(props0), self.m.i32(props1)];
        let p = self.m.aggregate(self.t.props, &p);
        self.op(
            block,
            "annotateHandle",
            Attr::ReadNone,
            self.t.handle,
            216,
            &[h, p],
        )
    }

    /// A descriptor heap handle, annotated with `props`; `nonuniform` when
    /// the index may differ between lanes (`NonUniformResourceIndex`).
    pub fn heap_handle(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
    ) -> V {
        // a view index past the host heap (`set_view_heap_limit`) reads its null slot instead
        let limit = VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed);
        // (as `dx.op.binary` UMin: a compare and select emitted here made the bitcode invalid)
        let index = if !sampler && limit != 0 {
            let null = self.m.i32(limit);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, null]);
            self.m.tag(v, super::bitcode::Tag::Clamp);
            v
        } else if sampler {
            // A sampler heap has at most 2,048 samplers on any host: an
            // index past that (a number read from memory the host has not
            // got yet) stays inside the largest heap there is.
            // shortcut: not the bound heap's own count, which a title
            // heap smaller than 2,048 would need.
            let last = self.m.i32(2047);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
            self.m.tag(v, super::bitcode::Tag::Clamp);
            v
        } else {
            index
        };
        self.flags |= if sampler {
            flags::SAMPLER_HEAP
        } else {
            flags::RESOURCE_HEAP
        };
        self.nonuniform_handles += u32::from(nonuniform);
        let (s, n) = (self.m.bool(sampler), self.m.bool(nonuniform));
        let h = self.op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &[index, s, n],
        );
        let handle = self.annotate(block, h, props.0, props.1);
        if !sampler && matches!(props.0 & 0xff, 1..=10) {
            self.texture_index.insert(handle, index);
        }
        if sampler {
            self.sampler_index.insert(handle, index);
        }
        handle
    }

    /// Creates an annotated descriptor heap handle from an already-clamped
    /// view index (from [`Self::texture_index`]) without re-clamping or
    /// double-counting `nonuniform_handles`.
    pub fn heap_handle_typed(
        &mut self,
        block: usize,
        index: V,
        nonuniform: bool,
        props: (u32, u32),
    ) -> V {
        self.flags |= flags::RESOURCE_HEAP;
        let (s, n) = (self.m.bool(false), self.m.bool(nonuniform));
        let h = self.op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &[index, s, n],
        );
        let handle = self.annotate(block, h, props.0, props.1);
        if matches!(props.0 & 0xff, 1..=10) {
            self.texture_index.insert(handle, index);
        }
        handle
    }

    /// The finished container.
    pub fn finish(self) -> Vec<u8> {
        self.finish_with_module().0
    }

    pub(super) fn finish_with_module(mut self) -> (Vec<u8>, Module) {
        if self.pixel {
            // Reading a per-vertex value with attributeAtVertex needs a
            // constant input, even when the source declaration was smooth.
            // D3D requires all components packed into the same register to
            // share a mode, including the ones the shader never reads.
            for index in 0..self.inputs.len() {
                let unused = &self.inputs[index];
                if unused.kind != 0 || unused.usage != 0 || unused.row.is_none() {
                    continue;
                }
                let mut modes = self.inputs.iter()
                    .filter(|e| e.row == unused.row && e.usage != 0)
                    .map(|e| e.interp);
                if let Some(mode) = modes.next()
                    && (mode == 1 || unused.comp == 9)
                    && modes.all(|other| other == mode)
                {
                    self.inputs[index].interp = mode;
                }
            }
        }
        let ud_size = (self.user_data * 4).next_multiple_of(16);
        self.fix_user_data_size(ud_size);
        self.m.guard_exchange_stores();
        // The clean-up, before anything is declared about the code: a
        // feature whose last use it removed must not be declared (the
        // validator compares the flags with what the code uses). A
        // translation that ran past the host's budget is made again with
        // none of them (`crate::budget::degraded`), as `VICTORY_SHADER_OPT=0`.
        let passes = if crate::budget::degraded() {
            0
        } else {
            let mut p = super::bitcode::opt::host_passes(
                super::shader_opt() & FINISH_PASSES,
                host_shared_size_queries(),
            );
            if self.pixel && super::ps_opt_v1() {
                p |= super::bitcode::opt::PS_OPT_SINK;
            }
            p
        };
        if passes != 0 {
            let time = crate::phases::Timer::start(crate::phases::Phase::Opt);
            self.m.optimise(passes);
            drop(time);
            let used = self.m.usage();
            for (flag, used) in [
                (flags::WAVE_OPS, used.wave_ops),
                (flags::INT64, used.int64),
                (flags::TYPED_UAV_LOADS, used.typed_uav_loads),
                (flags::RESOURCE_HEAP, used.heap_views),
                (flags::SAMPLER_HEAP, used.heap_samplers),
                (flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64, used.atomic64),
            ] {
                if !used {
                    self.flags &= !flag;
                }
            }
        }
        if self.m.uses_native16() {
            self.flags |= flags::LOW_PRECISION | flags::NATIVE_LOW_PRECISION;
        }
        // Unordered views outside pixel and compute programs (memory by
        // address), as DXC counts them: ranges declared below, not views
        // picked from the heap (VIctory a1a2077a).
        if needs_graphics_uav_flag(self.root_uavs.len(), self.pixel, self.threads.is_some(), self.mesh.is_some(), self.geometry.is_some()) {
            self.flags |= flags::UAVS_EVERY_STAGE;
        }
        let mut resources = None;
        let mut bindings = Vec::new();
        let i32c = |s: &mut Self, v: u32| {
            let c = s.m.i32(v);
            s.m.md_value(c)
        };
        if self.user_data > 0
            || self.samplers > 0
            || !self.root_cbvs.is_empty()
            || !self.root_srvs.is_empty()
            || !self.root_uavs.is_empty()
        {
            let empty = self.m.md_str("");
            let mut cbvs = None;
            let mut cbv_list = Vec::new();
            if self.user_data > 0 {
                let arr = self.m.array(self.user_data.next_multiple_of(4), self.t.i32);
                let ty = self.m.named_struct("UserData", vec![arr]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let ops = vec![
                    Some(i32c(&mut self, 0)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, USER_DATA_SPACE)),
                    Some(i32c(&mut self, 0)),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, ud_size)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: USER_DATA_SPACE,
                    register: 0,
                    dxil_kind: 13,
                });
            }
            let blob = self.m.array(16384, self.t.i32);
            let ty = self.m.named_struct("RootCbv", vec![blob]);
            let p = self.m.ptr(ty);
            let u = self.m.undef(p);
            for (slot, _) in self.root_cbvs.clone() {
                let ops = vec![
                    Some(i32c(&mut self, cbv_list.len() as u32)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, ROOT_CBV_SPACE)),
                    Some(i32c(&mut self, u32::from(slot))),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, 65536)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: ROOT_CBV_SPACE,
                    register: u32::from(slot),
                    dxil_kind: 13,
                });
            }
            if !cbv_list.is_empty() {
                cbvs = Some(self.m.md_node(cbv_list));
            }
            let mut srvs = None;
            if !self.root_srvs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.ByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_srvs.clone().into_iter().enumerate() {
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(i32c(&mut self, 0)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 4,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                srvs = Some(self.m.md_node(list));
            }
            let mut uavs = None;
            if !self.root_uavs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.RWByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let no = self.m.bool(false);
                let no = self.m.md_value(no);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_uavs.clone().into_iter().enumerate() {
                    // Id, variable, name, space, lower bound, range size,
                    // shape (11: raw buffer), globally coherent, counter,
                    // rasterizer ordered, no extra properties.
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(no),
                        Some(no),
                        Some(no),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 7,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                uavs = Some(self.m.md_node(list));
            }
            let mut samplers = None;
            if self.samplers > 0 {
                let ty = self.m.named_struct("struct.SamplerState", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for n in 0..self.samplers {
                    let kind = (self.cmp_samplers >> n & 1) as u32;
                    let ops = vec![
                        Some(i32c(&mut self, n)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, SAMPLER_SPACE)),
                        Some(i32c(&mut self, n)),
                        Some(i32c(&mut self, 1)),
                        // Sampler kind: 1 comparison.
                        Some(i32c(&mut self, kind)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 1,
                        space: SAMPLER_SPACE,
                        register: n,
                        dxil_kind: 14,
                    });
                }
                samplers = Some(self.m.md_node(list));
            }
            resources = Some(self.m.md_node(vec![srvs, uavs, cbvs, samplers]));
            // PSV0 lists them as the module does: CBVs, samplers, SRVs, UAVs.
            bindings.sort_by_key(|b| match b.kind {
                2 => 0,
                1 => 1,
                7 => 3,
                _ => 2,
            });
        }
        if let Some(r) = resources {
            self.m.named_md("dx.resources", vec![r]);
        }

        let graphics = self.threads.is_none() || self.mesh.is_some();
        if graphics {
            // shortcut: every output is declared to depend on every input; the
            // exact sets need a dependence pass. Drivers read this state.
            let scalars = |els: &[SigElement]| {
                els.iter()
                    .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                    .max()
                    .unwrap_or(0)
            };
            let (ni, no) = (scalars(&self.inputs), scalars(&self.outputs));
            let mut view = vec![ni, no];
            // Mesh shaders have no inputs: then the primitive outputs' count.
            if self.mesh.is_some() {
                view.push(scalars(&self.prims));
            }
            for _ in 0..ni {
                for k in 0..no.div_ceil(32) {
                    let bits = (no - 32 * k).min(32);
                    view.push(if bits == 32 {
                        u32::MAX
                    } else {
                        (1 << bits) - 1
                    });
                }
            }
            // A geometry shader lists four streams: the other three have
            // no outputs.
            if self.geometry.is_some() {
                view.extend([0, 0, 0]);
            }
            let arr = self.m.array(view.len() as u32, self.t.i32);
            let elems: Vec<V> = view.iter().map(|&v| self.m.i32(v)).collect();
            let arr = self.m.aggregate(arr, &elems);
            let arr = self.m.md_value(arr);
            let view_node = self.m.md_node(vec![Some(arr)]);
            self.m.named_md("dx.viewIdState", vec![view_node]);
        }

        if self.pixel {
            container::same_mode_per_row(&mut self.inputs, true);
        } else {
            container::same_mode_per_row(&mut self.outputs, false);
        }
        let sigs = if graphics {
            let ins = self.signature_md(self.inputs.clone());
            let outs = self.signature_md(self.outputs.clone());
            let prims = self.signature_md(self.prims.clone());
            Some(self.m.md_node(vec![ins, outs, prims]))
        } else {
            None
        };
        // A pixel shader with an SV_StencilRef output (as DXC collects it).
        if self.pixel && self.outputs.iter().any(|o| o.kind == 20) {
            self.flags |= flags::STENCIL_REF;
        }
        // Entry properties: shader flags (tag 0), geometry state (1),
        // thread-group size (4), wave size (11).
        let mut props = Vec::new();
        if self.flags != 0 {
            props.push(i32c(&mut self, 0));
            let i64t = self.m.int(64);
            let f = self.m.int_const(i64t, self.flags as i64);
            props.push(self.m.md_value(f));
        }
        if let Some(g) = self.geometry {
            // Input primitive (3: triangles), maximum vertices, stream
            // mask, output topology (5: triangle strips), instances.
            props.push(i32c(&mut self, 1));
            let state = [3, g.max_vertices, 1, 5, 1].map(|n| Some(i32c(&mut self, n)));
            props.push(self.m.md_node(state.to_vec()));
        }
        if let Some(threads) = self.host_threads.or(self.threads) {
            let t = threads.map(|n| Some(i32c(&mut self, n)));
            let t = self.m.md_node(t.to_vec());
            match self.mesh {
                // Mesh state (tag 9): threads, maximum vertices and
                // primitives, topology, payload bytes.
                Some(mesh) => {
                    props.push(i32c(&mut self, 9));
                    let state = [
                        mesh.max_vertices,
                        mesh.max_primitives,
                        mesh.topology.into(),
                        0,
                    ]
                    .map(|n| Some(i32c(&mut self, n)));
                    let mut node = vec![Some(t)];
                    node.extend(state);
                    props.push(self.m.md_node(node));
                }
                None => {
                    props.push(i32c(&mut self, 4));
                    props.push(t);
                }
            }
        }
        if let Some(n) = self.wave_size {
            props.push(i32c(&mut self, 11));
            let n = Some(i32c(&mut self, n));
            props.push(self.m.md_node(vec![n]));
        }
        let props =
            (!props.is_empty()).then(|| self.m.md_node(props.into_iter().map(Some).collect()));
        let main = self.m.md_value(self.main);
        let name = self.m.md_str("main");
        let entry = self
            .m
            .md_node(vec![Some(main), Some(name), sigs, resources, props]);

        let ident = self.m.md_str("victory");
        let ident = self.m.md_node(vec![Some(ident)]);
        self.m.named_md("llvm.ident", vec![ident]);
        let one = i32c(&mut self, 1);
        let six = i32c(&mut self, 6);
        let version = self.m.md_node(vec![Some(one), Some(six)]);
        self.m.named_md("dx.version", vec![version]);
        self.m.named_md("dx.valver", vec![version]);
        // Program kinds: 0 pixel, 1 vertex, 2 geometry, 5 compute, 13 mesh.
        let (name, kind) = match (self.threads, self.pixel) {
            _ if self.mesh.is_some() => ("ms", 13u32),
            _ if self.geometry.is_some() => ("gs", 2),
            (Some(_), _) => ("cs", 5u32),
            (None, true) => ("ps", 0),
            (None, false) => ("vs", 1),
        };
        let name = self.m.md_str(name);
        let sm = self.m.md_node(vec![Some(name), Some(six), Some(six)]);
        self.m.named_md("dx.shaderModel", vec![sm]);
        self.m.named_md("dx.entryPoints", vec![entry]);

        let bitcode = self.m.write();
        super::bitcode::census::note(&self.m, &bitcode);
        if super::paired_cost() != super::PairedCost::Off {
            super::bitcode::census::note_form(&self.m);
        }
        if super::wave64_barrier_diet::mode().any() {
            super::bitcode::region_sync::note_barriers(&self.m);
        }
        let mut dxil = Vec::with_capacity(24 + bitcode.len());
        dxil.extend((kind << 16 | 0x66).to_le_bytes());
        dxil.extend((((24 + bitcode.len()) / 4) as u32).to_le_bytes());
        dxil.extend(b"DXIL");
        dxil.extend(0x106u32.to_le_bytes());
        dxil.extend(16u32.to_le_bytes());
        dxil.extend((bitcode.len() as u32).to_le_bytes());
        dxil.extend(&bitcode);

        let mut features = 0u64;
        if self.flags & flags::DOUBLES != 0 {
            features |= 0x1;
        }
        if self.flags & flags::UAVS_EVERY_STAGE != 0 {
            features |= 0x4;
        }
        if self.flags & flags::STENCIL_REF != 0 {
            features |= 0x200;
        }
        if self.flags & flags::TYPED_UAV_LOADS != 0 {
            features |= 0x800;
        }
        if self.flags & flags::ROVS != 0 {
            features |= 0x1000;
        }
        if self.flags & flags::WAVE_OPS != 0 {
            features |= 0x4000;
        }
        if self.flags & flags::INT64 != 0 {
            features |= 0x8000;
        }
        if self.flags & flags::BARYCENTRICS != 0 {
            features |= 0x2_0000;
        }
        if self.flags & flags::NATIVE_LOW_PRECISION != 0 {
            features |= 0x4_0000;
        }
        if self.flags & flags::RESOURCE_HEAP != 0 {
            features |= 0x200_0000;
        }
        if self.flags & flags::SAMPLER_HEAP != 0 {
            features |= 0x400_0000;
        }
        if self.flags & flags::ATOMIC_TYPED64 != 0 {
            features |= 0x40_0000;
        }
        if self.flags & flags::ATOMIC_HEAP64 != 0 {
            features |= 0x1000_0000;
        }
        if self.flags & flags::RAYTRACING_1_1 != 0 {
            features |= 0x10_0000;
        }
        let sfi0 = features.to_le_bytes();
        let isg1 = container::signature(&self.inputs, true);
        let osg1 = container::signature(&self.outputs, false);
        let flag = if self.pixel {
            self.outputs.iter().any(|o| (17..=19).contains(&o.kind))
        } else {
            self.outputs.iter().any(|o| o.kind == 3)
        };
        let psv0 = container::psv(&Psv {
            stage: kind as u8,
            flag: flag && self.threads.is_none(),
            inputs: &self.inputs,
            outputs: &self.outputs,
            prims: &self.prims,
            mesh: self.mesh.map(|m| (m, self.lds_dwords * 4)),
            geometry: self.geometry.map(|g| g.max_vertices),
            bindings: &bindings,
            threads: self.host_threads.or(self.threads).unwrap_or_default(),
            wave_size: self.wave_size,
        });
        let hash = container::shader_hash(&dxil);
        let psg1 = container::signature(&self.prims, false);
        let mut parts: Vec<(&[u8; 4], &[u8])> =
            vec![(b"SFI0", &sfi0), (b"ISG1", &isg1), (b"OSG1", &osg1)];
        if self.mesh.is_some() {
            parts.push((b"PSG1", &psg1));
        }
        parts.extend([(b"PSV0", &psv0[..]), (b"HASH", &hash), (b"DXIL", &dxil)]);
        let built = container::build(&parts);
        // A printer installed on this thread sees the finished module ([`super::printer_hook`]).
        if self.mesh.is_none() && self.geometry.is_none() && !self.pixel
            && let Some(threads) = self.host_threads.or(self.threads)
        {
            super::printer_hook::offer(&built, &self.m, threads, self.wave_size);
        } else if self.pixel && self.mesh.is_none() && self.geometry.is_none() {
            let stage = super::printer_hook::PixelStage {
                wave: self.wave_size,
                guest_wave64: self.guest_wave64,
                early_depth: self.flags & flags::EARLY_DEPTH_STENCIL != 0,
            };
            super::printer_hook::offer_fragment(&built, &self.m, &self.inputs, &self.outputs, stage);
        }
        (built, self.m)
    }

    /// The user-data buffer's annotation carries its size, known only now.
    fn fix_user_data_size(&mut self, size: u32) {
        let old = [self.m.i32(13), self.m.i32(u32::MAX)];
        let old = self.m.aggregate(self.t.props, &old);
        let new = [self.m.i32(13), self.m.i32(size)];
        let new = self.m.aggregate(self.t.props, &new);
        self.m.replace_const(old, new);
    }

    fn signature_md(&mut self, elements: Vec<SigElement>) -> Option<Md> {
        if elements.is_empty() {
            return None;
        }
        let mut list = Vec::new();
        for (id, e) in elements.iter().enumerate() {
            let c32 = |s: &mut Self, v: u32| {
                let c = s.m.i32(v);
                Some(s.m.md_value(c))
            };
            let c8 = |s: &mut Self, v: u8| {
                let c = s.m.i8(v);
                Some(s.m.md_value(c))
            };
            let idx = c32(self, e.index);
            let indices = Some(self.m.md_node(vec![idx]));
            let usage = if e.usage != 0 {
                let (tag, mask) = (c32(self, 3), c32(self, u32::from(e.usage)));
                Some(self.m.md_node(vec![tag, mask]))
            } else {
                None
            };
            let ops = vec![
                c32(self, id as u32),
                Some(self.m.md_str(&e.name)),
                c8(self, e.comp),
                c8(self, e.kind),
                indices,
                c8(self, e.interp),
                c32(self, 1),
                c8(self, e.cols),
                c32(self, e.row.unwrap_or(u32::MAX)),
                c8(self, if e.row.is_some() { e.col } else { u8::MAX }),
                usage,
            ];
            list.push(Some(self.m.md_node(ops)));
        }
        Some(self.m.md_node(list))
    }
}

fn needs_graphics_uav_flag(uavs: usize, pixel: bool, threads: bool, mesh: bool, geometry: bool) -> bool {
    let compute = threads && !mesh && !geometry;
    uavs != 0 && !pixel && !compute
}

#[cfg(test)]
mod uav_feature_tests {
    use super::*;

    #[test]
    fn root_uavs_require_all_stages_feature_in_vertex_mesh_and_geometry() {
        assert!(needs_graphics_uav_flag(1, false, false, false, false));
        assert!(needs_graphics_uav_flag(1, false, true, true, false));
        assert!(needs_graphics_uav_flag(1, false, false, false, true));
        assert!(!needs_graphics_uav_flag(1, false, true, false, false));
        assert!(!needs_graphics_uav_flag(1, true, false, false, false));
        assert!(!needs_graphics_uav_flag(0, false, false, false, false));
    }
}
