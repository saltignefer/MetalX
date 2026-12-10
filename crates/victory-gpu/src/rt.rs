//! Native ray tracing, host side: what the title asks its structure builder
//! (`XboxBvhBuilder.dll`) to do, held as plain values, and what we leave in
//! title memory in its place.
//!
//! The HLE intercept (`victory_hle::modules::bvh_builder`) turns the
//! builder's descriptors into [`Build`]s and [`Copy`]s and hands them to
//! [`record_build`] / [`record_copy`]. The Metal backend registers a
//! [`Recorder`] once it can make acceleration structures (M1 step 2c); until
//! then nothing is recorded and every call goes to the title's DLL.
//!
//! Frozen contracts kept here (M0 report §3.1): C3 (the layout in title
//! memory), the host side of C5 (candidate identities), C6 (switches), and
//! copies of C1's enum values and C4's `USER_RT_BASE`. No platform code.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, OnceLock};

// ---------------------------------------------------------------------------
// C6: switches
// ---------------------------------------------------------------------------

/// `VICTORY_RT`: what happens to the builder's calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// Not intercepted: the title binds the DLL's own exports.
    #[default]
    Off,
    /// Intercepted, logged (`tracing` target `rt`), forwarded unchanged.
    Log,
    /// Builds become Metal acceleration structures when a backend recorder
    /// takes them; anything it refuses still goes to the DLL.
    Native,
}

/// Arms `VICTORY_RT=native`. Native recording stays off by default until
/// the M2 proof run; without this switch `native` behaves as `log`.
pub const NATIVE_ARM_SWITCH: &str = "VICTORY_METAL_NATIVE_RT";

impl Mode {
    /// The mode for `VICTORY_RT` = `rt` and [`NATIVE_ARM_SWITCH`] = `armed`,
    /// with a note when the request was not taken as given.
    pub fn parse(rt: Option<&str>, armed: Option<&str>) -> (Self, Option<&'static str>) {
        let armed = armed.is_some_and(|v| v.trim() == "1");
        match rt.map(str::trim) {
            None | Some("" | "off" | "0") => (Self::Off, None),
            Some("log") => (Self::Log, None),
            Some("native") if armed => (Self::Native, None),
            Some("native") => (
                Self::Log,
                Some("VICTORY_RT=native needs VICTORY_METAL_NATIVE_RT=1; logging only"),
            ),
            Some(_) => (Self::Off, Some("VICTORY_RT is not off, log or native; off")),
        }
    }

    /// [`Mode::parse`], except that under strict mode ([`strict_on`]) a
    /// request not taken as given (an unknown value, `native` unarmed) is an
    /// error.
    pub fn parse_checked(
        rt: Option<&str>,
        armed: Option<&str>,
        strict: Option<&str>,
    ) -> Result<(Self, Option<&'static str>), String> {
        let (mode, note) = Self::parse(rt, armed);
        match note {
            Some(note) if strict_on(strict) => Err(format!(
                "{STRICT_SWITCH}={:?}: VICTORY_RT={:?} with {NATIVE_ARM_SWITCH}={:?} would run as {mode:?} ({note})",
                strict.unwrap_or(""),
                rt.unwrap_or(""),
                armed.unwrap_or(""),
            )),
            _ => Ok((mode, note)),
        }
    }
}

/// `VICTORY_RT_STRICT`: the RT mode must be the one asked for. Benchmark
/// and A/B runs set it (gpuq arms that compare RT; the launcher passes it
/// through); without it a request the parser does not take is logged and
/// degraded as before.
pub const STRICT_SWITCH: &str = "VICTORY_RT_STRICT";

/// Whether [`STRICT_SWITCH`]'s value turns strict mode on: any value but
/// unset, empty or `0` (trimmed). A strict switch that silently read
/// `true` or `yes` as off would be the bug it exists to stop.
pub fn strict_on(value: Option<&str>) -> bool {
    value.is_some_and(|v| !matches!(v.trim(), "" | "0"))
}

/// The switches the mode is read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Switch {
    /// `VICTORY_RT`.
    Rt,
    /// [`NATIVE_ARM_SWITCH`].
    Armed,
    /// [`STRICT_SWITCH`].
    Strict,
}

/// [`Mode::parse_checked`] over the three switches as `get` reads them.
fn read_checked_with(get: impl Fn(Switch) -> Option<String>) -> Result<(Mode, Option<&'static str>), String> {
    Mode::parse_checked(
        get(Switch::Rt).as_deref(),
        get(Switch::Armed).as_deref(),
        get(Switch::Strict).as_deref(),
    )
}

/// A switch from the process environment, read through the registry.
fn env_switch(switch: Switch) -> Option<String> {
    match switch {
        Switch::Rt => victory_flags::flag_var!("VICTORY_RT"),
        Switch::Armed => victory_flags::flag_var!(NATIVE_ARM_SWITCH),
        Switch::Strict => victory_flags::flag_var!(STRICT_SWITCH),
    }
}

/// The mode the environment asks for, or the reason a strict run must not
/// start. `victory run` and `victory warm --metal` call this first.
pub fn checked_mode() -> Result<Mode, String> {
    read_checked_with(env_switch).map(|(mode, _)| mode)
}

/// The process's mode, read once. Under strict mode a request not taken as
/// given panics here; `victory run` and `warm --metal` report it earlier
/// through [`checked_mode`].
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match read_checked_with(env_switch) {
        Ok((mode, None)) => mode,
        Ok((mode, Some(note))) => {
            let (rt, armed) = (env_switch(Switch::Rt), env_switch(Switch::Armed));
            tracing::warn!(target: "rt", ?rt, ?armed, ?mode, "{note}");
            mode
        }
        Err(error) => {
            tracing::error!(target: "rt", "{error}");
            panic!("{error}");
        }
    })
}

/// Whether builds can go native now: the mode asks for it and a backend
/// recorder is registered.
pub fn native() -> bool {
    mode() == Mode::Native && RECORDER.get().is_some()
}

/// `VICTORY_RT_HEAP_MB`: the ceiling of all acceleration-structure heaps.
pub const DEFAULT_HEAP_MB: u64 = 3072;

pub fn parse_heap_mb(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| mb > 0)
        .unwrap_or(DEFAULT_HEAP_MB)
}

pub fn heap_cap_bytes() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| parse_heap_mb(std::env::var("VICTORY_RT_HEAP_MB").ok().as_deref()).saturating_mul(1 << 20))
}

/// `VICTORY_RT_COMPACT`: the size postbuild queries answer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Compact {
    /// At least 1024, the smallest size the real builder reports. A BLAS
    /// whose geometry flags need more keeps enough whole KiB for its image.
    #[default]
    Min,
    /// The prebuild size, if the title's pool turns out to mind a small one.
    Max,
}

impl Compact {
    pub fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("max") => Self::Max,
            _ => Self::Min,
        }
    }

    pub fn from_env() -> Self {
        static COMPACT: OnceLock<Compact> = OnceLock::new();
        *COMPACT.get_or_init(|| Self::parse(std::env::var("VICTORY_RT_COMPACT").ok().as_deref()))
    }
}

// ---------------------------------------------------------------------------
// D3D12 values the builder takes
// ---------------------------------------------------------------------------

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
pub mod build_flags {
    pub const ALLOW_UPDATE: u32 = 0x1;
    pub const ALLOW_COMPACTION: u32 = 0x2;
    pub const PREFER_FAST_TRACE: u32 = 0x4;
    pub const PREFER_FAST_BUILD: u32 = 0x8;
    pub const MINIMIZE_MEMORY: u32 = 0x10;
    pub const PERFORM_UPDATE: u32 = 0x20;
}

/// `D3D12_RAYTRACING_GEOMETRY_FLAGS`.
pub mod geometry_flags {
    pub const OPAQUE: u32 = 0x1;
    pub const NO_DUPLICATE_ANYHIT_INVOCATION: u32 = 0x2;
}

/// `D3D12_RAYTRACING_INSTANCE_FLAGS`; the Metal instance options have the
/// same four bits.
pub mod instance_flags {
    pub const TRIANGLE_CULL_DISABLE: u32 = 0x1;
    pub const TRIANGLE_FRONT_COUNTERCLOCKWISE: u32 = 0x2;
    pub const FORCE_OPAQUE: u32 = 0x4;
    pub const FORCE_NON_OPAQUE: u32 = 0x8;
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE`, and the
/// console's own type the builder skips.
pub mod postbuild_info {
    pub const COMPACTED_SIZE: u32 = 0;
    pub const TOOLS_VISUALIZATION: u32 = 1;
    pub const SERIALIZATION: u32 = 2;
    pub const CURRENT_SIZE: u32 = 3;
    pub const CONSOLE_SKIPPED: u32 = 0x10;
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE`.
pub mod copy_mode {
    pub const CLONE: u32 = 0;
    pub const COMPACT: u32 = 1;
}

/// DXGI formats a structure's geometry uses.
pub mod dxgi {
    pub const UNKNOWN: u32 = 0;
    pub const R32G32B32_FLOAT: u32 = 6;
    pub const R16G16B16A16_FLOAT: u32 = 10;
    pub const R16G16B16A16_SNORM: u32 = 13;
    pub const R32G32_FLOAT: u32 = 16;
    pub const R16G16_FLOAT: u32 = 34;
    pub const R16G16_SNORM: u32 = 37;
    pub const R32_TYPELESS: u32 = 39;
    pub const R32_UINT: u32 = 42;
    pub const R16_TYPELESS: u32 = 53;
    pub const R16_UINT: u32 = 57;
}

/// `MTLAttributeFormat` values C1's `vertex_format` carries.
pub mod mtl_format {
    pub const SHORT2_NORMALIZED: u32 = 22;
    pub const SHORT3_NORMALIZED: u32 = 23;
    pub const HALF2: u32 = 25;
    pub const HALF3: u32 = 26;
    pub const FLOAT2: u32 = 29;
    pub const FLOAT3: u32 = 30;
}

/// The Metal vertex format for a DXGI one: the three C1 takes (four-wide
/// formats are read as their first three components).
pub fn vertex_format(dxgi_format: u32) -> Option<u32> {
    match dxgi_format {
        dxgi::R32G32B32_FLOAT => Some(mtl_format::FLOAT3),
        dxgi::R16G16B16A16_FLOAT => Some(mtl_format::HALF3),
        dxgi::R16G16B16A16_SNORM => Some(mtl_format::SHORT3_NORMALIZED),
        _ => None,
    }
}

/// The two-component vertex formats of D3D12's tier 1.0 (Z reads as 0 in
/// both APIs). C1 passes `vertex_format` to Metal as is, so these need no
/// bridge change; taken only with `VICTORY_RT_EXTRA_VERTEX_FORMATS=1`.
pub fn extra_vertex_format(dxgi_format: u32) -> Option<u32> {
    match dxgi_format {
        dxgi::R32G32_FLOAT => Some(mtl_format::FLOAT2),
        dxgi::R16G16_FLOAT => Some(mtl_format::HALF2),
        dxgi::R16G16_SNORM => Some(mtl_format::SHORT2_NORMALIZED),
        _ => None,
    }
}

/// `VICTORY_RT_EXTRA_VERTEX_FORMATS=1`: [`extra_vertex_format`] is taken.
/// Off by default; read once, so recording and execution agree.
pub fn extra_vertex_formats() -> bool {
    static EXTRA: OnceLock<bool> = OnceLock::new();
    *EXTRA.get_or_init(|| std::env::var("VICTORY_RT_EXTRA_VERTEX_FORMATS").is_ok_and(|v| v == "1"))
}

/// C1's `index_type` for a DXGI index format: 0 none, 1 u16, 2 u32.
pub fn index_type(dxgi_format: u32) -> Option<u16> {
    index_type_with(dxgi_format, TypelessIndex::from_env())
}

/// [`index_type`] with the typeless mapping given rather than read.
pub fn index_type_with(dxgi_format: u32, typeless: TypelessIndex) -> Option<u16> {
    match dxgi_format {
        dxgi::UNKNOWN => Some(0),
        dxgi::R16_UINT => Some(1),
        dxgi::R32_UINT => Some(2),
        dxgi::R16_TYPELESS if typeless.0 => Some(1),
        dxgi::R32_TYPELESS if typeless.0 => Some(2),
        _ => None,
    }
}

/// `VICTORY_RT_TYPELESS_INDEX=1` (off by default; anything else is off):
/// read the console's typeless index formats by their width, `R16_TYPELESS`
/// (53) as u16 and `R32_TYPELESS` (39) as u32. Off, Metal is not given those
/// geometries (they stay empty, as before). On, a typeless geometry must also
/// name at least one whole triangle and an index address aligned to its
/// index size; the bridge then checks the index window's extent and offset
/// alignment as for `R16_UINT`/`R32_UINT`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TypelessIndex(pub bool);

impl TypelessIndex {
    pub fn parse(value: Option<&str>) -> Self {
        Self(value == Some("1"))
    }

    pub fn from_env() -> Self {
        static MODE: OnceLock<TypelessIndex> = OnceLock::new();
        *MODE.get_or_init(|| {
            Self::parse(std::env::var("VICTORY_RT_TYPELESS_INDEX").ok().as_deref())
        })
    }

    /// Whether `t`'s typeless indices are well formed: a non-zero count of
    /// whole triangles at an address aligned to the index size. Other
    /// formats are not judged here (their behavior is unchanged).
    fn admits(t: &Triangles, index: u16) -> bool {
        if !matches!(t.index_format, dxgi::R16_TYPELESS | dxgi::R32_TYPELESS) {
            return true;
        }
        let size = if index == 1 { 2 } else { 4 };
        t.index_count != 0
            && t.index_count.is_multiple_of(3)
            && t.index_va != 0
            && t.index_va.is_multiple_of(size)
    }
}

// ---------------------------------------------------------------------------
// Copies of C1 (owned by Track 1, `native/victorymetal/src/rt.h`)
// ---------------------------------------------------------------------------

/// `enum vm_rt_kind`.
pub mod as_kind {
    pub const BLAS_TRIANGLES: u16 = 1;
    pub const BLAS_BOXES: u16 = 2;
    pub const TLAS_INDIRECT: u16 = 3;
}

/// `enum vm_rt_usage`.
pub mod usage {
    pub const REFIT: u16 = 1;
    pub const FAST_BUILD: u16 = 2;
    pub const FAST_TRACE: u16 = 4;
}

/// `enum vm_rt_op_type`.
pub mod op_type {
    pub const BUILD_BLAS: u16 = 1;
    pub const REFIT_BLAS: u16 = 2;
    pub const BUILD_TLAS: u16 = 3;
    pub const REFIT_TLAS: u16 = 4;
    pub const COPY: u16 = 5;
    pub const COPY_COMPACT: u16 = 6;
    pub const WRITE_COMPACTED_SIZE: u16 = 7;
    pub const SPLIT: u16 = 8;
}

/// Metal usage bits for a build's D3D12 flags (Fable §5.4). Top levels are
/// always fast to build: they are rebuilt every frame. `PERFORM_UPDATE` is
/// not a usage but an operation.
pub fn usage_bits(kind: Kind, flags: u32) -> u16 {
    let mut bits = 0;
    if flags & build_flags::ALLOW_UPDATE != 0 {
        bits |= usage::REFIT;
    }
    if flags & build_flags::PREFER_FAST_BUILD != 0 || kind == Kind::Top {
        bits |= usage::FAST_BUILD;
    }
    if flags & build_flags::PREFER_FAST_TRACE != 0 {
        bits |= usage::FAST_TRACE;
    }
    bits
}

// ---------------------------------------------------------------------------
// What the builder is asked to do
// ---------------------------------------------------------------------------

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Top,
    Bottom,
}

impl Kind {
    pub fn from_d3d12(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Top),
            1 => Some(Self::Bottom),
            _ => None,
        }
    }
}

/// `D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC`, addresses as given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Triangles {
    pub transform_va: u64,
    pub index_format: u32,
    pub vertex_format: u32,
    pub index_count: u32,
    pub vertex_count: u32,
    pub index_va: u64,
    pub vertex_va: u64,
    pub vertex_stride: u64,
}

impl Triangles {
    pub fn triangle_count(&self) -> u32 {
        if self.index_format == dxgi::UNKNOWN {
            self.vertex_count / 3
        } else {
            self.index_count / 3
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Triangles(Triangles),
    /// Procedural boxes: the title's trace programs do not read them
    /// (`bvh.rs`, kind 7); kept as an empty geometry so ids stay in order.
    Aabbs {
        count: u64,
        va: u64,
        stride: u64,
    },
    /// A geometry type the D3D12 headers do not name: the title's code.
    Unknown(u32),
    /// What a recorded geometry becomes when a vertex, index or transform
    /// address has no title window or is misaligned: kept empty so the ids
    /// stay.
    Unwindowed,
}

/// Why a geometry is not given to Metal (the first reason that holds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skip {
    /// Procedural boxes.
    Boxes,
    /// A geometry type the D3D12 headers do not name ([`Shape::Unknown`]).
    Type(u32),
    /// Dropped at record ([`Shape::Unwindowed`]).
    Unwindowed,
    /// A DXGI vertex format Metal is not given.
    VertexFormat(u32),
    /// A taken vertex format with a stride Metal is not given: the title's
    /// raw stride. See [`GeometryDesc::classify`].
    VertexStride(u64),
    /// A DXGI index format Metal is not given.
    IndexFormat(u32),
}

/// One `D3D12_RAYTRACING_GEOMETRY_DESC`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub flags: u32,
    pub shape: Shape,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Inputs {
    /// A bottom level's geometry descriptors, in order (the order is C5's
    /// `geometry_id`, empty ones included).
    Geometry(Vec<Geometry>),
    /// A top level's instance descriptors: `count` of them at `va`, or
    /// `count` pointers to them there.
    Instances { va: u64, pointers: bool, count: u32 },
}

impl Inputs {
    pub fn kind(&self) -> Kind {
        match self {
            Self::Geometry(_) => Kind::Bottom,
            Self::Instances { .. } => Kind::Top,
        }
    }

    /// The `N` of the prebuild formula: triangles or instances. Saturates:
    /// box counts are the title's u64s, and this runs inside its hooks.
    pub fn elements(&self) -> u64 {
        match self {
            Self::Geometry(geometry) => geometry
                .iter()
                .map(|g| match g.shape {
                    Shape::Triangles(t) => u64::from(t.triangle_count()),
                    Shape::Aabbs { count, .. } => count,
                    Shape::Unknown(_) | Shape::Unwindowed => 0,
                })
                .fold(0, u64::saturating_add),
            Self::Instances { count, .. } => u64::from(*count),
        }
    }

    /// [`Inputs::elements`] as the u32 the header and stub carry.
    pub fn elements_u32(&self) -> u32 {
        u32::try_from(self.elements()).unwrap_or(u32::MAX)
    }
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Postbuild {
    pub dest: u64,
    pub info: u32,
}

/// One build, from `BuildRaytracingAccelerationStructureBatched2X` or
/// (with `rehydrate`) `RehydrateRaytracingAccelerationStructureBatched2X`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Build {
    pub dest: u64,
    pub source: u64,
    pub scratch: u64,
    pub flags: u32,
    pub inputs: Inputs,
    pub postbuild: Vec<Postbuild>,
    pub rehydrate: bool,
}

impl Build {
    pub fn kind(&self) -> Kind {
        self.inputs.kind()
    }

    /// A refit of `source` (or of `dest` itself) rather than a build.
    pub fn is_update(&self) -> bool {
        self.flags & build_flags::PERFORM_UPDATE != 0
    }
}

/// `CopyRaytracingAccelerationStructure`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copy {
    pub dst: u64,
    pub src: u64,
    pub mode: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    Build(Build),
    Copy(Copy),
}

// ---------------------------------------------------------------------------
// The recording seam
// ---------------------------------------------------------------------------

/// Takes one builder call's commands for the title list `list` and records
/// them in command order. Returns true only if it took all of them; false
/// leaves the call to the DLL.
pub type Recorder = fn(list: usize, commands: Vec<Command>) -> bool;

static RECORDER: OnceLock<Recorder> = OnceLock::new();

/// Installs the backend's recorder (M1 step 2c), before title entry.
pub fn register_recorder(recorder: Recorder) -> Result<(), Recorder> {
    RECORDER.set(recorder)
}

/// Records one builder call's builds on `list`; false when nothing takes
/// them (no recorder, or the recorder refused the list).
pub fn record_build(list: usize, builds: Vec<Build>) -> bool {
    record(list, builds.into_iter().map(Command::Build).collect())
}

/// Records a copy on `list`, as [`record_build`].
pub fn record_copy(list: usize, copy: Copy) -> bool {
    record(list, vec![Command::Copy(copy)])
}

fn record(list: usize, commands: Vec<Command>) -> bool {
    RECORDER
        .get()
        .is_some_and(|recorder| recorder(list, commands))
}

// ---------------------------------------------------------------------------
// C3: what title memory holds at a structure's address
// ---------------------------------------------------------------------------

/// Low half of header dword 0. Its high half holds the structure marks.
pub const HEADER_VERSION: u32 = 6;
pub const MARK_BLAS: u32 = 0x8000;
pub const MARK_COMPACTED: u32 = 0x4;
pub const MARK_REHYDRATED: u32 = 0x2;
/// `dword3`: the number of elements (triangles or instances).
pub const HEADER_ELEMENTS: usize = 0x0c;
/// `dword12`: the root node pointer trace programs read at `[base + 48]`.
pub const HEADER_ROOT: usize = 0x30;
pub const STUB: usize = 0x40;
/// 'VRT1': names our stub, and is the canary for reused memory.
pub const MAGIC: u32 = 0x3154_5256;
/// The slot of a top level (1..=8; 0 is a bottom level or the empty
/// structure; [`SLOT_OUT_OF_RANGE`] a top level without a slot). The only
/// field a lifted program reads.
pub const STUB_SLOT: usize = 0x44;
/// A top level that found every slot taken: past the lifter's 1..=8, so a
/// lifted program walks the image's empty root (a console miss) instead of
/// taking it for a bottom level.
pub const SLOT_OUT_OF_RANGE: u32 = 0xffff_ffff;
pub const STUB_RESOURCE_ID: usize = 0x48;
pub const STUB_GENERATION: usize = 0x50;
pub const STUB_INSTANCES: usize = 0x54;
/// An empty 32-bit box node: four absent children.
pub const EMPTY_ROOT: usize = 0x100;
/// `(EMPTY_ROOT >> 3) | 5`: a 32-bit box at `EMPTY_ROOT`.
pub const ROOT_POINTER: u32 = 0x25;
pub const BOX_NODE_BYTES: usize = 128;
/// Instance node `i` (RDNA2 layout) at `INSTANCE_BASE + INSTANCE_STRIDE * i`.
pub const INSTANCE_BASE: usize = 0x180;
pub const INSTANCE_STRIDE: usize = 128;
pub const INSTANCE_FLAGS_OFFSET: usize = 52;

// The walker reads these fields directly from the host's C3 image and C4 heap.
const _: () = {
    use victory_shader::{emit, rays::abi};
    assert!(USER_RT_BASE == emit::USER_RT_BASE);
    assert!(TLAS_SLOTS == abi::TOP_SLOTS as usize);
    assert!(STUB == abi::STUB as usize && MAGIC == abi::STUB_MAGIC);
    assert!(STUB_SLOT == abi::STUB_SLOT as usize);
    assert!(EMPTY_ROOT == abi::IMAGE_ROOT as usize && ROOT_POINTER == abi::ROOT_POINTER);
    assert!(INSTANCE_BASE == abi::INSTANCE_BASE as usize && INSTANCE_STRIDE == abi::INSTANCE_STRIDE as usize);
    assert!(INSTANCE_FLAGS_OFFSET == abi::INSTANCE_FLAGS_OFFSET as usize);
    assert!(instance_flags::TRIANGLE_FRONT_COUNTERCLOCKWISE << 24 == abi::INSTANCE_FRONT_CCW);
};
/// Top-level slots 1..=TLAS_SLOTS.
pub const TLAS_SLOTS: usize = 8;
/// C4 (owned by Track 3, `victory-shader/src/emit/shader.rs`): the heap
/// entry of slot 0; slots 0..=8 follow it.
pub const USER_RT_BASE: u32 = 0x122;
/// The size of one `IRRaytracingAccelerationStructureGPUHeader` (C4).
pub const SLOT_HEADER_BYTES: usize = 64;
/// Absent child, as the instruction returns for a missed box.
pub const NONE: u32 = 0xffff_ffff;

/// Bytes of title memory the C3 image covers, in whole 64-byte nodes.
/// A BLAS has one flag byte per geometry, including empty geometries.
pub fn image_len(kind: Kind, count: u32) -> u64 {
    match kind {
        Kind::Bottom => INSTANCE_BASE as u64 + u64::from(count).next_multiple_of(64),
        Kind::Top => INSTANCE_BASE as u64 + INSTANCE_STRIDE as u64 * u64::from(count),
    }
}

/// The console builder's result size for `elements` triangles or
/// instances (xcl `HANDOFF.md`): 256 header bytes, the leaves (64 bytes a
/// triangle, 128 an instance), `max(N − 1, 1)` box nodes of 128 bytes, and
/// 4 parent-table bytes per 64 node bytes, rounded up to 1 KiB. Saturates
/// (at the largest multiple of 1 KiB) rather than wrap on a title's count.
pub fn prebuild_size(kind: Kind, elements: u64) -> u64 {
    let leaf: u64 = match kind {
        Kind::Bottom => 64,
        Kind::Top => 128,
    };
    let nodes = elements
        .saturating_mul(leaf)
        .saturating_add(elements.saturating_sub(1).max(1).saturating_mul(128));
    256u64
        .saturating_add(nodes)
        .saturating_add(nodes.div_ceil(64).saturating_mul(4))
        .checked_next_multiple_of(1024)
        .unwrap_or(!1023)
}

/// The compacted size a postbuild query answers: the smallest buffer the
/// title may then give a compacting copy of the structure.
pub fn compacted_size(kind: Kind, elements: u64, compact: Compact) -> u64 {
    match compact {
        Compact::Min => 1024,
        Compact::Max => prebuild_size(kind, elements),
    }
}

/// What a postbuild query of `info` writes for a structure of `kind` with
/// `elements`; `None` for the types the builder skips.
pub fn postbuild_answer(info: u32, kind: Kind, elements: u64, compact: Compact) -> Option<Vec<u8>> {
    postbuild_with_size(info, kind, elements, compacted_size(kind, elements, compact))
}

/// The bytes a postbuild query of `info` writes: the D3D12 struct's width
/// (8 for a size, 16 for serialization); `None` for the types the builder
/// skips.
pub fn postbuild_width(info: u32) -> Option<u64> {
    match info {
        postbuild_info::COMPACTED_SIZE | postbuild_info::CURRENT_SIZE => Some(8),
        postbuild_info::SERIALIZATION => Some(16),
        _ => None,
    }
}

/// The most title bytes a build of `inputs` writes at its destination: its
/// C3 image, or only the header when that image outgrows the prebuild size
/// (the build is deferred with no flags). An in-place rehydrate of a
/// compacted structure holds no more than this.
pub fn image_extent(inputs: &Inputs) -> u64 {
    let image = match inputs {
        Inputs::Geometry(g) => image_len(Kind::Bottom, u32::try_from(g.len()).unwrap_or(u32::MAX)),
        Inputs::Instances { count, .. } => image_len(Kind::Top, *count),
    };
    if image <= prebuild_size(inputs.kind(), inputs.elements()) {
        image
    } else {
        INSTANCE_BASE as u64
    }
}

pub(crate) fn postbuild_with_size(info: u32, kind: Kind, elements: u64, size: u64) -> Option<Vec<u8>> {
    match info {
        postbuild_info::COMPACTED_SIZE | postbuild_info::CURRENT_SIZE => {
            Some(size.to_le_bytes().to_vec())
        }
        postbuild_info::SERIALIZATION => {
            let pointers = if kind == Kind::Top { elements } else { 0 };
            let mut out = prebuild_size(kind, elements).to_le_bytes().to_vec();
            out.extend_from_slice(&pointers.to_le_bytes());
            Some(out)
        }
        _ => None,
    }
}

/// The stub fields of one structure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stub {
    pub slot: u32,
    pub resource_id: u64,
    pub generation: u32,
    pub instances: u32,
    pub elements: u32,
}

fn put32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn get32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

fn get64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
}

/// The empty box node: four absent children, boxes whose minimum x is NaN
/// (switched off, `bvh.rs`), so it is missed whatever the ray.
pub fn empty_box() -> [u8; BOX_NODE_BYTES] {
    let mut node = [0u8; BOX_NODE_BYTES];
    for child in 0..4 {
        put32(&mut node, 4 * child, NONE);
    }
    for float in 0..24 {
        put32(&mut node, 16 + 4 * float, f32::NAN.to_bits());
    }
    node
}

/// Header, stub and empty root: the first `INSTANCE_BASE` bytes of every
/// structure's image.
pub fn header_image(stub: &Stub) -> [u8; INSTANCE_BASE] {
    image_header(stub, 0, INSTANCE_BASE)
}

fn image_header(stub: &Stub, marks: u32, len: usize) -> [u8; INSTANCE_BASE] {
    let mut image = [0u8; INSTANCE_BASE];
    let marks = marks | if stub.slot == 0 { MARK_BLAS } else { 0 };
    put32(&mut image, 0, HEADER_VERSION | marks << 16);
    put32(&mut image, 4, (len / 64 - 1) as u32);
    put32(&mut image, 13 * 4, INSTANCE_BASE as u32);
    // The BLAS restart reads dw14 + 4 * ((node >> 3) - (dw13 >> 6)).
    // Its root/mark and triangle precede the elements by two nodes and
    // one node. Point those reads at the zero dwords just past the stub.
    if stub.slot == 0 {
        put32(&mut image, 14 * 4, 0x60);
    }
    put32(&mut image, HEADER_ELEMENTS, stub.elements);
    put32(&mut image, HEADER_ROOT, ROOT_POINTER);
    put32(&mut image, STUB, MAGIC);
    put32(&mut image, STUB_SLOT, stub.slot);
    put64(&mut image, STUB_RESOURCE_ID, stub.resource_id);
    put32(&mut image, STUB_GENERATION, stub.generation);
    put32(&mut image, STUB_INSTANCES, stub.instances);
    image[EMPTY_ROOT..EMPTY_ROOT + BOX_NODE_BYTES].copy_from_slice(&empty_box());
    image
}

/// A BLAS's geometry flags or a TLAS's instance nodes follow its empty root.
/// Dword 1 names the last 64-byte node (the console decodes (dw1 + 1) * 64).
#[cfg(any(windows, test))]
pub(crate) fn structure_image(stub: &Stub, marks: u32, payload: &[u8]) -> Vec<u8> {
    let len = INSTANCE_BASE + payload.len().next_multiple_of(64);
    let mut bytes = Vec::with_capacity(len);
    bytes.extend_from_slice(&image_header(stub, marks, len));
    bytes.extend_from_slice(payload);
    bytes.resize(len, 0);
    bytes
}

#[cfg(any(windows, test))]
impl Inputs {
    /// Preserve the entire BLAS flags table across a compacting copy. A
    /// build with more empty geometries than fit in prebuild is deferred.
    pub(crate) fn compact_room(&self, prebuild: u64, compact: Compact) -> u64 {
        if compact == Compact::Max {
            return prebuild;
        }
        match self {
            Self::Geometry(g) => image_len(Kind::Bottom, g.len() as u32)
                .next_multiple_of(1024)
                .min(prebuild),
            Self::Instances { .. } => 1024,
        }
    }
}

/// Reads a stub back from title memory bytes (at least `INSTANCE_BASE`).
pub fn read_stub(image: &[u8]) -> Option<Stub> {
    (image.len() >= INSTANCE_BASE && get32(image, STUB) == MAGIC).then(|| Stub {
        slot: get32(image, STUB_SLOT),
        resource_id: get64(image, STUB_RESOURCE_ID),
        generation: get32(image, STUB_GENERATION),
        instances: get32(image, STUB_INSTANCES),
        elements: get32(image, HEADER_ELEMENTS),
    })
}

// ---------------------------------------------------------------------------
// Instances (C5)
// ---------------------------------------------------------------------------

pub const INSTANCE_DESC_BYTES: usize = 64;
pub const METAL_INSTANCE_BYTES: usize = 72;

/// `D3D12_RAYTRACING_INSTANCE_DESC`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InstanceDesc {
    /// Object to world, three rows of four.
    pub transform: [[f32; 4]; 3],
    pub instance_id: u32,
    pub mask: u8,
    pub contribution: u32,
    pub flags: u8,
    pub blas: u64,
}

impl InstanceDesc {
    pub fn parse(bytes: &[u8; INSTANCE_DESC_BYTES]) -> Self {
        let transform = std::array::from_fn(|r| {
            std::array::from_fn(|c| f32::from_bits(get32(bytes, 16 * r + 4 * c)))
        });
        let id = get32(bytes, 48);
        let contribution = get32(bytes, 52);
        Self {
            transform,
            instance_id: id & 0x00ff_ffff,
            mask: (id >> 24) as u8,
            contribution: contribution & 0x00ff_ffff,
            flags: (contribution >> 24) as u8,
            blas: get64(bytes, 56),
        }
    }

    pub fn to_bytes(&self) -> [u8; INSTANCE_DESC_BYTES] {
        let mut out = [0u8; INSTANCE_DESC_BYTES];
        for r in 0..3 {
            for c in 0..4 {
                put32(&mut out, 16 * r + 4 * c, self.transform[r][c].to_bits());
            }
        }
        put32(
            &mut out,
            48,
            self.instance_id & 0x00ff_ffff | u32::from(self.mask) << 24,
        );
        put32(
            &mut out,
            52,
            self.contribution & 0x00ff_ffff | u32::from(self.flags) << 24,
        );
        put64(&mut out, 56, self.blas);
        out
    }
}

/// Instances given mask 0 for a NaN or infinite transform ([`masked_if_not_finite`]), lifetime.
static INSTANCE_NONFINITE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Instances whose finite transform holds a value past [`HUGE_TRANSFORM`] (counted only).
static INSTANCE_HUGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A transform element past this, in either sign, is counted as huge
/// ([`instance_huge`]): no world of the title's reaches it.
pub const HUGE_TRANSFORM: f32 = 1.0e6;

/// The identity 3x4 a masked instance takes in place of its transform.
pub const IDENTITY_3X4: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

/// `rt_instance_huge`: finite instance transforms past [`HUGE_TRANSFORM`] seen so far (kept as they are).
pub fn instance_huge() -> u64 {
    INSTANCE_HUGE.load(std::sync::atomic::Ordering::Relaxed)
}

/// `rt_instance_nonfinite`: instances [`masked_if_not_finite`] masked so far.
pub fn instance_nonfinite() -> u64 {
    INSTANCE_NONFINITE.load(std::sync::atomic::Ordering::Relaxed)
}

/// `desc`, with mask 0 and the identity transform when its transform holds
/// a NaN or an infinity: no ray can then reach the instance, in Metal's
/// descriptor or the title's node, and Metal's build and refit (which read
/// the transform whatever the mask) see no NaN (counted,
/// [`instance_nonfinite`]). A finite transform past [`HUGE_TRANSFORM`] is
/// only counted ([`instance_huge`]). A guard of the native top level,
/// whatever else is on.
pub fn masked_if_not_finite(desc: &InstanceDesc) -> InstanceDesc {
    if desc.transform.iter().flatten().all(|v| v.is_finite()) {
        if desc.transform.iter().flatten().any(|v| v.abs() > HUGE_TRANSFORM) {
            INSTANCE_HUGE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        return *desc;
    }
    INSTANCE_NONFINITE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // Metal's build and refit read the transform whatever the mask.
    InstanceDesc { mask: 0, transform: IDENTITY_3X4, ..*desc }
}

/// The inverse of an affine 3x4 (rows of `[R | t]`): `[R⁻¹ | −R⁻¹t]`; zero
/// for a singular one.
pub fn inverse_3x4(m: &[[f32; 4]; 3]) -> [[f32; 4]; 3] {
    let r = |i: usize, j: usize| f64::from(m[i][j]);
    let cof = |i: usize, j: usize| {
        let (a, b) = ((i + 1) % 3, (i + 2) % 3);
        let (c, d) = ((j + 1) % 3, (j + 2) % 3);
        r(a, c) * r(b, d) - r(a, d) * r(b, c)
    };
    let det = r(0, 0) * cof(0, 0) + r(0, 1) * cof(0, 1) + r(0, 2) * cof(0, 2);
    if det == 0.0 || !det.is_finite() {
        return [[0.0; 4]; 3];
    }
    // The inverse is the transposed cofactor matrix over the determinant.
    let inv: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| cof(j, i) / det));
    std::array::from_fn(|i| {
        let t = -(inv[i][0] * r(0, 3) + inv[i][1] * r(1, 3) + inv[i][2] * r(2, 3));
        [
            inv[i][0] as f32,
            inv[i][1] as f32,
            inv[i][2] as f32,
            t as f32,
        ]
    })
}

/// Where element `(r, c)` of a world-to-object 3x4 (rows of `[R⁻¹ | T]`)
/// lies in an instance node, as the console builder writes it
/// (`LoadInstances`): the translation column first, `T` at +64, +68, +72,
/// then `R⁻¹` row by row at +76, +88, +100. The title computes
/// `o'x = [+64] + [+76]·ox + [+80]·oy + [+84]·oz`, `y` from +68 and +88..,
/// `z` from +72 and +100...
pub const fn node_w2o_offset(r: usize, c: usize) -> usize {
    if c == 3 { 64 + 4 * r } else { 76 + 12 * r + 4 * c }
}

/// An instance node's world-to-object 3x4 ([`node_w2o_offset`]).
pub fn node_w2o(node: &[u8]) -> [[f32; 4]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| f32::from_bits(get32(node, node_w2o_offset(r, c)))))
}

/// The RDNA2 instance node the title's candidate handler reads (C3):
/// +48 id | mask<<24, +52 contribution | flags<<24, +56 the root pointer
/// and +60 the base>>8 of the bottom level (`blas_base`: its stub, whose
/// root is empty), +64..+112 world to object ([`node_w2o_offset`]).
/// +0..+48 is not read by any of the 64 trace programs (M0 census) and
/// stays zero.
pub fn instance_node(desc: &InstanceDesc, blas_base: u64) -> [u8; INSTANCE_STRIDE] {
    let mut node = [0u8; INSTANCE_STRIDE];
    put32(
        &mut node,
        48,
        desc.instance_id & 0x00ff_ffff | u32::from(desc.mask) << 24,
    );
    put32(
        &mut node,
        INSTANCE_FLAGS_OFFSET,
        desc.contribution & 0x00ff_ffff | u32::from(desc.flags) << 24,
    );
    put32(&mut node, 56, ROOT_POINTER);
    put32(&mut node, 60, (blas_base >> 8) as u32);
    let w2o = inverse_3x4(&desc.transform);
    for r in 0..3 {
        for c in 0..4 {
            put32(&mut node, node_w2o_offset(r, c), w2o[r][c].to_bits());
        }
    }
    node
}

/// `MTLIndirectAccelerationStructureInstanceDescriptor` with row-major
/// transforms (C2's `IndirectInstance`, 72 bytes): the title's matrix,
/// options, mask (0 while the bottom level is not built), no intersection
/// function table, `user_id` = InstanceID, the bottom level's resource id.
pub fn metal_instance(desc: &InstanceDesc, resource_id: Option<u64>) -> [u8; METAL_INSTANCE_BYTES] {
    let mut out = [0u8; METAL_INSTANCE_BYTES];
    for r in 0..3 {
        for c in 0..4 {
            put32(&mut out, 16 * r + 4 * c, desc.transform[r][c].to_bits());
        }
    }
    // Metal uses guest winding for hardware culling. The lifted query
    // removes that winding adjustment when reporting raw facing to the title.
    let options = u32::from(desc.flags)
        & (instance_flags::TRIANGLE_CULL_DISABLE
            | instance_flags::TRIANGLE_FRONT_COUNTERCLOCKWISE
            | instance_flags::FORCE_OPAQUE
            | instance_flags::FORCE_NON_OPAQUE);
    put32(&mut out, 48, options);
    put32(
        &mut out,
        52,
        resource_id.map_or(0, |_| u32::from(desc.mask)),
    );
    put32(&mut out, 60, desc.instance_id);
    put64(&mut out, 64, resource_id.unwrap_or(0));
    out
}

// ---------------------------------------------------------------------------
// Host mirrors of the bridge's work (C1 semantics, title addresses)
// ---------------------------------------------------------------------------

/// One geometry of a bottom level as C1's `vm_rt_geometry` wants it, with
/// title addresses the bridge turns into buffers and offsets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GeometryDesc {
    pub vertex_va: u64,
    pub vertex_stride: u32,
    pub vertex_count: u32,
    pub vertex_format: u32,
    pub index_va: u64,
    pub index_type: u16,
    pub transform_va: u64,
    /// 0 for a geometry Metal is not given: its place keeps the ids.
    pub triangle_count: u32,
    pub opaque: bool,
    pub no_duplicate_anyhit: bool,
    /// `VICTORY_RT_XBOX_DECODE`: what the plan decodes or checks (off by
    /// default: a geometry Metal reads from the title as given).
    pub xbox: crate::rt_xbox_decode::Decode,
}

impl GeometryDesc {
    /// The bridge's form of `geometry`; empty (and false) for what Metal
    /// does not build: boxes, unknown types and vertex or index formats.
    pub fn from_geometry(geometry: &Geometry) -> (Self, bool) {
        let (desc, skip) = Self::classify_xbox(
            geometry,
            extra_vertex_formats(),
            TypelessIndex::from_env(),
            crate::rt_xbox_decode::enabled(),
        );
        (desc, skip.is_none())
    }

    /// [`Self::from_geometry`] with the typeless index mapping given and
    /// `VICTORY_RT_XBOX_DECODE` off.
    pub fn from_geometry_with(geometry: &Geometry, typeless: TypelessIndex) -> (Self, bool) {
        let (desc, skip) = Self::classify_with(geometry, extra_vertex_formats(), typeless);
        (desc, skip.is_none())
    }

    /// [`GeometryDesc::from_geometry`] with the reason it is skipped;
    /// `extra`: [`extra_vertex_format`] is taken too.
    pub fn classify(geometry: &Geometry, extra: bool) -> (Self, Option<Skip>) {
        Self::classify_with(geometry, extra, TypelessIndex::from_env())
    }

    /// [`GeometryDesc::classify`] with the typeless index mapping given
    /// (`VICTORY_RT_XBOX_DECODE` off: [`Self::classify_xbox`] takes it).
    pub fn classify_with(geometry: &Geometry, extra: bool, typeless: TypelessIndex) -> (Self, Option<Skip>) {
        Self::classify_parts(geometry, extra, typeless)
    }

    /// [`GeometryDesc::classify_with`] with `VICTORY_RT_XBOX_DECODE` given.
    /// On, a triangle geometry is classified as the console builder reads
    /// it ([`crate::rt_xbox_decode`]): the step without its flag (`raw &
    /// 0x7fff`), format 16 as the Float3s it decodes to (stride 12) and
    /// format 53 as the u16 triples it expands to (at `IB & !3`), whatever
    /// `extra` and `typeless` say; every indexed geometry is then checked
    /// by the plan ([`crate::rt_xbox_decode::Decode::on`]). Off, as before.
    pub fn classify_xbox(geometry: &Geometry, extra: bool, typeless: TypelessIndex, xbox: bool) -> (Self, Option<Skip>) {
        let Shape::Triangles(t) = geometry.shape else {
            return Self::classify_parts(geometry, extra, typeless);
        };
        if !xbox {
            return Self::classify_parts(geometry, extra, typeless);
        }
        use crate::rt_xbox_decode::{Decode, Indices, split_stride};
        let (stride, flip) = split_stride(t.vertex_stride);
        let q16 = t.vertex_format == dxgi::R32G32_FLOAT;
        let meshlet = t.index_format == dxgi::R16_TYPELESS;
        let seen = Triangles {
            vertex_format: if q16 { dxgi::R32G32B32_FLOAT } else { t.vertex_format },
            vertex_stride: if q16 {
                12
            } else if flip {
                u64::from(stride)
            } else {
                t.vertex_stride
            },
            index_format: if meshlet { dxgi::R16_UINT } else { t.index_format },
            index_va: if meshlet { t.index_va & !3 } else { t.index_va },
            ..t
        };
        let (mut desc, skip) = Self::classify_parts(&Geometry { flags: geometry.flags, shape: Shape::Triangles(seen) }, extra, typeless);
        if skip.is_some() {
            return (desc, skip);
        }
        let indices = match desc.index_type {
            0 => Indices::None,
            _ if meshlet => Indices::Meshlet,
            1 => Indices::U16,
            _ => Indices::U32,
        };
        if !(q16 || meshlet || flip || indices != Indices::None) {
            // Nothing for the decoder: as with the switch off.
            return (desc, None);
        }
        desc.xbox = Decode {
            on: true,
            q16,
            indices,
            raw_stride: t.vertex_stride as u32,
            vertex_format: t.vertex_format,
            index_format: t.index_format,
            staged_vertex: None,
            staged_index: None,
        };
        (desc, None)
    }

    /// What a geometry the decoder refused becomes: empty, its flags kept
    /// (as a skipped one), so the ids after it stay.
    pub fn emptied(&self) -> Self {
        Self { opaque: self.opaque, no_duplicate_anyhit: self.no_duplicate_anyhit, ..Self::default() }
    }

    /// The classification as it was before `VICTORY_RT_XBOX_DECODE`.
    fn classify_parts(geometry: &Geometry, extra: bool, typeless: TypelessIndex) -> (Self, Option<Skip>) {
        let flags = |mut d: Self| {
            d.opaque = geometry.flags & geometry_flags::OPAQUE != 0;
            d.no_duplicate_anyhit =
                geometry.flags & geometry_flags::NO_DUPLICATE_ANYHIT_INVOCATION != 0;
            d
        };
        let skipped = |skip| (flags(Self::default()), Some(skip));
        let t = match geometry.shape {
            Shape::Triangles(t) => t,
            Shape::Aabbs { .. } => return skipped(Skip::Boxes),
            Shape::Unwindowed => return skipped(Skip::Unwindowed),
            Shape::Unknown(kind) => return skipped(Skip::Type(kind)),
        };
        let base = vertex_format(t.vertex_format);
        let format = base.or_else(|| extra.then(|| extra_vertex_format(t.vertex_format)).flatten());
        let Some(format) = format else {
            return skipped(Skip::VertexFormat(t.vertex_format));
        };
        // DXR reads the stride's low 32 bits, and a 0 there makes every
        // vertex vertex 0: Metal cannot say that (its 0 is the packed size),
        // so it is skipped. Only a literal 0 with a base format stays the
        // packed size it has always been read as. Metal refuses a stride
        // below the vertex ("Vertex stride (4) must be at least 8 bytes"):
        // checked for the extra formats and for strides with high bits set;
        // a literal 32-bit stride with a base format is taken as it was.
        let guest = t.vertex_stride as u32;
        let packed = t.vertex_stride == 0 && base.is_some();
        let legacy = base.is_some() && t.vertex_stride <= u64::from(u32::MAX);
        let layout = (guest != 0 || packed)
            .then(|| Self::vertex_layout(format, guest))
            .flatten()
            .filter(|&(stride, width)| legacy || stride >= width);
        let Some((stride, _)) = layout else {
            return skipped(Skip::VertexStride(t.vertex_stride));
        };
        let index = index_type_with(t.index_format, typeless).filter(|&index| TypelessIndex::admits(&t, index));
        let Some(index) = index else {
            return skipped(Skip::IndexFormat(t.index_format));
        };
        (
            flags(Self {
                vertex_va: t.vertex_va,
                vertex_stride: stride,
                vertex_count: t.vertex_count,
                vertex_format: format,
                index_va: if index == 0 { 0 } else { t.index_va },
                index_type: index,
                transform_va: t.transform_va,
                triangle_count: t.triangle_count(),
                ..Self::default()
            }),
            None,
        )
    }

    /// Metal's `(stride, packed size)` for `format` at `stride`, `None` for
    /// one that splits a scalar. Metal reads three components, including
    /// for the guest's four-component half formats, or two for the
    /// two-component ones (Z = 0). A zero Metal stride is the packed size.
    fn vertex_layout(format: u32, stride: u32) -> Option<(u32, u32)> {
        let (component, components) = match format {
            mtl_format::FLOAT3 => (4, 3),
            mtl_format::HALF3 | mtl_format::SHORT3_NORMALIZED => (2, 3),
            mtl_format::FLOAT2 => (4, 2),
            mtl_format::HALF2 | mtl_format::SHORT2_NORMALIZED => (2, 2),
            _ => return None,
        };
        let width = component * components;
        let stride = if stride == 0 { width } else { stride };
        stride.is_multiple_of(component).then_some((stride, width))
    }

    /// The last vertex only needs its position bytes, even for interleaved attributes.
    #[cfg(any(windows, test))]
    pub(crate) fn vertex_bytes(&self) -> Option<u64> {
        self.vertex_bytes_for(self.vertex_count)
    }

    /// [`Self::vertex_bytes`] of `count` vertices (`None` for none).
    pub fn vertex_bytes_for(&self, count: u32) -> Option<u64> {
        let (stride, width) = Self::vertex_layout(self.vertex_format, self.vertex_stride)?;
        Some(u64::from(count.checked_sub(1)?) * u64::from(stride) + u64::from(width))
    }

    /// What makes two builds fit the same Metal object: everything but the
    /// addresses.
    pub fn shape_key(&self) -> (u32, u32, u16, bool, u32) {
        (
            self.vertex_format,
            self.vertex_stride,
            self.index_type,
            self.transform_va != 0,
            self.triangle_count,
        )
    }
}

/// Handle of a retained `id<MTLAccelerationStructure>` (C1 `obj_handle_t`).
pub type ObjectHandle = u64;

/// One item of a prepare call (C1 `vm_rt_prepare_item`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Prepare {
    /// [`as_kind`].
    pub kind: u16,
    pub usage: u16,
    /// Bottom: geometries; top: the most instances it will hold.
    pub count: u32,
    pub geometries: Vec<GeometryDesc>,
    pub made: Option<Prepared>,
}

/// What a prepare call made for one item.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Prepared {
    pub object: ObjectHandle,
    pub resource_id: u64,
    pub size: u64,
    pub build_scratch: u64,
    pub refit_scratch: u64,
    pub heap_size: u64,
}

/// One acceleration-structure operation (C1 `vm_rt_op`), on objects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    BuildBlas {
        dst: ObjectHandle,
        usage: u16,
        geometries: Vec<GeometryDesc>,
        scratch: u64,
        /// Which RT scratch buffer `scratch` is in ([`Op::scratch_slot`]).
        scratch_slot: u8,
    },
    /// `src` 0: in place.
    RefitBlas {
        dst: ObjectHandle,
        src: ObjectHandle,
        geometries: Vec<GeometryDesc>,
        scratch: u64,
        scratch_slot: u8,
    },
    /// `count` 72-byte instances at staging offset `instances`, the u32
    /// count at staging offset `count_at`. `refit`: a refit in place of
    /// `dst`'s last build, whose instances differed in their transforms
    /// only (`VICTORY_METAL_RT_FAST_AS`; `scratch` is refit scratch then).
    BuildTlas {
        dst: ObjectHandle,
        usage: u16,
        instances: u64,
        count: u32,
        count_at: u64,
        scratch: u64,
        scratch_slot: u8,
        refit: bool,
    },
    /// Bottom levels done: fence, new encoder (Metal wants them finished
    /// before a top level reads them).
    Split,
}

impl Op {
    pub fn code(&self) -> u16 {
        match self {
            Self::BuildBlas { .. } => op_type::BUILD_BLAS,
            Self::RefitBlas { .. } => op_type::REFIT_BLAS,
            Self::BuildTlas { refit: false, .. } => op_type::BUILD_TLAS,
            Self::BuildTlas { refit: true, .. } => op_type::REFIT_TLAS,
            Self::Split => op_type::SPLIT,
        }
    }

    pub fn is_bottom(&self) -> bool {
        matches!(self, Self::BuildBlas { .. } | Self::RefitBlas { .. })
    }

    /// The scratch buffer a build or refit uses (`VICTORY_RT_SCRATCH_SLOTS`:
    /// op `j` of a run between splits uses slot `j % N`); `None` for a split.
    pub fn scratch_slot(&self) -> Option<u8> {
        match *self {
            Self::BuildBlas { scratch_slot, .. }
            | Self::RefitBlas { scratch_slot, .. }
            | Self::BuildTlas { scratch_slot, .. } => Some(scratch_slot),
            Self::Split => None,
        }
    }
}

/// The Metal side of native ray tracing (C2 through Track 1's
/// `victory_metal::accel`, M1 step 2c). Each call is one bridge crossing.
pub trait RtBridge {
    /// Makes each item's structure on `heap` in order until the heap is
    /// full; returns how many were made (`VM_RtPrepare`).
    fn prepare(&mut self, heap: u64, items: &mut [Prepare]) -> usize;
    /// Encodes `ops` in order (`VM_EncodeAccelerationStructurePass`), after
    /// copying each `(offset, bytes)` upload into the staging ring; returns
    /// how many were encoded.
    fn encode(&mut self, ops: &[Op], uploads: &[(u64, Vec<u8>)], label: &str) -> u32;
    /// Like `encode`, with space in this command buffer's staging partition for
    /// a GPU-side copy when a remapped vertex window needs a new base.
    fn encode_with_staging(
        &mut self, ops: &[Op], uploads: &[(u64, Vec<u8>)], label: &str,
        _stage: &mut dyn FnMut(u64, u64) -> Option<u64>,
    ) -> u32 {
        self.encode(ops, uploads, label)
    }

    /// Writes `bytes` to title memory at `va` in command order. `id` names
    /// this one write (unique per device) when the bridge reports it dropped.
    fn write(&mut self, id: u64, va: u64, bytes: &[u8]);
    /// Whether a recorded destination can receive the complete image.
    /// Bridges that can write directly to title memory need no window.
    fn can_write_image(&self, _va: u64, _bytes: u64) -> bool { true }
    /// Points slot `slot`'s header (C4) at the structure `resource_id` (0:
    /// the empty one) and its `contribution[instance]` array, in command
    /// order.
    fn set_slot(&mut self, slot: u8, resource_id: u64, contributions: &[u32]);
    /// The `pad` the last encode came back with (0 for the base's encode):
    /// a `VICTORY_METAL_ASYNC_AS_ENCODE` ticket whose answer is read later.
    fn take_pad(&mut self) -> u32 { 0 }
}

// ---------------------------------------------------------------------------
// The registry: title address → native structure
// ---------------------------------------------------------------------------

/// The native structure behind one title address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeAs {
    pub kind: Kind,
    /// C3.1 payload shared with compacted aliases, in guest geometry order.
    pub(crate) geometry_flags: Arc<[u8]>,
    pub(crate) rehydrated: bool,
    /// The room advertised to the title for a compacting copy.
    pub(crate) compact_room: u64,
    /// Top level: 1..=8, or 0 when every slot is taken (traces miss).
    pub slot: u8,
    pub object: ObjectHandle,
    pub resource_id: u64,
    /// Grows with every change to the structure.
    pub generation: u32,
    /// Unique per registry for ever: every bind, rebuild and compacted
    /// alias takes a new one. Publications name it ([`Registry::mark_visible`],
    /// [`Registry::mark_lost`]), so a stub written for an entry since
    /// removed never publishes another one at the same address, even of the
    /// same generation.
    pub entry_id: u64,
    /// Top: instances the object holds. Bottom: geometries.
    pub capacity: u32,
    /// Triangles or instances of the last build.
    pub elements: u32,
    /// Title bytes our image covers from the address.
    pub extent: u64,
    pub build_scratch: u64,
    pub refit_scratch: u64,
    /// Bottom: the geometry shapes the object was made for.
    pub shape: u64,
    pub refit: bool,
    /// The object holds a finished build (false between a make and its
    /// first build, or after a deferred one).
    pub built: bool,
    /// The stub has reached title memory: from now on its canary is checked.
    pub stub_visible: bool,
    /// Every write of this entry's stub was dropped: nothing in title
    /// memory names it, so the next [`Registry::sweep`] drops it.
    pub stub_lost: bool,
    /// Bottom: what its chain of refits started from ([`BuildNote`]).
    pub(crate) note: BuildNote,
}

/// A bottom level's last full build and the refits since (the frame
/// profile's `rt_refit_*` fields, the `[vm-rt-blas-summary]` history): kept
/// on its entry and carried to the address an update not in place writes,
/// as the Metal object's tree is.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct BuildNote {
    /// Refits since that build.
    pub refits: u32,
    /// The plan frame of that build.
    pub frame: u64,
    /// That build was planned before the first 3D frame.
    pub pre3d: bool,
    /// RT probe: one of its Float3 geometries' used vertices was a box of
    /// one point (vertices the GPU had not written yet).
    pub flat: bool,
    /// RT probe: it kept a geometry with poisoned used vertices (not built
    /// empty).
    pub poison: bool,
    /// RT probe: each Float3 geometry's used-vertex box at that build
    /// (index, [`crate::rt_xbox_decode::box_bits`]).
    pub boxes: Arc<[(usize, [u32; 6])]>,
    /// RT probe: the last refit's box diagonal against the build's, ×100
    /// (0: none measured).
    pub ratio: u32,
}

impl NativeAs {
    /// The slot its stub carries ([`STUB_SLOT`]): a top level's own, or
    /// [`SLOT_OUT_OF_RANGE`] when every slot was taken; 0 for a bottom level.
    pub fn stub_slot(&self) -> u32 {
        match (self.kind, self.slot) {
            (Kind::Top, 0) => SLOT_OUT_OF_RANGE,
            (_, slot) => u32::from(slot),
        }
    }
}

/// A native structure being bound to a title address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bind {
    pub kind: Kind,
    pub object: ObjectHandle,
    pub resource_id: u64,
    pub capacity: u32,
    pub elements: u32,
    pub extent: u64,
    pub build_scratch: u64,
    pub refit_scratch: u64,
    pub shape: u64,
    pub refit: bool,
    /// The heap it was made on and its size there, given back on release.
    pub heap: u64,
    pub heap_size: u64,
}

/// An object nobody refers to any more: to be released after the GPU is
/// done with it, and its heap bytes given back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Retired {
    pub object: ObjectHandle,
    pub heap: u64,
    pub heap_size: u64,
}

#[derive(Clone, Copy, Debug)]
struct Object {
    refs: u32,
    heap: u64,
    heap_size: u64,
}

#[derive(Debug, Default)]
pub struct Registry {
    entries: BTreeMap<u64, NativeAs>,
    objects: HashMap<ObjectHandle, Object>,
    /// Objects retired and not yet released by the bridge: never bound
    /// again (their release is already queued).
    dead: HashSet<ObjectHandle>,
    /// Slot → the top level's address.
    slots: [Option<u64>; TLAS_SLOTS + 1],
    /// Slots whose structure changed since [`Registry::take_dirty_slots`].
    dirty: u16,
    retired: Vec<Retired>,
    max_extent: u64,
    pub slot_overflows: u64,
    pub canary_drops: u64,
    /// Structures [`Registry::sweep`] dropped because their stub never
    /// reached title memory.
    pub lost_drops: u64,
    /// The last [`NativeAs::entry_id`] given.
    last_entry_id: u64,
}

impl Registry {
    pub fn get(&self, va: u64) -> Option<&NativeAs> {
        self.entries.get(&va)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// A built bottom level at `va`, as an instance names it.
    pub fn bottom(&self, va: u64) -> Option<&NativeAs> {
        self.get(va).filter(|e| e.kind == Kind::Bottom && e.built)
    }

    /// The address of the top level at `slot`, if any.
    pub fn slot_address(&self, slot: u8) -> Option<u64> {
        self.slots.get(slot as usize).copied().flatten()
    }

    /// The structure at each slot: its resource id, 0 if none.
    pub fn slot_resource(&self, slot: u8) -> u64 {
        self.slots
            .get(slot as usize)
            .copied()
            .flatten()
            .and_then(|va| self.entries.get(&va))
            .map_or(0, |e| e.resource_id)
    }

    /// Whether at least one top-level slot in `1..=TLAS_SLOTS` is currently free.
    pub fn has_free_tlas_slot(&self) -> bool {
        (1..=TLAS_SLOTS).any(|s| self.slots[s].is_none())
    }

    /// How many addresses name `object` (0: not live).
    pub fn refs(&self, object: ObjectHandle) -> u32 {
        self.objects.get(&object).map_or(0, |o| o.refs)
    }

    /// Whether `object` retired and waits for its release.
    pub fn is_dead(&self, object: ObjectHandle) -> bool {
        self.dead.contains(&object)
    }

    /// The bridge released `object`: its handle may come back as a new one.
    pub fn released(&mut self, object: ObjectHandle) {
        self.dead.remove(&object);
    }

    /// The addresses that name `object`.
    pub fn addresses_of(&self, object: ObjectHandle) -> Vec<u64> {
        self.entries
            .iter()
            .filter(|(_, e)| e.object == object)
            .map(|(&va, _)| va)
            .collect()
    }

    /// Binds `bind` to `va`: any structure there or overlapping
    /// `[va, va + extent)` goes (the title reused that memory). A top level
    /// keeps the slot it had at `va`. `None`, and nothing changes, for an
    /// object that retired: its release is queued, so it is not ours to use.
    pub fn bind(&mut self, va: u64, bind: Bind) -> Option<&NativeAs> {
        if self.dead.contains(&bind.object) {
            return None;
        }
        // Referenced before the prior one is released: rebinding the object
        // a copy already names must not retire it.
        let object = self.objects.entry(bind.object).or_insert(Object {
            refs: 0,
            heap: bind.heap,
            heap_size: bind.heap_size,
        });
        object.refs += 1;
        let prior = self.entries.remove(&va);
        let mut slot = 0;
        let mut generation = 1;
        if let Some(prior) = prior {
            generation = prior.generation.wrapping_add(1);
            if prior.kind == Kind::Top && bind.kind == Kind::Top {
                slot = prior.slot;
            } else {
                self.free_slot(prior.slot);
            }
            self.release(prior.object);
        }
        for other in self.overlapping(va, bind.extent) {
            self.remove(other);
        }
        if bind.kind == Kind::Top && slot == 0 {
            slot = self.take_slot(va);
        }
        if slot != 0 {
            self.dirty |= 1 << slot;
        }
        self.max_extent = self.max_extent.max(bind.extent);
        self.last_entry_id += 1;
        let entry_id = self.last_entry_id;
        Some(self.entries.entry(va).or_insert(NativeAs {
            kind: bind.kind,
            geometry_flags: Arc::default(),
            rehydrated: false,
            compact_room: 1024,
            slot,
            object: bind.object,
            resource_id: bind.resource_id,
            generation,
            entry_id,
            capacity: bind.capacity,
            elements: bind.elements,
            extent: bind.extent,
            build_scratch: bind.build_scratch,
            refit_scratch: bind.refit_scratch,
            shape: bind.shape,
            refit: bind.refit,
            built: false,
            stub_visible: false,
            stub_lost: false,
            note: BuildNote::default(),
        }))
    }

    /// The structure at `va` was built (or refit) in place: a new
    /// generation. Returns it.
    pub fn rebuilt(&mut self, va: u64, elements: u32, extent: u64) -> Option<&NativeAs> {
        self.rebuilt_entry(va, elements, extent).map(|entry| &*entry)
    }

    pub(crate) fn rebuilt_entry(
        &mut self,
        va: u64,
        elements: u32,
        extent: u64,
    ) -> Option<&mut NativeAs> {
        let entry = self.entries.get_mut(&va)?;
        entry.generation = entry.generation.wrapping_add(1);
        self.last_entry_id += 1;
        entry.entry_id = self.last_entry_id;
        entry.elements = elements;
        entry.extent = extent;
        entry.built = true;
        entry.stub_visible = false;
        entry.stub_lost = false;
        self.max_extent = self.max_extent.max(extent);
        Some(entry)
    }

    /// A compacting copy: `dst` names the same native object as `src`, with
    /// a slot of its own if it is a top level, covering at most `room`
    /// bytes of title memory (its buffer's size), as a new entry. False if
    /// `src` is not ours. The caller writes `dst`'s stub: in place
    /// (`dst == src`) that stub is on its way again, so the entry is no
    /// longer lost (a sweep before the write lands or drops keeps it).
    pub fn copy(&mut self, dst: u64, src: u64, room: u64) -> bool {
        let Some(source) = self.entries.get(&src).cloned() else {
            return false;
        };
        if dst == src {
            if let Some(entry) = self.entries.get_mut(&src) {
                entry.stub_lost = false;
            }
            return true;
        }
        let Some(object) = self.objects.get(&source.object).copied() else {
            return false;
        };
        let Some(entry) = self.bind(
            dst,
            Bind {
                kind: source.kind,
                object: source.object,
                resource_id: source.resource_id,
                capacity: source.capacity,
                elements: source.elements,
                extent: source.extent.min(room),
                build_scratch: source.build_scratch,
                refit_scratch: source.refit_scratch,
                shape: source.shape,
                refit: source.refit,
                heap: object.heap,
                heap_size: object.heap_size,
            },
        ) else {
            return false;
        };
        let generation = entry.generation;
        if let Some(entry) = self.entries.get_mut(&dst) {
            entry.built = source.built;
            entry.geometry_flags = source.geometry_flags;
            entry.rehydrated = source.rehydrated;
            entry.compact_room = source.compact_room;
            entry.note = source.note;
            entry.generation = generation.max(source.generation.wrapping_add(1));
        }
        true
    }

    /// Forgets the structure at `va`.
    pub fn remove(&mut self, va: u64) -> Option<NativeAs> {
        let entry = self.entries.remove(&va)?;
        self.free_slot(entry.slot);
        self.release(entry.object);
        Some(entry)
    }

    /// The stub written for entry `entry_id` at `va` reached title memory.
    pub fn mark_visible(&mut self, va: u64, entry_id: u64) {
        if let Some(entry) = self.entries.get_mut(&va)
            && entry.entry_id == entry_id
        {
            entry.stub_visible = true;
            entry.stub_lost = false;
        }
    }

    /// Every write of the stub for entry `entry_id` at `va` was dropped:
    /// unless an earlier one of that entry already reached title memory, the
    /// structure is unpublished and goes at the next [`Self::sweep`].
    pub fn mark_lost(&mut self, va: u64, entry_id: u64) {
        if let Some(entry) = self.entries.get_mut(&va)
            && entry.entry_id == entry_id
            && !entry.stub_visible
        {
            entry.stub_lost = true;
        }
    }

    /// Drops each structure whose visible stub no longer carries the magic
    /// (`read` gives the u32 at an address, `None` if unreadable): the title
    /// reused its memory. Drops too each one whose stub never reached title
    /// memory ([`Self::mark_lost`]): no canary can ever tell whether the
    /// title still owns it. One whose stub is on its way stays. Returns
    /// how many went.
    pub fn sweep(&mut self, read: impl Fn(u64) -> Option<u32>) -> usize {
        let gone: Vec<(u64, bool)> = self
            .entries
            .iter()
            .filter(|&(&va, e)| e.stub_lost || (e.stub_visible && read(va + STUB as u64) != Some(MAGIC)))
            .map(|(&va, e)| (va, e.stub_lost))
            .collect();
        for &(va, lost) in &gone {
            self.remove(va);
            if lost {
                self.lost_drops += 1;
            } else {
                self.canary_drops += 1;
            }
        }
        gone.len()
    }

    /// Objects to release, once the GPU is past their last use.
    pub fn take_retired(&mut self) -> Vec<Retired> {
        std::mem::take(&mut self.retired)
    }

    /// Slots whose slot header needs rewriting: `(slot, resource id)`, 0
    /// for an empty slot.
    pub fn take_dirty_slots(&mut self) -> Vec<(u8, u64)> {
        let dirty = std::mem::take(&mut self.dirty);
        (1..=TLAS_SLOTS as u8)
            .filter(|s| dirty & (1 << s) != 0)
            .map(|s| (s, self.slot_resource(s)))
            .collect()
    }

    fn overlapping(&self, va: u64, extent: u64) -> Vec<u64> {
        let end = va.saturating_add(extent.max(1));
        self.entries
            .range(va.saturating_sub(self.max_extent)..end)
            .filter(|&(&other, e)| other != va && other.saturating_add(e.extent.max(1)) > va)
            .map(|(&other, _)| other)
            .collect()
    }

    fn take_slot(&mut self, va: u64) -> u8 {
        match (1..=TLAS_SLOTS).find(|&s| self.slots[s].is_none()) {
            Some(s) => {
                self.slots[s] = Some(va);
                s as u8
            }
            None => {
                self.slot_overflows += 1;
                0
            }
        }
    }

    fn free_slot(&mut self, slot: u8) {
        if slot != 0 && (slot as usize) <= TLAS_SLOTS {
            self.slots[slot as usize] = None;
            self.dirty |= 1 << slot;
        }
    }

    fn release(&mut self, object: ObjectHandle) {
        let Some(o) = self.objects.get_mut(&object) else {
            return;
        };
        o.refs = o.refs.saturating_sub(1);
        if o.refs == 0 {
            let o = *o;
            self.objects.remove(&object);
            self.dead.insert(object);
            self.retired.push(Retired {
                object,
                heap: o.heap,
                heap_size: o.heap_size,
            });
        }
    }

    /// Live objects (an object shared by copies counts once).
    pub fn objects(&self) -> usize {
        self.objects.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_instance_with_a_nan_or_infinite_transform_gets_mask_0() {
        let fine = InstanceDesc {
            transform: [[1.0, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, 6.0], [0.0, 0.0, 1.0, 7.0]],
            instance_id: 9,
            mask: 0xd5,
            blas: 0x1000,
            ..InstanceDesc::default()
        };
        assert_eq!(masked_if_not_finite(&fine), fine);
        let mut far = fine;
        far.transform[1][3] = -2.0e6;
        let before = instance_huge();
        assert_eq!(masked_if_not_finite(&far), far, "a huge finite transform is kept");
        assert!(instance_huge() > before);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for (r, c) in [(0, 0), (1, 3), (2, 2)] {
                let before = instance_nonfinite();
                let mut d = fine;
                d.transform[r][c] = bad;
                let masked = masked_if_not_finite(&d);
                assert_eq!(masked.to_bytes(), InstanceDesc { mask: 0, transform: IDENTITY_3X4, ..d }.to_bytes(), "{bad} at {r},{c}");
                assert!(instance_nonfinite() > before);
                // Metal's descriptor and the title's node both read mask 0.
                assert_eq!(metal_instance(&masked, Some(7))[52..56], [0; 4]);
                assert_eq!(instance_node(&masked, 0x1000)[51], 0);
            }
        }
    }

    fn bind(kind: Kind, object: ObjectHandle, capacity: u32) -> Bind {
        Bind {
            kind,
            object,
            resource_id: 0x1000 + object,
            capacity,
            elements: capacity,
            extent: image_len(kind, if kind == Kind::Top { capacity } else { 0 }),
            build_scratch: 4096,
            refit_scratch: 1024,
            shape: 7,
            refit: true,
            heap: 1,
            heap_size: 65536,
        }
    }

    #[test]
    fn mode_defaults_off_and_native_needs_arming() {
        assert_eq!(Mode::parse(None, None), (Mode::Off, None));
        assert_eq!(Mode::parse(Some(""), Some("1")).0, Mode::Off);
        assert_eq!(Mode::parse(Some("off"), Some("1")).0, Mode::Off);
        assert_eq!(Mode::parse(Some("log"), None), (Mode::Log, None));
        let (mode, note) = Mode::parse(Some("native"), None);
        assert_eq!(mode, Mode::Log);
        assert!(note.is_some());
        assert_eq!(Mode::parse(Some("native"), Some("0")).0, Mode::Log);
        assert_eq!(Mode::parse(Some("native"), Some("1")), (Mode::Native, None));
        let (mode, note) = Mode::parse(Some("software"), Some("1"));
        assert_eq!(mode, Mode::Off);
        assert!(note.is_some());
        assert_eq!(parse_heap_mb(None), 3072);
        assert_eq!(parse_heap_mb(Some("512")), 512);
        assert_eq!(parse_heap_mb(Some("0")), 3072);
        assert_eq!(parse_heap_mb(Some("lots")), 3072);
        assert_eq!(Compact::parse(None), Compact::Min);
        assert_eq!(Compact::parse(Some("max")), Compact::Max);
    }

    #[test]
    fn strict_mode_refuses_a_request_not_taken_as_given() {
        for strict in ["1", " 1\n", "true", "yes", "on", "2", "01"] {
            let strict = Some(strict);
            // The run that lost the lead's comparison: `metal` is not a mode.
            let error = Mode::parse_checked(Some("metal"), Some("1"), strict).unwrap_err();
            assert!(error.contains("VICTORY_RT=\"metal\"") && error.contains("Off"), "{error}");
            assert!(error.contains("VICTORY_METAL_NATIVE_RT=\"1\""), "{error}");
            // `native` without the arming switch would log only.
            let error = Mode::parse_checked(Some("native"), None, strict).unwrap_err();
            assert!(error.contains("Log"), "{error}");
            assert!(Mode::parse_checked(Some("native"), Some("0"), strict).is_err());
            // What is taken as given passes.
            assert_eq!(Mode::parse_checked(Some("native"), Some("1"), strict), Ok((Mode::Native, None)));
            assert_eq!(Mode::parse_checked(Some(" log "), None, strict), Ok((Mode::Log, None)));
            assert_eq!(Mode::parse_checked(None, None, strict), Ok((Mode::Off, None)));
            assert_eq!(Mode::parse_checked(Some("off"), Some("1"), strict), Ok((Mode::Off, None)));
        }
    }

    #[test]
    fn strict_is_any_value_but_unset_empty_or_zero() {
        for off in [None, Some(""), Some(" "), Some("0"), Some(" 0\n")] {
            assert!(!strict_on(off), "{off:?}");
        }
        for on in ["1", "true", "yes", "on", "2", "01", "off"] {
            assert!(strict_on(Some(on)), "{on:?}");
        }
    }

    #[test]
    fn without_strict_mode_parse_checked_is_parse() {
        for strict in [None, Some("0"), Some(""), Some(" 0 ")] {
            for rt in [None, Some(""), Some("off"), Some("log"), Some("native"), Some("metal")] {
                for armed in [None, Some("0"), Some("1")] {
                    assert_eq!(
                        Mode::parse_checked(rt, armed, strict),
                        Ok(Mode::parse(rt, armed)),
                        "{rt:?} {armed:?} {strict:?}"
                    );
                }
            }
        }
    }

    /// `read_checked_with` reads each switch in its own place.
    #[test]
    fn read_checked_with_reads_the_three_switches_apart() {
        use Switch::{Armed, Rt, Strict};
        let env = |pairs: &'static [(Switch, &'static str)]| {
            move |switch: Switch| pairs.iter().find(|(s, _)| *s == switch).map(|(_, v)| v.to_string())
        };
        assert_eq!(read_checked_with(env(&[(Rt, "native"), (Armed, "1")])), Ok((Mode::Native, None)));
        assert_eq!(read_checked_with(env(&[(Rt, "native")])).map(|(m, _)| m), Ok(Mode::Log));
        assert_eq!(read_checked_with(env(&[(Rt, "1"), (Armed, "native")])).map(|(m, _)| m), Ok(Mode::Off));
        assert!(read_checked_with(env(&[(Rt, "metal"), (Strict, "1")])).is_err());
        assert!(read_checked_with(env(&[(Rt, "metal"), (Armed, "1")])).is_ok());
    }

    /// Set by [`process_reads_honour_strict_mode`] in the child it starts.
    const CHILD: &str = "RT_STRICT_PROBE_CHILD";

    /// Runs only as the child of [`process_reads_honour_strict_mode`]: the
    /// real environment readers, [`checked_mode`] and [`mode`], in a fresh
    /// process (`mode` caches for the process).
    #[test]
    fn strict_probe_child() {
        match std::env::var(CHILD).as_deref() {
            Ok("strict") => {
                let error = checked_mode().unwrap_err();
                assert!(error.contains("\"metal\""), "{error}");
                assert!(std::panic::catch_unwind(mode).is_err(), "mode() must stop a strict run");
            }
            Ok("native") => {
                assert_eq!(checked_mode(), Ok(Mode::Native));
                assert_eq!(mode(), Mode::Native);
            }
            Ok(other) => panic!("unknown child {other}"),
            Err(_) => {}
        }
    }

    #[test]
    fn process_reads_honour_strict_mode() {
        let run = |child: &str, env: &[(&str, &str)]| {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command
                .args(["--exact", "rt::tests::strict_probe_child", "--nocapture", "--test-threads=1"])
                .env(CHILD, child)
                .env_remove("VICTORY_RT")
                .env_remove("VICTORY_METAL_NATIVE_RT")
                .env_remove("VICTORY_RT_STRICT");
            for (name, value) in env {
                command.env(name, value);
            }
            let out = command.output().unwrap();
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && text.contains("1 passed"), "{child}: {text}");
        };
        run("strict", &[("VICTORY_RT", "metal"), ("VICTORY_METAL_NATIVE_RT", "1"), ("VICTORY_RT_STRICT", "yes")]);
        run("native", &[("VICTORY_RT", "native"), ("VICTORY_METAL_NATIVE_RT", "1"), ("VICTORY_RT_STRICT", "1")]);
    }

    #[test]
    fn the_rt_switches_are_registered() {
        for name in ["VICTORY_RT", NATIVE_ARM_SWITCH, STRICT_SWITCH] {
            assert!(victory_flags::lookup(name).is_some(), "{name}");
        }
    }

    #[test]
    fn nothing_is_recorded_without_a_recorder() {
        // The default build registers none: the intercept forwards every
        // call to the title's DLL.
        assert!(!record_build(1, Vec::new()));
        assert!(!record_copy(
            1,
            Copy {
                dst: 0x100,
                src: 0x200,
                mode: copy_mode::COMPACT
            }
        ));
        assert!(!native());
    }

    #[test]
    fn layout_fits_prebuild() {
        assert_eq!(INSTANCE_BASE, 384);
        for n in 1..=6000u32 {
            let ours = image_len(Kind::Top, n);
            assert_eq!(ours, 384 + 128 * u64::from(n));
            assert!(ours <= prebuild_size(Kind::Top, u64::from(n)), "N = {n}");
            assert_eq!(prebuild_size(Kind::Top, u64::from(n)) % 1024, 0);
        }
        for n in 0..=6000u64 {
            assert!(image_len(Kind::Bottom, 0) <= prebuild_size(Kind::Bottom, n));
        }
        assert!(image_len(Kind::Top, 0) <= prebuild_size(Kind::Top, 0));
        // The formula: 256 + 64 + 128 + 4·3 → 1 KiB.
        assert_eq!(prebuild_size(Kind::Bottom, 1), 1024);
        // 256 + 128·10 + 128·9 + 4·38 = 2840 → 3 KiB.
        assert_eq!(prebuild_size(Kind::Top, 10), 3072);
    }

    #[test]
    fn header_and_stub_layout() {
        let stub = Stub {
            slot: 3,
            resource_id: 0xdead_beef_0bad_f00d,
            generation: 9,
            instances: 2,
            elements: 2,
        };
        let image = header_image(&stub);
        assert_eq!(get32(&image, 0), 6);
        assert_eq!(get32(&image, 0x0c), 2);
        assert_eq!(get32(&image, 0x30), 0x25);
        assert_eq!(get32(&image, 0x40), 0x3154_5256);
        assert_eq!(&image[0x40..0x44], b"VRT1");
        assert_eq!(get32(&image, 0x44), 3);
        assert_eq!(get64(&image, 0x48), 0xdead_beef_0bad_f00d);
        assert_eq!(get32(&image, 0x50), 9);
        assert_eq!(get32(&image, 0x54), 2);
        assert_eq!(read_stub(&image), Some(stub));
        assert!(image[0x58..0x100].iter().all(|&b| b == 0));
        for child in 0..4 {
            assert_eq!(get32(&image, 0x100 + 4 * child), NONE);
        }
        // The root pointer names the empty box.
        assert_eq!(((ROOT_POINTER as usize) >> 3) << 6, EMPTY_ROOT);
        assert_eq!(ROOT_POINTER & 7, 5);
        let mut broken = image;
        broken[0x40] ^= 1;
        assert_eq!(read_stub(&broken), None);
    }

    #[test]
    fn empty_root_misses() {
        use victory_shader::bvh;
        let image = header_image(&Stub::default());
        let root = get32(&image, HEADER_ROOT);
        let base = 0x7_0000_0000u64;
        let address = bvh::node_address((base >> 8) as u32, 0, u64::from(root));
        assert_eq!(address - base, EMPTY_ROOT as u64);
        let at = (address - base) as usize;
        let words: [u32; 28] = std::array::from_fn(|i| get32(&image, at + 4 * i));
        let rays = [
            bvh::Ray::new([0.0; 3], [0.0, 0.0, 1.0], f32::MAX),
            bvh::Ray::new([1e30, -1e30, 0.0], [-1.0, 1.0, 0.5], f32::INFINITY),
            bvh::Ray::new([f32::NAN; 3], [1.0, 0.0, 0.0], 1.0),
            bvh::Ray::new([0.5; 3], [0.0, 0.0, 0.0], 100.0),
        ];
        for ray in &rays {
            for sort in [false, true] {
                assert_eq!(
                    bvh::intersect(&words, bvh::kind(u64::from(root)), ray, sort),
                    [bvh::NONE; 4]
                );
            }
        }
    }

    #[test]
    fn compacted_size_constant() {
        for info in [postbuild_info::COMPACTED_SIZE, postbuild_info::CURRENT_SIZE] {
            for (kind, n) in [
                (Kind::Bottom, 1u64),
                (Kind::Bottom, 50_000),
                (Kind::Top, 3000),
            ] {
                let min = postbuild_answer(info, kind, n, Compact::Min).unwrap();
                assert_eq!(min, 1024u64.to_le_bytes());
                let max = postbuild_answer(info, kind, n, Compact::Max).unwrap();
                assert_eq!(max, prebuild_size(kind, n).to_le_bytes());
            }
        }
        let serial =
            postbuild_answer(postbuild_info::SERIALIZATION, Kind::Top, 5, Compact::Min).unwrap();
        assert_eq!(get64(&serial, 0), prebuild_size(Kind::Top, 5));
        assert_eq!(get64(&serial, 8), 5);
        assert_eq!(
            postbuild_answer(postbuild_info::CONSOLE_SKIPPED, Kind::Top, 5, Compact::Min),
            None
        );
        assert_eq!(
            postbuild_answer(
                postbuild_info::TOOLS_VISUALIZATION,
                Kind::Top,
                5,
                Compact::Max
            ),
            None
        );
    }

    #[test]
    fn postbuild_width_is_what_the_answer_writes() {
        for info in [
            postbuild_info::COMPACTED_SIZE,
            postbuild_info::TOOLS_VISUALIZATION,
            postbuild_info::SERIALIZATION,
            postbuild_info::CURRENT_SIZE,
            postbuild_info::CONSOLE_SKIPPED,
        ] {
            for kind in [Kind::Bottom, Kind::Top] {
                let answer = postbuild_with_size(info, kind, 7, 1024);
                assert_eq!(
                    answer.map(|b| b.len() as u64),
                    postbuild_width(info),
                    "info {info}"
                );
            }
        }
        assert_eq!(postbuild_width(postbuild_info::COMPACTED_SIZE), Some(8));
    }

    #[test]
    fn image_extent_covers_every_image_write() {
        let triangles = |n: u32| Geometry {
            flags: 0,
            shape: Shape::Triangles(Triangles { vertex_count: 3 * n, ..Triangles::default() }),
        };
        let empty = Geometry { flags: 0, shape: Shape::Unknown(u32::MAX) };
        for inputs in [
            Inputs::Geometry(vec![triangles(1)]),
            Inputs::Geometry(vec![triangles(1); 70]),
            Inputs::Geometry(vec![empty; 3]),
            Inputs::Geometry(vec![empty; 2000]),
            Inputs::Instances { va: 0, pointers: false, count: 0 },
            Inputs::Instances { va: 0, pointers: true, count: 9 },
        ] {
            let extent = image_extent(&inputs);
            let prebuild = prebuild_size(inputs.kind(), inputs.elements());
            assert!(extent <= prebuild, "{inputs:?}");
            // A built (or flag-carrying deferred) image, else a bare header.
            let payload = match &inputs {
                Inputs::Geometry(g) => g.len().next_multiple_of(64),
                Inputs::Instances { count, .. } => INSTANCE_STRIDE * *count as usize,
            };
            let written = structure_image(&Stub::default(), 0, &vec![0u8; payload]).len() as u64;
            let written = if written <= prebuild { written } else { INSTANCE_BASE as u64 };
            assert_eq!(extent, written, "{inputs:?}");
        }
        // A compacted BLAS's 1 KiB room holds its in-place rehydrate.
        let one = Inputs::Geometry(vec![triangles(1)]);
        assert!(
            image_extent(&one) <= one.compact_room(prebuild_size(Kind::Bottom, 1), Compact::Min)
        );
    }

    #[test]
    fn instance_desc_round_trip_and_node_layout() {
        let desc = InstanceDesc {
            transform: [
                [2.0, 0.0, 0.0, 10.0],
                [0.0, 4.0, 0.0, -2.0],
                [0.0, 0.0, 0.5, 3.0],
            ],
            instance_id: 0x12_3456,
            mask: 0xd5,
            contribution: 0x00_0042,
            flags: (instance_flags::TRIANGLE_FRONT_COUNTERCLOCKWISE | instance_flags::FORCE_OPAQUE)
                as u8,
            blas: 0x7_1234_5600,
        };
        let bytes = desc.to_bytes();
        assert_eq!(get32(&bytes, 48), 0xd512_3456);
        assert_eq!(get32(&bytes, 52), 0x0600_0042);
        assert_eq!(InstanceDesc::parse(&bytes), desc);

        let node = instance_node(&desc, desc.blas);
        assert!(node[..48].iter().all(|&b| b == 0));
        assert_eq!(get32(&node, 48), 0xd512_3456);
        assert_eq!(get32(&node, 52), 0x0600_0042);
        assert_eq!(get32(&node, 56), ROOT_POINTER);
        assert_eq!(get32(&node, 60), 0x0712_3456);
        // World point of object point (1, 1, 1) maps back, read as the title
        // does: o' = [+64 + 4r] + Σ [+76 + 12r + 4c]·o_c.
        let p = [12.0f32, 2.0, 3.5];
        let at = |off: usize| f32::from_bits(get32(&node, off));
        let back: [f32; 3] = std::array::from_fn(|r| {
            at(64 + 4 * r) + at(76 + 12 * r) * p[0] + at(80 + 12 * r) * p[1] + at(84 + 12 * r) * p[2]
        });
        for v in back {
            assert!((v - 1.0).abs() < 1e-6, "{back:?}");
        }
        assert!(node[112..].iter().all(|&b| b == 0));

        let metal = metal_instance(&desc, Some(0xabcd));
        assert_eq!(&metal[..48], &bytes[..48]);
        // Force opaque and counter-clockwise, with culling enabled.
        assert_eq!(get32(&metal, 48), 0x4 | 0x2);
        assert_eq!(get32(&metal, 52), 0xd5);
        assert_eq!(get32(&metal, 56), 0);
        assert_eq!(get32(&metal, 60), 0x12_3456);
        assert_eq!(get64(&metal, 64), 0xabcd);
        // Not built yet: invisible to rays, ordinal kept.
        let pending = metal_instance(&desc, None);
        assert_eq!(get32(&pending, 52), 0);
        assert_eq!(get64(&pending, 64), 0);
    }

    /// The console's world-to-object layout (`LoadInstances`): T at +64,
    /// +68, +72, then R⁻¹'s rows at +76, +88, +100. For a rotation, a
    /// non-uniform scale and a translation, `o' = T + R⁻¹·o` read from those
    /// offsets is the inverse of `transform`, for any world point.
    #[test]
    fn instance_node_world_to_object_is_t_then_rows() {
        let offsets: Vec<usize> = (0..3).flat_map(|r| (0..4).map(move |c| node_w2o_offset(r, c))).collect();
        assert_eq!(offsets, [76, 80, 84, 64, 88, 92, 96, 68, 100, 104, 108, 72]);
        // Rotation by 90° about Z, scale (2, 3, 0.5), translation (10, -4, 7).
        let transform = [[0.0, -3.0, 0.0, 10.0], [2.0, 0.0, 0.0, -4.0], [0.0, 0.0, 0.5, 7.0]];
        let node = instance_node(&InstanceDesc { transform, ..InstanceDesc::default() }, 0x1000);
        let at = |off: usize| f32::from_bits(get32(&node, off));
        let inv = inverse_3x4(&transform);
        assert_eq!([at(64), at(68), at(72)], [inv[0][3], inv[1][3], inv[2][3]], "T first");
        assert_eq!([at(76), at(80), at(84)], [inv[0][0], inv[0][1], inv[0][2]], "R⁻¹ row 0");
        assert_eq!([at(100), at(104), at(108)], [inv[2][0], inv[2][1], inv[2][2]], "R⁻¹ row 2");
        assert_eq!(node_w2o(&node), inv);
        for o in [[1.0f32, 2.0, 3.0], [-5.5, 0.25, 100.0], [0.0; 3]] {
            let world: [f32; 3] = std::array::from_fn(|r| transform[r][0] * o[0] + transform[r][1] * o[1] + transform[r][2] * o[2] + transform[r][3]);
            let back: [f32; 3] = std::array::from_fn(|r| {
                at(64 + 4 * r) + at(76 + 12 * r) * world[0] + at(80 + 12 * r) * world[1] + at(84 + 12 * r) * world[2]
            });
            for k in 0..3 {
                assert!((back[k] - o[k]).abs() < 1e-4, "{o:?} -> {world:?} -> {back:?}");
            }
        }
    }

    #[test]
    fn instance_options_from_d3d12() {
        use victory_shader::rays::abi;
        for flags in 0..16u8 {
            for mask in [0, 0x80, 0xd5, 0xff] {
                let guest = InstanceDesc {
                    flags: flags | 0x80,
                    mask,
                    instance_id: 0x12_3456,
                    contribution: 0x65_4321,
                    ..InstanceDesc::default()
                };
                let desc = InstanceDesc::parse(&guest.to_bytes());
                let node = instance_node(&desc, desc.blas);
                assert_eq!(get32(&node, 48), u32::from(mask) << 24 | 0x12_3456);
                assert_eq!(get32(&node, 52), u32::from(guest.flags) << 24 | 0x65_4321);
                let winding = get32(&node, abi::INSTANCE_FLAGS_OFFSET as usize) & abi::INSTANCE_FRONT_CCW;
                assert_eq!(winding != 0, flags & 2 != 0);
                let metal = metal_instance(&desc, Some(7));
                assert_eq!(get32(&metal, 48), u32::from(flags), "guest flags {flags:#x}");
                assert_eq!(get32(&metal, 52), u32::from(mask));
                assert_eq!(get32(&metal_instance(&desc, None), 52), 0);
            }
        }
    }

    #[test]
    fn c3_1_geometry_flags_fit() {
        for count in [0, 1, 63, 64, 65, 640, 641, 6000] {
            let flags: Vec<_> = (0..count).map(|i| (i % 4) as u8).collect();
            let stub = Stub { resource_id: 0x1234_5678_abcd_ef01, generation: 7, instances: 2, elements: count, ..Stub::default() };
            let image = structure_image(&stub, 0, &flags);
            assert_eq!(get32(&image, 14 * 4), 0x60);
            assert_eq!(&image[0x180..0x180 + flags.len()], &flags);
            assert!(image[0x180 + flags.len()..].iter().all(|&b| b == 0));
            assert_eq!(get32(&image, 0), 0x8000_0006);
            assert_eq!((get32(&image, 4) + 1) * 64, image.len() as u32);
            assert_eq!(get32(&image, 13 * 4), 0x180);
            let (elements, parents) = (get32(&image, 52) >> 6, get32(&image, 56) >> 2);
            for node in [ROOT_POINTER, (EMPTY_ROOT >> 3 | 4) as u32, ((EMPTY_ROOT + 64) >> 3) as u32] {
                let index = (node >> 3) + parents - elements;
                assert_eq!(get32(&image, 4 * index as usize), 0, "restart after {node:#x}");
            }
            assert_eq!(image.len() as u64, image_len(Kind::Bottom, count));
            assert!(image.len() as u64 <= prebuild_size(Kind::Bottom, u64::from(count)));
        }
    }

    #[test]
    fn singular_transforms_invert_to_zero() {
        assert_eq!(inverse_3x4(&[[0.0; 4]; 3]), [[0.0; 4]; 3]);
        let id = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        assert_eq!(inverse_3x4(&id), id);
    }

    #[test]
    fn geometry_translation_keeps_order_for_what_metal_skips() {
        let tri = Triangles {
            transform_va: 0,
            index_format: dxgi::R16_UINT,
            vertex_format: dxgi::R16G16B16A16_FLOAT,
            index_count: 300,
            vertex_count: 120,
            index_va: 0x1000,
            vertex_va: 0x2000,
            vertex_stride: 8,
        };
        let (desc, ok) = GeometryDesc::from_geometry(&Geometry {
            flags: geometry_flags::OPAQUE,
            shape: Shape::Triangles(tri),
        });
        assert!(ok);
        assert_eq!(desc.triangle_count, 100);
        assert_eq!(desc.vertex_format, mtl_format::HALF3);
        assert_eq!(desc.index_type, 1);
        assert!(desc.opaque && !desc.no_duplicate_anyhit);
        let unindexed = Triangles {
            index_format: 0,
            index_va: 0x1000,
            vertex_format: dxgi::R32G32B32_FLOAT,
            ..tri
        };
        let (desc, ok) = GeometryDesc::from_geometry(&Geometry {
            flags: 0,
            shape: Shape::Triangles(unindexed),
        });
        assert!(ok);
        assert_eq!(
            (desc.triangle_count, desc.index_va, desc.vertex_format),
            (40, 0, mtl_format::FLOAT3)
        );
        let odd = Triangles {
            vertex_format: 2,
            ..tri
        };
        let (desc, ok) = GeometryDesc::from_geometry(&Geometry {
            flags: 0,
            shape: Shape::Triangles(odd),
        });
        assert!(!ok);
        assert_eq!(desc.triangle_count, 0);
        let boxes = Geometry {
            flags: 0,
            shape: Shape::Aabbs {
                count: 4,
                va: 0x10,
                stride: 32,
            },
        };
        assert_eq!(
            GeometryDesc::from_geometry(&boxes),
            (GeometryDesc::default(), false)
        );
        assert_eq!(
            vertex_format(dxgi::R16G16B16A16_SNORM),
            Some(mtl_format::SHORT3_NORMALIZED)
        );
        assert_eq!(index_type(dxgi::R32_UINT), Some(2));
        assert_eq!(index_type(99), None);
    }

    fn typeless_desc(
        index_format: u32,
        index_count: u32,
        index_va: u64,
        typeless: TypelessIndex,
    ) -> (GeometryDesc, bool) {
        let geometry = Geometry {
            flags: geometry_flags::OPAQUE,
            shape: Shape::Triangles(Triangles {
                transform_va: 0,
                index_format,
                vertex_format: dxgi::R32G32B32_FLOAT,
                index_count,
                vertex_count: 64,
                index_va,
                vertex_va: 0x2000,
                vertex_stride: 12,
            }),
        };
        GeometryDesc::from_geometry_with(&geometry, typeless)
    }

    #[test]
    fn typeless_index_flag_parses_only_one() {
        assert_eq!(TypelessIndex::parse(None), TypelessIndex(false));
        assert_eq!(TypelessIndex::parse(Some("0")), TypelessIndex(false));
        assert_eq!(TypelessIndex::parse(Some("true")), TypelessIndex(false));
        assert_eq!(TypelessIndex::parse(Some("1")), TypelessIndex(true));
        assert_eq!(TypelessIndex::parse(Some(" 1 ")), TypelessIndex(false));
        assert_eq!(TypelessIndex::default(), TypelessIndex(false));
    }

    /// Off (the default): the console's typeless index formats are still
    /// empty geometries, exactly as before the flag.
    #[test]
    fn typeless_indices_off_stay_rejected() {
        let off = TypelessIndex(false);
        for format in [dxgi::R16_TYPELESS, dxgi::R32_TYPELESS] {
            assert_eq!(index_type_with(format, off), None, "format {format}");
            let (desc, kept) = typeless_desc(format, 300, 0x1000, off);
            assert!(!kept, "format {format}");
            assert_eq!(
                desc,
                GeometryDesc {
                    opaque: true,
                    ..GeometryDesc::default()
                }
            );
        }
        // The typed formats do not depend on the flag.
        assert_eq!(index_type_with(dxgi::R16_UINT, off), Some(1));
        assert_eq!(index_type_with(dxgi::R32_UINT, off), Some(2));
        assert_eq!(index_type_with(dxgi::UNKNOWN, off), Some(0));
    }

    /// On: 53 reads as u16, 39 as u32, like their UINT forms; malformed
    /// typeless geometries stay empty.
    #[test]
    fn typeless_indices_on_read_by_width() {
        let on = TypelessIndex(true);
        assert_eq!(index_type_with(dxgi::R16_TYPELESS, on), Some(1));
        assert_eq!(index_type_with(dxgi::R32_TYPELESS, on), Some(2));
        assert_eq!(index_type_with(54, on), None, "DXGI_FORMAT_R16_FLOAT is no index format");
        for (format, typed, index) in [
            (dxgi::R16_TYPELESS, dxgi::R16_UINT, 1u16),
            (dxgi::R32_TYPELESS, dxgi::R32_UINT, 2),
        ] {
            let (desc, kept) = typeless_desc(format, 300, 0x1000, on);
            assert!(kept, "format {format}");
            assert_eq!((desc.index_type, desc.index_va, desc.triangle_count), (index, 0x1000, 100));
            // The same geometry as its typed form, so the same Metal object.
            let (typed_desc, _) = typeless_desc(typed, 300, 0x1000, on);
            assert_eq!(desc, typed_desc);
        }
        let rejected = [
            (dxgi::R16_TYPELESS, 0, 0x1000, "no indices"),
            (dxgi::R16_TYPELESS, 301, 0x1000, "partial triangle"),
            (dxgi::R16_TYPELESS, 300, 0x1001, "u16 at an odd address"),
            (dxgi::R16_TYPELESS, 300, 0, "no index buffer"),
            (dxgi::R32_TYPELESS, 2, 0x1000, "under one triangle"),
            (dxgi::R32_TYPELESS, 300, 0x1002, "u32 at a two-byte address"),
        ];
        for (format, count, va, why) in rejected {
            let (desc, kept) = typeless_desc(format, count, va, on);
            assert!(!kept, "{why}");
            assert_eq!(desc.triangle_count, 0, "{why}");
        }
        // A u16 typeless buffer at a two-byte (not four-byte) address is fine.
        assert!(typeless_desc(dxgi::R16_TYPELESS, 3, 0x1002, on).1);
        // The typed formats keep their old (unchecked) behavior with the flag on.
        assert!(typeless_desc(dxgi::R16_UINT, 301, 0x1001, on).1);
    }

    #[test]
    fn skips_name_their_first_reason() {
        let tri = Triangles {
            index_format: dxgi::R16_UINT,
            vertex_format: dxgi::R32G32B32_FLOAT,
            index_count: 6,
            vertex_count: 4,
            index_va: 0x1000,
            vertex_va: 0x2000,
            vertex_stride: 12,
            ..Triangles::default()
        };
        let skip = |shape| GeometryDesc::classify(&Geometry { flags: 0, shape }, false).1;
        assert_eq!(skip(Shape::Triangles(tri)), None);
        assert_eq!(skip(Shape::Aabbs { count: 1, va: 0x10, stride: 24 }), Some(Skip::Boxes));
        assert_eq!(skip(Shape::Unknown(7)), Some(Skip::Type(7)));
        assert_eq!(skip(Shape::Unwindowed), Some(Skip::Unwindowed));
        // The title's own 0xffffffff is an unknown type, not a window.
        assert_eq!(skip(Shape::Unknown(u32::MAX)), Some(Skip::Type(u32::MAX)));
        let flat = Triangles { vertex_format: dxgi::R32G32_FLOAT, vertex_stride: 8, ..tri };
        assert_eq!(skip(Shape::Triangles(flat)), Some(Skip::VertexFormat(dxgi::R32G32_FLOAT)));
        assert_eq!(
            skip(Shape::Triangles(Triangles { vertex_stride: 14, ..tri })),
            Some(Skip::VertexStride(14))
        );
        assert_eq!(
            skip(Shape::Triangles(Triangles { index_format: 53, ..tri })),
            Some(Skip::IndexFormat(53))
        );
        // Both formats unknown: the vertex format is named.
        assert_eq!(
            skip(Shape::Triangles(Triangles { index_format: 53, ..flat })),
            Some(Skip::VertexFormat(dxgi::R32G32_FLOAT))
        );
        // The flags survive a skip.
        let (desc, _) = GeometryDesc::classify(
            &Geometry { flags: geometry_flags::OPAQUE, shape: Shape::Aabbs { count: 1, va: 0, stride: 24 } },
            false,
        );
        assert_eq!(desc, GeometryDesc { opaque: true, ..GeometryDesc::default() });
    }

    /// `VICTORY_RT_EXTRA_VERTEX_FORMATS`: off, the two-component formats are
    /// skipped as before; on, they are Metal's two-component formats with
    /// the title's stride, and the vertex window covers two components.
    #[test]
    fn extra_vertex_formats_are_opt_in() {
        let tri = |vertex_format, vertex_stride| Geometry {
            flags: geometry_flags::OPAQUE,
            shape: Shape::Triangles(Triangles {
                index_format: dxgi::R32_UINT,
                vertex_format,
                index_count: 9,
                vertex_count: 5,
                index_va: 0x1000,
                vertex_va: 0x2000,
                vertex_stride,
                ..Triangles::default()
            }),
        };
        for (dxgi_format, mtl, stride, bytes) in [
            (dxgi::R32G32_FLOAT, mtl_format::FLOAT2, 8, 4 * 8 + 8),
            (dxgi::R32G32_FLOAT, mtl_format::FLOAT2, 20, 4 * 20 + 8),
            (dxgi::R16G16_FLOAT, mtl_format::HALF2, 4, 4 * 4 + 4),
            (dxgi::R16G16_SNORM, mtl_format::SHORT2_NORMALIZED, 12, 4 * 12 + 4),
        ] {
            let g = tri(dxgi_format, stride);
            assert_eq!(vertex_format(dxgi_format), None, "not in the base table");
            let (off, skip) = GeometryDesc::classify(&g, false);
            assert_eq!((off, skip), (GeometryDesc { opaque: true, ..GeometryDesc::default() }, Some(Skip::VertexFormat(dxgi_format))));
            let (on, skip) = GeometryDesc::classify(&g, true);
            assert_eq!(skip, None);
            assert_eq!(
                (on.vertex_format, u64::from(on.vertex_stride), on.triangle_count, on.index_type, on.index_va),
                (mtl, stride, 3, 2, 0x1000)
            );
            assert_eq!(on.vertex_bytes(), Some(bytes));
            // DXR takes the low 32 bits of the stride.
            let (high, skip) = GeometryDesc::classify(&tri(dxgi_format, (1 << 32) | stride), true);
            assert_eq!((u64::from(high.vertex_stride), skip), (stride, None));
            // DXR's 0 repeats vertex 0, which Metal has no stride for.
            for zero in [0, 1 << 32] {
                assert_eq!(GeometryDesc::classify(&tri(dxgi_format, zero), true).1, Some(Skip::VertexStride(zero)));
            }
        }
        // Metal refuses a stride below the vertex (M3 Max validation:
        // "Vertex stride (4) must be at least 8 bytes") or splitting a scalar.
        for (dxgi_format, refused, taken) in [
            (dxgi::R32G32_FLOAT, &[4, 10][..], &[8, 12, 20][..]),
            (dxgi::R16G16_FLOAT, &[2, 5], &[4, 6]),
            (dxgi::R16G16_SNORM, &[2, 5], &[4, 6]),
        ] {
            for &stride in refused {
                assert_eq!(GeometryDesc::classify(&tri(dxgi_format, stride), true).1, Some(Skip::VertexStride(stride)));
            }
            for &stride in taken {
                let (desc, skip) = GeometryDesc::classify(&tri(dxgi_format, stride), true);
                assert_eq!((u64::from(desc.vertex_stride), skip), (stride, None));
            }
        }
        // The base formats, either way: a literal 0 stays packed, a stride
        // below the vertex is taken as before, and only the low 32 bits count.
        for (dxgi_format, packed, short) in
            [(dxgi::R32G32B32_FLOAT, 12, 8), (dxgi::R16G16B16A16_FLOAT, 6, 4), (dxgi::R16G16B16A16_SNORM, 6, 4)]
        {
            for extra in [false, true] {
                let (desc, skip) = GeometryDesc::classify(&tri(dxgi_format, 0), extra);
                assert_eq!((desc.vertex_stride, skip), (packed, None));
                let (desc, skip) = GeometryDesc::classify(&tri(dxgi_format, short), extra);
                assert_eq!((u64::from(desc.vertex_stride), skip), (short, None));
                let (desc, skip) = GeometryDesc::classify(&tri(dxgi_format, (1 << 32) | 16), extra);
                assert_eq!((desc.vertex_stride, skip), (16, None));
                assert_eq!(GeometryDesc::classify(&tri(dxgi_format, 1 << 32), extra).1, Some(Skip::VertexStride(1 << 32)));
                // High bits never admit a stride below the vertex.
                let high_short = (1 << 32) | short;
                assert_eq!(GeometryDesc::classify(&tri(dxgi_format, high_short), extra).1, Some(Skip::VertexStride(high_short)));
                let (desc, skip) = GeometryDesc::classify(&tri(dxgi_format, (1 << 32) | packed as u64), extra);
                assert_eq!((desc.vertex_stride, skip), (packed, None));
            }
        }
        // R32G32B32_FLOAT: 0x1_0000_0008 is refused, 0x1_0000_000c taken.
        for extra in [false, true] {
            let refused = GeometryDesc::classify(&tri(dxgi::R32G32B32_FLOAT, 0x1_0000_0008), extra).1;
            assert_eq!(refused, Some(Skip::VertexStride(0x1_0000_0008)));
            let (desc, skip) = GeometryDesc::classify(&tri(dxgi::R32G32B32_FLOAT, 0x1_0000_000c), extra);
            assert_eq!((desc.vertex_format, desc.vertex_stride, skip), (mtl_format::FLOAT3, 12, None));
        }
        // The base formats do not depend on the switch.
        for extra in [false, true] {
            let (desc, skip) = GeometryDesc::classify(&tri(dxgi::R16G16B16A16_FLOAT, 8), extra);
            assert_eq!((desc.vertex_format, skip), (mtl_format::HALF3, None));
        }
        // Formats outside tier 1.0 stay skipped either way.
        for odd in [dxgi::UNKNOWN, 11, 24, 28, 31, 35, 49, 51, 2] {
            assert_eq!(extra_vertex_format(odd), None);
            assert_eq!(GeometryDesc::classify(&tri(odd, 8), true).1, Some(Skip::VertexFormat(odd)));
        }
        // Off unless the environment says `1`.
        assert!(!extra_vertex_formats() || std::env::var("VICTORY_RT_EXTRA_VERTEX_FORMATS").as_deref() == Ok("1"));
    }

    /// `VICTORY_RT_XBOX_DECODE`: off, every geometry classifies as before
    /// (nothing for the decoder); on, as the console builder reads it,
    /// whatever the two older switches say.
    #[test]
    fn xbox_decode_classifies_as_the_console_builder_reads() {
        use crate::rt_xbox_decode::{Decode, Indices};
        let tri = |vertex_format, vertex_stride, index_format, index_va| Geometry {
            flags: geometry_flags::OPAQUE,
            shape: Shape::Triangles(Triangles {
                index_format,
                vertex_format,
                index_count: 9,
                vertex_count: 5,
                index_va,
                vertex_va: 0x2000,
                vertex_stride,
                ..Triangles::default()
            }),
        };
        let shapes = [
            tri(dxgi::R32G32_FLOAT, 0x8008, dxgi::R16_TYPELESS, 0x1002),
            tri(dxgi::R32G32_FLOAT, 8, dxgi::UNKNOWN, 0),
            tri(dxgi::R32G32B32_FLOAT, 12, dxgi::R16_TYPELESS, 0x1000),
            tri(dxgi::R32G32B32_FLOAT, 0x800c, dxgi::R16_UINT, 0x1000),
            tri(dxgi::R32G32B32_FLOAT, 12, dxgi::R16_UINT, 0x1000),
            tri(dxgi::R32G32B32_FLOAT, 12, dxgi::R32_UINT, 0x1000),
            tri(dxgi::R32G32B32_FLOAT, 12, dxgi::UNKNOWN, 0),
            tri(dxgi::R32G32B32_FLOAT, 0, dxgi::R16_UINT, 0x1000),
            tri(dxgi::R16G16_FLOAT, 4, dxgi::R16_UINT, 0x1000),
            tri(dxgi::R32G32B32_FLOAT, 0x8000, dxgi::R16_UINT, 0x1000),
            tri(dxgi::R32G32_FLOAT, 0, dxgi::R16_TYPELESS, 0x1000),
        ];
        for extra in [false, true] {
            for typeless in [false, true] {
                for g in &shapes {
                    let off = GeometryDesc::classify_xbox(g, extra, TypelessIndex(typeless), false);
                    assert_eq!(off, GeometryDesc::classify_parts(g, extra, TypelessIndex(typeless)), "{g:?}");
                    assert!(!off.0.xbox.on);
                }
                let on = |k: usize| GeometryDesc::classify_xbox(&shapes[k], extra, TypelessIndex(typeless), true);
                // Format 16 with the flag and meshlet indices: Float3 at 12, u16 at IB & !3.
                let (d, skip) = on(0);
                assert_eq!(skip, None);
                assert_eq!(
                    (d.vertex_format, d.vertex_stride, d.index_type, d.index_va, d.triangle_count, d.vertex_va),
                    (mtl_format::FLOAT3, 12, 1, 0x1000, 3, 0x2000)
                );
                assert_eq!(
                    d.xbox,
                    Decode {
                        on: true,
                        q16: true,
                        indices: Indices::Meshlet,
                        raw_stride: 0x8008,
                        vertex_format: dxgi::R32G32_FLOAT,
                        index_format: dxgi::R16_TYPELESS,
                        staged_vertex: None,
                        staged_index: None,
                    }
                );
                assert!(d.xbox.flip() && d.xbox.stride() == 8);
                // Format 16 without indices: its vertices only.
                let (d, skip) = on(1);
                assert_eq!((skip, d.xbox.q16, d.xbox.indices, d.triangle_count, d.index_type), (None, true, Indices::None, 1, 0));
                // Format 6 with meshlet indices: the title's vertices, the indices expanded.
                let (d, skip) = on(2);
                assert_eq!((skip, d.xbox.q16, d.xbox.indices, d.vertex_stride), (None, false, Indices::Meshlet, 12));
                // The flag off a typed geometry's step.
                let (d, skip) = on(3);
                assert_eq!((skip, d.vertex_stride, d.xbox.indices, d.xbox.flip()), (None, 12, Indices::U16, true));
                // Typed indices are checked, a geometry without indices is not the decoder's.
                assert_eq!(on(4).0.xbox.indices, Indices::U16);
                assert!(on(4).0.xbox.on);
                assert_eq!(on(5).0.xbox.indices, Indices::U32);
                assert_eq!(on(6), GeometryDesc::classify_parts(&shapes[6], extra, TypelessIndex(typeless)));
                // A literal 0 stays packed for a base format.
                assert_eq!((on(7).0.vertex_stride, on(7).1), (12, None));
                // The other two-component formats follow the older switch.
                assert_eq!(on(8).1, (!extra).then_some(Skip::VertexFormat(dxgi::R16G16_FLOAT)));
                // Nothing left of the step: the plan refuses it.
                let (d, skip) = on(9);
                assert_eq!((skip, d.xbox.on, d.xbox.stride()), (None, true, 0));
                let (d, skip) = on(10);
                assert_eq!((skip, d.xbox.on, d.xbox.stride()), (None, true, 0));
            }
        }
        let refused = GeometryDesc { vertex_va: 1, triangle_count: 3, opaque: true, no_duplicate_anyhit: true, ..GeometryDesc::default() };
        assert_eq!(refused.emptied(), GeometryDesc { opaque: true, no_duplicate_anyhit: true, ..GeometryDesc::default() });
    }

    #[test]
    fn usage_mapping() {
        use build_flags::*;
        assert_eq!(usage_bits(Kind::Bottom, ALLOW_UPDATE), usage::REFIT);
        assert_eq!(
            usage_bits(Kind::Bottom, PREFER_FAST_BUILD),
            usage::FAST_BUILD
        );
        assert_eq!(
            usage_bits(Kind::Bottom, PREFER_FAST_TRACE),
            usage::FAST_TRACE
        );
        assert_eq!(
            usage_bits(Kind::Bottom, PERFORM_UPDATE | ALLOW_COMPACTION),
            0
        );
        assert_eq!(usage_bits(Kind::Top, 0), usage::FAST_BUILD);
        assert_eq!(usage_bits(Kind::Top, ALLOW_UPDATE | PREFER_FAST_TRACE), 7);
    }

    #[test]
    fn registry_generation_and_canary() {
        let mut reg = Registry::default();
        let tlas = 0x10_0000u64;
        let blas = 0x20_0000u64;
        assert_eq!(reg.bind(blas, bind(Kind::Bottom, 1, 1)).unwrap().generation, 1);
        let top = reg.bind(tlas, bind(Kind::Top, 2, 16)).unwrap().clone();
        assert_eq!(top.slot, 1);
        assert!(!top.built);
        assert_eq!(reg.take_dirty_slots(), vec![(1, 0x1002)]);
        assert_eq!(
            reg.rebuilt(tlas, 3, image_len(Kind::Top, 3))
                .unwrap()
                .generation,
            2
        );
        assert!(reg.get(tlas).unwrap().built);
        assert_eq!(reg.bottom(blas), None, "made but never built");
        reg.rebuilt(blas, 1, image_len(Kind::Bottom, 0));
        assert!(reg.bottom(blas).is_some());

        // Copy-compact: the copy names the same object, with a slot of its own.
        let compact = 0x30_0000u64;
        assert!(reg.copy(compact, tlas, u64::MAX));
        assert!(
            reg.copy(compact, tlas, u64::MAX),
            "again: the object both name stays live"
        );
        assert!(reg.take_retired().is_empty());
        let copy = reg.get(compact).unwrap().clone();
        assert_eq!((copy.object, copy.resource_id, copy.slot), (2, 0x1002, 2));
        assert!(copy.built);
        assert!(copy.generation > reg.get(tlas).unwrap().generation);
        assert_eq!(reg.objects(), 2);
        assert!(!reg.copy(0x40_0000, 0x50_0000, u64::MAX), "an unknown source");
        // The source goes: the object lives on in the copy.
        reg.remove(tlas);
        assert!(reg.take_retired().is_empty());
        assert_eq!(reg.slot_resource(1), 0);
        assert_eq!(reg.slot_resource(2), 0x1002);

        // Growth of a top level's capacity: a new object at the same
        // address keeps the slot and retires the old one with its heap bytes.
        let grown = reg.bind(compact, bind(Kind::Top, 3, 64)).unwrap().clone();
        assert_eq!(grown.slot, 2);
        assert_eq!(grown.generation, copy.generation + 1);
        assert_eq!(
            reg.take_retired(),
            vec![Retired {
                object: 2,
                heap: 1,
                heap_size: 65536
            }]
        );
        assert_eq!(reg.take_dirty_slots(), vec![(1, 0), (2, 0x1003)]);

        // The canary: only visible stubs are checked.
        let read = |magic_at: u64| move |va: u64| (va == magic_at + STUB as u64).then_some(MAGIC);
        assert_eq!(reg.sweep(read(compact)), 0, "nothing visible yet");
        let entry_id = reg.get(blas).unwrap().entry_id;
        reg.mark_visible(blas, entry_id - 1);
        assert_eq!(
            reg.sweep(read(compact)),
            0,
            "a stale entry is not visible"
        );
        reg.mark_visible(blas, entry_id);
        reg.mark_visible(compact, reg.get(compact).unwrap().entry_id);
        assert_eq!(
            reg.sweep(read(compact)),
            1,
            "the title overwrote the bottom level"
        );
        assert_eq!(reg.get(blas), None);
        assert!(reg.get(compact).is_some());
        assert_eq!(reg.canary_drops, 1);
        assert_eq!(
            reg.take_retired(),
            vec![Retired {
                object: 1,
                heap: 1,
                heap_size: 65536
            }]
        );
    }

    #[test]
    fn title_counts_saturate_instead_of_overflowing() {
        let boxes = |count| Geometry {
            flags: 0,
            shape: Shape::Aabbs {
                count,
                va: 0x1000,
                stride: 32,
            },
        };
        let inputs = Inputs::Geometry(vec![boxes(u64::MAX), boxes(u64::MAX), boxes(7)]);
        assert_eq!(inputs.elements(), u64::MAX);
        assert_eq!(inputs.elements_u32(), u32::MAX);
        for kind in [Kind::Top, Kind::Bottom] {
            for n in [u64::MAX, u64::MAX / 64, u64::MAX / 128 + 1, 1 << 60] {
                let size = prebuild_size(kind, n);
                assert_eq!(size % 1024, 0);
                assert!(size >= prebuild_size(kind, 1 << 20), "{kind:?} {n}");
            }
        }
        assert_eq!(
            image_len(Kind::Top, u32::MAX),
            384 + 128 * u64::from(u32::MAX)
        );
        assert_eq!(compacted_size(Kind::Top, 6, Compact::Min), 1024);
        assert_eq!(
            compacted_size(Kind::Top, 6, Compact::Max),
            prebuild_size(Kind::Top, 6)
        );
    }

    #[test]
    fn a_retired_object_is_not_bound_again_until_released() {
        let mut reg = Registry::default();
        let va = 0x10_0000u64;
        reg.bind(va, bind(Kind::Bottom, 1, 1)).unwrap();
        reg.remove(va);
        assert_eq!(reg.take_retired().len(), 1);
        assert!(reg.is_dead(1));
        assert_eq!(reg.bind(va, bind(Kind::Bottom, 1, 1)), None, "not resurrected");
        assert!(reg.get(va).is_none() && reg.objects() == 0);
        assert!(reg.take_retired().is_empty(), "retired once");
        // The bridge released it: the handle may name a new object.
        reg.released(1);
        assert!(reg.bind(va, bind(Kind::Bottom, 1, 1)).is_some());
        assert_eq!(reg.refs(1), 1);
        assert_eq!(reg.addresses_of(1), vec![va]);
    }

    #[test]
    fn registry_drops_overlapped_structures_and_overflows_slots() {
        let mut reg = Registry::default();
        let base = 0x100_0000u64;
        // A top level of 16 instances covers 0x180 + 16·128 = 0x980 bytes.
        reg.bind(base, bind(Kind::Top, 1, 16));
        reg.bind(base + 0x800, bind(Kind::Bottom, 2, 1));
        assert_eq!(
            reg.len(),
            1,
            "the bottom level was placed inside the top level's image"
        );
        assert_eq!(reg.get(base), None);
        assert_eq!(reg.take_retired().len(), 1);
        // A bottom level at `base` covers only 0x180 bytes: +0x800 stays.
        reg.bind(base, bind(Kind::Bottom, 3, 1));
        assert_eq!(reg.len(), 2);
        assert!(reg.get(base + 0x800).is_some());
        // One that straddles the start of another drops it.
        reg.bind(base + 0x700, bind(Kind::Top, 4, 4));
        assert!(reg.get(base + 0x800).is_none());
        assert!(reg.get(base).is_some());

        let mut reg = Registry::default();
        for i in 0..TLAS_SLOTS as u64 + 2 {
            reg.bind(0x1000_0000 + i * 0x10_0000, bind(Kind::Top, 10 + i, 4));
        }
        assert_eq!(reg.slot_overflows, 2);
        let slots: Vec<u8> = (0..TLAS_SLOTS as u64 + 2)
            .map(|i| reg.get(0x1000_0000 + i * 0x10_0000).unwrap().slot)
            .collect();
        assert_eq!(slots, [1, 2, 3, 4, 5, 6, 7, 8, 0, 0]);
        // The stubs of the two without a slot are out of the lifter's range.
        let stub_slots: Vec<u32> = (0..TLAS_SLOTS as u64 + 2)
            .map(|i| reg.get(0x1000_0000 + i * 0x10_0000).unwrap().stub_slot())
            .collect();
        assert_eq!(stub_slots, [1, 2, 3, 4, 5, 6, 7, 8, SLOT_OUT_OF_RANGE, SLOT_OUT_OF_RANGE]);
        assert_eq!(read_stub(&header_image(&Stub { slot: SLOT_OUT_OF_RANGE, ..Stub::default() })).unwrap().slot,
            SLOT_OUT_OF_RANGE);
        reg.bind(0x3000_0000, bind(Kind::Bottom, 98, 1));
        assert_eq!(reg.get(0x3000_0000).unwrap().stub_slot(), 0, "a bottom level is slot 0");
        reg.remove(0x1000_0000 + 3 * 0x10_0000);
        reg.bind(0x2000_0000, bind(Kind::Top, 99, 4));
        assert_eq!(
            reg.get(0x2000_0000).unwrap().slot,
            4,
            "a freed slot is taken again"
        );
    }
}
