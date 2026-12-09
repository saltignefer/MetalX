//! Intercepts the title's ray-tracing structure builder,
//! `XboxBvhBuilder.dll`: the seven methods the executable imports, as
//! `ffx` does for the FidelityFX loader.
//!
//! `VICTORY_RT` (`victory_gpu::rt::mode`) decides:
//! - `off` (the default): nothing is hooked; the title binds the DLL's own
//!   exports and this module does not run at all.
//! - `log`: every import is hooked, its descriptors read and logged
//!   (`tracing` target `rt`), and the call forwarded unchanged.
//! - `native` (armed by `VICTORY_METAL_NATIVE_RT=1`): builds, rehydrations
//!   and compacting copies go to `victory_gpu::rt` when its recorder takes
//!   them; the constructor, destructor, `Set64BitMortonCodes` and
//!   `GetRaytracingAccelerationStructurePrebuildInfo` always stay with the
//!   DLL (the title then allocates the console's sizes, which our image
//!   fits by construction).
//!
//! The methods are x64 member functions: `this` comes first, in `rcx`.
//! Descriptor layouts: the D3D12 DXR structures (PC sizes) and the
//! console's batched descriptor, from the DLL's disassembly (M0 report,
//! Track 2): `Inputs` 24 bytes, `BuildDesc` 48, `BATCHED_DESC2` 80 (+48
//! postbuild count, +56 their pointer, +64..80 zero in the DLL's own path),
//! `PostbuildDesc` 16 (type at +8), `PrebuildInfo` 24, and the geometry
//! descriptor the PC's 56: the DLL indexes a geometry array at 0x38 bytes
//! everywhere (the prebuild's triangle count at RVA 0x142cb, the build's
//! descriptor copy of `NumDescs * 0x38` bytes at RVA 0x1ce86, the rehydrate
//! validation at RVA 0x21ac2), so the array is read whole at that stride.
//! A descriptor Metal cannot take (an index or vertex format it has no
//! form for) stays an empty geometry of a native build: its ids keep their
//! place, and the build's other geometries and every other build of the
//! call stay ours.

use std::ffi::c_void;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use victory_gpu::rt::{self, Build, Geometry, Inputs, Mode, Postbuild, Shape, Triangles};

pub const BUILDER: &str = "XboxBvhBuilder.dll";

/// The seven exports the executable imports, in hook order.
pub const NAMES: [&str; 7] = [
    "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z",
    "??1XboxBvhBuilder@@QEAA@XZ",
    "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z",
    "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
    "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
    "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
    "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
];

/// The DLL's other five exports: the executable does not import them, and
/// they are never hooked.
pub const NOT_IMPORTED: [&str; 5] = [
    "?BuildRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@IPEBUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC@@@Z",
    "?CpuValidateResultX@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z",
    "?RehydrateRaytracingAccelerationStructureBatchedX@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z",
    "?RehydrateRaytracingAccelerationStructureX@XboxBvhBuilder@@QEAAJPEAUID3D12Device11@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z",
    "?ValidateRehydrateAccelerationStructureBuildDesc@XboxBvhBuilder@@QEAAJPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z",
];

const CTOR: usize = 0;
const DTOR: usize = 1;
const MORTON: usize = 2;
const PREBUILD: usize = 3;
const BUILD: usize = 4;
const REHYDRATE: usize = 5;
const COPY: usize = 6;

const S_OK: i32 = 0;
const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;

// ---------------------------------------------------------------------------
// Descriptor layouts
// ---------------------------------------------------------------------------

pub const INPUTS_BYTES: usize = 24;
pub const BUILD_DESC_BYTES: usize = 48;
pub const BATCHED_DESC2_BYTES: usize = 80;
pub const POSTBUILD_DESC_BYTES: usize = 16;
pub const PREBUILD_INFO_BYTES: usize = 24;
pub const STREAM_DESC_BYTES: usize = 16;
/// `D3D12_RAYTRACING_GEOMETRY_DESC`, as on PC: the DLL's stride (module
/// docs).
pub const GEOMETRY_DESC_BYTES: usize = 56;

/// `D3D12_ELEMENTS_LAYOUT`.
const LAYOUT_ARRAY: u32 = 0;
const LAYOUT_ARRAY_OF_POINTERS: u32 = 1;

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
}

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawInputs {
    pub kind: u32,
    pub flags: u32,
    pub count: u32,
    pub layout: u32,
    /// Instance descriptors' address, or the geometry descriptors (or the
    /// pointers to them).
    pub descs: u64,
}

impl RawInputs {
    pub fn parse(bytes: &[u8]) -> Self {
        Self {
            kind: u32_at(bytes, 0),
            flags: u32_at(bytes, 4),
            count: u32_at(bytes, 8),
            layout: u32_at(bytes, 12),
            descs: u64_at(bytes, 16),
        }
    }
}

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawBuildDesc {
    pub dest: u64,
    pub inputs: RawInputs,
    pub source: u64,
    pub scratch: u64,
}

impl RawBuildDesc {
    pub fn parse(bytes: &[u8]) -> Self {
        Self {
            dest: u64_at(bytes, 0),
            inputs: RawInputs::parse(&bytes[8..8 + INPUTS_BYTES]),
            source: u64_at(bytes, 32),
            scratch: u64_at(bytes, 40),
        }
    }
}

/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawBatchedDesc2 {
    pub build: RawBuildDesc,
    pub postbuild_count: u32,
    pub postbuild: u64,
    /// +64..+80: zero in the DLL's own path; meaning unknown.
    pub tail: [u64; 2],
}

impl RawBatchedDesc2 {
    pub fn parse(bytes: &[u8]) -> Self {
        Self {
            build: RawBuildDesc::parse(&bytes[..BUILD_DESC_BYTES]),
            postbuild_count: u32_at(bytes, 48),
            postbuild: u64_at(bytes, 56),
            tail: [u64_at(bytes, 64), u64_at(bytes, 72)],
        }
    }
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC`.
pub fn parse_postbuild(bytes: &[u8]) -> Postbuild {
    Postbuild {
        dest: u64_at(bytes, 0),
        info: u32_at(bytes, 8),
    }
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO`: result, scratch
/// and update-scratch sizes.
pub fn parse_prebuild_info(bytes: &[u8]) -> [u64; 3] {
    [u64_at(bytes, 0), u64_at(bytes, 8), u64_at(bytes, 16)]
}

/// One `D3D12_RAYTRACING_GEOMETRY_DESC`.
pub fn parse_geometry(bytes: &[u8]) -> Geometry {
    let flags = u32_at(bytes, 4);
    let shape = match u32_at(bytes, 0) {
        0 => Shape::Triangles(Triangles {
            transform_va: u64_at(bytes, 8),
            index_format: u32_at(bytes, 16),
            vertex_format: u32_at(bytes, 20),
            index_count: u32_at(bytes, 24),
            vertex_count: u32_at(bytes, 28),
            index_va: u64_at(bytes, 32),
            vertex_va: u64_at(bytes, 40),
            vertex_stride: u64_at(bytes, 48),
        }),
        1 => Shape::Aabbs {
            count: u64_at(bytes, 8),
            va: u64_at(bytes, 16),
            stride: u64_at(bytes, 24),
        },
        other => Shape::Unknown(other),
    };
    Geometry { flags, shape }
}

/// `len` bytes of title memory at `va`, `None` for a null address or a
/// length no slice can have.
///
/// # Safety
/// A non-null `va` must be readable for `len` bytes while the result lives.
unsafe fn title<'a>(va: u64, len: usize) -> Option<&'a [u8]> {
    if va == 0 || len > isize::MAX as usize {
        return None;
    }
    // SAFETY: the caller's contract.
    Some(unsafe { std::slice::from_raw_parts(va as usize as *const u8, len) })
}

/// `count` items of `size` bytes, `None` past `usize`.
fn array_len(size: usize, count: usize) -> Option<usize> {
    size.checked_mul(count)
}

/// The inputs as values: geometry descriptors copied (they live only for
/// the call), instances left in title memory.
///
/// # Safety
/// The descriptor addresses in `inputs` must be the title's, live for the call.
pub unsafe fn read_inputs(inputs: &RawInputs) -> Option<Inputs> {
    match rt::Kind::from_d3d12(inputs.kind)? {
        rt::Kind::Top => {
            let pointers = match inputs.layout {
                LAYOUT_ARRAY => false,
                LAYOUT_ARRAY_OF_POINTERS => true,
                _ => return None,
            };
            Some(Inputs::Instances {
                va: inputs.descs,
                pointers,
                count: inputs.count,
            })
        }
        rt::Kind::Bottom => {
            let count = inputs.count as usize;
            if count == 0 {
                return Some(Inputs::Geometry(Vec::new()));
            }
            let geometry = match inputs.layout {
                LAYOUT_ARRAY => {
                    // SAFETY: the title's array of `count` descriptors, as
                    // many bytes as the DLL reads of it.
                    let all =
                        unsafe { title(inputs.descs, array_len(GEOMETRY_DESC_BYTES, count)?) }?;
                    all.chunks_exact(GEOMETRY_DESC_BYTES)
                        .map(parse_geometry)
                        .collect()
                }
                LAYOUT_ARRAY_OF_POINTERS => {
                    // SAFETY: the title's array of `count` pointers.
                    let table = unsafe { title(inputs.descs, array_len(8, count)?) }?;
                    table
                        .chunks_exact(8)
                        // SAFETY: each pointer names one descriptor.
                        .map(|p| {
                            unsafe { title(u64_at(p, 0), GEOMETRY_DESC_BYTES) }.map(parse_geometry)
                        })
                        .collect::<Option<Vec<_>>>()?
                }
                _ => return None,
            };
            Some(Inputs::Geometry(geometry))
        }
    }
}

/// # Safety
/// As [`read_inputs`], for `desc`'s inputs.
unsafe fn read_build(
    desc: &RawBuildDesc,
    postbuild: Vec<Postbuild>,
    rehydrate: bool,
) -> Option<Build> {
    Some(Build {
        dest: desc.dest,
        source: desc.source,
        scratch: desc.scratch,
        flags: desc.inputs.flags,
        // SAFETY: the caller's contract.
        inputs: unsafe { read_inputs(&desc.inputs) }?,
        postbuild,
        rehydrate,
    })
}

/// `count` batched descriptors at `descs`, as builds (and their tails).
///
/// # Safety
/// `descs` must point at `count` live descriptors whose addresses are the
/// title's.
pub unsafe fn read_batched(descs: *const u8, count: u32) -> Option<Vec<(Build, [u64; 2])>> {
    let count = count as usize;
    if count == 0 {
        return Some(Vec::new());
    }
    // SAFETY: the caller's contract.
    let all = unsafe { title(descs as u64, array_len(BATCHED_DESC2_BYTES, count)?) }?;
    all.chunks_exact(BATCHED_DESC2_BYTES)
        .map(|bytes| {
            let desc = RawBatchedDesc2::parse(bytes);
            let n = desc.postbuild_count as usize;
            let postbuild = if n == 0 {
                Vec::new()
            } else {
                // SAFETY: `n` postbuild descriptors at the given address.
                unsafe { title(desc.postbuild, array_len(POSTBUILD_DESC_BYTES, n)?) }?
                    .chunks_exact(POSTBUILD_DESC_BYTES)
                    .map(parse_postbuild)
                    .collect()
            };
            // SAFETY: the caller's contract.
            Some((
                unsafe { read_build(&desc.build, postbuild, false) }?,
                desc.tail,
            ))
        })
        .collect()
}

/// `count` plain build descriptors at `descs` (rehydration: no postbuild).
///
/// # Safety
/// As [`read_batched`], for 48-byte descriptors.
pub unsafe fn read_rehydrate(descs: *const u8, count: u32) -> Option<Vec<Build>> {
    let count = count as usize;
    if count == 0 {
        return Some(Vec::new());
    }
    // SAFETY: the caller's contract.
    let all = unsafe { title(descs as u64, array_len(BUILD_DESC_BYTES, count)?) }?;
    all.chunks_exact(BUILD_DESC_BYTES)
        // SAFETY: the caller's contract.
        .map(|bytes| unsafe { read_build(&RawBuildDesc::parse(bytes), Vec::new(), true) })
        .collect()
}

// ---------------------------------------------------------------------------
// The hooks
// ---------------------------------------------------------------------------

type Ctor = extern "system" fn(*mut c_void, *mut c_void, u8) -> *mut c_void;
type Dtor = extern "system" fn(*mut c_void);
type Morton = extern "system" fn(*mut c_void, u8);
type PrebuildInfo = extern "system" fn(*mut c_void, *const u8, *const u8, *mut u8);
type BuildBatched = extern "system" fn(*mut c_void, *mut c_void, u32, *const u8);
type Rehydrate = extern "system" fn(*mut c_void, *mut c_void, u32, *const u8, *const u64) -> i32;
type CopyFn = extern "system" fn(*mut c_void, *mut c_void, u64, u64, u32);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Builder {
    base: usize,
    exports: [usize; 7],
}

static REAL: RwLock<Builder> = RwLock::new(Builder {
    base: 0,
    exports: [0; 7],
});
/// The mode the builder was observed with (`Mode as u8`); hooks exist only
/// when it is not `Off`.
static ACTIVE: AtomicU8 = AtomicU8::new(0);
static CALLS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// Descriptor reads, for the zero-impact check.
static READS: AtomicU64 = AtomicU64::new(0);

#[cfg(any(windows, test))]
fn mode_code(mode: Mode) -> u8 {
    match mode {
        Mode::Off => 0,
        Mode::Log => 1,
        Mode::Native => 2,
    }
}

fn active() -> Mode {
    match ACTIVE.load(Ordering::Relaxed) {
        1 => Mode::Log,
        2 => Mode::Native,
        _ => Mode::Off,
    }
}

fn real(slot: usize) -> usize {
    REAL.read().unwrap_or_else(|e| e.into_inner()).exports[slot]
}

/// Calls of each import so far, in [`NAMES`] order.
pub fn calls() -> [u64; 7] {
    std::array::from_fn(|i| CALLS[i].load(Ordering::Relaxed))
}

/// Counts a call of `slot`; whether to log it (the first 8, then powers of
/// two).
fn note(slot: usize) -> (u64, bool) {
    let n = CALLS[slot].fetch_add(1, Ordering::Relaxed) + 1;
    (n, n <= 8 || n.is_power_of_two())
}

fn read_marker() {
    READS.fetch_add(1, Ordering::Relaxed);
}

extern "system" fn ctor(this: *mut c_void, device: *mut c_void, flag: u8) -> *mut c_void {
    let (n, log) = note(CTOR);
    if log {
        tracing::info!(target: "rt", n, ?this, ?device, flag, "XboxBvhBuilder::XboxBvhBuilder");
    }
    match real(CTOR) {
        0 => this,
        // SAFETY: the DLL's constructor, with the title's arguments.
        address => unsafe { std::mem::transmute::<usize, Ctor>(address)(this, device, flag) },
    }
}

extern "system" fn dtor(this: *mut c_void) {
    let (n, log) = note(DTOR);
    if log {
        tracing::info!(target: "rt", n, ?this, "XboxBvhBuilder::~XboxBvhBuilder");
    }
    if let address @ 1.. = real(DTOR) {
        // SAFETY: the DLL's destructor, with the title's arguments.
        unsafe { std::mem::transmute::<usize, Dtor>(address)(this) }
    }
}

extern "system" fn morton(this: *mut c_void, enable: u8) {
    let (n, log) = note(MORTON);
    if log {
        tracing::info!(target: "rt", n, enable, "XboxBvhBuilder::Set64BitMortonCodes");
    }
    if let address @ 1.. = real(MORTON) {
        // SAFETY: the DLL's method, with the title's arguments.
        unsafe { std::mem::transmute::<usize, Morton>(address)(this, enable) }
    }
}

extern "system" fn prebuild(
    this: *mut c_void,
    inputs: *const u8,
    stream: *const u8,
    info: *mut u8,
) {
    let (n, log) = note(PREBUILD);
    if let address @ 1.. = real(PREBUILD) {
        // SAFETY: the DLL's method, with the title's arguments.
        unsafe { std::mem::transmute::<usize, PrebuildInfo>(address)(this, inputs, stream, info) }
    }
    if !log || active() == Mode::Off {
        return;
    }
    read_marker();
    // SAFETY: the title passes its inputs, stream descriptor and answer.
    let (raw, stream, sizes) = unsafe {
        (
            title(inputs as u64, INPUTS_BYTES).map(RawInputs::parse),
            title(stream as u64, STREAM_DESC_BYTES).map(|b| [u64_at(b, 0), u64_at(b, 8)]),
            title(info as u64, PREBUILD_INFO_BYTES).map(parse_prebuild_info),
        )
    };
    // Our image must fit what the DLL sized; the formula is xcl's.
    let ours = raw.and_then(|r| {
        let kind = rt::Kind::from_d3d12(r.kind)?;
        // SAFETY: as above.
        let elements = unsafe { read_inputs(&r) }.map_or(u64::from(r.count), |i| i.elements());
        Some((
            rt::prebuild_size(kind, elements),
            rt::image_len(kind, if kind == rt::Kind::Top { r.count } else { 0 }),
        ))
    });
    tracing::info!(
        target: "rt", n, inputs = ?raw, ?stream, dll = ?sizes, formula_and_image = ?ours,
        fits = ?sizes.zip(ours).map(|(s, (_, image))| image <= s[0]),
        "XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo"
    );
}

/// What `log` mode says about one build.
fn log_build(n: u64, i: usize, build: &Build, tail: Option<[u64; 2]>, raw_layout: u32) {
    let summary = match &build.inputs {
        Inputs::Geometry(geometry) => {
            // (vertex format, stride) and index formats seen, at most four
            // each; Metal's own verdict on each geometry.
            let mut formats: Vec<(u32, u64)> = Vec::new();
            let mut index_formats: Vec<u32> = Vec::new();
            for g in geometry {
                if let Shape::Triangles(t) = g.shape {
                    if !formats.contains(&(t.vertex_format, t.vertex_stride)) && formats.len() < 4 {
                        formats.push((t.vertex_format, t.vertex_stride));
                    }
                    if !index_formats.contains(&t.index_format) && index_formats.len() < 4 {
                        index_formats.push(t.index_format);
                    }
                }
            }
            let unsupported = geometry
                .iter()
                .filter(|g| !rt::GeometryDesc::from_geometry(g).1)
                .count();
            format!(
                "{} geometries, (format, stride) {formats:?}, index formats {index_formats:?}, \
                 {unsupported} not for Metal",
                geometry.len()
            )
        }
        Inputs::Instances {
            va,
            pointers,
            count,
        } => format!("{count} instances at {va:#x}, pointers {pointers}"),
    };
    tracing::info!(
        target: "rt", n, i, dest = build.dest, source = build.source, scratch = build.scratch,
        flags = build.flags, kind = ?build.kind(), layout = raw_layout,
        dest_is_source = build.dest == build.source, update = build.is_update(),
        postbuild = ?build.postbuild, ?tail, rehydrate = build.rehydrate, "{summary}"
    );
}

extern "system" fn build_batched(
    this: *mut c_void,
    list: *mut c_void,
    count: u32,
    descs: *const u8,
) {
    let (n, log) = note(BUILD);
    let mode = active();
    let builds = (mode != Mode::Off).then(|| {
        read_marker();
        // SAFETY: the title passes `count` live descriptors.
        unsafe { read_batched(descs, count) }
    });
    if log {
        match &builds {
            Some(Some(builds)) => {
                // SAFETY: read whole above.
                let all = unsafe { title(descs as u64, BATCHED_DESC2_BYTES * builds.len()) }
                    .unwrap_or_default();
                for (i, ((build, tail), raw)) in builds
                    .iter()
                    .zip(all.chunks_exact(BATCHED_DESC2_BYTES))
                    .enumerate()
                {
                    let inputs = RawBatchedDesc2::parse(raw).build.inputs;
                    log_build(n, i, build, Some(*tail), inputs.layout);
                }
            }
            Some(None) => {
                tracing::warn!(target: "rt", n, count, "BuildRaytracingAccelerationStructureBatched2X: unreadable descriptors; the whole call stays with the DLL");
            }
            None => {}
        }
        tracing::info!(target: "rt", n, ?list, count, ?mode, "XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X");
    }
    if mode == Mode::Native
        && let Some(Some(builds)) = builds
        && rt::record_build(list as usize, builds.into_iter().map(|(b, _)| b).collect())
    {
        return;
    }
    if let address @ 1.. = real(BUILD) {
        // SAFETY: the DLL's method, with the title's arguments.
        unsafe { std::mem::transmute::<usize, BuildBatched>(address)(this, list, count, descs) }
    }
}

extern "system" fn rehydrate(
    this: *mut c_void,
    list: *mut c_void,
    count: u32,
    descs: *const u8,
    extra: *const u64,
) -> i32 {
    let (n, log) = note(REHYDRATE);
    let mode = active();
    let builds = (mode != Mode::Off).then(|| {
        read_marker();
        // SAFETY: the title passes `count` live descriptors.
        unsafe { read_rehydrate(descs, count) }
    });
    if log {
        // The fourth argument's meaning is unknown: its first value (how
        // many follow is not known either, so no more is read), and none
        // of an empty batch's.
        let first = if count > 0 {
            // SAFETY: if not null, it points at a u64 (by the signature).
            unsafe { title(extra as u64, 8) }.map(|b| u64_at(b, 0))
        } else {
            None
        };
        match &builds {
            Some(Some(builds)) => {
                // SAFETY: read whole above.
                let all = unsafe { title(descs as u64, BUILD_DESC_BYTES * builds.len()) }
                    .unwrap_or_default();
                for (i, (build, raw)) in builds
                    .iter()
                    .zip(all.chunks_exact(BUILD_DESC_BYTES))
                    .enumerate()
                {
                    log_build(n, i, build, None, RawBuildDesc::parse(raw).inputs.layout);
                }
            }
            Some(None) => {
                tracing::warn!(target: "rt", n, count, "RehydrateRaytracingAccelerationStructureBatched2X: unreadable descriptors; the whole call stays with the DLL");
            }
            None => {}
        }
        tracing::info!(target: "rt", n, ?list, count, ?extra, ?first, ?mode, "XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X");
    }
    if mode == Mode::Native
        && let Some(Some(builds)) = builds
    {
        // The DLL refuses a rehydrate with nothing to rehydrate from: no
        // `extra` and no source (RVA 0x1478a..0x14791 -> 0x14827).
        if extra.is_null() && builds.iter().any(|b| b.source == 0) {
            return E_INVALIDARG;
        }
        if rt::record_build(list as usize, builds) {
            return S_OK;
        }
    }
    match real(REHYDRATE) {
        0 => S_OK,
        // SAFETY: the DLL's method, with the title's arguments.
        address => unsafe {
            std::mem::transmute::<usize, Rehydrate>(address)(this, list, count, descs, extra)
        },
    }
}

extern "system" fn copy(this: *mut c_void, list: *mut c_void, dst: u64, src: u64, mode_value: u32) {
    let (n, log) = note(COPY);
    let mode = active();
    if log {
        tracing::info!(target: "rt", n, ?list, dst, src, copy_mode = mode_value, ?mode, "XboxBvhBuilder::CopyRaytracingAccelerationStructure");
    }
    // The DLL does something only for compacting copies.
    if mode == Mode::Native
        && mode_value == rt::copy_mode::COMPACT
        && rt::record_copy(
            list as usize,
            rt::Copy {
                dst,
                src,
                mode: mode_value,
            },
        )
    {
        return;
    }
    if let address @ 1.. = real(COPY) {
        // SAFETY: the DLL's method, with the title's arguments.
        unsafe { std::mem::transmute::<usize, CopyFn>(address)(this, list, dst, src, mode_value) }
    }
}

fn hooks() -> [usize; 7] {
    [
        ctor as *const () as usize,
        dtor as *const () as usize,
        morton as *const () as usize,
        prebuild as *const () as usize,
        build_batched as *const () as usize,
        rehydrate as *const () as usize,
        copy as *const () as usize,
    ]
}

/// Our address for import `name`: only in `log` or `native`, and only for
/// an export the DLL has.
fn hook_address(builder: &Builder, mode: Mode, name: &str) -> Option<usize> {
    if mode == Mode::Off {
        return None;
    }
    let slot = NAMES.iter().position(|&export| export == name)?;
    (builder.exports[slot] != 0).then(|| hooks()[slot])
}

/// Records the DLL mapped at `base` (its exports by name from `export`)
/// for `mode`. `Off` records nothing: no hook will exist.
#[cfg(any(windows, test))]
fn observe(base: usize, mode: Mode, export: impl Fn(&str) -> Option<usize>) {
    ACTIVE.store(mode_code(mode), Ordering::Relaxed);
    if mode == Mode::Off {
        *REAL.write().unwrap_or_else(|e| e.into_inner()) = Builder::default();
        return;
    }
    let builder = Builder {
        base,
        exports: NAMES.map(|name| export(name).unwrap_or(0)),
    };
    let found = builder.exports.iter().filter(|&&a| a != 0).count();
    tracing::info!(target: "rt", ?mode, base, found, "XboxBvhBuilder.dll intercepted");
    *REAL.write().unwrap_or_else(|e| e.into_inner()) = builder;
}

#[cfg(windows)]
pub fn observe_loader(name: &str, image: &victory_loader::LoadedImage) {
    if name.eq_ignore_ascii_case(BUILDER) {
        observe(image.base(), rt::mode(), |export| image.export(export));
    }
}

pub fn forget_loader(base: usize) {
    let mut builder = REAL.write().unwrap_or_else(|e| e.into_inner());
    if builder.base == base {
        *builder = Builder::default();
    }
}

/// Wraps the title DLL resolver after the builder's exports are recorded.
pub struct Intercept<'a>(pub &'a dyn victory_loader::ImportResolver);

impl victory_loader::ImportResolver for Intercept<'_> {
    fn resolve(&self, dll: &str, symbol: &victory_pe::ImportSymbol) -> victory_loader::Resolution {
        use victory_loader::{Provenance, Resolution};

        if dll.eq_ignore_ascii_case(BUILDER)
            && let victory_pe::ImportSymbol::Name { name, .. } = symbol
            && let Some(address) = hook_address(
                &REAL.read().unwrap_or_else(|e| e.into_inner()),
                active(),
                name,
            )
        {
            return Resolution::Found {
                address,
                provenance: Provenance::Hle,
            };
        }
        self.0.resolve(dll, symbol)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    use victory_loader::{ImportResolver, Provenance, Resolution};
    use victory_pe::ImportSymbol;

    use super::*;

    /// The hooks share process-wide state.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn put32(b: &mut [u8], at: usize, v: u32) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn put64(b: &mut [u8], at: usize, v: u64) {
        b[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }

    fn triangles(vertex_format: u32, stride: u64) -> [u8; GEOMETRY_DESC_BYTES] {
        let mut g = [0u8; GEOMETRY_DESC_BYTES];
        put32(&mut g, 0, 0);
        put32(&mut g, 4, rt::geometry_flags::OPAQUE);
        put64(&mut g, 8, 0x7000);
        put32(&mut g, 16, rt::dxgi::R32_UINT);
        put32(&mut g, 20, vertex_format);
        put32(&mut g, 24, 36);
        put32(&mut g, 28, 24);
        put64(&mut g, 32, 0x1_0000);
        put64(&mut g, 40, 0x2_0000);
        put64(&mut g, 48, stride);
        g
    }

    fn build_desc(
        dest: u64,
        kind: u32,
        flags: u32,
        count: u32,
        layout: u32,
        descs: u64,
        source: u64,
    ) -> [u8; BUILD_DESC_BYTES] {
        let mut d = [0u8; BUILD_DESC_BYTES];
        put64(&mut d, 0, dest);
        put32(&mut d, 8, kind);
        put32(&mut d, 12, flags);
        put32(&mut d, 16, count);
        put32(&mut d, 20, layout);
        put64(&mut d, 24, descs);
        put64(&mut d, 32, source);
        put64(&mut d, 40, 0x5c_0000);
        d
    }

    fn batched(build: [u8; BUILD_DESC_BYTES], postbuild: &[u8]) -> [u8; BATCHED_DESC2_BYTES] {
        let mut b = [0u8; BATCHED_DESC2_BYTES];
        b[..BUILD_DESC_BYTES].copy_from_slice(&build);
        put32(&mut b, 48, (postbuild.len() / POSTBUILD_DESC_BYTES) as u32);
        put64(
            &mut b,
            56,
            if postbuild.is_empty() {
                0
            } else {
                postbuild.as_ptr() as u64
            },
        );
        b
    }

    fn postbuilds(types: &[u32]) -> Vec<u8> {
        types
            .iter()
            .enumerate()
            .flat_map(|(i, &t)| {
                let mut p = [0u8; POSTBUILD_DESC_BYTES];
                put64(&mut p, 0, 0x9000 + 8 * i as u64);
                put32(&mut p, 8, t);
                p
            })
            .collect()
    }

    #[test]
    fn abi_sizes_and_offsets() {
        // Inputs, 24 bytes.
        let mut inputs = [0u8; INPUTS_BYTES];
        put32(&mut inputs, 0, 1);
        put32(&mut inputs, 4, 0x21);
        put32(&mut inputs, 8, 3);
        put32(&mut inputs, 12, 1);
        put64(&mut inputs, 16, 0xabc0);
        assert_eq!(
            RawInputs::parse(&inputs),
            RawInputs {
                kind: 1,
                flags: 0x21,
                count: 3,
                layout: 1,
                descs: 0xabc0
            }
        );
        // PrebuildInfo, 24 bytes.
        let mut info = [0u8; PREBUILD_INFO_BYTES];
        put64(&mut info, 0, 4096);
        put64(&mut info, 8, 512);
        put64(&mut info, 16, 256);
        assert_eq!(parse_prebuild_info(&info), [4096, 512, 256]);
        // PostbuildDesc, 16 bytes, the type at +8.
        let post = postbuilds(&[rt::postbuild_info::CURRENT_SIZE]);
        assert_eq!(post.len(), 16);
        assert_eq!(
            parse_postbuild(&post),
            Postbuild {
                dest: 0x9000,
                info: 3
            }
        );
        // Geometry descriptors, both shapes.
        let g = parse_geometry(&triangles(rt::dxgi::R16G16B16A16_FLOAT, 8));
        let Shape::Triangles(t) = g.shape else {
            panic!("{g:?}")
        };
        assert_eq!(g.flags, 1);
        assert_eq!(
            (
                t.transform_va,
                t.index_format,
                t.vertex_format,
                t.index_count,
                t.vertex_count
            ),
            (0x7000, 42, 10, 36, 24)
        );
        assert_eq!(
            (t.index_va, t.vertex_va, t.vertex_stride),
            (0x1_0000, 0x2_0000, 8)
        );
        let mut boxes = [0u8; GEOMETRY_DESC_BYTES];
        put32(&mut boxes, 0, 1);
        put64(&mut boxes, 8, 5);
        put64(&mut boxes, 16, 0x4000);
        put64(&mut boxes, 24, 32);
        assert_eq!(
            parse_geometry(&boxes).shape,
            Shape::Aabbs {
                count: 5,
                va: 0x4000,
                stride: 32
            }
        );
        put32(&mut boxes, 0, 9);
        assert_eq!(parse_geometry(&boxes).shape, Shape::Unknown(9));

        // BuildDesc, 48 bytes; BATCHED_DESC2, 80, with 0, 1 and 3 postbuild.
        let geometry: Vec<u8> = [
            triangles(rt::dxgi::R32G32B32_FLOAT, 12),
            triangles(rt::dxgi::R16G16B16A16_SNORM, 8),
        ]
        .concat();
        let desc = build_desc(
            0x100_0000,
            1,
            rt::build_flags::ALLOW_UPDATE,
            2,
            0,
            geometry.as_ptr() as u64,
            0,
        );
        let raw = RawBuildDesc::parse(&desc);
        assert_eq!(
            (
                raw.dest,
                raw.inputs.kind,
                raw.inputs.count,
                raw.source,
                raw.scratch
            ),
            (0x100_0000, 1, 2, 0, 0x5c_0000)
        );
        for types in [&[][..], &[0][..], &[0, 2, 0x10][..]] {
            let post = postbuilds(types);
            let mut desc2 = batched(desc, &post);
            put64(&mut desc2, 64, 0x1111);
            let parsed = RawBatchedDesc2::parse(&desc2);
            assert_eq!(parsed.build, raw);
            assert_eq!(parsed.postbuild_count as usize, types.len());
            assert_eq!(parsed.tail, [0x1111, 0]);
            // SAFETY: the descriptors and what they point at are live here.
            let builds = unsafe { read_batched(desc2.as_ptr(), 1) }.unwrap();
            let (build, tail) = &builds[0];
            assert_eq!(*tail, [0x1111, 0]);
            assert_eq!(
                build.postbuild.iter().map(|p| p.info).collect::<Vec<_>>(),
                types
            );
            assert_eq!(
                build.postbuild.first().map(|p| p.dest),
                types.first().map(|_| 0x9000)
            );
            let Inputs::Geometry(g) = &build.inputs else {
                panic!()
            };
            assert_eq!(g.len(), 2);
            assert_eq!(build.inputs.elements(), 24, "36 indices: 12 triangles each");
            assert!(!build.rehydrate);
        }

        // Top level, instances by pointer; and a pointer-array bottom level.
        let tlas = build_desc(0x200_0000, 0, 0, 7, 1, 0xfeed_0000, 0x200_0000);
        // SAFETY: a top level's inputs are not read past the descriptor.
        let builds = unsafe { read_batched(batched(tlas, &[]).as_ptr(), 1) }.unwrap();
        assert_eq!(
            builds[0].0.inputs,
            Inputs::Instances {
                va: 0xfeed_0000,
                pointers: true,
                count: 7
            }
        );
        assert_eq!(builds[0].0.source, builds[0].0.dest);
        let one = triangles(rt::dxgi::R32G32B32_FLOAT, 16);
        let table = [one.as_ptr() as u64, one.as_ptr() as u64];
        let blas = build_desc(0x300_0000, 1, 0, 2, 1, table.as_ptr() as u64, 0);
        // SAFETY: the pointer table and descriptor are live.
        let builds = unsafe { read_rehydrate(blas.as_ptr(), 1) }.unwrap();
        assert!(builds[0].rehydrate);
        assert_eq!(builds[0].inputs.elements(), 24);
        // Unknown types and layouts are not taken.
        let bad = build_desc(0x300_0000, 2, 0, 2, 0, 0, 0);
        // SAFETY: nothing past the descriptor is read.
        assert_eq!(unsafe { read_rehydrate(bad.as_ptr(), 1) }, None);
        let bad = build_desc(0x300_0000, 0, 0, 2, 5, 0, 0);
        // SAFETY: as above.
        assert_eq!(unsafe { read_rehydrate(bad.as_ptr(), 1) }, None);
        // SAFETY: a null array of none.
        assert_eq!(
            unsafe { read_batched(std::ptr::null(), 0) },
            Some(Vec::new())
        );
    }

    /// A geometry array with descriptors Metal has no form for (the
    /// console's index format 53, a two-component vertex format, boxes) is
    /// still read whole at the DLL's 56-byte stride: those become empty
    /// geometries in their place, and the call's every build is taken. The
    /// Series X streaming batches (16 builds of 2..47 geometries each) were
    /// all left to the DLL before, so their bottom levels were never ours.
    #[test]
    fn mixed_geometry_arrays_are_read_whole() {
        const CONSOLE_INDEX_FORMAT: u32 = 53;
        let mut odd_index = triangles(rt::dxgi::R32G32B32_FLOAT, 12);
        put32(&mut odd_index, 16, CONSOLE_INDEX_FORMAT);
        let flat = triangles(16, 8); // DXGI_FORMAT_R32G32_FLOAT
        let mut boxes = [0u8; GEOMETRY_DESC_BYTES];
        put32(&mut boxes, 0, 1);
        put64(&mut boxes, 8, 2);
        let geometry: Vec<u8> = [
            triangles(rt::dxgi::R32G32B32_FLOAT, 12),
            odd_index,
            flat,
            boxes,
            triangles(rt::dxgi::R16G16B16A16_FLOAT, 8),
        ]
        .concat();
        let count = 5u32;
        assert_eq!(geometry.len(), GEOMETRY_DESC_BYTES * count as usize);
        let raw = RawInputs {
            kind: 1,
            flags: 0,
            count,
            layout: LAYOUT_ARRAY,
            descs: geometry.as_ptr() as u64,
        };
        // SAFETY: five descriptors, exactly as many bytes as are read.
        let Some(Inputs::Geometry(read)) = (unsafe { read_inputs(&raw) }) else {
            panic!("a mixed array is read")
        };
        assert_eq!(read.len(), 5, "ids keep their place");
        let kept = |extra, typeless| -> Vec<bool> {
            read.iter()
                .map(|g| rt::GeometryDesc::classify_with(g, extra, rt::TypelessIndex(typeless)).1.is_none())
                .collect()
        };
        assert_eq!(kept(false, false), [true, false, false, false, true]);
        assert_eq!(kept(true, false), [true, false, true, false, true]);
        // Format 53 is R16_TYPELESS: on, its 36 indices at 0x1_0000 are read.
        assert_eq!(kept(false, true), [true, true, false, false, true]);
        assert_eq!(kept(true, true), [true, true, true, false, true]);
        let Shape::Triangles(t) = read[1].shape else {
            panic!("{:?}", read[1])
        };
        assert_eq!(t.index_format, CONSOLE_INDEX_FORMAT);
        // Triangles still count for the prebuild formula: 12 + 12 + 12 + 2 + 12.
        assert_eq!(Inputs::Geometry(read.clone()).elements(), 50);

        // A 16-wide batched call of such builds: all 16 are taken, in order.
        let descs: Vec<[u8; BATCHED_DESC2_BYTES]> = (0..16u64)
            .map(|i| {
                let desc = build_desc(
                    0x400_0000 + i * 0x1_0000,
                    1,
                    0,
                    count,
                    LAYOUT_ARRAY,
                    geometry.as_ptr() as u64,
                    0,
                );
                batched(desc, &[])
            })
            .collect();
        let all = descs.concat();
        // SAFETY: sixteen descriptors naming the live array above.
        let builds = unsafe { read_batched(all.as_ptr(), 16) }.expect("every build read");
        assert_eq!(builds.len(), 16);
        for (i, (build, _)) in builds.iter().enumerate() {
            assert_eq!(build.dest, 0x400_0000 + i as u64 * 0x1_0000);
            assert_eq!(build.inputs, Inputs::Geometry(read.clone()));
        }
        // Rehydration reads the same descriptors (the DLL validates them at
        // the same stride).
        let plain: Vec<u8> = (0..16u64)
            .flat_map(|i| {
                build_desc(
                    0x400_0000 + i * 0x1_0000,
                    1,
                    0x14,
                    count,
                    LAYOUT_ARRAY,
                    geometry.as_ptr() as u64,
                    0x400_0000 + i * 0x1_0000,
                )
            })
            .collect();
        // SAFETY: sixteen 48-byte descriptors naming the live array.
        let builds = unsafe { read_rehydrate(plain.as_ptr(), 16) }.expect("every rehydration read");
        assert_eq!(builds.len(), 16);
        assert!(
            builds
                .iter()
                .all(|b| b.rehydrate && b.inputs == Inputs::Geometry(read.clone()))
        );
    }

    #[test]
    fn huge_title_counts_do_not_overflow() {
        assert_eq!(array_len(BATCHED_DESC2_BYTES, usize::MAX / 2), None);
        // SAFETY: refused before any read.
        assert!(unsafe { title(0x1000, usize::MAX) }.is_none());
        // Box counts the title gives sum without wrapping.
        let mut boxes = [0u8; GEOMETRY_DESC_BYTES];
        put32(&mut boxes, 0, 1);
        put64(&mut boxes, 8, u64::MAX);
        let all = [boxes, boxes].concat();
        let raw = RawInputs {
            kind: 1,
            flags: 0,
            count: 2,
            layout: LAYOUT_ARRAY,
            descs: all.as_ptr() as u64,
        };
        // SAFETY: two descriptors.
        let inputs = unsafe { read_inputs(&raw) }.unwrap();
        assert_eq!(inputs.elements(), u64::MAX);
        let size = rt::prebuild_size(rt::Kind::Bottom, inputs.elements());
        assert_eq!(size % 1024, 0);
    }

    struct Inner;
    impl ImportResolver for Inner {
        fn resolve(&self, _dll: &str, _symbol: &ImportSymbol) -> Resolution {
            Resolution::Found {
                address: 0x4242,
                provenance: Provenance::Title,
            }
        }
    }

    fn name(n: &str) -> ImportSymbol {
        ImportSymbol::Name {
            hint: 0,
            name: n.to_owned(),
        }
    }

    #[test]
    fn resolver_names() {
        let _serial = serial();
        let all = Builder {
            base: 1,
            exports: [1; 7],
        };
        for (slot, n) in NAMES.iter().enumerate() {
            assert_eq!(hook_address(&all, Mode::Log, n), Some(hooks()[slot]));
            assert_eq!(hook_address(&all, Mode::Native, n), Some(hooks()[slot]));
        }
        for n in NOT_IMPORTED {
            assert_eq!(hook_address(&all, Mode::Log, n), None);
        }
        let mut missing = all;
        missing.exports[BUILD] = 0;
        assert_eq!(hook_address(&missing, Mode::Log, NAMES[BUILD]), None);

        observe(0x1800_0000, Mode::Log, |_| Some(0x77));
        let intercept = Intercept(&Inner);
        for (slot, n) in NAMES.iter().enumerate() {
            assert_eq!(
                intercept.resolve("xboxbvhbuilder.DLL", &name(n)),
                Resolution::Found {
                    address: hooks()[slot],
                    provenance: Provenance::Hle
                }
            );
            // The same name from another DLL is not ours.
            assert_eq!(
                intercept.resolve("other.dll", &name(n)),
                Resolution::Found {
                    address: 0x4242,
                    provenance: Provenance::Title
                }
            );
        }
        for n in NOT_IMPORTED {
            assert_eq!(
                intercept.resolve(BUILDER, &name(n)),
                Inner.resolve(BUILDER, &name(n))
            );
        }
        assert_eq!(
            intercept.resolve(BUILDER, &ImportSymbol::Ordinal(3)),
            Inner.resolve(BUILDER, &ImportSymbol::Ordinal(3))
        );
        forget_loader(0x1800_0000);
        assert_eq!(
            intercept.resolve(BUILDER, &name(NAMES[0])),
            Inner.resolve(BUILDER, &name(NAMES[0]))
        );
        observe(0, Mode::Off, |_| None);
    }

    #[test]
    fn default_off_is_zero_impact() {
        let _serial = serial();
        if std::env::var_os("VICTORY_RT").is_none() {
            assert_eq!(rt::mode(), Mode::Off, "off unless asked for");
        }
        // Off observes nothing, so no import is ours.
        observe(0x1800_0000, Mode::Off, |_| Some(0x77));
        assert_eq!(*REAL.read().unwrap(), Builder::default());
        let intercept = Intercept(&Inner);
        for n in NAMES.iter().chain(NOT_IMPORTED.iter()) {
            assert_eq!(
                intercept.resolve(BUILDER, &name(n)),
                Inner.resolve(BUILDER, &name(n))
            );
        }
        // And if a hook were reached anyway it reads no descriptor.
        let reads = READS.load(Ordering::Relaxed);
        build_batched(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            3,
            0x10 as *const u8,
        );
        assert_eq!(
            rehydrate(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                3,
                0x10 as *const u8,
                std::ptr::null()
            ),
            S_OK
        );
        prebuild(
            std::ptr::null_mut(),
            0x10 as *const u8,
            0x10 as *const u8,
            std::ptr::null_mut(),
        );
        assert_eq!(READS.load(Ordering::Relaxed), reads);
    }

    static FORWARDED: [AtomicUsize; 7] = [const { AtomicUsize::new(0) }; 7];
    static RECORDED: Mutex<Vec<(usize, Vec<rt::Command>)>> = Mutex::new(Vec::new());
    /// The one list the test recorder takes.
    const TAKEN: usize = 0x5eed;

    extern "system" fn real_ctor(this: *mut c_void, device: *mut c_void, flag: u8) -> *mut c_void {
        assert_eq!((device as usize, flag), (0xde71ce, 1));
        FORWARDED[CTOR].fetch_add(1, Ordering::Relaxed);
        this
    }
    extern "system" fn real_dtor(this: *mut c_void) {
        assert_eq!(this as usize, 0x7415);
        FORWARDED[DTOR].fetch_add(1, Ordering::Relaxed);
    }
    extern "system" fn real_morton(_: *mut c_void, enable: u8) {
        assert_eq!(enable, 1);
        FORWARDED[MORTON].fetch_add(1, Ordering::Relaxed);
    }
    extern "system" fn real_prebuild(
        _: *mut c_void,
        _inputs: *const u8,
        _stream: *const u8,
        info: *mut u8,
    ) {
        // SAFETY: the test passes a 24-byte answer.
        unsafe { std::ptr::write_unaligned(info.cast::<[u64; 3]>(), [8192, 1024, 512]) };
        FORWARDED[PREBUILD].fetch_add(1, Ordering::Relaxed);
    }
    extern "system" fn real_build(_: *mut c_void, _: *mut c_void, count: u32, _: *const u8) {
        assert_eq!(count, 1);
        FORWARDED[BUILD].fetch_add(1, Ordering::Relaxed);
    }
    extern "system" fn real_rehydrate(
        _: *mut c_void,
        _: *mut c_void,
        _: u32,
        _: *const u8,
        _: *const u64,
    ) -> i32 {
        FORWARDED[REHYDRATE].fetch_add(1, Ordering::Relaxed);
        0x0BAD_F00D_u32 as i32
    }
    extern "system" fn real_copy(_: *mut c_void, _: *mut c_void, dst: u64, src: u64, _: u32) {
        assert_eq!((dst, src), (0x2000, 0x1000));
        FORWARDED[COPY].fetch_add(1, Ordering::Relaxed);
    }

    fn recorder(list: usize, commands: Vec<rt::Command>) -> bool {
        if list != TAKEN {
            return false;
        }
        RECORDED.lock().unwrap().push((list, commands));
        true
    }

    fn forwarded() -> [usize; 7] {
        std::array::from_fn(|i| FORWARDED[i].load(Ordering::Relaxed))
    }

    fn install(mode: Mode) {
        let exports = [
            real_ctor as *const () as usize,
            real_dtor as *const () as usize,
            real_morton as *const () as usize,
            real_prebuild as *const () as usize,
            real_build as *const () as usize,
            real_rehydrate as *const () as usize,
            real_copy as *const () as usize,
        ];
        observe(0x1800_0000, mode, |n| {
            NAMES.iter().position(|&x| x == n).map(|i| exports[i])
        });
    }

    /// Calls all seven hooks once through the addresses the resolver gives.
    fn call_all(list: usize, copy_mode: u32) -> i32 {
        let intercept = Intercept(&Inner);
        let address = |slot: usize| match intercept.resolve(BUILDER, &name(NAMES[slot])) {
            Resolution::Found {
                address,
                provenance: Provenance::Hle,
            } => address,
            other => panic!("{other:?}"),
        };
        let geometry = triangles(rt::dxgi::R32G32B32_FLOAT, 12);
        let post = postbuilds(&[rt::postbuild_info::COMPACTED_SIZE]);
        let desc2 = batched(
            build_desc(0x100_0000, 1, 0, 1, 0, geometry.as_ptr() as u64, 0),
            &post,
        );
        let plain = build_desc(0x110_0000, 1, 0, 1, 0, geometry.as_ptr() as u64, 0);
        let inputs = &plain[8..8 + INPUTS_BYTES];
        let stream = [0u8; STREAM_DESC_BYTES];
        let mut info = [0u8; PREBUILD_INFO_BYTES];
        let this = 0x7415 as *mut c_void;
        let list = list as *mut c_void;
        // SAFETY: each address is a hook of that signature.
        unsafe {
            assert_eq!(
                std::mem::transmute::<usize, Ctor>(address(CTOR))(this, 0xde71ce as *mut c_void, 1),
                this
            );
            std::mem::transmute::<usize, Morton>(address(MORTON))(this, 1);
            std::mem::transmute::<usize, PrebuildInfo>(address(PREBUILD))(
                this,
                inputs.as_ptr(),
                stream.as_ptr(),
                info.as_mut_ptr(),
            );
            assert_eq!(
                parse_prebuild_info(&info),
                [8192, 1024, 512],
                "the DLL's answer reaches the title"
            );
            std::mem::transmute::<usize, BuildBatched>(address(BUILD))(
                this,
                list,
                1,
                desc2.as_ptr(),
            );
            let extra = [0x77u64];
            let hr = std::mem::transmute::<usize, Rehydrate>(address(REHYDRATE))(
                this,
                list,
                1,
                plain.as_ptr(),
                extra.as_ptr(),
            );
            std::mem::transmute::<usize, CopyFn>(address(COPY))(
                this, list, 0x2000, 0x1000, copy_mode,
            );
            std::mem::transmute::<usize, Dtor>(address(DTOR))(this);
            hr
        }
    }

    #[test]
    fn hooks_forward_all_seven_entry_points() {
        let _serial = serial();
        let _ = rt::register_recorder(recorder);
        let calls = calls();
        let before = forwarded();

        // Log: everything reaches the DLL unchanged.
        install(Mode::Log);
        let reads = READS.load(Ordering::Relaxed);
        assert_eq!(
            call_all(TAKEN, rt::copy_mode::COMPACT),
            0x0BAD_F00D_u32 as i32,
            "the DLL's HRESULT"
        );
        let after = forwarded();
        assert_eq!(
            std::array::from_fn::<usize, 7, _>(|i| after[i] - before[i]),
            [1; 7]
        );
        assert_eq!(
            std::array::from_fn::<u64, 7, _>(|i| super::calls()[i] - calls[i]),
            [1; 7]
        );
        assert!(
            READS.load(Ordering::Relaxed) > reads,
            "log mode reads the descriptors"
        );
        assert!(RECORDED.lock().unwrap().iter().all(|(l, _)| *l == TAKEN));
        let recorded = RECORDED.lock().unwrap().len();
        assert_eq!(recorded, 0, "log records nothing");

        // Native, on a list the backend does not take: still the DLL.
        install(Mode::Native);
        let before = forwarded();
        assert_eq!(
            call_all(0x1157, rt::copy_mode::COMPACT),
            0x0BAD_F00D_u32 as i32
        );
        let after = forwarded();
        assert_eq!(
            std::array::from_fn::<usize, 7, _>(|i| after[i] - before[i]),
            [1; 7]
        );
        assert!(RECORDED.lock().unwrap().is_empty());

        // Native, taken: builds, rehydration and the compacting copy are
        // recorded, not forwarded; the other four still go to the DLL.
        let before = forwarded();
        assert_eq!(call_all(TAKEN, rt::copy_mode::COMPACT), S_OK);
        let after = forwarded();
        assert_eq!(
            std::array::from_fn::<usize, 7, _>(|i| after[i] - before[i]),
            [1, 1, 1, 1, 0, 0, 0]
        );
        let recorded = std::mem::take(&mut *RECORDED.lock().unwrap());
        assert_eq!(recorded.len(), 3);
        let rt::Command::Build(build) = &recorded[0].1[0] else {
            panic!()
        };
        assert_eq!(
            (build.dest, build.rehydrate, build.postbuild.len()),
            (0x100_0000, false, 1)
        );
        let rt::Command::Build(build) = &recorded[1].1[0] else {
            panic!()
        };
        assert_eq!((build.dest, build.rehydrate), (0x110_0000, true));
        assert_eq!(
            recorded[2].1,
            vec![rt::Command::Copy(rt::Copy {
                dst: 0x2000,
                src: 0x1000,
                mode: 1
            })]
        );

        // A clone copy is the DLL's (which does nothing with it).
        let before = forwarded();
        call_all(TAKEN, rt::copy_mode::CLONE);
        assert_eq!(forwarded()[COPY] - before[COPY], 1);
        RECORDED.lock().unwrap().clear();

        observe(0, Mode::Off, |_| None);
        forget_loader(0x1800_0000);
    }

    #[test]
    fn rehydrate_without_extra_or_source_is_invalid() {
        let _serial = serial();
        let _ = rt::register_recorder(recorder);
        install(Mode::Native);
        RECORDED.lock().unwrap().clear();
        let geometry = triangles(rt::dxgi::R32G32B32_FLOAT, 12);
        let rehydrate_one = |source: u64, extra: *const u64| {
            let plain = build_desc(0x110_0000, 1, 0, 1, 0, geometry.as_ptr() as u64, source);
            rehydrate(
                0x7415 as *mut c_void,
                TAKEN as *mut c_void,
                1,
                plain.as_ptr(),
                extra,
            )
        };
        let before = forwarded();

        // As the DLL: refused, neither recorded nor forwarded.
        assert_eq!(rehydrate_one(0, std::ptr::null()), E_INVALIDARG);
        assert!(RECORDED.lock().unwrap().is_empty());

        // A source, or `extra`, is something to rehydrate from.
        assert_eq!(rehydrate_one(0x120_0000, std::ptr::null()), S_OK);
        let extra = [0x77u64];
        assert_eq!(rehydrate_one(0, extra.as_ptr()), S_OK);
        assert_eq!(RECORDED.lock().unwrap().len(), 2);
        assert_eq!(forwarded()[REHYDRATE], before[REHYDRATE]);
        RECORDED.lock().unwrap().clear();

        observe(0, Mode::Off, |_| None);
        forget_loader(0x1800_0000);
    }
}
