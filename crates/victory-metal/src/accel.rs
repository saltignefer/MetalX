//! Metal acceleration structures through three batched unix calls
//! (`native/victorymetal/src/rt.h`, native RT contract C1/C2).
//!
//! Each unix call is a Wine and Rosetta round trip, so every entry point
//! takes a batch: [`prepare`] sizes N acceleration structures and makes them
//! in one `MTLHeap`, [`encode`] records a frame's builds (all BLAS work, a
//! [`OpType::Split`], then the TLAS) in one call. A victorymetal.dll without
//! the exports answers [`caps`] with `None`.
//!
//! The structs mirror rt.h field for field; a test reads rt.h's
//! `_Static_assert`s and checks every size and offset against them.

/// `VM_RT_ABI_VERSION`.
pub const ABI_VERSION: u32 = 1;

/// `struct vm_rt_caps_params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CapsParams {
    pub device: u64,
    pub abi_version: u32,
    pub supports_raytracing: u32,
    pub buffer_offset_alignment: u64,
    pub heap_as_alignment: u64,
    pub row_major_instances: u32,
    pub pad: u32,
}

/// What the device offers for acceleration structures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtCaps {
    pub abi_version: u32,
    /// `[MTLDevice supportsRaytracing]`.
    pub supports_raytracing: bool,
    /// What a geometry's `vertex_offset` must be a multiple of.
    pub buffer_offset_alignment: u64,
    /// Heap alignment of a one-triangle BLAS (0 without ray tracing).
    pub heap_as_alignment: u64,
    /// TLAS instances take row-major 3x4 transforms ([`IndirectInstance`]);
    /// without it they are Metal's column-major 4x3 (before macOS 15).
    pub row_major_instances: bool,
}

impl CapsParams {
    /// The caps the unix side filled in; `None` when it speaks another
    /// [`ABI_VERSION`], whose structs this side cannot trust.
    fn caps(&self) -> Option<RtCaps> {
        (self.abi_version == ABI_VERSION).then(|| RtCaps {
            abi_version: self.abi_version,
            supports_raytracing: self.supports_raytracing != 0,
            buffer_offset_alignment: self.buffer_offset_alignment,
            heap_as_alignment: self.heap_as_alignment,
            row_major_instances: self.row_major_instances != 0,
        })
    }
}

/// `enum vm_rt_kind`.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    BlasTriangles = 1,
    /// Geometries are axis-aligned boxes: `vertex_buffer`/`vertex_offset`
    /// the 24-B `D3D12_RAYTRACING_AABB` array, `vertex_stride` its stride,
    /// `triangle_count` the box count. Prepare only: C1 ops build triangles.
    BlasBoxes = 2,
    TlasIndirect = 3,
}

/// `enum vm_rt_usage` bits.
pub const USAGE_REFIT: u16 = 1;
pub const USAGE_FAST_BUILD: u16 = 2;
/// `MTLAccelerationStructureUsagePreferFastIntersection` (macOS 26+; ignored before).
pub const USAGE_FAST_TRACE: u16 = 4;

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
pub const D3D12_ALLOW_UPDATE: u32 = 0x1;
pub const D3D12_ALLOW_COMPACTION: u32 = 0x2;
pub const D3D12_PREFER_FAST_TRACE: u32 = 0x4;
pub const D3D12_PREFER_FAST_BUILD: u32 = 0x8;
pub const D3D12_MINIMIZE_MEMORY: u32 = 0x10;
pub const D3D12_PERFORM_UPDATE: u32 = 0x20;

/// The Metal usage of a D3D12 build (Fable 5.4). `PERFORM_UPDATE` is no
/// usage but the op: [`is_update`] picks a refit over a build.
pub fn usage_from_d3d12(flags: u32) -> u16 {
    let mut usage = 0;
    if flags & D3D12_ALLOW_UPDATE != 0 {
        usage |= USAGE_REFIT;
    }
    if flags & D3D12_PREFER_FAST_BUILD != 0 {
        usage |= USAGE_FAST_BUILD;
    }
    if flags & D3D12_PREFER_FAST_TRACE != 0 {
        usage |= USAGE_FAST_TRACE;
    }
    usage
}

/// A D3D12 build with `PERFORM_UPDATE`: a refit of its source.
pub fn is_update(flags: u32) -> bool {
    flags & D3D12_PERFORM_UPDATE != 0
}

/// `MTLAttributeFormat` values a [`Geometry`] takes.
pub const VERTEX_FLOAT3: u32 = 30;
/// Read from 4 halves (`R16G16B16A16_FLOAT`) with the title's stride.
pub const VERTEX_HALF3: u32 = 26;
/// Read from 4 shorts (`R16G16B16A16_SNORM`) with the title's stride.
pub const VERTEX_SHORT3_NORMALIZED: u32 = 23;

/// `index_type`.
pub const INDEX_NONE: u16 = 0;
pub const INDEX_U16: u16 = 1;
pub const INDEX_U32: u16 = 2;

/// `VM_RT_GEOMETRY_NO_DUPLICATE_ANYHIT` (`flags` bit 0).
pub const GEOMETRY_NO_DUPLICATE_ANYHIT: u8 = 0x1;

/// `struct vm_rt_geometry`: one D3D12 geometry desc.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Geometry {
    /// `MTLBuffer` handle + byte offset (0 while only sizing).
    pub vertex_buffer: u64,
    pub vertex_offset: u64,
    /// 0 = non-indexed.
    pub index_buffer: u64,
    pub index_offset: u64,
    /// 0 = none; a row-major 3x4 float matrix.
    pub transform_buffer: u64,
    pub transform_offset: u64,
    pub vertex_stride: u32,
    /// `VERTEX_*`.
    pub vertex_format: u32,
    /// 0 allowed: keeps the geometry ids of the ones after it.
    pub triangle_count: u32,
    /// `INDEX_*`.
    pub index_type: u16,
    /// D3D12 `GEOMETRY_FLAG_OPAQUE`.
    pub opaque: u8,
    /// `GEOMETRY_NO_DUPLICATE_ANYHIT`.
    pub flags: u8,
}

/// `struct vm_rt_prepare_item`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrepareItem {
    /// [`Kind`].
    pub kind: u16,
    /// `USAGE_*`.
    pub usage: u16,
    /// BLAS: geometries; TLAS: max instances.
    pub count: u32,
    /// BLAS: address of `Geometry[count]`; TLAS: 0.
    pub geometries: u64,
    /// Out: an owned `id<MTLAccelerationStructure>`, 0 if not made
    /// (take it with [`AccelerationStructure::take`]).
    pub out_as: u64,
    /// Out: its `gpuResourceID`.
    pub out_resource_id: u64,
    /// Out: `accelerationStructureSize`.
    pub out_size: u64,
    /// Out: `buildScratchBufferSize`.
    pub out_build_scratch: u64,
    /// Out: `refitScratchBufferSize`.
    pub out_refit_scratch: u64,
    /// Out: `heapAccelerationStructureSizeAndAlign.size`.
    pub out_heap_size: u64,
}

impl PrepareItem {
    /// A BLAS of `geometries`, which must stay put until [`prepare`] returns.
    pub fn blas(kind: Kind, usage: u16, geometries: &[Geometry]) -> Self {
        Self {
            kind: kind as u16,
            usage,
            count: geometries.len() as u32,
            geometries: geometries.as_ptr() as u64,
            ..Self::default()
        }
    }

    /// An indirect-instance TLAS for up to `max_instances`, sized for builds
    /// and refits with or without a count buffer.
    pub fn tlas(usage: u16, max_instances: u32) -> Self {
        Self {
            kind: Kind::TlasIndirect as u16,
            usage,
            count: max_instances,
            ..Self::default()
        }
    }
}

/// `struct vm_rt_prepare_params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrepareParams {
    pub device: u64,
    /// 0: sizes only, nothing made.
    pub heap: u64,
    /// `PrepareItem[count]`.
    pub items: u64,
    pub count: u32,
    /// Out: items made before the heap filled.
    pub made: u32,
}

/// `enum vm_rt_op_type`.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpType {
    BuildBlas = 1,
    RefitBlas = 2,
    BuildTlas = 3,
    RefitTlas = 4,
    Copy = 5,
    CopyCompact = 6,
    WriteCompactedSize = 7,
    /// `updateFence`, `endEncoding`, a new encoder, `waitForFence`: what
    /// comes after sees everything before (BLAS before the TLAS).
    Split = 8,
}

/// `struct vm_rt_op`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RtOp {
    /// [`OpType`].
    pub op_type: u16,
    /// `USAGE_*` the AS was prepared with.
    pub usage: u16,
    /// BLAS: geometries; TLAS: max instances.
    pub count: u32,
    /// The AS written (`WriteCompactedSize`: the AS measured).
    pub dst: u64,
    /// Refit/copy source; 0 = in place.
    pub src: u64,
    /// BLAS: address of `Geometry[count]`; TLAS: the instance `MTLBuffer`.
    pub desc: u64,
    /// TLAS: offset of the [`IndirectInstance`] array.
    pub desc_offset: u64,
    pub scratch: u64,
    pub scratch_offset: u64,
    /// TLAS: the u32 instance-count `MTLBuffer` (0: `count` instances);
    /// `WriteCompactedSize`: the u32 destination `MTLBuffer`.
    pub aux: u64,
    pub aux_offset: u64,
    /// 0; a `RefitTlas` whose scratch range is build-sized:
    /// `VM_RT_OP_STANDIN_SCRATCH` (1, native `as_async.h`, #5981).
    pub reserved: u64,
}

impl RtOp {
    fn new(op_type: OpType) -> Self {
        Self {
            op_type: op_type as u16,
            ..Self::default()
        }
    }

    /// A BLAS build of `geometries`, which must stay put until [`encode`] returns.
    pub fn build_blas(
        dst: u64,
        usage: u16,
        geometries: &[Geometry],
        scratch: u64,
        scratch_offset: u64,
    ) -> Self {
        Self {
            usage,
            count: geometries.len() as u32,
            dst,
            desc: geometries.as_ptr() as u64,
            scratch,
            scratch_offset,
            ..Self::new(OpType::BuildBlas)
        }
    }

    /// A refit of `src` into `dst` (`src` 0: in place) with moved vertices.
    pub fn refit_blas(
        dst: u64,
        src: u64,
        usage: u16,
        geometries: &[Geometry],
        scratch: u64,
        scratch_offset: u64,
    ) -> Self {
        Self {
            op_type: OpType::RefitBlas as u16,
            src,
            ..Self::build_blas(dst, usage, geometries, scratch, scratch_offset)
        }
    }

    /// A TLAS build over `max_instances` [`IndirectInstance`]s at
    /// `instances` + `instances_offset`, their number read from the u32 at
    /// `count_buffer` + `count_offset` (`count_buffer` 0: all of them).
    #[allow(clippy::too_many_arguments)]
    pub fn build_tlas(
        dst: u64,
        usage: u16,
        max_instances: u32,
        instances: u64,
        instances_offset: u64,
        count_buffer: u64,
        count_offset: u64,
        scratch: u64,
        scratch_offset: u64,
    ) -> Self {
        Self {
            usage,
            count: max_instances,
            dst,
            desc: instances,
            desc_offset: instances_offset,
            scratch,
            scratch_offset,
            aux: count_buffer,
            aux_offset: count_offset,
            ..Self::new(OpType::BuildTlas)
        }
    }

    /// [`Self::build_tlas`] as a refit of `src` (0: in place).
    pub fn refit_tlas(build: Self, src: u64) -> Self {
        Self {
            op_type: OpType::RefitTlas as u16,
            src,
            ..build
        }
    }

    pub fn copy(dst: u64, src: u64) -> Self {
        Self {
            dst,
            src,
            ..Self::new(OpType::Copy)
        }
    }

    pub fn copy_compact(dst: u64, src: u64) -> Self {
        Self {
            dst,
            src,
            ..Self::new(OpType::CopyCompact)
        }
    }

    /// The compacted size of `of` as a u32 at `buffer` + `offset`.
    pub fn write_compacted_size(of: u64, buffer: u64, offset: u64) -> Self {
        Self {
            dst: of,
            aux: buffer,
            aux_offset: offset,
            ..Self::new(OpType::WriteCompactedSize)
        }
    }

    pub fn split() -> Self {
        Self::new(OpType::Split)
    }
}

/// `struct vm_rt_encode_params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EncodeParams {
    pub cmdbuf: u64,
    /// `RtOp[count]`.
    pub ops: u64,
    pub count: u32,
    /// Out: ops encoded.
    pub done: u32,
    /// `u64[use_count]` handles: `useResource:Read` on every encoder.
    pub uses: u64,
    pub use_count: u32,
    pub pad: u32,
    /// For `Split`; 0 = no split allowed.
    pub fence: u64,
    /// NUL-terminated UTF-8, or 0.
    pub label: u64,
}

/// `MTLIndirectAccelerationStructureInstanceDescriptor` (72 B), one TLAS
/// instance naming its BLAS by `gpuResourceID`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IndirectInstance {
    /// Row-major 3x4 when [`RtCaps::row_major_instances`] (the D3D12 layout).
    pub transform: [[f32; 4]; 3],
    /// `INSTANCE_*`.
    pub options: u32,
    pub mask: u32,
    /// `intersectionFunctionTableOffset`.
    pub ift_offset: u32,
    pub user_id: u32,
    /// The BLAS's `gpuResourceID`.
    pub resource_id: u64,
}

/// `MTLAccelerationStructureInstanceOptions`.
pub const INSTANCE_DISABLE_TRIANGLE_CULLING: u32 = 1 << 0;
pub const INSTANCE_FRONT_FACING_WINDING_COUNTER_CLOCKWISE: u32 = 1 << 1;
pub const INSTANCE_OPAQUE: u32 = 1 << 2;
pub const INSTANCE_NON_OPAQUE: u32 = 1 << 3;

const _: () = assert!(size_of::<CapsParams>() == 40);
const _: () = assert!(size_of::<Geometry>() == 64);
const _: () = assert!(size_of::<PrepareItem>() == 64);
const _: () = assert!(size_of::<PrepareParams>() == 32);
const _: () = assert!(size_of::<RtOp>() == 80);
const _: () = assert!(size_of::<EncodeParams>() == 56);
const _: () = assert!(size_of::<IndirectInstance>() == 72);

/// Wall time spent in `VM_EncodeAccelerationStructurePass` as the PE side
/// sees it, while the frame profile is on. Its native part goes to the unix
/// side's `encode_native_*_ns` with the pass thunks', so add this to
/// [`crate::pass::take_encode_cross_ns`] when comparing the two.
static ENCODE_CROSS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Reads and resets the PE-side AS pass call time (0 while the profile is off).
pub fn take_encode_cross_ns() -> u64 {
    ENCODE_CROSS_NS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// The encoders one call made: one, plus one per split it got through.
fn encoders_made(ops: &[RtOp], done: u32) -> usize {
    if done == 0 {
        return 0;
    }
    1 + ops[..done as usize]
        .iter()
        .filter(|op| op.op_type == OpType::Split as u16)
        .count()
}

#[cfg(windows)]
mod bridge {
    use super::*;
    use crate::{CommandBuffer, Device, Heap, Object, Pool, sys};
    use std::sync::OnceLock;

    fn export(slot: &'static OnceLock<usize>, name: &[u8]) -> usize {
        *slot.get_or_init(|| sys::symbol(name) as usize)
    }

    /// An owned acceleration structure: its Metal reference goes when the
    /// last clone drops, so retiring it (`retire.rs`) until the GPU is done
    /// with it is the caller's.
    #[derive(Clone, Debug)]
    pub struct AccelerationStructure {
        object: Object,
        size: u64,
    }

    impl AccelerationStructure {
        /// Takes over the AS [`prepare`] made for `item` (clearing `out_as`);
        /// `None` when it made none.
        pub fn take(item: &mut PrepareItem) -> Option<Self> {
            let handle = core::mem::take(&mut item.out_as);
            Object::adopt_with_gpu_resource_id(handle, item.out_resource_id).map(|object| Self {
                object,
                size: item.out_size,
            })
        }

        pub fn handle(&self) -> u64 {
            self.object.handle()
        }

        /// `gpuResourceID`: what [`IndirectInstance::resource_id`] and the
        /// shader-visible header take.
        pub fn resource_id(&self) -> u64 {
            self.object.gpu_resource_id()
        }

        /// `accelerationStructureSize` when prepared.
        pub fn size(&self) -> u64 {
            self.size
        }
    }

    /// An owned `MTLFence`, for [`OpType::Split`].
    #[derive(Clone, Debug)]
    pub struct Fence(Object);

    impl Fence {
        pub fn new(device: &Device) -> Option<Self> {
            let _pool = Pool::unless_native();
            // SAFETY: the device is live; newFence returns an owned object.
            Object::adopt(unsafe { sys::MTLDevice_newFence(device.handle()) }).map(Self)
        }

        pub fn handle(&self) -> u64 {
            self.0.handle()
        }
    }

    /// The device's ray tracing caps; `None` when victorymetal.dll has no
    /// `VM_RtCaps`, the call failed, or it answers another [`ABI_VERSION`].
    pub fn caps(device: &Device) -> Option<RtCaps> {
        static F: OnceLock<usize> = OnceLock::new();
        let f = export(&F, b"VM_RtCaps\0");
        if f == 0 {
            return None;
        }
        let mut params = CapsParams {
            device: device.handle(),
            ..CapsParams::default()
        };
        // SAFETY: rt.h's signature; the device is live.
        let ok = unsafe {
            core::mem::transmute::<usize, unsafe extern "C" fn(*mut CapsParams) -> i32>(f)(
                &mut params,
            )
        };
        if ok == 0 {
            return None;
        }
        params.caps()
    }

    /// Sizes every item and, with a heap, makes its AS there, stopping at
    /// the first the heap cannot hold. The number made (0 without a heap or
    /// without `VM_RtPrepare`); take each with [`AccelerationStructure::take`]
    /// or it leaks.
    ///
    /// # Safety
    /// Every BLAS item's `geometries` is 0 (with `count` 0) or the address of
    /// `count` live [`Geometry`]s that stay put through the call (as
    /// [`PrepareItem::blas`] makes it), and every buffer handle they name is
    /// 0 or a live `MTLBuffer`. The unix side reads them unchecked.
    pub unsafe fn prepare(
        device: &Device,
        heap: Option<&Heap>,
        items: &mut [PrepareItem],
    ) -> usize {
        static F: OnceLock<usize> = OnceLock::new();
        let f = export(&F, b"VM_RtPrepare\0");
        if f == 0 || items.is_empty() {
            return 0;
        }
        let mut params = PrepareParams {
            device: device.handle(),
            heap: heap.map_or(0, Heap::handle),
            items: items.as_mut_ptr() as u64,
            count: u32::try_from(items.len()).expect("prepare batch fits u32"),
            made: 0,
        };
        // SAFETY: rt.h's signature; device, heap and items live through the
        // call, and the caller's contract covers the geometries they name.
        let made = unsafe {
            core::mem::transmute::<usize, unsafe extern "C" fn(*mut PrepareParams) -> u32>(f)(
                &mut params,
            )
        };
        made as usize
    }

    /// Encodes `ops` in order into `cb`'s acceleration structure encoder
    /// (one more per [`OpType::Split`], which needs `fence`), each encoder
    /// with `useResource:Read` of `uses`. Stops at the first op that cannot
    /// be encoded; the number encoded (0 without the export).
    ///
    /// The encoders are outside the buffer's intra fence chain (rt.h carries
    /// no chain fences): with [`CommandBuffer::has_intra_fences`] order
    /// them against the buffer's other encoders some other way.
    ///
    /// # Safety
    /// Every handle in `ops` and `uses` is 0 or a live Metal object of the
    /// kind the field names (`dst`/`src` acceleration structures, `scratch`,
    /// a TLAS `desc` and `aux` `MTLBuffer`s), recorded into `cb` and kept
    /// alive until it completes. A BLAS op's `desc` is the address of
    /// `count` live [`Geometry`]s that stay put through the call (as
    /// [`RtOp::build_blas`] makes it), their buffers live `MTLBuffer`s. The
    /// unix side reads all of them unchecked.
    pub unsafe fn encode(
        cb: &CommandBuffer,
        ops: &[RtOp],
        uses: &[u64],
        fence: Option<&Fence>,
        label: Option<&str>,
    ) -> u32 {
        // SAFETY: the caller's contract, as `encode_ticketed`'s.
        unsafe { encode_ticketed(cb, ops, uses, fence, label) }.0
    }

    /// [`encode`], with the `pad` the call came back with: 0, or a
    /// `VICTORY_METAL_ASYNC_AS_ENCODE` ticket (native `as_async.h`) whose
    /// answer [`as_query`] reads. With a ring ticket the count is the
    /// proxy's prediction, not yet what the daemon encoded.
    ///
    /// # Safety
    /// As [`encode`].
    pub unsafe fn encode_ticketed(
        cb: &CommandBuffer,
        ops: &[RtOp],
        uses: &[u64],
        fence: Option<&Fence>,
        label: Option<&str>,
    ) -> (u32, u32) {
        static F: OnceLock<usize> = OnceLock::new();
        let f = export(&F, b"VM_EncodeAccelerationStructurePass\0");
        if f == 0 || ops.is_empty() {
            return (0, 0);
        }
        let label = label.and_then(|label| std::ffi::CString::new(label).ok());
        let mut params = EncodeParams {
            cmdbuf: cb.handle(),
            ops: ops.as_ptr() as u64,
            count: u32::try_from(ops.len()).expect("encode batch fits u32"),
            done: 0,
            uses: uses.as_ptr() as u64,
            use_count: u32::try_from(uses.len()).expect("use list fits u32"),
            pad: 0,
            fence: fence.map_or(0, Fence::handle),
            label: label.as_ref().map_or(0, |label| label.as_ptr() as u64),
        };
        let start = crate::frame_profile::enabled().then(std::time::Instant::now);
        // With the GPU profile on, its encoders sample their GPU time
        // (`Kind::Accel`) in the same pass, never as a ticket; otherwise,
        // or when it cannot, the plain call.
        let splits = ops.iter().filter(|op| op.op_type == OpType::Split as u16).count();
        let profiled = crate::gpu_profile::encode_accel_live(
            cb.gpu_profile_ref(),
            u32::try_from(splits + 1).unwrap_or(u32::MAX),
            &mut params,
            |done| encoders_made(ops, done),
        );
        // SAFETY: rt.h's signature; the buffer, ops, uses, fence and label
        // live through the call, and the caller's contract covers the
        // handles and geometries the ops name.
        let done = profiled.unwrap_or_else(|| unsafe {
            core::mem::transmute::<usize, unsafe extern "C" fn(*mut EncodeParams) -> u32>(f)(
                &mut params,
            )
        });
        if let Some(start) = start {
            let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            ENCODE_CROSS_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
        }
        for _ in 0..encoders_made(ops, done) {
            cb.record_encoder();
        }
        (done, params.pad)
    }

    /// The daemon's answer to an [`encode_ticketed`] ticket: a query (no
    /// command buffer, no ops, `pad` = `query_pad`) the split proxy answers
    /// from the ticket's status word, waiting for it at most as a fenced
    /// call does. Returns the query's `done` and `pad` out (0 and the query
    /// pad when nothing answered).
    pub fn as_query(query_pad: u32) -> (u32, u32) {
        static F: OnceLock<usize> = OnceLock::new();
        let f = export(&F, b"VM_EncodeAccelerationStructurePass\0");
        if f == 0 {
            return (0, 0);
        }
        let mut params = EncodeParams { pad: query_pad, ..EncodeParams::default() };
        // SAFETY: rt.h's signature; a query carries no pointer or handle.
        let done = unsafe {
            core::mem::transmute::<usize, unsafe extern "C" fn(*mut EncodeParams) -> u32>(f)(&mut params)
        };
        (done, params.pad)
    }
}

#[cfg(windows)]
pub use bridge::{AccelerationStructure, Fence, as_query, caps, encode, encode_ticketed, prepare};

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::offset_of;

    const RT_H: &str = include_str!("../../../native/victorymetal/src/rt.h");

    /// rt.h's `_Static_assert`s as (struct, field or "" for sizeof, bytes).
    fn c_layout() -> Vec<(String, String, usize)> {
        RT_H.lines()
            .filter_map(|line| {
                let (expr, _) = line
                    .trim()
                    .strip_prefix("_Static_assert(")?
                    .rsplit_once(", \"")?;
                let (lhs, value) = expr.split_once("==")?;
                let value = value.trim().parse().ok()?;
                let lhs = lhs.trim();
                if let Some(ty) = lhs.strip_prefix("sizeof(struct ") {
                    return Some((ty.trim_end_matches(')').to_owned(), String::new(), value));
                }
                let (ty, field) = lhs
                    .strip_prefix("offsetof(struct ")?
                    .trim_end_matches(')')
                    .split_once(',')?;
                Some((ty.trim().to_owned(), field.trim().to_owned(), value))
            })
            .collect()
    }

    macro_rules! layout {
        ($c:literal, $rust:ty { $($cf:literal => $rf:ident),* $(,)? }) => {{
            let mut rows = vec![($c.to_owned(), String::new(), size_of::<$rust>())];
            $(rows.push(($c.to_owned(), $cf.to_owned(), offset_of!($rust, $rf)));)*
            rows
        }};
    }

    #[test]
    fn layouts_match_rt_h() {
        let mut rust = Vec::new();
        rust.extend(layout!("vm_rt_caps_params", CapsParams {
            "device" => device, "abi_version" => abi_version, "supports_raytracing" => supports_raytracing,
            "buffer_offset_alignment" => buffer_offset_alignment, "heap_as_alignment" => heap_as_alignment,
            "row_major_instances" => row_major_instances, "pad" => pad,
        }));
        rust.extend(layout!("vm_rt_geometry", Geometry {
            "vertex_buffer" => vertex_buffer, "vertex_offset" => vertex_offset, "index_buffer" => index_buffer,
            "index_offset" => index_offset, "transform_buffer" => transform_buffer, "transform_offset" => transform_offset,
            "vertex_stride" => vertex_stride, "vertex_format" => vertex_format, "triangle_count" => triangle_count,
            "index_type" => index_type, "opaque" => opaque, "flags" => flags,
        }));
        rust.extend(layout!("vm_rt_prepare_item", PrepareItem {
            "kind" => kind, "usage" => usage, "count" => count, "geometries" => geometries, "out_as" => out_as,
            "out_resource_id" => out_resource_id, "out_size" => out_size, "out_build_scratch" => out_build_scratch,
            "out_refit_scratch" => out_refit_scratch, "out_heap_size" => out_heap_size,
        }));
        rust.extend(layout!("vm_rt_prepare_params", PrepareParams {
            "device" => device, "heap" => heap, "items" => items, "count" => count, "made" => made,
        }));
        rust.extend(layout!("vm_rt_op", RtOp {
            "type" => op_type, "usage" => usage, "count" => count, "dst" => dst, "src" => src, "desc" => desc,
            "desc_offset" => desc_offset, "scratch" => scratch, "scratch_offset" => scratch_offset, "aux" => aux,
            "aux_offset" => aux_offset, "reserved" => reserved,
        }));
        rust.extend(layout!("vm_rt_encode_params", EncodeParams {
            "cmdbuf" => cmdbuf, "ops" => ops, "count" => count, "done" => done, "uses" => uses, "use_count" => use_count,
            "pad" => pad, "fence" => fence, "label" => label,
        }));
        let mut c = c_layout();
        rust.sort();
        c.sort();
        assert_eq!(c, rust, "rt.h's _Static_asserts against the Rust mirrors");
        // Every rt.h struct has its size and every field's offset asserted.
        assert_eq!(c.iter().filter(|(_, field, _)| field.is_empty()).count(), 6);
        assert_eq!(c.len(), 6 + 7 + 12 + 10 + 5 + 12 + 9);
    }

    /// The value rt.h gives `symbol`, as a `#define` or an enumerator.
    fn c_value(symbol: &str) -> u64 {
        let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        RT_H.match_indices(symbol)
            .filter(|&(at, _)| !RT_H[..at].ends_with(word))
            .find_map(|(at, _)| {
                let rest = &RT_H[at + symbol.len()..];
                if rest.starts_with(word) {
                    return None;
                }
                let rest = rest
                    .trim_start()
                    .strip_prefix('=')
                    .unwrap_or(rest)
                    .trim_start();
                let digits: String = rest
                    .chars()
                    .take_while(|&c| c.is_ascii_alphanumeric())
                    .collect();
                match digits.strip_prefix("0x") {
                    Some(hex) => u64::from_str_radix(hex, 16).ok(),
                    None => digits.parse().ok(),
                }
            })
            .unwrap_or_else(|| panic!("rt.h has no {symbol}"))
    }

    #[test]
    fn constants_match_rt_h() {
        assert_eq!(c_value("VM_RT_ABI_VERSION"), ABI_VERSION as u64);
        for (symbol, value) in [
            ("VM_RT_BLAS_TRIANGLES", Kind::BlasTriangles as u64),
            ("VM_RT_BLAS_BOXES", Kind::BlasBoxes as u64),
            ("VM_RT_TLAS_INDIRECT", Kind::TlasIndirect as u64),
            ("VM_RT_USAGE_REFIT", USAGE_REFIT as u64),
            ("VM_RT_USAGE_FAST_BUILD", USAGE_FAST_BUILD as u64),
            ("VM_RT_USAGE_FAST_TRACE", USAGE_FAST_TRACE as u64),
            ("VM_RT_OP_BUILD_BLAS", OpType::BuildBlas as u64),
            ("VM_RT_OP_REFIT_BLAS", OpType::RefitBlas as u64),
            ("VM_RT_OP_BUILD_TLAS", OpType::BuildTlas as u64),
            ("VM_RT_OP_REFIT_TLAS", OpType::RefitTlas as u64),
            ("VM_RT_OP_COPY", OpType::Copy as u64),
            ("VM_RT_OP_COPY_COMPACT", OpType::CopyCompact as u64),
            (
                "VM_RT_OP_WRITE_COMPACTED_SIZE",
                OpType::WriteCompactedSize as u64,
            ),
            ("VM_RT_OP_SPLIT", OpType::Split as u64),
            (
                "VM_RT_GEOMETRY_NO_DUPLICATE_ANYHIT",
                GEOMETRY_NO_DUPLICATE_ANYHIT as u64,
            ),
        ] {
            assert_eq!(c_value(symbol), value, "{symbol}");
        }
    }

    #[test]
    fn indirect_instance_is_metals_72_bytes() {
        assert_eq!(size_of::<IndirectInstance>(), 72);
        assert_eq!(offset_of!(IndirectInstance, transform), 0);
        assert_eq!(offset_of!(IndirectInstance, options), 48);
        assert_eq!(offset_of!(IndirectInstance, mask), 52);
        assert_eq!(offset_of!(IndirectInstance, ift_offset), 56);
        assert_eq!(offset_of!(IndirectInstance, user_id), 60);
        assert_eq!(offset_of!(IndirectInstance, resource_id), 64);
    }

    #[test]
    fn usage_mapping() {
        assert_eq!(usage_from_d3d12(D3D12_ALLOW_UPDATE), USAGE_REFIT);
        assert_eq!(usage_from_d3d12(D3D12_PREFER_FAST_BUILD), USAGE_FAST_BUILD);
        assert_eq!(usage_from_d3d12(D3D12_PREFER_FAST_TRACE), USAGE_FAST_TRACE);
        assert_eq!(
            usage_from_d3d12(D3D12_ALLOW_UPDATE | D3D12_PREFER_FAST_TRACE),
            USAGE_REFIT | USAGE_FAST_TRACE
        );
        // PERFORM_UPDATE is the op, not a usage; compaction and memory are no usage either.
        assert_eq!(
            usage_from_d3d12(D3D12_PERFORM_UPDATE | D3D12_ALLOW_COMPACTION | D3D12_MINIMIZE_MEMORY),
            0
        );
        assert!(is_update(D3D12_PERFORM_UPDATE | D3D12_ALLOW_UPDATE));
        assert!(!is_update(D3D12_ALLOW_UPDATE));
    }

    #[test]
    fn ops_carry_their_fields() {
        let geometries = [Geometry {
            triangle_count: 2,
            ..Geometry::default()
        }; 3];
        let build = RtOp::build_blas(0x10, USAGE_REFIT, &geometries, 0x20, 256);
        assert_eq!(
            (build.op_type, build.count, build.desc),
            (OpType::BuildBlas as u16, 3, geometries.as_ptr() as u64)
        );
        assert_eq!(
            (build.dst, build.src, build.scratch, build.scratch_offset),
            (0x10, 0, 0x20, 256)
        );
        let refit = RtOp::refit_blas(0x10, 0, USAGE_REFIT, &geometries, 0x20, 0);
        assert_eq!((refit.op_type, refit.src), (OpType::RefitBlas as u16, 0));
        let tlas = RtOp::build_tlas(0x30, 0, 8, 0x40, 72, 0x50, 4, 0x20, 512);
        assert_eq!(
            (
                tlas.count,
                tlas.desc,
                tlas.desc_offset,
                tlas.aux,
                tlas.aux_offset
            ),
            (8, 0x40, 72, 0x50, 4)
        );
        assert_eq!(
            RtOp::refit_tlas(tlas, 0x31).op_type,
            OpType::RefitTlas as u16
        );
        let size = RtOp::write_compacted_size(0x10, 0x60, 8);
        assert_eq!((size.dst, size.aux, size.aux_offset), (0x10, 0x60, 8));
        assert_eq!(
            RtOp::split(),
            RtOp {
                op_type: 8,
                ..RtOp::default()
            }
        );
        let item = PrepareItem::blas(Kind::BlasTriangles, USAGE_REFIT, &geometries);
        assert_eq!(
            (item.kind, item.count, item.geometries),
            (1, 3, geometries.as_ptr() as u64)
        );
        assert_eq!(
            (
                PrepareItem::tlas(0, 6000).kind,
                PrepareItem::tlas(0, 6000).count
            ),
            (3, 6000)
        );
    }

    #[test]
    fn every_split_done_is_one_more_encoder() {
        let ops = [
            RtOp::copy(1, 2),
            RtOp::split(),
            RtOp::copy(3, 4),
            RtOp::split(),
            RtOp::copy(5, 6),
        ];
        assert_eq!(encoders_made(&ops, 0), 0);
        assert_eq!(encoders_made(&ops, 1), 1);
        assert_eq!(encoders_made(&ops, 2), 2);
        assert_eq!(encoders_made(&ops, 5), 3);
    }

    #[test]
    fn caps_read_the_out_fields() {
        let params = CapsParams {
            device: 1,
            abi_version: ABI_VERSION,
            supports_raytracing: 1,
            buffer_offset_alignment: 4,
            heap_as_alignment: 256,
            row_major_instances: 1,
            pad: 0,
        };
        assert_eq!(
            params.caps(),
            Some(RtCaps {
                abi_version: ABI_VERSION,
                supports_raytracing: true,
                buffer_offset_alignment: 4,
                heap_as_alignment: 256,
                row_major_instances: true,
            })
        );
    }

    #[test]
    fn caps_refuse_another_abi() {
        for abi_version in [0, ABI_VERSION + 1] {
            let params = CapsParams {
                device: 1,
                abi_version,
                supports_raytracing: 1,
                ..CapsParams::default()
            };
            assert_eq!(params.caps(), None, "abi {abi_version}");
        }
    }
}
