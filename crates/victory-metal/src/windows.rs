pub mod archive;
pub mod blit;
pub mod chunks;
pub mod metalfx;
pub mod events;
pub mod sampler;
pub mod sys;
pub mod texture;

use core::ffi::c_void;
use std::fmt;

use sys::obj_handle_t;

/// A failure reported by Metal (its `NSError` description) or a null result.
#[derive(Debug, Clone)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// An owned reference to an Objective-C object: one +1 reference released
/// when the last clone drops. `Clone` is a Rust reference count, not a
/// `retain` (each of those is a Wine unix call; see `retained.rs`).
#[derive(Clone)]
pub struct Object(retained::Shared);

/// The release of an [`Object::adopt_allocation`]: after it, the memory is
/// gone from the next `currentAllocatedSize` reading.
unsafe fn release_allocation(handle: obj_handle_t) {
    // SAFETY: the +1 reference the object came with, released once.
    unsafe { sys::NSObject_release(handle) };
    crate::bridge_diet::invalidate();
}

impl Object {
    /// Takes over a +1 reference (`new*`/`Copy*`); `None` for null.
    pub fn adopt(handle: obj_handle_t) -> Option<Self> {
        (handle != 0).then(|| Self(retained::Shared::new(handle, sys::NSObject_release)))
    }
    /// [`Object::adopt`] with the `gpuResourceID` the creating call returned
    /// (0 = ask the bridge on first use, as for `adopt`).
    pub fn adopt_with_gpu_resource_id(handle: obj_handle_t, id: u64) -> Option<Self> {
        (handle != 0).then(|| Self(retained::Shared::with_gpu_resource_id(handle, sys::NSObject_release, id)))
    }
    /// [`Object::adopt_with_gpu_resource_id`] for a device allocation
    /// `currentAllocatedSize` counts (buffer, texture, heap, counter sample
    /// buffer): its making and its final release each end a reused reading
    /// ([`crate::bridge_diet::invalidate`]).
    pub(crate) fn adopt_allocation(handle: obj_handle_t, id: u64) -> Option<Self> {
        crate::bridge_diet::invalidate();
        (handle != 0).then(|| Self(retained::Shared::with_gpu_resource_id(handle, release_allocation, id)))
    }
    /// Retains an autoreleased object; `None` for null.
    pub fn retain(handle: obj_handle_t) -> Option<Self> {
        if handle == 0 {
            return None;
        }
        // SAFETY: a live object handle from the unix side.
        unsafe { sys::NSObject_retain(handle) };
        Self::adopt(handle)
    }
    pub fn handle(&self) -> obj_handle_t {
        self.0.handle()
    }

    /// The `gpuResourceID` of a texture or (argument-buffer capable)
    /// sampler state, for descriptor entries; 0 for anything else. Asked
    /// of the bridge once per object: it never changes.
    pub fn gpu_resource_id(&self) -> u64 {
        self.0.gpu_resource_id(gpu_resource_id)
    }
}

/// `gpuResourceID` of a texture or sampler state handle (victorymetal's
/// `VM_GpuResourceID`); 0 for anything else.
pub fn gpu_resource_id(handle: obj_handle_t) -> u64 {
    static F: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let f = *F.get_or_init(|| sys::symbol(b"VM_GpuResourceID\0") as usize);
    if f == 0 || handle == 0 {
        return 0;
    }
    // SAFETY: msc.h's signature.
    unsafe { core::mem::transmute::<usize, unsafe extern "C" fn(u64) -> u64>(f)(handle) }
}

/// Updates the compilation HUD on a live `CAMetalLayer` handle.
pub fn set_shader_hud(layer_handle: u64, text: &str, progress: f32, visible: bool) {
    let mut len = text.len().min(255);
    while !text.is_char_boundary(len) {
        len -= 1;
    }
    let mut utf8 = [0; 256];
    utf8[..len].copy_from_slice(&text.as_bytes()[..len]);
    // SAFETY: the caller keeps the layer alive and the thunk copies the text during the call.
    unsafe { sys::VM_SetShaderHud(layer_handle, utf8.as_ptr().cast(), progress, visible) };
}

impl fmt::Debug for Object {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Object({:#x})", self.handle())
    }
}

/// An autorelease pool for the current thread: autoreleased objects made
/// while it lives are freed when it drops. Every thread that calls Metal
/// needs one around its work.
pub struct Pool(obj_handle_t);

impl Pool {
    pub fn new() -> Self {
        // SAFETY: no preconditions.
        Self(unsafe { sys::NSAutoreleasePool_alloc_init() })
    }
}

impl Pool {
    pub(crate) fn unless_native_sync() -> Option<Self> {
        (!native_sync_pools()).then(Self::new)
    }

    /// A pool around a +1 creator, unless victorymetal drains one of its own
    /// on the unix side (`VM_NativePools`): then the two unix calls of a PE
    /// pool are saved. An older victorymetal.dll keeps the PE pool.
    pub fn unless_native() -> Option<Self> {
        (!native_pools()).then(Self::new)
    }
}

/// Whether victorymetal's +1 creators drain an autorelease pool natively.
pub(crate) fn native_pools() -> bool {
    static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NATIVE.get_or_init(|| {
        let f = sys::symbol(b"VM_NativePools\0");
        // SAFETY: winemetal_thunks.h's signature.
        !f.is_null() && unsafe { core::mem::transmute::<*const c_void, unsafe extern "C" fn() -> i32>(f)() } == 1
    })
}

/// Paired bridges with native pools for fences, event creation, completion
/// waits and labels. The export probes the unixlib once via an empty request.
fn native_sync_pools() -> bool {
    static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NATIVE.get_or_init(|| {
        let f = sys::symbol(b"VM_NativeSyncPools\0");
        !f.is_null() && unsafe { core::mem::transmute::<*const c_void, unsafe extern "C" fn() -> i32>(f)() } != 0
    })
}

impl Default for Pool {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // SAFETY: releasing the pool drains it.
        unsafe { sys::NSObject_release(self.0) };
    }
}

/// The longest `NSString` [`text`] copies out; a longer one reads as a short note.
const MAX_DIAG_BYTES: usize = 1 << 20;

/// The buffer [`text`] allocates for a string of `utf8_bytes` UTF-8 bytes: at
/// least 4 KiB, with room for the terminator. `None` past [`MAX_DIAG_BYTES`].
fn diag_buf_len(utf8_bytes: u64) -> Option<usize> {
    if utf8_bytes > MAX_DIAG_BYTES as u64 {
        return None;
    }
    Some(usize::max(utf8_bytes as usize, 4095) + 1)
}

/// The text of an `NSString`.
pub fn text(handle: obj_handle_t) -> String {
    if handle == 0 {
        return String::new();
    }
    // 4 = NSUTF8StringEncoding. Sized to the string, not a fixed 4 KiB: the description of
    // a Metal compile error on a large source runs past that, and was lost.
    let utf8 = sys::WMTStringEncoding(4);
    // SAFETY: a live string.
    let len = unsafe { sys::NSString_lengthOfBytesUsingEncoding(handle, utf8) };
    let Some(buf_len) = diag_buf_len(len) else {
        return format!("<string too long: {len} bytes>");
    };
    let mut buf = vec![0u8; buf_len];
    // SAFETY: the buffer is writable for its length (with room for the terminator).
    let ok = unsafe {
        sys::NSString_getCString(handle, buf.as_mut_ptr().cast(), buf.len() as u64, utf8)
    };
    if ok == 0 {
        return String::from("<not a string>");
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// Set once a part of the bridge could not carry the threadgroup cap: every later
/// compute pipeline goes straight to selector 29.
static TG_CAP_REFUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether compute pipelines can carry `maxTotalThreadsPerThreadgroup`: this
/// victorymetal.dll has `VM_NewComputePipelineTgCap2` and the unix call table it reaches
/// holds the selector ([`sys::VM_ComputePipelineTgCapSupported`]). An older split
/// daemon is found at the first call ([`new_capped_compute_pipeline`]).
pub fn compute_pipeline_tg_cap_supported() -> bool {
    sys::VM_ComputePipelineTgCapSupported()
}

/// The compute pipeline of `info` with `maxTotalThreadsPerThreadgroup` set to
/// `max_total_threads` (`VICTORY_METAL_PSO_TG_CAP`, [`crate::msc::threadgroup_cap`]),
/// through `VM_NewComputePipelineTgCap2`. `None` when the caller makes it without the
/// cap through selector 29: no cap asked (`0`), a pipeline Metal made for fewer threads
/// than the cap (Metal may lower it for a function's own limit; one a dispatch of the
/// full group could overrun is never used or collected), or a bridge that cannot carry
/// the cap (no export, an older unix call table or split daemon): one warning, and the
/// cap is off for the rest of the process. Lookup misses and compile errors are the
/// caller's `Err`.
pub(crate) fn new_capped_compute_pipeline(
    device: &Device, info: &sys::WMTComputePipelineInfo, max_total_threads: u32,
) -> Option<Result<ComputePipeline>> {
    use std::sync::atomic::Ordering::Relaxed;
    if max_total_threads == 0 || TG_CAP_REFUSED.load(Relaxed) {
        return None;
    }
    let (mut pso, mut made, mut err) = (0, 0, 0);
    // SAFETY: the caller keeps the descriptor, function and archive handles live.
    let ran = unsafe {
        sys::VM_NewComputePipelineTgCap2(device.handle(), info, max_total_threads, &mut pso, &mut made, &mut err)
    };
    if !ran {
        if !TG_CAP_REFUSED.swap(true, Relaxed) {
            tracing::warn!(
                "victorymetal cannot carry VICTORY_METAL_PSO_TG_CAP (an older victorymetal.dll, unix side or split \
                 daemon): compute pipelines keep Metal's default threadgroup limit"
            );
        }
        return None;
    }
    match Object::adopt(pso) {
        Some(pso) if crate::msc::capped_pipeline_fits(max_total_threads, made) => {
            drop(Object::adopt(err));
            Some(Ok(ComputePipeline(pso)))
        }
        // Released here when the bridge kept it (an older check-less one).
        _ if made != 0 => {
            drop(Object::adopt(err));
            tracing::warn!(cap = max_total_threads, made, "Metal made a capped compute pipeline for fewer threads; made again without the cap");
            None
        }
        _ => Some(Err(error_text(err, "newComputePipelineState"))),
    }
}


/// Set once a part of the bridge could not carry the mesh threadgroup caps: every
/// later mesh pipeline goes straight to selector 35.
static MESH_TG_CAP_REFUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether mesh pipelines can carry `maxTotalThreadsPerMeshThreadgroup` and
/// `maxTotalThreadsPerObjectThreadgroup`: this victorymetal.dll has
/// `VM_NewMeshPipelineTgCap2` and every unix call table its selector goes through holds
/// it, a split daemon's included ([`sys::VM_MeshPipelineTgCapSupported`]).
pub fn mesh_pipeline_tg_cap_supported() -> bool {
    sys::VM_MeshPipelineTgCapSupported()
}

/// One `VM_NewMeshPipelineTgCap2` call: `(pso, mesh, object, err)` as the bridge gives
/// them, `None` when the bridge cannot carry the caps (no export, an older unix call table
/// or split daemon): one warning, and the caps are off for the rest of the process.
fn mesh_tg_cap_call(
    device: &Device, info: &sys::WMTMeshRenderPipelineInfo, caps: crate::msc::MeshThreadgroupCaps, flags: u32,
) -> Option<(sys::obj_handle_t, u32, u32, sys::obj_handle_t)> {
    use std::sync::atomic::Ordering::Relaxed;
    if !caps.any() || MESH_TG_CAP_REFUSED.load(Relaxed) {
        return None;
    }
    let (mut pso, mut mesh, mut object, mut err) = (0, 0, 0, 0);
    // SAFETY: the caller keeps the descriptor, functions and archive handles live.
    let ran = unsafe {
        sys::VM_NewMeshPipelineTgCap2(
            device.handle(), info, caps.mesh, caps.object, flags, &mut pso, &mut mesh, &mut object, &mut err,
        )
    };
    if !ran {
        if !MESH_TG_CAP_REFUSED.swap(true, Relaxed) {
            crate::msc::MESH_TG_CAP_COUNTS.refused();
            tracing::warn!(
                "victorymetal cannot carry VICTORY_METAL_MESH_TG_CAP (an older victorymetal.dll, unix side or split \
                 daemon): mesh pipelines keep Metal's default threadgroup limits"
            );
        }
        return None;
    }
    Some((pso, mesh, object, err))
}

/// The mesh pipeline of `info` with the threadgroup `caps` (`VICTORY_METAL_MESH_TG_CAP`,
/// [`crate::msc::MeshThreadgroupCaps`]) through `VM_NewMeshPipelineTgCap2`: its handle
/// and error as selector 35 gives them (both owned). `None` when the caller makes it
/// without the caps ([`new_checked_mesh_pipeline`], else selector 35): no cap asked, a
/// pipeline Metal made for fewer threads than a cap (released by the bridge, never
/// collected: one a draw of the full group could overrun is never used), or a bridge
/// that cannot carry the caps. Lookup misses and compile errors (a descriptor Metal
/// rejects for its caps included) are a 0 handle with their error.
pub(crate) fn new_capped_mesh_pipeline(
    device: &Device, info: &sys::WMTMeshRenderPipelineInfo, caps: crate::msc::MeshThreadgroupCaps,
) -> Option<(sys::obj_handle_t, sys::obj_handle_t)> {
    let (pso, mesh, object, err) = mesh_tg_cap_call(device, info, caps, 0)?;
    let counts = &crate::msc::MESH_TG_CAP_COUNTS;
    if pso != 0 && caps.fit(mesh, object) {
        counts.capped();
        return Some((pso, err));
    }
    if pso != 0 || mesh != 0 || object != 0 {
        // Released here when the bridge kept it (an older check-less one).
        drop(Object::adopt(pso));
        drop(Object::adopt(err));
        counts.fallback();
        tracing::warn!(
            ?caps, mesh, object,
            "Metal made a capped mesh pipeline for fewer threads; made again without the caps"
        );
        return None;
    }
    Some((0, err))
}

/// The mesh pipeline of `info` without the threadgroup caps, made for a draw of `caps`
/// all the same (`VM_MESH_TG_CAP_UNCAPPED`): the retry of a pipeline
/// [`new_capped_mesh_pipeline`] could not make. Metal's default limits may still be fewer
/// threads than every draw dispatches; such a pipeline is released (never collected nor
/// used) and the build fails with an error that says so. `None` when the bridge cannot
/// carry the call: the caller makes it through selector 35 as before the lever.
pub(crate) fn new_checked_mesh_pipeline(
    device: &Device, info: &sys::WMTMeshRenderPipelineInfo, caps: crate::msc::MeshThreadgroupCaps,
) -> Option<Result<(sys::obj_handle_t, sys::obj_handle_t)>> {
    let (pso, mesh, object, err) = mesh_tg_cap_call(device, info, caps, sys::VM_MESH_TG_CAP_UNCAPPED)?;
    let Some(failure) = caps.uncapped_retry_failure(pso != 0, err != 0, mesh, object) else {
        return Some(Ok((pso, err)));
    };
    drop(Object::adopt(pso));
    drop(Object::adopt(err));
    Some(Err(Error(failure)))
}

/// The description of an `NSError` returned through an `err_out` (owned:
/// released here).
pub(crate) fn error_text(err: obj_handle_t, what: &str) -> Error {
    if err == 0 {
        return Error(format!("{what}: failed"));
    }
    let _pool = Pool::new();
    // SAFETY: a live error; the description is autoreleased.
    let message = text(unsafe { sys::NSObject_description(err) });
    // SAFETY: err_out objects are returned retained (T1 §7.2.7).
    unsafe { sys::NSObject_release(err) };
    Error(format!("{what}: {message}"))
}

/// A Metal device. Clones share what is cached about it.
#[derive(Clone, Debug)]
pub struct Device(Object, std::sync::Arc<linear_alignment::LinearAlignments>);

impl Device {
    /// The first device (the only one on Apple Silicon).
    pub fn first() -> Result<Self> {
        let _pool = Pool::new();
        // SAFETY: Copy returns an owned array.
        let devices = Object::adopt(unsafe { sys::WMTCopyAllDevices() }).ok_or(Error("no device list".into()))?;
        // SAFETY: a live array.
        if unsafe { sys::NSArray_count(devices.handle()) } == 0 {
            return Err(Error("no Metal device".into()));
        }
        // SAFETY: index 0 exists; the element is borrowed from the array.
        let device = Object::retain(unsafe { sys::NSArray_object(devices.handle(), 0) }).ok_or(Error("device 0".into()))?;
        Ok(Self(device, Default::default()))
    }

    pub fn handle(&self) -> obj_handle_t {
        self.0.handle()
    }

    /// `minimumLinearTextureAlignmentForPixelFormat:`, asked of the bridge
    /// once per Metal pixel format.
    pub fn minimum_linear_texture_alignment(&self, format: sys::WMTPixelFormat) -> u64 {
        self.1.get(format.0, || {
            // SAFETY: a live device.
            unsafe { sys::MTLDevice_minimumLinearTextureAlignmentForPixelFormat(self.handle(), format) }
        })
    }

    pub fn recommended_max_working_set_size(&self) -> u64 {
        self.0.0.recommended_working_set(|handle| {
            // SAFETY: the shared device reference keeps the device live.
            unsafe { sys::MTLDevice_recommendedMaxWorkingSetSize(handle) }
        })
    }

    pub fn name(&self) -> String {
        let _pool = Pool::new();
        // SAFETY: a live device; the name is autoreleased.
        text(unsafe { sys::MTLDevice_name(self.handle()) })
    }

    /// Memory the caller already has, as a shared buffer without a copy
    /// (`newBufferWithBytesNoCopy`). The buffer keeps the physical pages
    /// mapped at `at` when it is made; after a remap, wrap again (T4).
    ///
    /// # Safety
    /// `at` and `len` must be page aligned and mapped throughout wrapping.
    /// Keep the backing alive until every command using the buffer completes;
    /// section-backed guest views may remap once the wrap has pinned the pages.
    pub unsafe fn wrap(&self, at: *mut c_void, len: u64) -> Result<Buffer> {
        // SAFETY: as this function's.
        unsafe { self.wrap_with(at, len, sys::WMTResourceOptions::WMTResourceStorageModeShared) }
    }

    /// [`Self::wrap`] for title memory: untracked after
    /// [`set_title_wraps_untracked`]`(true)`, tracked (as `wrap`) otherwise.
    ///
    /// # Safety
    /// As [`Self::wrap`].
    pub unsafe fn wrap_title(&self, at: *mut c_void, len: u64) -> Result<Buffer> {
        let untracked = TITLE_WRAPS_UNTRACKED.load(std::sync::atomic::Ordering::Relaxed);
        let options = if untracked {
            sys::WMTResourceOptions(sys::WMTResourceOptions::WMTResourceStorageModeShared.0
                | sys::WMTResourceOptions::WMTResourceHazardTrackingModeUntracked.0)
        } else {
            sys::WMTResourceOptions::WMTResourceStorageModeShared
        };
        // SAFETY: as this function's.
        let buffer = unsafe { self.wrap_with(at, len, options) }?;
        if untracked { TITLE_WRAPS_MADE_UNTRACKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
        Ok(buffer)
    }

    /// # Safety
    /// As [`Self::wrap`].
    unsafe fn wrap_with(&self, at: *mut c_void, len: u64, options: sys::WMTResourceOptions) -> Result<Buffer> {
        let mut info = sys::WMTBufferInfo {
            length: len,
            options,
            memory: sys::WMTMemoryPointer { ptr: at },
            gpu_address: 0,
        };
        // SAFETY: info is valid for the call; the caller guarantees the memory.
        let buffer = Object::adopt_allocation(unsafe { sys::MTLDevice_newBuffer(self.handle(), &mut info) }, 0)
            .ok_or_else(|| Error(format!("newBufferWithBytesNoCopy({at:p}, {len:#x}) refused")))?;
        Ok(Buffer { object: buffer, gpu_address: info.gpu_address, len, cpu_address: Some(at as u64), guest: false, guest_window: None, span_live: None,
            options: info.options, pool: false })
    }

    pub fn private_buffer(&self, len: u64) -> Result<Buffer> {
        let mut info = sys::WMTBufferInfo {
            length: len,
            options: sys::WMTResourceOptions::WMTResourceStorageModePrivate,
            memory: sys::WMTMemoryPointer { ptr: std::ptr::null_mut() },
            gpu_address: 0,
        };
        // SAFETY: a live device and a descriptor with no caller-owned storage.
        let buffer = Object::adopt_allocation(unsafe { sys::MTLDevice_newBuffer(self.handle(), &mut info) }, 0)
            .ok_or(Error("newBufferWithLength (private)".into()))?;
        Ok(Buffer { object: buffer, gpu_address: info.gpu_address, len, cpu_address: None, guest: false, guest_window: None, span_live: None,
            options: info.options, pool: false })
    }

    /// A zeroed shared buffer with no hazard tracking (Metal adds no order
    /// between the work that uses it), its contents at `cpu_address`: for
    /// diagnostics that must see the order the caller encodes and nothing
    /// else.
    pub fn shared_untracked_buffer(&self, len: u64) -> Result<Buffer> {
        let mut info = sys::WMTBufferInfo {
            length: len,
            options: crate::pool::BUFFER_OPTIONS,
            memory: sys::WMTMemoryPointer { ptr: std::ptr::null_mut() },
            gpu_address: 0,
        };
        // SAFETY: a live device and a descriptor with no caller-owned storage.
        let buffer = Object::adopt_allocation(unsafe { sys::MTLDevice_newBuffer(self.handle(), &mut info) }, 0)
            .ok_or(Error("newBufferWithLength (shared, untracked)".into()))?;
        let contents = info.memory.ptr.cast::<u8>();
        if contents.is_null() {
            return Err(Error("no shared buffer contents".into()));
        }
        // SAFETY: Metal allocated `len` shared bytes and no GPU work refers to them yet.
        unsafe { contents.write_bytes(0, len as usize) };
        Ok(Buffer { object: buffer, gpu_address: info.gpu_address, len, cpu_address: Some(contents as u64), guest: false, guest_window: None,
            span_live: None, options: info.options, pool: true })
    }

    /// A compute pipeline from MSL source (runtime compiled: tests and our
    /// own helper kernels; title shaders come as metallibs).
    pub fn compute_pipeline_msl(&self, source: &str, function: &str) -> Result<ComputePipeline> {
        let _pool = Pool::new();
        let mut err = 0;
        // SAFETY: source is valid for its length.
        let library = Object::adopt(unsafe {
            sys::MTLDevice_newLibraryWithSource(self.handle(), source.as_ptr().cast(), source.len() as u64, &mut err)
        })
        .ok_or_else(|| error_text(err, "newLibraryWithSource"))?;
        self.compute_pipeline_from_library(&library, function)
    }

    /// A compute pipeline from function `function` of `library`.
    pub fn compute_pipeline_from_library(&self, library: &Object, function: &str) -> Result<ComputePipeline> {
        self.compute_pipeline_from_library_with_hints(library, function, crate::msc::ComputePipelineHints::default())
    }

    pub fn compute_pipeline_from_library_with_hints(
        &self, library: &Object, function: &str, hints: crate::msc::ComputePipelineHints,
    ) -> Result<ComputePipeline> {
        let _pool = Pool::new();
        let name = std::ffi::CString::new(function).map_err(|_| Error("function name has a NUL".into()))?;
        // SAFETY: a live library; name is NUL terminated.
        let function = Object::adopt(unsafe { sys::MTLLibrary_newFunction(library.handle(), name.as_ptr()) })
            .ok_or_else(|| Error(format!("no function {function:?} in the library")))?;
        // SAFETY: all-zero is the default for the info struct (as the C smoke test does).
        let mut info: sys::WMTComputePipelineInfo = unsafe { std::mem::zeroed() };
        info.compute_function = function.handle();
        info.tgsize_is_multiple_of_sgwidth = hints.tgsize_is_multiple_of_sgwidth;
        info.immutable_buffers = hints.immutable_buffers;
        if let Some(capped) = new_capped_compute_pipeline(self, &info, hints.max_total_threads) {
            return capped;
        }
        let mut err = 0;
        // SAFETY: info is valid for the call.
        let pso = Object::adopt(unsafe { sys::MTLDevice_newComputePipelineState(self.handle(), &info, &mut err) })
            .ok_or_else(|| error_text(err, "newComputePipelineState"))?;
        Ok(ComputePipeline(pso))
    }

    pub fn new_queue(&self, max_command_buffers: u64) -> Result<Queue> {
        // SAFETY: a live device.
        let queue = Object::adopt(unsafe { sys::MTLDevice_newCommandQueue(self.handle(), max_command_buffers) })
            .ok_or(Error("newCommandQueue".into()))?;
        // Ids start at 1 and never repeat: a queue made where a dropped one
        // lived does not inherit its identity (unlike its object address).
        static NEXT_QUEUE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = NEXT_QUEUE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Queue(queue, Default::default(), id))
    }
}

/// A buffer over memory we did not allocate (see [`Device::wrap`]).
#[derive(Clone, Debug)]
pub struct Buffer {
    object: Object,
    /// Where the GPU sees its first byte (not the CPU address).
    pub gpu_address: u64,
    pub len: u64,
    /// Stable CPU alias of a no-copy wrapper.
    pub cpu_address: Option<u64>,
    /// Snapshot of one or more guest mappings that may change on remap.
    pub guest: bool,
    /// Requested title address, length and offset in the cached wrapper.
    pub guest_window: Option<(u64, u64, u64)>,
    /// Shared validity of a wrapper registered with Chunks.
    pub(crate) span_live: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// The options the buffer was made with (storage and hazard tracking).
    pub(crate) options: sys::WMTResourceOptions,
    /// Made with [`crate::pool::BUFFER_OPTIONS`] by the pool or
    /// [`Device::shared_untracked_buffer`]; an untracked title wrapper
    /// ([`Device::wrap_title`]) has the same options but is not one.
    pub(crate) pool: bool,
}

impl Buffer {
    pub fn has_other_references(&self) -> bool { self.object.0.has_other_references() }

    /// The options the buffer was made with: what a texture view over it
    /// is made with too (`newTextureWithDescriptor:offset:bytesPerRow:`).
    pub fn resource_options(&self) -> sys::WMTResourceOptions {
        self.options
    }

    /// Whether this is a pool section's heap buffer
    /// ([`crate::pool::BUFFER_OPTIONS`], the only untracked buffers made
    /// besides [`Device::shared_untracked_buffer`]'s, which no caller asks).
    pub fn in_pool(&self) -> bool {
        self.pool
    }

    pub fn span_live(&self) -> bool {
        self.span_live.as_ref().is_none_or(|live| live.load(std::sync::atomic::Ordering::Acquire))
    }

    pub(crate) fn invalidate_span(&self) {
        if let Some(live) = &self.span_live { live.store(false, std::sync::atomic::Ordering::Release); }
    }


    pub fn handle(&self) -> obj_handle_t {
        self.object.handle()
    }
}

#[derive(Clone, Debug)]
pub struct ComputePipeline(Object);

impl ComputePipeline {
    pub fn handle(&self) -> obj_handle_t {
        self.0.handle()
    }
}

/// An owned reference to a backing Metal allocation eligible for residency.
#[derive(Clone, Debug)]
pub struct ResidencyAllocation(Object);

impl ResidencyAllocation {
    pub(crate) fn from_backing(object: &Object) -> Self {
        Self(object.clone())
    }

    fn handle(&self) -> obj_handle_t {
        self.0.handle()
    }
}

impl Buffer {
    pub fn residency_allocation(&self) -> ResidencyAllocation {
        ResidencyAllocation::from_backing(&self.object)
    }
}

/// Queue-wide residency for allocations reached only through GPU addresses.
/// Membership changes and their commits share one lock across every shard.
pub struct ResidencySet {
    device: Device,
    state: std::sync::Arc<std::sync::Mutex<ResidencyState>>,
    bytes: std::sync::Arc<crate::residency::ResidencyBytes>,
    label: Option<&'static str>,
}

/// Every residency set, for the flush ahead of each command buffer commit.
static RESIDENCY_SETS: std::sync::Mutex<Vec<std::sync::Weak<std::sync::Mutex<ResidencyState>>>> =
    std::sync::Mutex::new(Vec::new());

struct ResidencyState {
    shards: crate::residency::Shards<MetalResidencyShard>,
    queues: Vec<Queue>,
    closed: bool,
}

/// A Metal residency set, the label its commits log as (`op`), if any, and
/// its allocated bytes after its last commit (`VICTORY_METAL_COMMIT_STATS=1`).
struct MetalResidencyShard(Object, Option<&'static str>, std::sync::atomic::AtomicU64);

impl MetalResidencyShard {
    fn new(device: &Device, label: Option<&'static str>) -> Result<Self> {
        let mut err = 0;
        // SAFETY: a live device; reserve the initial shard capacity at creation.
        let set = Object::adopt(unsafe {
            sys::MTLDevice_newResidencySet(device.handle(), crate::residency::SHARD_CAPACITY as u64, &mut err)
        }).ok_or_else(|| error_text(err, "newResidencySet"))?;
        Ok(Self(set, label, std::sync::atomic::AtomicU64::new(0)))
    }

    fn query_bytes(&self) -> Option<u64> {
        static QUERY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let export = *QUERY.get_or_init(|| sys::symbol(b"VM_ResidencyBytes\0") as usize);
        if export == 0 {
            return None;
        }
        let query: unsafe extern "C" fn(obj_handle_t, *mut u64) -> i32 =
            unsafe { core::mem::transmute(export) };
        let mut bytes = 0;
        // SAFETY: the export matches msc.h, the set is live, and the out pointer is writable.
        (unsafe { query(self.0.handle(), &mut bytes) } != 0).then_some(bytes)
    }

    /// Counts a commit of a batched set, with the growth of its allocated
    /// bytes since its last commit (what this one made resident, net).
    fn note_stats(&self, commit: &crate::residency::Commit, elapsed: std::time::Duration) {
        use std::sync::atomic::Ordering;
        let after = self.query_bytes();
        let before = after.map(|after| self.2.swap(after, Ordering::Relaxed));
        let added = after.zip(before).map_or(0, |(after, before)| after.saturating_sub(before));
        let us = elapsed.as_micros().min(u128::from(u64::MAX)) as u64;
        if let Some(observe) = crate::residency::observer() {
            observe(&crate::residency::CommitRecord { op: commit.op, shard: commit.shard, changes: commit.changes, us, before, after });
        }
        if !crate::residency::commit_stats_on() {
            return;
        }
        crate::residency::COMMIT_COUNTERS.note(commit.op, commit.changes, us, added);
        if us > 50_000 {
            tracing::info!(commit_ms = us / 1000, op = commit.op, changes = commit.changes, added_mib = added >> 20,
                set_mib = after.map(|bytes| bytes >> 20), "Metal slow residency commit size");
        }
    }

    fn attach(&self, queue: &Queue) {
        // SAFETY: both live.
        unsafe { sys::MTLCommandQueue_addResidencySet(queue.0.handle(), self.0.handle()) };
    }
}

impl crate::residency::Shard for MetalResidencyShard {
    fn allocated_bytes(&self) -> Option<u64> { self.query_bytes() }

    fn add(&self, handles: &[obj_handle_t]) {
        // SAFETY: live allocations, count matches.
        unsafe { sys::MTLResidencySet_addAllocations(self.0.handle(), handles.as_ptr(), handles.len() as u64) };
    }
    fn remove(&self, handles: &[obj_handle_t]) {
        // SAFETY: as above.
        unsafe { sys::MTLResidencySet_removeAllocations(self.0.handle(), handles.as_ptr(), handles.len() as u64) };
    }
    fn clear(&self) {
        // SAFETY: a live set under the residency lock.
        unsafe { sys::MTLResidencySet_removeAllAllocations(self.0.handle()) };
    }
    fn commit(&self, mut commit: crate::residency::Commit) {
        if let Some(label) = self.1 {
            commit.op = label;
        }
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let trace = *TRACE.get_or_init(|| std::env::var("VICTORY_TRACE_RESIDENCY").is_ok_and(|v| v == "1"));
        let log = |phase| tracing::info!(phase, shard = commit.shard, op = commit.op,
            changes = commit.changes, shards = commit.shards, unique_allocations = commit.unique_allocations,
            allocated_bytes = ?self.query_bytes(), "Metal residency commit");
        tracing::trace!(set = self.0.handle(), changes = commit.changes, "Metal residency commit started");
        if trace {
            log("before");
        }
        let start = std::time::Instant::now();
        // SAFETY: a live set under the residency lock.
        unsafe { sys::MTLResidencySet_commit(self.0.handle()) };
        let elapsed = start.elapsed();
        if trace {
            log("after");
        }
        if elapsed > std::time::Duration::from_millis(50) {
            tracing::warn!(set = self.0.handle(), changes = commit.changes, commit_ms = elapsed.as_millis(),
                op = commit.op, shard = commit.shard, shard_allocations = commit.shard_allocations,
                removable = commit.removable, shards = commit.shards, unique_allocations = commit.unique_allocations,
                "Metal slow residency commit");
        }
        // A labelled set commits off the submission path: it holds no submit.
        if self.1.is_some() {
            return;
        }
        if crate::residency::commit_stats_on() || crate::residency::observer().is_some() {
            self.note_stats(&commit, elapsed);
        }
        let breaker = crate::retire::BreakerSettings::from_env();
        let elapsed_ms = elapsed.as_millis().min(u128::from(u64::MAX)) as u64;
        // Only a commit past the low threshold reads the host.
        let strain = if breaker.threshold_ms != 0 && elapsed_ms >= breaker.threshold_ms { crate::host::strain() } else { None };
        if let Some(trip) = crate::retire::COMMIT_BREAKER.note(&breaker, elapsed_ms, commit.changes, strain, crate::retire::now_ms())
            && trip.latched_now
        {
            tracing::warn!(commit_ms = elapsed_ms, changes = commit.changes, threshold_ms = breaker.threshold_ms,
                quiet_ms = breaker.quiet_ms, strain = strain.map_or("none", |s| s.name()), cooldown_ms = breaker.cooldown_ms,
                trips = trip.trips, allocated_bytes = ?self.query_bytes(),
                "Metal residency commit breaker tripped; wrappers and textures neither grow nor go until the cooldown passes");
        }
    }
}

impl ResidencySet {
    pub fn new(device: &Device) -> Result<Self> {
        let set = Self::create(device, true, None)?;
        let mut sets = RESIDENCY_SETS.lock().unwrap_or_else(|e| e.into_inner());
        sets.retain(|set| set.strong_count() != 0);
        sets.push(std::sync::Arc::downgrade(&set.state));
        drop(sets);
        tracing::info!("Metal residency set created");
        Ok(set)
    }

    /// A set whose adds and removals commit at once on the caller's thread.
    /// The flush ahead of each command buffer commit never takes its lock,
    /// its commits log as `op=label`, and a slow one does not trip the
    /// commit breaker.
    pub fn immediate(device: &Device, label: &'static str) -> Result<Self> {
        let set = Self::create(device, false, Some(label))?;
        tracing::info!(label, "Metal residency set created");
        Ok(set)
    }

    fn create(device: &Device, batch: bool, label: Option<&'static str>) -> Result<Self> {
        let shards = crate::residency::Shards::new(
            MetalResidencyShard::new(device, label)?,
            batch.then_some(&crate::residency::UNCOMMITTED),
        );
        let bytes = shards.bytes.clone();
        let state = std::sync::Arc::new(std::sync::Mutex::new(ResidencyState {
            shards,
            queues: Vec::new(),
            closed: false,
        }));
        Ok(Self { device: device.clone(), state, bytes, label })
    }

    /// Adds permanent backing allocations. They are committed before the next
    /// command buffer commit.
    pub fn add(&self, allocations: &[ResidencyAllocation]) {
        self.add_allocations(allocations, false);
    }

    /// Adds backing allocations that may later be retired after GPU completion.
    pub fn add_removable(&self, allocations: &[ResidencyAllocation]) {
        self.add_allocations(allocations, true);
    }

    fn add_allocations(&self, allocations: &[ResidencyAllocation], removable: bool) {
        if allocations.is_empty() {
            return;
        }
        let handles: Vec<_> = allocations.iter().map(ResidencyAllocation::handle).collect();
        let mut state = self.state.lock().expect("residency lock poisoned");
        if state.closed {
            return;
        }
        let ResidencyState { shards, queues, .. } = &mut *state;
        let before = shards.stats().active_sets;
        let overflowed = shards.add(&handles, removable, || {
            // Submission cannot safely proceed with missing residency.
            let set = MetalResidencyShard::new(&self.device, self.label).expect("create Metal residency shard");
            for queue in queues.iter() {
                set.attach(queue);
            }
            set
        });
        crate::residency::note_adds(handles.len());
        let stats = shards.stats();
        if overflowed {
            use std::sync::atomic::{AtomicU64, Ordering};
            static OVERFLOWS: AtomicU64 = AtomicU64::new(0);
            let count = OVERFLOWS.fetch_add(1, Ordering::Relaxed) + 1;
            if count.is_power_of_two() {
                tracing::warn!(?stats, removable, count, "Metal residency shard capacity reached; sharing existing shards");
            }
        }
        if stats.active_sets != before {
            tracing::info!(?stats, "Metal residency shards expanded");
        } else {
            tracing::debug!(?stats, "Metal residency allocations added");
        }
    }

    /// Retires backing allocations while the caller holds its pending-add lock.
    /// An unpublished add can be cancelled, but resident membership must still
    /// be removed and committed before the allocation is freed.
    pub fn remove_with_pending(&self, allocations: &[ResidencyAllocation], pending: &mut Vec<ResidencyAllocation>) {
        crate::residency::discard_pending_retired(pending, allocations, ResidencyAllocation::handle);
        self.remove(allocations);
    }

    /// Removes retired backing allocations and commits their changes in bounded
    /// batches before returning, so their memory can be freed.
    pub fn remove(&self, allocations: &[ResidencyAllocation]) {
        if allocations.is_empty() { return; }
        let handles: Vec<_> = allocations.iter().map(ResidencyAllocation::handle).collect();
        let mut state = self.state.lock().expect("residency lock poisoned");
        state.shards.remove(&handles);
        tracing::debug!(stats = ?state.shards.stats(), "Metal residency allocations retired");
    }

    pub fn stats(&self) -> ResidencyStats {
        self.state.lock().expect("residency lock poisoned").shards.stats()
    }

    /// Commits deferred adds now; command buffer commits do this already.
    pub fn flush(&self) {
        self.state.lock().expect("residency lock poisoned").shards.flush();
    }

    /// Removes all backing allocations after the queue has drained.
    pub fn clear_all_for_shutdown(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            return;
        }
        state.closed = true;
        // All command buffers have drained.
        state.shards.clear_all();
    }

    /// Total size in bytes of all committed residency shards, when supported.
    pub fn allocated_bytes(&self) -> Option<u64> {
        self.bytes.get().or_else(|| {
            let state = self.state.lock().expect("residency lock poisoned");
            state.shards.allocated_bytes()
        })
    }

    fn attach(&self, queue: &Queue) {
        let mut state = self.state.lock().expect("residency lock poisoned");
        if state.queues.iter().any(|q| q.0.handle() == queue.0.handle()) {
            return;
        }
        for shard in state.shards.sets() {
            shard.attach(queue);
        }
        state.queues.push(queue.clone());
    }
}

/// Whether [`Device::wrap_title`] makes untracked wrappers.
static TITLE_WRAPS_UNTRACKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `VICTORY_METAL_WRAP_UNTRACKED=1` (set once, before the first title
/// wrapper): title-memory wrappers are made untracked, so Metal adds no
/// order of its own between one queue's encoders that bind them. Shaders
/// reach title memory through GPU addresses, which Metal never tracks; the
/// submit path orders that with its own barriers and events.
pub fn set_title_wraps_untracked(on: bool) {
    TITLE_WRAPS_UNTRACKED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether title-memory wrappers are untracked ([`set_title_wraps_untracked`]).
pub fn title_wraps_untracked() -> bool {
    TITLE_WRAPS_UNTRACKED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Title-memory wrappers [`Device::wrap_title`] made untracked so far.
static TITLE_WRAPS_MADE_UNTRACKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many title-memory wrappers were made untracked
/// ([`set_title_wraps_untracked`]) so far.
pub fn title_wraps_made_untracked() -> u64 {
    TITLE_WRAPS_MADE_UNTRACKED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The command queue, its fence pool, and its process-unique id (never 0;
/// clones share it): [`CommandBuffer::queue_id`].
#[derive(Clone, Debug)]
pub struct Queue(Object, events::FencePool, u64);

impl Queue {
    /// Every command buffer of this queue keeps all current and future shards resident.
    pub fn add_residency_set(&self, set: &ResidencySet) {
        set.attach(self);
    }

    /// A command buffer (autoreleased by Metal, retained here).
    pub fn command_buffer(&self) -> Result<CommandBuffer> {
        type NewBuffer = unsafe extern "C" fn(u64, *mut u64) -> i32;
        static NEW: std::sync::OnceLock<Option<NewBuffer>> = std::sync::OnceLock::new();
        let new = NEW.get_or_init(|| {
            if !native_sync_pools() { return None; }
            let f = sys::symbol(b"VM_NewCommandBuffer\0");
            (!f.is_null()).then(|| unsafe { core::mem::transmute::<*const c_void, NewBuffer>(f) })
        });
        let mut handle = 0;
        let cb = if new.is_some_and(|new| unsafe { new(self.0.handle(), &mut handle) } != 0) {
            Object::adopt(handle)
        } else {
            let _pool = Pool::new();
            Object::retain(unsafe { sys::MTLCommandQueue_commandBuffer(self.0.handle()) })
        }.ok_or_else(|| Error("commandBuffer".into()))?;
        Ok(CommandBuffer {
            object: cb,
            queue: self.2,
            encoders: std::sync::atomic::AtomicUsize::new(0),
            fences: None,
            queue_fences: self.1.clone(),
            profile: Default::default(),
            wait_events: std::sync::Mutex::new(Vec::new()),
            batch: Default::default(),
            gpu_profile: None,
        })
    }
}

/// One step of a compute pass.
#[derive(Clone, Copy, Debug)]
pub enum Compute<'a> {
    Pipeline { pipeline: &'a ComputePipeline, threads_per_group: [u64; 3] },
    Buffer { buffer: &'a Buffer, offset: u64, index: u8 },
    /// `setBufferOffset:atIndex:`: the buffer already at `index` in this
    /// encoder, at a new offset.
    BufferOffset { offset: u64, index: u8 },
    Texture { texture: &'a Object, index: u8 },
    Dispatch { groups: [u64; 3] },
    DispatchIndirect { buffer: &'a Buffer, offset: u64 },
    /// Bytes copied into the command (Metal's `setBytes`, at most 4 KiB):
    /// the top-level argument buffer goes this way.
    Bytes { bytes: &'a [u8], index: u8 },
    /// Writes of earlier dispatches to buffers and textures are seen by later ones
    /// (Metal tracks no hazards for memory reached by address).
    Barrier,
    /// [`Self::Barrier`] for buffers alone (`MTLBarrierScopeBuffers`): only
    /// where no texture access needs ordering across it.
    BufferBarrier,
    /// Makes a buffer resident for reading through its GPU address
    /// (`useResource:usage:`); binds no slot.
    UseBuffer { buffer: &'a Buffer },
    /// Makes a ray-tracing structure (and so its heap's pages) resident for
    /// reading (`useResource:usage:`, the same command as [`Self::UseBuffer`]).
    UseStructure { structure: &'a crate::accel::AccelerationStructure },
}

pub struct CommandBuffer {
    object: Object,
    /// The id of the queue this buffer came from: [`Self::queue_id`].
    queue: u64,
    encoders: std::sync::atomic::AtomicUsize,
    fences: Option<std::sync::Arc<events::EncoderFences>>,
    queue_fences: events::FencePool,
    pub(crate) profile: std::sync::Mutex<frame_profile::CommandBufferLabel>,
    wait_events: std::sync::Mutex<Vec<std::sync::Arc<Object>>>,
    /// Ops a [`PassBatch`] has queued and not flushed (every direct entry
    /// point checks there are none and waits for the batches on the encode
    /// thread, [`pass::check_direct`]), and whether a batch lost an ordering
    /// command.
    batch: std::sync::Arc<crate::pass::BatchState>,
    /// Per-encoder timestamps, only with `VICTORY_METAL_GPU_PROFILE` on
    /// ([`Self::enable_gpu_profile`]); `None` keeps every pass as before.
    gpu_profile: Option<std::sync::Arc<gpu_profile::CbProfile>>,
}

fn label_encoder(encoder: obj_handle_t, label: &str) {
    if let Ok(label) = std::ffi::CString::new(label) {
        // SAFETY: NSString is autoreleased in the encoder's pool. Metal copies the label.
        unsafe {
            let string = sys::NSString_string(label.as_ptr(), sys::WMTStringEncoding(4));
            sys::MTLCommandEncoder_setLabel(encoder, string);
        }
    }
}


impl CommandBuffer {
    /// The command buffer for direct bridge calls: none may be made while a
    /// [`PassBatch`] of this buffer holds ops (flush it first).
    pub fn handle(&self) -> obj_handle_t {
        pass::check_direct(&self.batch, "CommandBuffer::handle");
        self.object.handle()
    }

    /// The id of the queue this buffer came from (never 0, never reused by a
    /// later queue): Metal orders a tracked resource's uses only within one
    /// queue, so state reused across encoders is scoped by it.
    pub fn queue_id(&self) -> u64 {
        self.queue
    }

    /// The handle without the ordering guard, for this crate's own calls
    /// that are guarded already or order-free (labels, batch flushes).
    pub(crate) fn raw_handle(&self) -> obj_handle_t {
        self.object.handle()
    }

    /// `GPUStartTime` and `GPUEndTime` in ns of `CLOCK_UPTIME_RAW` after GPU completion.
    pub fn gpu_time_ns(&self) -> Option<(u64, u64)> {
        let handle = self.raw_handle();
        // SAFETY: `handle` is a valid completed `MTLCommandBuffer`.
        let start = unsafe { sys::MTLCommandBuffer_property(handle, sys::WMTCommandBufferProperty::WMTCommandBufferPropertyGPUStartTime) };
        let end = unsafe { sys::MTLCommandBuffer_property(handle, sys::WMTCommandBufferProperty::WMTCommandBufferPropertyGPUEndTime) };
        (start != 0 && end > start).then_some((start, end))
    }

    pub fn set_label(&self, label: &str) {
        if !native_sync_pools() {
            let _pool = Pool::new();
            label_encoder(self.raw_handle(), label);
        } else if let Ok(label) = std::ffi::CString::new(label) {
            // Metal copies the NSString. Release our +1 as soon as setLabel returns.
            unsafe {
                let string = sys::NSString_alloc_init(label.as_ptr(), sys::WMTStringEncoding(4));
                sys::MTLCommandEncoder_setLabel(self.raw_handle(), string);
                sys::NSObject_release(string);
            }
        }
    }

    pub fn encoder_count(&self) -> usize {
        self.encoders.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Accounts for an encoder created through the raw bridge.
    pub fn record_encoder(&self) {
        self.encoders.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Encodes a compute pass: the steps become winemetal's command chain
    /// (built here, read by the unix side during the call).
    pub fn compute(&self, steps: &[Compute<'_>]) -> Result<()> {
        self.compute_labeled(steps, None)
    }

    pub fn compute_labeled(&self, steps: &[Compute<'_>], label: Option<&str>) -> Result<()> {
        self.compute_with(steps, false, label)
    }

    /// [`Self::compute_labeled`] on a concurrent (`MTLDispatchTypeConcurrent`)
    /// or serial encoder.
    pub fn compute_labeled_with_dispatch_type(&self, steps: &[Compute<'_>], label: Option<&str>, concurrent: bool) -> Result<()> {
        self.compute_with(steps, concurrent, label)
    }

    /// [`Self::compute_labeled`] on a concurrent (`concurrent`) or serial encoder.
    pub(crate) fn compute_with(&self, steps: &[Compute<'_>], concurrent: bool, label: Option<&str>) -> Result<()> {
        let (waits, update) = self.next_fence_set();
        thread_local! {
            static CHAIN: std::cell::Cell<Vec<ComputeCommand>> = const { std::cell::Cell::new(Vec::new()) };
        }
        CHAIN.with(|scratch| pass::with_chain_scratch(scratch, |chain| {
            build_compute_chain(chain, steps, waits.into_iter().take_while(|w| *w != 0), update, None);
            let head: *const sys::wmtcmd_base = pass::link_chain(chain).cast();
            self.encode_pass(pass::PassKind::Compute, u64::from(concurrent), head, label, |encoder| {
                if !head.is_null() {
                    // SAFETY: the chain is well formed and lives until the call returns.
                    unsafe { sys::MTLComputeCommandEncoder_encodeCommands(encoder, head) };
                }
            })
        }))
    }

    /// Makes an encoder of `kind`, labels it, encodes the chain at `head`
    /// and ends it: in one unix call when victorymetal.dll has
    /// `VM_Encode*Pass`, else through the separate calls (`encode` hands
    /// the chain to the open encoder). `info` is the render pass info for a
    /// render pass, 1 for a concurrent compute encoder.
    pub(crate) fn encode_pass(
        &self,
        kind: pass::PassKind,
        info: u64,
        head: *const sys::wmtcmd_base,
        label: Option<&str>,
        encode: impl FnOnce(obj_handle_t),
    ) -> Result<()> {
        pass::check_direct(&self.batch, "CommandBuffer::encode_pass");
        let what = match kind {
            pass::PassKind::Compute => "computeCommandEncoder",
            pass::PassKind::Render => "renderCommandEncoder",
            pass::PassKind::Blit => "blitCommandEncoder",
        };
        if let Some(fused) = pass::encoder(kind) {
            let mut params = pass::EncodePassParams::new(self.raw_handle(), info, head as u64, label);
            // SAFETY: a live command buffer; the chain, label and pass info
            // live until the call returns.
            if !unsafe { gpu_profile::encode(self.gpu_profile.as_deref(), kind, fused, &mut params) } {
                return Err(Error(what.into()));
            }
            self.confirm_fenced_encoder();
            return Ok(());
        }
        let _pool = Pool::new();
        // SAFETY: a live command buffer; the encoder is autoreleased in `_pool`.
        let encoder = unsafe {
            match kind {
                pass::PassKind::Compute => sys::MTLCommandBuffer_computeCommandEncoder(self.raw_handle(), info != 0),
                pass::PassKind::Render => {
                    sys::MTLCommandBuffer_renderCommandEncoder(self.raw_handle(), info as *mut sys::WMTRenderPassInfo)
                }
                pass::PassKind::Blit => sys::MTLCommandBuffer_blitCommandEncoder(self.raw_handle()),
            }
        };
        if encoder == 0 {
            return Err(Error(what.into()));
        }
        self.confirm_fenced_encoder();
        if let Some(label) = label {
            label_encoder(encoder, label);
        }
        encode(encoder);
        // SAFETY: a live encoder.
        unsafe { sys::MTLCommandEncoder_endEncoding(encoder) };
        Ok(())
    }

    /// Commits the residency adds made so far (batched residency), as
    /// [`Self::commit`] does first. A caller that serializes commits under
    /// its own lock calls this before taking it, so a slow residency commit
    /// does not hold that lock; the commit then flushes only what was added
    /// meanwhile.
    pub fn flush_residency(&self) {
        crate::residency::flush_before_submit(&crate::residency::UNCOMMITTED, &RESIDENCY_SETS, |state| {
            state.lock().unwrap_or_else(|e| e.into_inner()).shards.flush();
        });
    }

    /// A batch lost an event or a fence update without a stand-in. Later
    /// commands may already wait on it, so this buffer cannot be submitted.
    ///
    /// Exact whenever no batch of this buffer is on the encode thread: with
    /// no [`PassBatch`] of it alive, after [`PassBatch::flush`] or
    /// [`PassBatch::finish_last`], and inside `commit`/`wait`, which wait for
    /// the encode thread first. Otherwise it can still miss a failure of a
    /// batch being replayed (`VICTORY_METAL_ENCODE_THREAD` only).
    pub fn recording_failed(&self) -> bool {
        self.batch.invalid.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Marks the buffer as one whose recording failed: it is never
    /// committed (`VICTORY_METAL_FORCE_INVALID_CB`, a test switch).
    pub fn invalidate(&self) {
        self.batch.invalid.store(true, std::sync::atomic::Ordering::Release);
    }

    pub fn commit(&self) {
        pass::check_direct(&self.batch, "CommandBuffer::commit");
        if self.recording_failed() { return; }
        self.set_profile_label();
        // Allocations added for this buffer must be resident when it runs.
        self.flush_residency();
        // Before the call: from here on its fences may be in GPU use.
        if let Some(fences) = &self.fences { fences.committed(); }
        // SAFETY: a live command buffer.
        unsafe { sys::MTLCommandBuffer_commit(self.raw_handle()) };
    }

    /// Waits for the GPU; an error if the command buffer did not complete.
    pub fn wait(&self) -> Result<()> {
        pass::check_direct(&self.batch, "CommandBuffer::wait");
        if self.recording_failed() { return Err(Error("pass batch failed to encode its ordering commands".into())); }
        let _pool = Pool::unless_native_sync();
        // SAFETY: a live, committed command buffer.
        unsafe { sys::MTLCommandBuffer_waitUntilCompleted(self.raw_handle()) };
        // SAFETY: as above.
        let status = unsafe { sys::MTLCommandBuffer_status(self.raw_handle()) };
        if status == sys::WMTCommandBufferStatus::WMTCommandBufferStatusCompleted {
            if let Some(fences) = &self.fences { fences.completed(); }
            return Ok(());
        }
        let _error_pool = _pool.is_none().then(Pool::new);
        // SAFETY: as above; the error and its description are autoreleased.
        let err = unsafe { sys::MTLCommandBuffer_error(self.raw_handle()) };
        // SAFETY: a live error object when non-null.
        let description = if err == 0 { 0 } else { unsafe { sys::NSObject_description(err) } };
        Err(Error(format!("command buffer status {}: {}", status.0, text(description))))
    }
}

impl pass::BatchTarget for CommandBuffer {
    fn raw_handle(&self) -> u64 {
        self.object.handle()
    }

    fn batch_state(&self) -> &std::sync::Arc<pass::BatchState> {
        &self.batch
    }

    fn queue_encoder(&self) -> ([u64; crate::intra_fence::SLOTS], Option<u64>) {
        self.record_fence_set()
    }
}

/// Queues the passes and event signals/waits of one command buffer and
/// encodes them in one `VM_EncodePasses` call (one Rosetta crossing and one
/// native autorelease pool for up to [`pass::MAX_BATCH_OPS`] ops).
///
/// `'a` covers everything the queued steps borrow (pipelines, buffers,
/// textures, events): the borrow checker keeps those alive until the batch
/// is flushed or dropped (drop flushes). Raw handles (`RenderPassDesc`
/// attachments, `Render::FragmentTextureHandle`) are the caller's to keep
/// alive until then. Chains, `setBytes` payloads, labels and pass infos are
/// copied into the batch.
///
/// While ops are queued no direct encode, `handle()`, `commit` or `wait` may
/// touch the command buffer ([`pass::check_direct`]): flush first.
/// Intra-buffer fences advance at queue time; the native side encodes a
/// fence-only stand-in for a refused encoder, so the chain stays intact.
///
/// Without `VM_EncodePasses` (old victorymetal.dll) or unless
/// batching is enabled explicitly or for an open submission, ops use the
/// per-pass path, exactly as without a batch.
///
/// A buffer borrowed by a queued pass must outlive the batch's destructor:
///
/// ```compile_fail,E0597
/// use victory_metal::{CommandBuffer, Compute, Device, PassBatch};
///
/// fn encode(cb: &CommandBuffer, device: &Device) {
///     let mut batch = PassBatch::new(cb);
///     let buffer = device.private_buffer(16).unwrap();
///     batch.compute(&[Compute::Buffer { buffer: &buffer, offset: 0, index: 0 }], false, None);
/// }
/// ```
pub struct PassBatch<'cb, 'a> {
    pub(crate) queue: pass::OpQueue<'cb, CommandBuffer>,
    compute: Vec<ComputeCommand>,
    pub(crate) render: Vec<render::RenderCommand>,
    pub(crate) blit: Vec<blit::BlitCommand>,
    _borrows: core::marker::PhantomData<&'a ()>,
}

impl<'cb, 'a> PassBatch<'cb, 'a> {
    /// A profiled command buffer ([`CommandBuffer::enable_gpu_profile`])
    /// encodes pass by pass, so every pass is sampled.
    pub fn new(cb: &'cb CommandBuffer) -> Self {
        Self::for_submission(cb, false)
    }

    /// An open submission opts into batching unless explicitly disabled.
    pub fn for_submission(cb: &'cb CommandBuffer, open_buffer: bool) -> Self {
        Self::with_encoder(cb, pass::passes_encoder_for(open_buffer).filter(|_| cb.gpu_profile.is_none()))
    }

    pub(crate) fn with_encoder(cb: &'cb CommandBuffer, encode: Option<pass::EncodePasses>) -> Self {
        Self {
            queue: pass::OpQueue::new(cb, encode),
            compute: Vec::new(),
            render: Vec::new(),
            blit: Vec::new(),
            _borrows: core::marker::PhantomData,
        }
    }

    /// # Safety
    /// All objects referenced by the steps must have owners independent of
    /// the step vector, live through flush (including unwind). Inline bytes
    /// and the label are copied immediately.
    pub unsafe fn compute_with_live_objects(&mut self, steps: &[Compute<'_>], concurrent: bool, label: Option<&str>) {
        self.record_compute(steps, concurrent, label);
    }

    /// A render pass whose fence waits block `wait`.
    ///
    /// # Safety
    /// All Metal objects in the pass (including raw attachments and
    /// resolves) must have owners live through flush, including unwind.
    /// Descriptors, bytes and command records are copied at queue time.
    pub unsafe fn render_waiting_with_live_objects(&mut self, desc: &render::RenderPassDesc,
        resolves: &[render::ColorResolve], steps: &[render::Render<'_>], label: Option<&str>, wait: crate::intra_fence::RenderWait) {
        // Only PhantomData carries the resource lifetime. The render builder
        // copies the records and never stores a Rust reference to the steps.
        let batch = unsafe { &mut *(self as *mut Self).cast::<PassBatch<'cb, '_>>() };
        batch.render_waiting(desc, resolves, steps, label, wait);
    }

    /// Report the pass just recorded. In batched mode, flush() still
    /// reports the total failures to the submission.
    pub fn finish_last(&mut self) -> bool {
        let done = if self.is_batching() { self.queue.finish_last() } else { self.flush() == 0 };
        done && !self.command_buffer().recording_failed()
    }

    pub fn command_buffer(&self) -> &'cb CommandBuffer {
        self.queue.target()
    }

    /// Whether ops are queued for one call (else encoded as they come).
    pub fn is_batching(&self) -> bool {
        self.queue.batching()
    }

    /// Ops queued and not flushed.
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.len() == 0
    }

    /// Encode the queued prefix before a direct command. Its failures are
    /// kept for the submission's final flush. With the encode thread the
    /// prefix goes there; the direct command waits for it.
    pub fn drain(&mut self) {
        self.queue.encode_queued();
    }

    /// Encodes every queued op. Returns how many failed (the encoder was
    /// refused; batched: `OP_STANDIN`/`OP_FAILED`) since the last flush.
    pub fn flush(&mut self) -> u32 {
        self.queue.flush()
    }

    /// A compute pass ([`CommandBuffer::compute_labeled`]), on a concurrent
    /// encoder when `concurrent`.
    pub fn compute(&mut self, steps: &[Compute<'a>], concurrent: bool, label: Option<&str>) {
        self.record_compute(steps, concurrent, label);
    }

    fn record_compute(&mut self, steps: &[Compute<'_>], concurrent: bool, label: Option<&str>) {
        if !self.queue.batching() {
            if self.queue.target().compute_with(steps, concurrent, label).is_err() {
                self.queue.note_failure();
            }
            return;
        }
        let (waits, update) = self.queue.queue_encoder();
        let flags = if concurrent { pass::OP_CONCURRENT } else { 0 };
        if pass::OpQueue::<CommandBuffer>::compute_encode_v3_direct_enabled() {
            let wait_count = waits.iter().take_while(|&&w| w != 0).count();
            let count = wait_count + steps.len() + usize::from(update.is_some());
            // SAFETY: the closure writes exactly `wait_count + steps.len() + update.is_some() == count`
            // contiguous `ComputeCommand` records at `dst[0..count]`.
            unsafe {
                self.queue.push_pass_direct::<ComputeCommand>(
                    pass::OpKind::Compute,
                    flags,
                    0,
                    count,
                    label,
                    |arena, dst| {
                        let mut idx = 0usize;
                        for &wait in &waits[..wait_count] {
                            dst.add(idx).write(ComputeCommand { fence: events::compute_fence(wait, false) });
                            idx += 1;
                        }
                        for step in steps {
                            let cmd = encode_compute_step(step, Some(arena));
                            dst.add(idx).write(cmd);
                            idx += 1;
                        }
                        if let Some(update) = update {
                            dst.add(idx).write(ComputeCommand { fence: events::compute_fence(update, true) });
                        }
                    },
                );
            }
            return;
        }
        build_compute_chain(&mut self.compute, steps, waits.into_iter().take_while(|w| *w != 0), update, Some(self.queue.arena()));
        self.queue.push_pass(pass::OpKind::Compute, flags, 0, &self.compute, label);
    }
}

impl Drop for PassBatch<'_, '_> {
    fn drop(&mut self) {
        // Keep the resource borrows live until the queued handles are consumed.
        self.queue.flush();
    }
}

/// The compute chain of a pass: the fence wait first, the steps, the fence
/// update last (the native stand-in relies on that order). With `arena`
/// the `Bytes` payloads are copied there (a batched pass outlives the
/// caller's scratch); else the chain points at them.
pub(crate) fn build_compute_chain(
    chain: &mut Vec<ComputeCommand>,
    steps: &[Compute<'_>],
    waits: impl Iterator<Item = obj_handle_t>,
    update: Option<obj_handle_t>,
    mut arena: Option<&mut pass::ByteArena>,
) {
    chain.clear();
    chain.reserve(steps.len() + 1 + usize::from(update.is_some()));
    for wait in waits {
        chain.push(ComputeCommand { fence: events::compute_fence(wait, false) });
    }
    for step in steps {
        chain.push(encode_compute_step(step, arena.as_deref_mut()));
    }
    if let Some(update) = update {
        chain.push(ComputeCommand { fence: events::compute_fence(update, true) });
    }
}

#[inline]
fn encode_compute_step(step: &Compute<'_>, arena: Option<&mut pass::ByteArena>) -> ComputeCommand {
    match *step {
        Compute::Pipeline { pipeline, threads_per_group: [w, h, d] } => ComputeCommand { pipeline: sys::wmtcmd_compute_setpso {
            type_: sys::WMTComputeCommandType::WMTComputeCommandSetPSO,
            reserved: [0; 3],
            next: null_next(),
            pso: pipeline.handle(),
            threadgroup_size: sys::WMTSize { width: w, height: h, depth: d },
        } },
        Compute::Buffer { buffer, offset, index } => ComputeCommand { buffer: sys::wmtcmd_compute_setbuffer {
            type_: sys::WMTComputeCommandType::WMTComputeCommandSetBuffer,
            reserved: [0; 3],
            next: null_next(),
            buffer: buffer.handle(),
            offset,
            index,
        } },
        Compute::BufferOffset { offset, index } => ComputeCommand { buffer_offset: sys::wmtcmd_compute_setbufferoffset {
            type_: sys::WMTComputeCommandType::WMTComputeCommandSetBufferOffset,
            reserved: [0; 3],
            next: null_next(),
            offset,
            index,
        } },
        Compute::Texture { texture, index } => ComputeCommand { texture: sys::wmtcmd_compute_settexture {
            type_: sys::WMTComputeCommandType::WMTComputeCommandSetTexture,
            reserved: [0; 3],
            next: null_next(),
            texture: texture.handle(),
            index,
        } },
        Compute::Bytes { bytes, index } => ComputeCommand { bytes: sys::wmtcmd_compute_setbytes {
            type_: sys::WMTComputeCommandType::WMTComputeCommandSetBytes,
            reserved: [0; 3],
            next: null_next(),
            bytes: sys::WMTMemoryPointer {
                ptr: arena.map_or(bytes.as_ptr(), |arena| arena.push_bytes(bytes)) as *mut c_void,
            },
            length: bytes.len() as u64,
            index,
        } },
        Compute::Barrier | Compute::BufferBarrier => ComputeCommand { barrier: sys::wmtcmd_compute_memory_barrier {
            type_: sys::WMTComputeCommandType::WMTComputeCommandMemoryBarrier,
            reserved: [0; 3],
            next: null_next(),
            scope: sys::WMTBarrierScope(crate::pass::compute_barrier_scope(matches!(step, Compute::BufferBarrier))),
        } },
        Compute::Dispatch { groups: [w, h, d] } => ComputeCommand { dispatch: sys::wmtcmd_compute_dispatch {
            type_: sys::WMTComputeCommandType::WMTComputeCommandDispatch,
            reserved: [0; 3],
            next: null_next(),
            size: sys::WMTSize { width: w, height: h, depth: d },
        } },
        Compute::DispatchIndirect { buffer, offset } => ComputeCommand { dispatch_indirect: sys::wmtcmd_compute_dispatch_indirect {
            type_: sys::WMTComputeCommandType::WMTComputeCommandDispatchIndirect,
            reserved: [0; 3],
            next: null_next(),
            indirect_args_buffer: buffer.handle(),
            indirect_args_offset: offset,
        } },
        Compute::UseBuffer { buffer } => ComputeCommand { use_resource: sys::wmtcmd_compute_useresource {
            type_: sys::WMTComputeCommandType::WMTComputeCommandUseResource,
            reserved: [0; 3],
            next: null_next(),
            resource: buffer.handle(),
            usage: sys::WMTResourceUsage::WMTResourceUsageRead,
        } },
        Compute::UseStructure { structure } => ComputeCommand { use_resource: sys::wmtcmd_compute_useresource {
            type_: sys::WMTComputeCommandType::WMTComputeCommandUseResource,
            reserved: [0; 3],
            next: null_next(),
            resource: structure.handle(),
            usage: sys::WMTResourceUsage::WMTResourceUsageRead,
        } },
    }
}

fn null_next() -> sys::WMTMemoryPointer {
    sys::WMTMemoryPointer { ptr: core::ptr::null_mut() }
}

/// The C compute command records all start with the same header
/// ([`sys::wmtcmd_base`]). Kept inline so a whole pass needs one
/// allocation, then linked in place (as `render.rs`'s `RenderCommand`):
/// a `Box` a step cost 66.71 -> 2.41 ns a node under Rosetta (Astra A4).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union ComputeCommand {
    header: sys::wmtcmd_base,
    pipeline: sys::wmtcmd_compute_setpso,
    buffer: sys::wmtcmd_compute_setbuffer,
    buffer_offset: sys::wmtcmd_compute_setbufferoffset,
    texture: sys::wmtcmd_compute_settexture,
    bytes: sys::wmtcmd_compute_setbytes,
    barrier: sys::wmtcmd_compute_memory_barrier,
    fence: sys::wmtcmd_compute_fence_op,
    dispatch: sys::wmtcmd_compute_dispatch,
    dispatch_indirect: sys::wmtcmd_compute_dispatch_indirect,
    use_resource: sys::wmtcmd_compute_useresource,
}

// SAFETY: every variant starts with the C header (`wmtcmd_base`).
unsafe impl pass::ChainRecord for ComputeCommand {
    fn set_next(&mut self, next: *const Self) {
        // The header is at offset zero of every variant.
        self.header.next = sys::WMTMemoryPointer { ptr: next.cast_mut().cast() };
    }
}

#[cfg(test)]
mod compute_chain_tests {
    use super::{ComputeCommand, null_next, pass, sys};

    /// Each record points at the one after it, in place, and the last at
    /// nothing: the chain the unix side walks.
    #[test]
    fn compute_commands_link_in_place() {
        let dispatch = |w| ComputeCommand {
            dispatch: sys::wmtcmd_compute_dispatch {
                type_: sys::WMTComputeCommandType::WMTComputeCommandDispatch,
                reserved: [0; 3],
                next: null_next(),
                size: sys::WMTSize { width: w, height: 1, depth: 1 },
            },
        };
        let mut chain: Vec<ComputeCommand> = (1..=3).map(dispatch).collect();
        let head: *const sys::wmtcmd_base = pass::link_chain(&mut chain).cast();
        assert_eq!(head, chain.as_ptr().cast());
        let mut at = head;
        let mut widths = Vec::new();
        while !at.is_null() {
            // SAFETY: every record of the chain is a dispatch, live in `chain`.
            let record = unsafe { &*at.cast::<sys::wmtcmd_compute_dispatch>() };
            widths.push(record.size.width);
            at = record.next.ptr.cast();
        }
        assert_eq!(widths, [1, 2, 3]);
    }
}
#[cfg(test)]
mod diag_buf_tests {
    use super::{MAX_DIAG_BYTES, diag_buf_len};

    #[test]
    fn diag_buf_len_floors_at_4k_and_caps_at_max() {
        assert_eq!(diag_buf_len(0), Some(4096));
        assert_eq!(diag_buf_len(100), Some(4096));
        assert_eq!(diag_buf_len(4095), Some(4096));
        assert_eq!(diag_buf_len(8192), Some(8193));
        assert_eq!(diag_buf_len(MAX_DIAG_BYTES as u64), Some(MAX_DIAG_BYTES + 1));
        assert_eq!(diag_buf_len(MAX_DIAG_BYTES as u64 + 1), None);
        assert_eq!(diag_buf_len(u64::MAX), None);
    }
}
pub mod render;
pub mod present;
