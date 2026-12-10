//! Per-encoder GPU timestamps (`native/victorymetal/src/gpu_profile.h`,
//! unix call 171 `VM_GpuProfile`), opt-in with `VICTORY_METAL_GPU_PROFILE`.
//!
//! With the profile on, a native submission's command buffer takes one
//! timestamp sample buffer from a pool ([`POOL_BUFFERS`] × [`BUFFER_SAMPLES`]).
//! [`crate::CommandBuffer::encode_pass`] and the deferred blit encoder (the
//! single point every `VM_Encode*Pass` goes through) then encode each pass
//! through `VM_GPU_PROFILE_ENCODE`, whose descriptor samples the stage
//! boundaries into that buffer, and note an [`EncoderMeta`]. The backend
//! annotates the metas (class, shader, draws, attachment bytes) and, once
//! the GPU is done, resolves the samples ([`Resolved`]). Acceleration
//! structure passes (`crate::accel::encode_ticketed`) go through
//! `VM_GPU_PROFILE_ENCODE_ACCEL` when the unix side has it
//! ([`FEATURE_ACCEL`]): each of their encoders is a [`Kind::Accel`] meta.
//!
//! Off (unset, or anything but `1`/`2`) nothing here runs: no export
//! lookup, no unix call, no sample buffer; a command buffer carries `None`
//! and `encode_pass` takes the path it took before.

/// `struct vm_gpu_profile_params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuProfileParams {
    pub op: u32,
    pub kind: u32,
    pub object: u64,
    pub pass: u64,
    pub base: u32,
    pub count: u32,
    pub out: u64,
    pub out_len: u64,
    pub ret: u64,
}

/// `enum vm_gpu_profile_op`.
pub const OP_CAPS: u32 = 1;
pub const OP_NEW_BUFFER: u32 = 2;
pub const OP_ENCODE: u32 = 3;
pub const OP_RESOLVE: u32 = 4;
pub const OP_CALIBRATE: u32 = 5;
pub const OP_ENCODE_ACCEL: u32 = 6;

/// `VM_GPU_PROFILE_ABI`.
pub const ABI: u32 = 1;

/// `struct vm_gpu_profile_caps.sampling` bits.
pub const AT_STAGE: u32 = 0x1;
pub const AT_DRAW: u32 = 0x2;
pub const AT_DISPATCH: u32 = 0x4;
pub const AT_TILE: u32 = 0x8;
pub const AT_BLIT: u32 = 0x10;
pub const TIMESTAMP_SET: u32 = 0x100;

/// `struct vm_gpu_profile_caps.features` bits: [`OP_ENCODE_ACCEL`] is there.
pub const FEATURE_ACCEL: u32 = 0x1;

/// `struct vm_gpu_profile_caps`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Caps {
    pub abi_version: u32,
    pub sampling: u32,
    pub counter_sets: u32,
    /// `FEATURE_*` (0 from a victorymetal that predates them).
    pub features: u32,
}

impl Caps {
    /// Stage-boundary samples of the timestamp set: what the profile uses
    /// (render: vertex and fragment start/end; compute and blit: encoder
    /// start/end, which Metal takes at the stage boundary too).
    pub fn usable(&self) -> bool {
        self.abi_version >= ABI && self.sampling & AT_STAGE != 0 && self.sampling & TIMESTAMP_SET != 0
    }

    /// Acceleration structure passes sample too ([`OP_ENCODE_ACCEL`]).
    pub fn accel(&self) -> bool {
        self.usable() && self.features & FEATURE_ACCEL != 0
    }
}

/// `struct vm_gpu_profile_calibration`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Calibration {
    pub cpu_ns: u64,
    pub gpu_ticks: u64,
    /// `CLOCK_UPTIME_RAW` ns, the clock of `GPUStartTime`/`GPUEndTime`.
    pub uptime_ns: u64,
}

/// What `VICTORY_METAL_GPU_PROFILE` asks for: `1` logs a window every
/// `VICTORY_METAL_GPU_PROFILE_EVERY` frames (default 120), `2` every frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Periodic,
    EveryFrame,
}

/// `None` (off) for anything but `1` and `2`.
pub fn mode(value: Option<&std::ffi::OsStr>) -> Option<Mode> {
    match value?.to_str()? {
        "1" => Some(Mode::Periodic),
        "2" => Some(Mode::EveryFrame),
        _ => None,
    }
}

/// The process's [`mode`], read once.
pub fn configured() -> Option<Mode> {
    static MODE: std::sync::OnceLock<Option<Mode>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| mode(std::env::var_os("VICTORY_METAL_GPU_PROFILE").as_deref()))
}

/// Samples in one pooled buffer: 512 render passes (4 samples each).
pub const BUFFER_SAMPLES: u32 = 2048;
/// Sample buffers the pool makes at most (16 KiB each); a command buffer
/// that finds the pool empty goes unprofiled ([`take_skipped_cbs`]). A
/// frame has ~66 native command buffers and 2-3 frames are in flight.
pub const POOL_BUFFERS: usize = 256;
/// `MTLCounterErrorValue`: no sample was written at that index.
pub const COUNTER_ERROR: u64 = u64::MAX;

/// `enum vm_encode_op_kind` of a pass; [`Kind::Accel`] is ours (never
/// sent as a pass kind).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum Kind {
    Compute = 1,
    #[default]
    Render = 2,
    Blit = 3,
    /// An acceleration structure encoder ([`OP_ENCODE_ACCEL`]).
    Accel = 4,
}

impl Kind {
    /// Sample indices a pass of this kind uses.
    pub fn samples(self) -> u32 {
        match self {
            Self::Render => 4,
            Self::Compute | Self::Blit | Self::Accel => 2,
        }
    }

    /// One letter, as `CommandBufferLabel` heads use.
    pub fn letter(self) -> char {
        match self {
            Self::Compute => 'c',
            Self::Render => 'r',
            Self::Blit => 'b',
            Self::Accel => 'a',
        }
    }
}

/// What an encoder was for, set by the backend branch that made it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum EncoderClass {
    #[default]
    Unknown,
    Title,
    Clear,
    ClearRects,
    Resolve,
    Copy,
    WriteBuffer,
    DepthSync,
    Translate,
    Writeback,
    SkinFill,
    Present,
    Upload,
    MetalFx,
    /// Indirect argument translation encoders that hold at least one
    /// batched translation.
    TranslateBatch,
    /// Title draws in a render pass without attachments (binning passes).
    Attachmentless,
    /// The native ray tracing bridge's encoders.
    Rt,
    /// Byte copies Metal's blit refuses, run as compute.
    ByteCopy,
}

impl EncoderClass {
    pub fn key(self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::Title => "Title",
            Self::Clear => "Clear",
            Self::ClearRects => "ClearRects",
            Self::Resolve => "Resolve",
            Self::Copy => "Copy",
            Self::WriteBuffer => "WriteBuffer",
            Self::DepthSync => "DepthSync",
            Self::Translate => "Translate",
            Self::Writeback => "Writeback",
            Self::SkinFill => "SkinFill",
            Self::Present => "Present",
            Self::Upload => "Upload",
            Self::MetalFx => "MetalFx",
            Self::TranslateBatch => "TranslateBatch",
            Self::Attachmentless => "Attachmentless",
            Self::Rt => "Rt",
            Self::ByteCopy => "ByteCopy",
        }
    }
}

/// Modelled attachment and copy bytes of one encoder (no hardware counter:
/// Metal exposes only timestamps on Apple GPUs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Traffic {
    pub load: u64,
    pub store: u64,
    pub resolve: u64,
    pub copy: u64,
}

impl std::ops::AddAssign for Traffic {
    fn add_assign(&mut self, other: Self) {
        self.load += other.load;
        self.store += other.store;
        self.resolve += other.resolve;
        self.copy += other.copy;
    }
}

/// One plane of an attachment: depth and stencil of one texture are two.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PlaneKey {
    pub texture: u64,
    pub level: u16,
    pub slice: u16,
    /// 0 color, 1 depth, 2 stencil.
    pub aspect: u8,
}

/// What a render pass did with one plane, in modelled bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlaneUse {
    pub plane: PlaneKey,
    pub load: u64,
    pub store: u64,
}

/// Up to eight color formats, the depth and stencil formats (Metal pixel
/// format numbers, 0 for none) and the size of a render pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AttachSummary {
    pub width: u32,
    pub height: u32,
    pub samples: u8,
    pub colors: [u32; 8],
    pub depth: u32,
    pub stencil: u32,
}

/// Host-side annotation for an isolated, direct title dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchSample {
    pub frame: u64,
    pub ordinal: u32,
    pub groups: [u32; 3],
    pub threads: [u64; 3],
}

/// Host-side annotation for an isolated differing `VICTORY_AB` compute dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AbDispatchSample {
    /// `0` = side A, `1` = side B.
    pub side: u8,
    /// Dispatched threadgroups (`gx * gy * gz`; 0 for indirect dispatches).
    pub groups: u64,
}

/// One encoder a profiled command buffer made through `encode_pass`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EncoderMeta {
    pub kind: Kind,
    pub class: EncoderClass,
    /// First sample index, or `None` when the encoder does not sample.
    pub base: Option<u32>,
    /// The first shader's hash, 8 bytes.
    pub head: u64,
    /// Render passes: the first draw's pixel shader hash, 8 bytes (0 for
    /// none, e.g. a depth-only pass).
    pub pixel: u64,
    pub draws: u32,
    pub dispatches: u32,
    /// Backend dispatches in a title compute encoder beyond the title's own
    /// native dispatch commands (translations, helpers, no-op probe).
    pub helpers: u32,
    pub dispatch_sample: Option<DispatchSample>,
    pub ab_sample: Option<AbDispatchSample>,
    pub attach: Option<AttachSummary>,
    pub traffic: Traffic,
    /// Render passes: the planes loaded or stored, for the mergeable pairs.
    pub planes: Vec<PlaneUse>,
}

/// The samples and metas of one command buffer while it is encoded.
#[derive(Debug, Default)]
pub struct CbSamples {
    /// The `id<MTLCounterSampleBuffer>`; 0 never samples.
    buffer: u64,
    capacity: u32,
    next: u32,
    encoders: Vec<EncoderMeta>,
}

impl CbSamples {
    pub fn new(buffer: u64, capacity: u32) -> Self {
        Self { buffer, capacity, next: 0, encoders: Vec::new() }
    }

    /// The sample range of the next pass of `kind`, or `None` when the
    /// buffer is full (the pass is then encoded unsampled).
    pub fn reserve(&mut self, kind: Kind) -> Option<u32> {
        self.reserve_samples(kind.samples())
    }

    /// `n` consecutive samples, or `None` when the buffer has no room.
    fn reserve_samples(&mut self, n: u32) -> Option<u32> {
        let base = self.next;
        let end = base.checked_add(n)?;
        if self.buffer == 0 || end > self.capacity {
            return None;
        }
        self.next = end;
        Some(base)
    }

    pub fn push(&mut self, kind: Kind, base: Option<u32>) {
        self.encoders.push(EncoderMeta { kind, base, ..EncoderMeta::default() });
    }

    /// Encoders noted so far; with [`Self::annotate_since`].
    pub fn mark(&self) -> usize {
        self.encoders.len()
    }

    /// Applies `f` to every encoder noted since `mark`.
    pub fn annotate_since(&mut self, mark: usize, f: impl FnMut(&mut EncoderMeta)) {
        self.encoders.iter_mut().skip(mark).for_each(f);
    }

    /// Samples used (the resolve range is `0..used`).
    pub fn used(&self) -> u32 {
        self.next
    }

    pub fn encoders(&self) -> &[EncoderMeta] {
        &self.encoders
    }

    pub fn take_encoders(&mut self) -> Vec<EncoderMeta> {
        std::mem::take(&mut self.encoders)
    }
}

/// A finished command buffer's profile.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Resolved {
    /// `GPUStartTime`/`GPUEndTime` in ns of `CLOCK_UPTIME_RAW` (0 unknown).
    pub gpu_start_ns: u64,
    pub gpu_end_ns: u64,
    /// GPU timestamps by sample index; [`COUNTER_ERROR`] where none was written.
    pub samples: Vec<u64>,
    pub encoders: Vec<EncoderMeta>,
    /// Encoders of the buffer that bypassed `encode_pass` (raw encoders,
    /// MetalFX): their time shows as idle.
    pub raw_encoders: u32,
}

/// The two bridge entry points a profiled pass may use.
#[cfg(any(windows, test))]
pub(crate) trait Bridge {
    /// `VM_Encode*Pass`: true when the encoder was made.
    fn encode_pass(&mut self, params: &mut crate::pass::EncodePassParams) -> bool;
    /// `VM_GpuProfile`: false without the export (or the unix call).
    fn gpu_profile(&mut self, params: &mut GpuProfileParams) -> bool;
}

/// Encodes one pass: without a profile (`samples` is `None`) exactly as
/// `VM_Encode*Pass` and nothing else; with one, sampled while it has room,
/// else (and on any profile failure) the plain pass. A profiled pass is
/// noted when its encoder was made. True when it was.
#[cfg(any(windows, test))]
pub(crate) fn encode_pass(
    samples: Option<&std::sync::Mutex<CbSamples>>,
    kind: Kind,
    params: &mut crate::pass::EncodePassParams,
    bridge: &mut impl Bridge,
) -> bool {
    let Some(samples) = samples else { return bridge.encode_pass(params) };
    let mut samples = samples.lock().unwrap_or_else(|e| e.into_inner());
    let (made, base) = match samples.reserve(kind) {
        Some(base) => {
            let mut profile = GpuProfileParams {
                op: OP_ENCODE,
                kind: kind as u32,
                object: samples.buffer,
                pass: std::ptr::from_mut(params) as u64,
                base,
                ..GpuProfileParams::default()
            };
            if bridge.gpu_profile(&mut profile) {
                (params.encoder != 0, (profile.ret == 1).then_some(base))
            } else {
                (bridge.encode_pass(params), None)
            }
        }
        None => (bridge.encode_pass(params), None),
    };
    if made {
        samples.push(kind, base);
    }
    made
}

/// The most encoders of one acceleration structure pass that sample
/// (`ret`'s bits).
pub const ACCEL_ENCODERS: u32 = 64;
/// What a pass's `done` is preset to: a unix side without
/// [`OP_ENCODE_ACCEL`] leaves it, and the caller encodes the plain pass.
#[cfg(any(windows, test))]
const NOT_RUN: u32 = u32::MAX;

/// An acceleration structure pass through [`OP_ENCODE_ACCEL`]: up to
/// `encoders` encoders (one, plus one per split) sample at two indices each
/// from one reservation. `Some(done)` once the unix side encoded it, each
/// encoder `made(done)` counts noted as [`Kind::Accel`] (sampled when its
/// bit in `ret` is set); `None`, with nothing encoded, when the buffer has
/// no room or the side lacks the op: the caller encodes the plain pass.
#[cfg(any(windows, test))]
pub(crate) fn encode_accel(
    samples: &std::sync::Mutex<CbSamples>,
    encoders: u32,
    pass: &mut crate::accel::EncodeParams,
    made: impl Fn(u32) -> usize,
    call: impl FnOnce(&mut GpuProfileParams) -> bool,
) -> Option<u32> {
    let mut samples = samples.lock().unwrap_or_else(|e| e.into_inner());
    let count = 2 * encoders.clamp(1, ACCEL_ENCODERS);
    let base = samples.reserve_samples(count)?;
    pass.done = NOT_RUN;
    let mut profile = GpuProfileParams {
        op: OP_ENCODE_ACCEL,
        object: samples.buffer,
        pass: std::ptr::from_mut(pass) as u64,
        base,
        count,
        ..GpuProfileParams::default()
    };
    if !call(&mut profile) || pass.done == NOT_RUN {
        pass.done = 0;
        return None;
    }
    for k in 0..made(pass.done) as u32 {
        let sampled = k < ACCEL_ENCODERS && profile.ret >> k & 1 != 0;
        samples.push(Kind::Accel, sampled.then(|| base + 2 * k));
    }
    Some(pass.done)
}

static SKIPPED_CBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Reads and resets the command buffers left unprofiled for want of a
/// pooled sample buffer.
pub fn take_skipped_cbs() -> u64 {
    SKIPPED_CBS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

#[cfg(windows)]
pub use live::{calibrate, CbProfile};
#[cfg(windows)]
pub(crate) use live::{encode, encode_accel as encode_accel_live};

#[cfg(windows)]
mod live {
    use std::sync::{Arc, Mutex, OnceLock};

    use super::{Calibration, Caps, CbSamples, EncoderMeta, GpuProfileParams, Kind, Resolved};
    use crate::sys::obj_handle_t;
    use crate::{CommandBuffer, Device, Object};

    type Call = unsafe extern "C" fn(*mut GpuProfileParams) -> i32;

    fn export() -> Option<Call> {
        static F: OnceLock<usize> = OnceLock::new();
        let f = *F.get_or_init(|| crate::sys::symbol(b"VM_GpuProfile\0") as usize);
        // SAFETY: gpu_profile.h's signature.
        (f != 0).then(|| unsafe { core::mem::transmute::<usize, Call>(f) })
    }

    /// One `VM_GpuProfile` call; false without the export or the unix call.
    fn call(params: &mut GpuProfileParams) -> bool {
        let Some(f) = export() else { return false };
        // SAFETY: a writable struct of the C layout; its pointers are the
        // caller's and valid for the call.
        unsafe { f(params) != 0 }
    }

    /// The pool and the device the profile samples, made once on the first
    /// profiled command buffer; `None` (and logged once) without the export
    /// or stage-boundary timestamp sampling.
    struct Profiler {
        device: Device,
        pool: Mutex<Pool>,
        /// The unix side samples acceleration structure passes ([`Caps::accel`]).
        accel: bool,
    }

    #[derive(Default)]
    struct Pool {
        free: Vec<Object>,
        made: usize,
    }

    fn profiler(device: &Device) -> Option<&'static Profiler> {
        static PROFILER: OnceLock<Option<Profiler>> = OnceLock::new();
        PROFILER
            .get_or_init(|| {
                export().or_else(|| {
                    tracing::warn!("Metal GPU profile off: victorymetal.dll lacks VM_GpuProfile");
                    None
                })?;
                let mut caps = Caps::default();
                let mut params = GpuProfileParams {
                    op: super::OP_CAPS,
                    object: device.handle(),
                    out: std::ptr::from_mut(&mut caps) as u64,
                    out_len: size_of::<Caps>() as u64,
                    ..GpuProfileParams::default()
                };
                let answered = call(&mut params) && params.ret == 1;
                if !answered || !caps.usable() {
                    tracing::warn!(answered, abi = caps.abi_version, sampling = caps.sampling, counter_sets = caps.counter_sets,
                        "Metal GPU profile off: no stage-boundary timestamp sampling");
                    return None;
                }
                tracing::info!(abi = caps.abi_version, sampling = caps.sampling, counter_sets = caps.counter_sets,
                    accel = caps.accel(), buffers = super::POOL_BUFFERS, samples = super::BUFFER_SAMPLES, "Metal GPU profile on");
                Some(Profiler { device: device.clone(), pool: Mutex::default(), accel: caps.accel() })
            })
            .as_ref()
    }

    impl Profiler {
        fn take_buffer(&self) -> Option<Object> {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(buffer) = pool.free.pop() {
                return Some(buffer);
            }
            if pool.made >= super::POOL_BUFFERS {
                return None;
            }
            let mut params = GpuProfileParams {
                op: super::OP_NEW_BUFFER,
                object: self.device.handle(),
                count: super::BUFFER_SAMPLES,
                ..GpuProfileParams::default()
            };
            // A refused buffer still counts, so a device that refuses them
            // is asked POOL_BUFFERS times at most.
            pool.made += 1;
            if !call(&mut params) {
                return None;
            }
            // A counter sample buffer counts in currentAllocatedSize.
            Object::adopt_allocation(params.ret, 0)
        }

        fn give_back(&self, buffer: Object) {
            self.pool.lock().unwrap_or_else(|e| e.into_inner()).free.push(buffer);
        }
    }

    /// A calibration point (`[device sampleTimestamps:gpuTimestamp:]`);
    /// `None` with the profile off or unavailable.
    pub fn calibrate() -> Option<Calibration> {
        let profiler = PROFILER_REF.get().copied()?;
        let mut point = Calibration::default();
        let mut params = GpuProfileParams {
            op: super::OP_CALIBRATE,
            object: profiler.device.handle(),
            out: std::ptr::from_mut(&mut point) as u64,
            out_len: size_of::<Calibration>() as u64,
            ..GpuProfileParams::default()
        };
        (call(&mut params) && params.ret == 1).then_some(point)
    }

    /// The profiler once a command buffer found it, for [`calibrate`].
    static PROFILER_REF: OnceLock<&'static Profiler> = OnceLock::new();

    /// A profiled command buffer's sample buffer and encoder notes; the
    /// buffer goes back to the pool when the command buffer is dropped
    /// (after its completion, or unsubmitted).
    pub struct CbProfile {
        samples: Mutex<CbSamples>,
        buffer: Option<Object>,
        profiler: &'static Profiler,
    }

    impl Drop for CbProfile {
        fn drop(&mut self) {
            if let Some(buffer) = self.buffer.take() {
                self.profiler.give_back(buffer);
            }
        }
    }

    struct Live(crate::pass::EncodePass);

    impl super::Bridge for Live {
        fn encode_pass(&mut self, params: &mut crate::pass::EncodePassParams) -> bool {
            // SAFETY: the caller's contract (`encode`).
            unsafe { crate::pass::encode(self.0, params) }
        }

        fn gpu_profile(&mut self, params: &mut GpuProfileParams) -> bool {
            call(params)
        }
    }

    /// One pass through `fused` (`VM_Encode*Pass`): sampled when the
    /// command buffer has a `profile` with room, else exactly as before.
    ///
    /// # Safety
    /// As [`crate::pass::encode`].
    pub(crate) unsafe fn encode(
        profile: Option<&CbProfile>,
        kind: crate::pass::PassKind,
        fused: crate::pass::EncodePass,
        params: &mut crate::pass::EncodePassParams,
    ) -> bool {
        let kind = match kind {
            crate::pass::PassKind::Compute => Kind::Compute,
            crate::pass::PassKind::Render => Kind::Render,
            crate::pass::PassKind::Blit => Kind::Blit,
        };
        super::encode_pass(profile.map(|p| &p.samples), kind, params, &mut Live(fused))
    }

    /// An acceleration structure pass sampled through [`super::encode_accel`]
    /// when the command buffer has a `profile` whose unix side takes the
    /// op; `None` (nothing encoded) otherwise.
    pub(crate) fn encode_accel(
        profile: Option<&CbProfile>,
        encoders: u32,
        pass: &mut crate::accel::EncodeParams,
        made: impl Fn(u32) -> usize,
    ) -> Option<u32> {
        let profile = profile.filter(|p| p.profiler.accel)?;
        super::encode_accel(&profile.samples, encoders, pass, made, call)
    }

    impl CommandBuffer {
        /// The buffer's profile, for an acceleration structure pass.
        pub(crate) fn gpu_profile_ref(&self) -> Option<&CbProfile> {
            self.gpu_profile.as_deref()
        }

        /// Samples this buffer's passes when `VICTORY_METAL_GPU_PROFILE` is
        /// on; before its first encoder. False (and nothing called) when off.
        pub fn enable_gpu_profile(&mut self, device: &Device) -> bool {
            if super::configured().is_none() || self.gpu_profile.is_some() {
                return self.gpu_profile.is_some();
            }
            debug_assert_eq!(self.encoder_count(), 0);
            let Some(profiler) = profiler(device) else { return false };
            let _ = PROFILER_REF.set(profiler);
            let Some(buffer) = profiler.take_buffer() else {
                super::SKIPPED_CBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return false;
            };
            let samples = CbSamples::new(buffer.handle(), super::BUFFER_SAMPLES);
            self.gpu_profile = Some(Arc::new(CbProfile { samples: Mutex::new(samples), buffer: Some(buffer), profiler }));
            true
        }

        pub fn has_gpu_profile(&self) -> bool {
            self.gpu_profile.is_some()
        }

        /// Encoders noted so far, for [`Self::gpu_profile_annotate`];
        /// `None` without a profile.
        pub fn gpu_profile_mark(&self) -> Option<usize> {
            let profile = self.gpu_profile.as_ref()?;
            Some(profile.samples.lock().unwrap_or_else(|e| e.into_inner()).mark())
        }

        /// Applies `f` to the encoders noted since `mark`.
        pub fn gpu_profile_annotate(&self, mark: Option<usize>, f: impl FnMut(&mut EncoderMeta)) {
            if let (Some(mark), Some(profile)) = (mark, &self.gpu_profile) {
                profile.samples.lock().unwrap_or_else(|e| e.into_inner()).annotate_since(mark, f);
            }
        }

        /// The finished buffer's samples and notes (once; `None` after, or
        /// without a profile). Call after the GPU completed it.
        pub fn take_gpu_profile(&self) -> Option<Resolved> {
            let profile = self.gpu_profile.as_ref()?;
            let (encoders, used) = {
                let mut samples = profile.samples.lock().unwrap_or_else(|e| e.into_inner());
                let encoders = samples.take_encoders();
                if encoders.is_empty() {
                    return None;
                }
                (encoders, samples.used())
            };
            let buffer: obj_handle_t = profile.buffer.as_ref().map_or(0, Object::handle);
            // [GPUStartTime, GPUEndTime, samples...] (gpu_profile.h).
            let mut out = vec![super::COUNTER_ERROR; 2 + used as usize];
            let mut params = GpuProfileParams {
                op: super::OP_RESOLVE,
                object: buffer,
                pass: self.raw_handle(),
                base: 0,
                count: used,
                out: out.as_mut_ptr() as u64,
                out_len: (out.len() * size_of::<u64>()) as u64,
                ..GpuProfileParams::default()
            };
            if !call(&mut params) {
                return None;
            }
            let written = (params.ret as usize).min(used as usize);
            let mut samples = out.split_off(2);
            samples[written..].fill(super::COUNTER_ERROR);
            let raw_encoders = (self.encoder_count() as u64).saturating_sub(encoders.len() as u64) as u32;
            Some(Resolved { gpu_start_ns: out[0], gpu_end_ns: out[1], samples, encoders, raw_encoders })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pass::EncodePassParams;

    #[test]
    fn params_layout_matches_the_c_struct() {
        assert_eq!(size_of::<GpuProfileParams>(), 56);
        assert_eq!(core::mem::offset_of!(GpuProfileParams, kind), 4);
        assert_eq!(core::mem::offset_of!(GpuProfileParams, object), 8);
        assert_eq!(core::mem::offset_of!(GpuProfileParams, pass), 16);
        assert_eq!(core::mem::offset_of!(GpuProfileParams, base), 24);
        assert_eq!(core::mem::offset_of!(GpuProfileParams, count), 28);
        assert_eq!(core::mem::offset_of!(GpuProfileParams, out), 32);
        assert_eq!(core::mem::offset_of!(GpuProfileParams, out_len), 40);
        assert_eq!(core::mem::offset_of!(GpuProfileParams, ret), 48);
        assert_eq!(size_of::<Caps>(), 16);
        assert_eq!(size_of::<Calibration>(), 24);
        assert_eq!(core::mem::offset_of!(Calibration, uptime_ns), 16);
        let header = include_str!("../../../native/victorymetal/src/gpu_profile.h");
        for check in [
            "sizeof(struct vm_gpu_profile_params) == 56",
            "offsetof(struct vm_gpu_profile_params, object) == 8",
            "offsetof(struct vm_gpu_profile_params, base) == 24",
            "offsetof(struct vm_gpu_profile_params, out) == 32",
            "offsetof(struct vm_gpu_profile_params, ret) == 48",
            "sizeof(struct vm_gpu_profile_caps) == 16",
            "sizeof(struct vm_gpu_profile_calibration) == 24",
        ] {
            assert!(header.contains(check), "gpu_profile.h lacks {check}");
        }
        let fields: Vec<&str> = header
            .split("struct vm_gpu_profile_params {")
            .nth(1)
            .and_then(|body| body.split("};").next())
            .expect("the C struct")
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .collect();
        assert_eq!(fields, [
            "uint32_t op;", "uint32_t kind;", "uint64_t object;", "uint64_t pass;", "uint32_t base;",
            "uint32_t count;", "uint64_t out;", "uint64_t out_len;", "uint64_t ret;",
        ]);
    }

    #[test]
    fn op_and_bit_numbers_match_the_header() {
        let header = include_str!("../../../native/victorymetal/src/gpu_profile.h");
        let value = |name: &str| -> u32 {
            header
                .lines()
                .find_map(|line| {
                    let line = line.trim();
                    let rest = line.strip_prefix("#define ").unwrap_or(line).strip_prefix(name)?;
                    let rest = rest.trim().trim_start_matches('=').trim();
                    let digits: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric()).collect();
                    match digits.strip_prefix("0x") {
                        Some(hex) => u32::from_str_radix(hex, 16).ok(),
                        None => digits.parse().ok(),
                    }
                })
                .unwrap_or_else(|| panic!("no {name} in gpu_profile.h"))
        };
        assert_eq!(value("VM_UNIX_GPU_PROFILE"), 171);
        assert_eq!(value("VM_GPU_PROFILE_ABI"), ABI);
        assert_eq!(value("VM_GPU_PROFILE_CAPS"), OP_CAPS);
        assert_eq!(value("VM_GPU_PROFILE_NEW_BUFFER"), OP_NEW_BUFFER);
        assert_eq!(value("VM_GPU_PROFILE_ENCODE"), OP_ENCODE);
        assert_eq!(value("VM_GPU_PROFILE_RESOLVE"), OP_RESOLVE);
        assert_eq!(value("VM_GPU_PROFILE_CALIBRATE"), OP_CALIBRATE);
        assert_eq!(value("VM_GPU_PROFILE_ENCODE_ACCEL"), OP_ENCODE_ACCEL);
        assert_eq!(value("VM_GPU_PROFILE_FEATURE_ACCEL"), FEATURE_ACCEL);
        assert!(header.contains("uint32_t features;"), "caps.features");
        assert_eq!(value("VM_GPU_PROFILE_AT_STAGE"), AT_STAGE);
        assert_eq!(value("VM_GPU_PROFILE_AT_DRAW"), AT_DRAW);
        assert_eq!(value("VM_GPU_PROFILE_AT_DISPATCH"), AT_DISPATCH);
        assert_eq!(value("VM_GPU_PROFILE_AT_TILE"), AT_TILE);
        assert_eq!(value("VM_GPU_PROFILE_AT_BLIT"), AT_BLIT);
        assert_eq!(value("VM_GPU_PROFILE_TIMESTAMP_SET"), TIMESTAMP_SET);
        let pass = include_str!("../../../native/victorymetal/src/pass.h");
        for (name, kind) in [("VM_ENCODE_OP_COMPUTE = ", Kind::Compute), ("VM_ENCODE_OP_RENDER = ", Kind::Render),
            ("VM_ENCODE_OP_BLIT = ", Kind::Blit)]
        {
            assert!(pass.contains(&format!("{name}{},", kind as u32)), "{name}");
        }
    }

    #[test]
    fn mode_is_on_only_for_one_and_two() {
        use std::ffi::OsStr;
        assert_eq!(mode(None), None);
        assert_eq!(mode(Some(OsStr::new("0"))), None);
        assert_eq!(mode(Some(OsStr::new(""))), None);
        assert_eq!(mode(Some(OsStr::new("cb"))), None);
        assert_eq!(mode(Some(OsStr::new("1"))), Some(Mode::Periodic));
        assert_eq!(mode(Some(OsStr::new("2"))), Some(Mode::EveryFrame));
    }

    #[test]
    fn caps_need_stage_sampling_of_the_timestamp_set() {
        let caps = |sampling| Caps { abi_version: ABI, sampling, ..Caps::default() };
        assert!(caps(AT_STAGE | TIMESTAMP_SET).usable());
        assert!(!caps(AT_STAGE).usable());
        assert!(!caps(TIMESTAMP_SET | AT_DRAW | AT_DISPATCH).usable());
        assert!(!Caps { abi_version: 0, sampling: AT_STAGE | TIMESTAMP_SET, ..Caps::default() }.usable());
    }

    #[test]
    fn accel_needs_the_feature_bit_of_a_usable_profile() {
        let caps = |features| Caps { abi_version: ABI, sampling: AT_STAGE | TIMESTAMP_SET, features, ..Caps::default() };
        assert!(caps(FEATURE_ACCEL).accel());
        assert!(!caps(0).accel(), "an older victorymetal answers 0 there");
        assert!(!Caps { sampling: AT_STAGE, features: FEATURE_ACCEL, ..caps(0) }.accel());
    }

    /// One reservation for the pass's encoders; each encoder the pass made
    /// is noted, sampled by its bit; a side without the op (`done` left as
    /// preset) or no room: `None`, nothing noted, `done` 0.
    #[test]
    fn accel_passes_sample_each_encoder_by_its_bit() {
        let samples = std::sync::Mutex::new(CbSamples::new(0xabc, 12));
        samples.lock().unwrap().reserve(Kind::Blit);
        let mut pass = crate::accel::EncodeParams::default();
        let made = |done: u32| if done == 0 { 0 } else { 1 + usize::from(done >= 3) + usize::from(done >= 5) };
        let got = encode_accel(&samples, 3, &mut pass, made, |p| {
            assert_eq!((p.op, p.object, p.base, p.count), (OP_ENCODE_ACCEL, 0xabc, 2, 6));
            // SAFETY: encode_accel hands its own pass.
            let pass = unsafe { &mut *(p.pass as *mut crate::accel::EncodeParams) };
            assert_eq!(pass.done, NOT_RUN);
            pass.done = 5;
            p.ret = 0b101;
            true
        });
        assert_eq!(got, Some(5));
        let metas: Vec<_> = samples.lock().unwrap().encoders().iter().map(|m| (m.kind, m.base)).collect();
        assert_eq!(metas, [(Kind::Accel, Some(2)), (Kind::Accel, None), (Kind::Accel, Some(6))]);
        assert_eq!(samples.lock().unwrap().used(), 8);
        // An older side (or the split proxy): the op answered, the pass untouched.
        let got = encode_accel(&samples, 1, &mut pass, made, |p| {
            p.ret = 0;
            true
        });
        assert_eq!((got, pass.done), (None, 0));
        // No export.
        assert_eq!(encode_accel(&samples, 1, &mut pass, made, |_| false), None);
        // No room: no call.
        assert_eq!(encode_accel(&samples, 1, &mut pass, made, |_| unreachable!("no room")), None);
        assert_eq!(samples.lock().unwrap().encoders().len(), 3);
    }

    #[test]
    fn samples_are_reserved_by_kind_until_the_buffer_is_full() {
        let mut samples = CbSamples::new(0x1000, 9);
        assert_eq!(samples.reserve(Kind::Render), Some(0));
        assert_eq!(samples.reserve(Kind::Compute), Some(4));
        assert_eq!(samples.reserve(Kind::Render), None, "6 + 4 > 9 would overrun");
        assert_eq!(samples.reserve(Kind::Blit), Some(6));
        assert_eq!(samples.reserve(Kind::Blit), None, "8 + 2 > 9");
        assert_eq!(samples.used(), 8);
        let mut exact = CbSamples::new(0x1000, 8);
        assert_eq!((exact.reserve(Kind::Render), exact.reserve(Kind::Render)), (Some(0), Some(4)));
        assert_eq!(exact.reserve(Kind::Blit), None);
        assert_eq!(CbSamples::new(0, 2048).reserve(Kind::Blit), None, "no buffer never samples");
    }

    #[test]
    fn annotations_reach_only_encoders_after_the_mark() {
        let mut samples = CbSamples::new(1, 64);
        samples.push(Kind::Blit, Some(0));
        let mark = samples.mark();
        samples.push(Kind::Render, Some(2));
        samples.push(Kind::Compute, None);
        samples.annotate_since(mark, |m| m.class = EncoderClass::Clear);
        let classes: Vec<_> = samples.encoders().iter().map(|m| m.class).collect();
        assert_eq!(classes, [EncoderClass::Unknown, EncoderClass::Clear, EncoderClass::Clear]);
    }

    /// Records the bridge calls; answers as configured.
    #[derive(Default)]
    struct FakeBridge {
        calls: Vec<&'static str>,
        /// None: no export.
        profile_ret: Option<u64>,
        make: bool,
    }

    impl Bridge for FakeBridge {
        fn encode_pass(&mut self, params: &mut EncodePassParams) -> bool {
            self.calls.push("VM_EncodePass");
            params.encoder = u64::from(self.make);
            self.make
        }

        fn gpu_profile(&mut self, params: &mut GpuProfileParams) -> bool {
            self.calls.push("VM_GpuProfile");
            let Some(ret) = self.profile_ret else { return false };
            assert_eq!(params.op, OP_ENCODE);
            // SAFETY: encode_pass hands its own params.
            let pass = unsafe { &mut *(params.pass as *mut EncodePassParams) };
            pass.encoder = u64::from(self.make);
            params.ret = ret;
            true
        }
    }

    #[test]
    fn profiled_passes_sample_through_one_call_and_fall_back_without_room() {
        let samples = std::sync::Mutex::new(CbSamples::new(0xabc, 6));
        let mut bridge = FakeBridge { profile_ret: Some(1), make: true, ..FakeBridge::default() };
        let mut params = EncodePassParams::new(1, 0, 0, None);
        assert!(encode_pass(Some(&samples), Kind::Render, &mut params, &mut bridge));
        assert!(encode_pass(Some(&samples), Kind::Compute, &mut params, &mut bridge));
        // Full: encoded as before, noted unsampled.
        assert!(encode_pass(Some(&samples), Kind::Blit, &mut params, &mut bridge));
        assert_eq!(bridge.calls, ["VM_GpuProfile", "VM_GpuProfile", "VM_EncodePass"]);
        let bases: Vec<_> = samples.lock().unwrap().encoders().iter().map(|m| (m.kind, m.base)).collect();
        assert_eq!(bases, [(Kind::Render, Some(0)), (Kind::Compute, Some(4)), (Kind::Blit, None)]);
    }

    #[test]
    fn a_refused_sampling_descriptor_or_a_missing_export_never_loses_the_pass() {
        // The unix side made the encoder without sampling.
        let samples = std::sync::Mutex::new(CbSamples::new(0xabc, 64));
        let mut bridge = FakeBridge { profile_ret: Some(0), make: true, ..FakeBridge::default() };
        let mut params = EncodePassParams::new(1, 0, 0, None);
        assert!(encode_pass(Some(&samples), Kind::Render, &mut params, &mut bridge));
        assert_eq!(samples.lock().unwrap().encoders()[0].base, None);
        // An older victorymetal.dll: the plain pass.
        let mut bridge = FakeBridge { profile_ret: None, make: true, ..FakeBridge::default() };
        assert!(encode_pass(Some(&samples), Kind::Compute, &mut params, &mut bridge));
        assert_eq!(bridge.calls, ["VM_GpuProfile", "VM_EncodePass"]);
        assert_eq!(samples.lock().unwrap().encoders()[1].base, None);
        // No encoder at all: nothing noted.
        let mut bridge = FakeBridge { profile_ret: Some(0), make: false, ..FakeBridge::default() };
        assert!(!encode_pass(Some(&samples), Kind::Blit, &mut params, &mut bridge));
        assert_eq!(samples.lock().unwrap().encoders().len(), 2);
    }

    /// A command buffer without a profile (the only kind with
    /// `VICTORY_METAL_GPU_PROFILE` unset or 0): every pass is one
    /// `VM_Encode*Pass` call, success or not, and nothing is noted.
    #[test]
    fn profile_off_encodes_no_extra_calls() {
        for make in [true, false] {
            let mut bridge = FakeBridge { profile_ret: Some(1), make, ..FakeBridge::default() };
            let mut params = EncodePassParams::new(1, 0, 0, None);
            for kind in [Kind::Render, Kind::Compute, Kind::Blit] {
                assert_eq!(encode_pass(None, kind, &mut params, &mut bridge), make);
            }
            assert_eq!(bridge.calls, ["VM_EncodePass"; 3]);
        }
        // Only `enable_gpu_profile` makes a profile, and it reads the mode
        // before any lookup or call.
        let this = include_str!("gpu_profile.rs");
        let enable = this.split("pub fn enable_gpu_profile(").nth(1).expect("enable_gpu_profile");
        let first = enable.lines().nth(1).expect("its first line").trim();
        assert_eq!(first, "if super::configured().is_none() || self.gpu_profile.is_some() {");
    }
}
