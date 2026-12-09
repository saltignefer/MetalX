//! Intercepts the title's FidelityFX loader while leaving context ownership,
//! queries, configuration and unhandled dispatches with the title DLL.
//! Descriptor layouts follow the FidelityFX SDK 1.1.4 public API.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, RwLock};

pub use victory_gpu::ffx::{
    Resource, UpscaleCallback, UpscaleContext, UpscaleDispatch, register_upscaler,
};

pub const LOADER: &str = "amd_fidelityfx_loader_xbox.dll";
const CREATE_UPSCALE: u64 = 0x0001_0000;
#[cfg(windows)]
pub use victory_gpu::ffx::register_native_upscaler;

const DISPATCH_UPSCALE: u64 = 0x0001_0001;
const QUERY_JITTER_PHASE_COUNT: u64 = 0x0001_0004;
const QUERY_JITTER_OFFSET: u64 = 0x0001_0005;
const OK: u32 = 0;
const ERROR: u32 = 1;

#[repr(C)]
struct Header {
    kind: u64,
    next: *const Header,
}

#[repr(C)]
struct CreateUpscale {
    header: Header,
    flags: u32,
}

#[repr(C)]
struct FfxResource {
    resource: *const c_void,
    description: [u32; 8],
    state: u32,
}

impl From<&FfxResource> for Resource {
    fn from(value: &FfxResource) -> Self {
        Self {
            id: value.resource as usize,
            description: value.description,
            state: value.state,
        }
    }
}

#[repr(C)]
struct Upscale {
    header: Header,
    list: *const c_void,
    color: FfxResource,
    depth: FfxResource,
    motion: FfxResource,
    exposure: FfxResource,
    reactive: FfxResource,
    composition: FfxResource,
    output: FfxResource,
    jitter: [f32; 2],
    motion_scale: [f32; 2],
    render: [u32; 2],
    upscale: [u32; 2],
    enable_sharpening: u8,
    sharpness: f32,
    frame_time_delta: f32,
    pre_exposure: f32,
    reset: u8,
    camera_near: f32,
    camera_far: f32,
    camera_fov: f32,
    view_to_meters: f32,
    flags: u32,
}

impl Upscale {
    fn decode(&self, context: Option<UpscaleContext>) -> UpscaleDispatch {
        UpscaleDispatch {
            context,
            command_list: self.list as usize,
            color: (&self.color).into(),
            depth: (&self.depth).into(),
            motion: (&self.motion).into(),
            exposure: (&self.exposure).into(),
            reactive: (&self.reactive).into(),
            composition: (&self.composition).into(),
            output: (&self.output).into(),
            jitter: self.jitter,
            motion_scale: self.motion_scale,
            render_size: self.render,
            upscale_size: self.upscale,
            reset: self.reset != 0,
            pre_exposure: self.pre_exposure,
            frame_time_ms: self.frame_time_delta,
            camera_near: self.camera_near,
            camera_far: self.camera_far,
            vertical_fov_radians: self.camera_fov,
            view_space_to_meters: self.view_to_meters,
            sharpening: (self.enable_sharpening != 0).then_some(self.sharpness),
            flags: self.flags,
        }
    }
}

/// The jitter phase count query: render width, display width, and where the
/// answer goes. The title keeps the answer as the length of its jitter ring
/// and takes each frame's index modulo it.
#[repr(C)]
struct QueryJitterPhaseCount {
    header: Header,
    render_width: u32,
    display_width: u32,
    phase_count: *mut i32,
}

/// The jitter offset query: the frame's index in the jitter ring, the
/// ring's length, and where the pixel offset goes.
#[repr(C)]
struct QueryJitterOffset {
    header: Header,
    index: i32,
    phase_count: i32,
    x: *mut f32,
    y: *mut f32,
}

const _: () = {
    assert!(size_of::<QueryJitterPhaseCount>() == 0x20);
    assert!(size_of::<QueryJitterOffset>() == 0x28);
    assert!(size_of::<FfxResource>() == 48);
    assert!(size_of::<Upscale>() == 0x1b0);
    assert!(std::mem::offset_of!(Upscale, output) == 0x138);
    assert!(std::mem::offset_of!(Upscale, reset) == 0x198);
};

type Context = *mut *mut c_void;
type Create = extern "system" fn(Context, *mut Header, *const c_void) -> u32;
type Destroy = extern "system" fn(Context, *const c_void) -> u32;
type Configure = extern "system" fn(Context, *const Header) -> u32;
type Query = extern "system" fn(Context, *mut Header) -> u32;
type Dispatch = extern "system" fn(Context, *const Header) -> u32;

const NAMES: [&str; 5] = [
    "ffxCreateContext",
    "ffxDestroyContext",
    "ffxConfigure",
    "ffxQuery",
    "ffxDispatch",
];

#[derive(Default)]
struct Loader {
    base: usize,
    exports: [usize; 5],
}

static REAL: RwLock<Loader> = RwLock::new(Loader {
    base: 0,
    exports: [0; 5],
});

fn real(slot: usize) -> usize {
    REAL.read().unwrap_or_else(|e| e.into_inner()).exports[slot]
}

static CONTEXTS: LazyLock<Mutex<HashMap<usize, UpscaleContext>>> = LazyLock::new(Default::default);
static NEXT_CONTEXT: AtomicU64 = AtomicU64::new(1);

fn context_from_flags(flags: u32) -> UpscaleContext {
    UpscaleContext {
        id: NEXT_CONTEXT.fetch_add(1, Ordering::Relaxed),
        hdr: flags & (1 << 0) != 0,
        output_resolution_motion: flags & (1 << 1) != 0,
        jittered_motion: flags & (1 << 2) != 0,
        reversed_depth: flags & (1 << 3) != 0,
        auto_exposure: flags & (1 << 5) != 0,
        dynamic_resolution: flags & (1 << 6) != 0,
        perceptual_color: flags & (1 << 8) != 0,
    }
}

extern "system" fn create(context: Context, desc: *mut Header, allocator: *const c_void) -> u32 {
    let address = real(0);
    if address == 0 {
        return ERROR;
    }
    // SAFETY: the title passes the create descriptor and its tagged prefix.
    let flags = unsafe { desc.as_ref() }
        .filter(|header| header.kind == CREATE_UPSCALE)
        .map(|_| unsafe { (*desc.cast::<CreateUpscale>()).flags });
    // SAFETY: forward the original arguments to the title's ffxCreateContext.
    let result = unsafe { std::mem::transmute::<usize, Create>(address)(context, desc, allocator) };
    if result == OK
        && let Some(flags) = flags
        && !context.is_null()
    {
        // SAFETY: a successful create wrote a context handle to this slot.
        let handle = unsafe { *context } as usize;
        if handle != 0 {
            CONTEXTS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(handle, context_from_flags(flags));
        }
    }
    result
}

extern "system" fn destroy(context: Context, allocator: *const c_void) -> u32 {
    let address = real(1);
    if address == 0 {
        return ERROR;
    }
    // Remove before the real destroy so a concurrent create reusing that
    // address keeps its new metadata. Restore on failure if still vacant.
    let handle = if context.is_null() {
        0
    } else {
        (unsafe { *context }) as usize
    };
    let prior = CONTEXTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&handle);
    // SAFETY: forward the original arguments to the title's ffxDestroyContext.
    let result = unsafe { std::mem::transmute::<usize, Destroy>(address)(context, allocator) };
    if result != OK
        && let Some(prior) = prior
    {
        CONTEXTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(handle)
            .or_insert(prior);
    }
    result
}

extern "system" fn configure(context: Context, desc: *const Header) -> u32 {
    let address = real(2);
    if address == 0 {
        return ERROR;
    }
    // SAFETY: forward the original arguments to the title's ffxConfigure.
    unsafe { std::mem::transmute::<usize, Configure>(address)(context, desc) }
}

extern "system" fn query(context: Context, desc: *mut Header) -> u32 {
    let address = real(3);
    if address == 0 {
        return ERROR;
    }
    // SAFETY: forward the original arguments to the title's ffxQuery.
    let code = unsafe { std::mem::transmute::<usize, Query>(address)(context, desc) };
    // SAFETY: the title passes a live descriptor tagged with its layout.
    if unsafe { desc.as_ref() }.is_some_and(|header| header.kind == QUERY_JITTER_PHASE_COUNT) {
        // SAFETY: this descriptor's tag is QUERY_JITTER_PHASE_COUNT.
        return answer_phase_count(unsafe { &*desc.cast::<QueryJitterPhaseCount>() }, code);
    }
    // SAFETY: as above.
    if unsafe { desc.as_ref() }.is_some_and(|header| header.kind == QUERY_JITTER_OFFSET) {
        // SAFETY: this descriptor's tag is QUERY_JITTER_OFFSET.
        return answer_jitter_offset(unsafe { &*desc.cast::<QueryJitterOffset>() }, code);
    }
    code
}

/// Whose jitter answers the title's FidelityFX queries (`VICTORY_FFX_JITTER`,
/// unset: `none`; `title` or `0`: the DLL's). The title shifts its projection by the answer and passes it back with
/// the dispatch, so raster and upscaler stay matched either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JitterAnswer {
    /// `title` (or `0`): the title DLL's own sequence.
    Title,
    /// `halton`: FidelityFX 3's Halton(2,3) sequence, as Apple's MetalFX
    /// samples use.
    Halton,
    /// `none` and unset: one phase at offset 0, so the title renders
    /// unjittered, as macbox-gdk answered before f1bae74 (MetalFX keeps
    /// ~20% history, so a jittered frame reads soft; d-jitter-read).
    None,
}

impl JitterAnswer {
    fn parse(set: Option<&str>) -> Self {
        match set.map(str::trim) {
            None | Some("none") => Self::None,
            Some("halton") => Self::Halton,
            Some(_) => Self::Title,
        }
    }
}

fn jitter_answer() -> JitterAnswer {
    static MODE: std::sync::OnceLock<JitterAnswer> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| JitterAnswer::parse(std::env::var("VICTORY_FFX_JITTER").ok().as_deref()))
}

/// The offset we answer instead of the DLL's; `None` keeps the DLL's.
fn our_offset(answer: JitterAnswer, index: i32, phase_count: i32) -> Option<[f32; 2]> {
    match answer {
        JitterAnswer::Title => None,
        JitterAnswer::Halton => Some(halton_offset(index, phase_count)),
        JitterAnswer::None => Some([0.0, 0.0]),
    }
}

fn halton(mut index: i32, base: i32) -> f32 {
    let (mut fraction, mut result) = (1.0f32, 0.0f32);
    while index > 0 {
        fraction /= base as f32;
        result += fraction * (index % base) as f32;
        index /= base;
    }
    result
}

/// FidelityFX 3's `ffxFsr3GetJitterOffset`: pixel offsets in [-0.5, 0.5).
fn halton_offset(index: i32, phase_count: i32) -> [f32; 2] {
    let sample = index.rem_euclid(phase_count.max(1)) + 1;
    [halton(sample, 2) - 0.5, halton(sample, 3) - 0.5]
}

/// Logs the DLL's first answers and, unless [`jitter_answer`] is the
/// title's, replaces them.
fn answer_jitter_offset(query: &QueryJitterOffset, code: u32) -> u32 {
    if query.x.is_null() || query.y.is_null() {
        return code;
    }
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let seen = SEEN.fetch_add(1, Ordering::Relaxed);
    // SAFETY: the title's answer slots, passed for this call.
    let given = unsafe { [query.x.read_unaligned(), query.y.read_unaligned()] };
    let ours = our_offset(jitter_answer(), query.index, query.phase_count);
    if seen < 4 || seen.is_power_of_two() {
        tracing::info!(
            seen, code, index = query.index, phase_count = query.phase_count, ?given, ?ours,
            "FidelityFX jitter offset query"
        );
    }
    let Some([x, y]) = ours else { return code };
    // SAFETY: as above.
    unsafe {
        query.x.write_unaligned(x);
        query.y.write_unaligned(y);
    }
    OK
}

/// FidelityFX's jitter phase count for upscaling `render_width` to
/// `display_width`: 8 times the square of the scale (the SDK's
/// `ffxFsr3GetJitterPhaseCount`), at least 1.
fn phase_count(render_width: u32, display_width: u32) -> i32 {
    if render_width == 0 {
        return 8;
    }
    let scale = display_width as f32 / render_width as f32;
    ((8.0 * scale * scale) as i32).max(1)
}

/// Leaves the title's phase count query with a count of 1 or more. The
/// shipping FSR refuses sizes it has no tables for and contexts it failed to
/// make, writing nothing: the title's jitter ring then stays 0 long and its
/// next frame divides by zero. An answer of the DLL's own is kept, except
/// that `VICTORY_FFX_JITTER=none` answers a ring of 1.
fn answer_phase_count(query: &QueryJitterPhaseCount, code: u32) -> u32 {
    answer_phase_count_as(query, code, jitter_answer())
}

fn answer_phase_count_as(query: &QueryJitterPhaseCount, code: u32, answer: JitterAnswer) -> u32 {
    if query.phase_count.is_null() {
        return code;
    }
    // SAFETY: the title's answer slot, passed for this call.
    let given = unsafe { query.phase_count.read_unaligned() };
    if answer == JitterAnswer::None {
        // SAFETY: as above.
        unsafe { query.phase_count.write_unaligned(1) };
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::info!(
                code,
                given,
                "FidelityFX jitter phase count answered with 1 (VICTORY_FFX_JITTER=none)"
            );
        }
        return OK;
    }
    if code == OK && given > 0 {
        return code;
    }
    let ours = phase_count(query.render_width, query.display_width);
    // SAFETY: as above.
    unsafe { query.phase_count.write_unaligned(ours) };
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            code,
            given,
            ours,
            render_width = query.render_width,
            display_width = query.display_width,
            "FidelityFX gave no jitter phase count; answered with the SDK's formula"
        );
    }
    OK
}

extern "system" fn dispatch(context: Context, desc: *const Header) -> u32 {
    // SAFETY: the title passes a live descriptor tagged with its layout.
    let kind = unsafe { desc.as_ref() }.map(|header| header.kind);
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let calls = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    let log_call = calls.is_power_of_two() || victory_gpu::queue::live_stats();
    if log_call {
        tracing::info!(calls, ?kind, "FidelityFX ffxDispatch");
    }
    if kind == Some(DISPATCH_UPSCALE) {
        let config = if context.is_null() {
            None
        } else {
            // SAFETY: the title passed a pointer to its FFX context handle.
            let handle = unsafe { *context } as usize;
            CONTEXTS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&handle)
                .copied()
        };
        // SAFETY: this descriptor's tag is DISPATCH_UPSCALE.
        let input = unsafe { &*desc.cast::<Upscale>() }.decode(config);
        let native_recorded = victory_gpu::ffx::dispatch_upscale(&input);
        if log_call {
            tracing::info!(calls, native_recorded, ?input, "FidelityFX upscale descriptor");
        }
        if native_recorded {
            return OK;
        }
    }
    let address = real(4);
    if address == 0 {
        return ERROR;
    }
    // SAFETY: forward the original arguments to the title's ffxDispatch.
    unsafe { std::mem::transmute::<usize, Dispatch>(address)(context, desc) }
}

fn hook_address(loader: &Loader, name: &str) -> Option<usize> {
    let slot = NAMES.iter().position(|&export| export == name)?;
    let hooks = [
        create as *const (),
        destroy as *const (),
        configure as *const (),
        query as *const (),
        dispatch as *const (),
    ];
    (loader.exports[slot] != 0).then_some(hooks[slot] as usize)
}

#[cfg(windows)]
pub fn observe_loader(name: &str, image: &victory_loader::LoadedImage) {
    if name.eq_ignore_ascii_case(LOADER) {
        let loader = Loader {
            base: image.base(),
            exports: NAMES.map(|name| image.export(name).unwrap_or(0)),
        };
        *REAL.write().unwrap_or_else(|e| e.into_inner()) = loader;
    }
}

pub fn forget_loader(base: usize) {
    let mut loader = REAL.write().unwrap_or_else(|e| e.into_inner());
    if loader.base == base {
        *loader = Loader::default();
    }
}

pub(crate) fn dynamic_export(base: usize, name: &str) -> Option<usize> {
    let loader = REAL.read().unwrap_or_else(|e| e.into_inner());
    (base != 0 && loader.base == base)
        .then(|| hook_address(&loader, name))
        .flatten()
}

/// Wraps the title DLL resolver after the original loader exports are recorded.
pub struct Intercept<'a>(pub &'a dyn victory_loader::ImportResolver);

impl victory_loader::ImportResolver for Intercept<'_> {
    fn resolve(&self, dll: &str, symbol: &victory_pe::ImportSymbol) -> victory_loader::Resolution {
        use victory_loader::{Provenance, Resolution};

        if dll.eq_ignore_ascii_case(LOADER)
            && let victory_pe::ImportSymbol::Name { name, .. } = symbol
            && let Some(address) =
                hook_address(&REAL.read().unwrap_or_else(|e| e.into_inner()), name)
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
    use std::mem::offset_of;

    use super::*;

    #[test]
    fn ffx_descriptor_offsets() {
        assert_eq!(size_of::<Header>(), 16);
        assert_eq!(offset_of!(Upscale, list), 0x10);
        assert_eq!(offset_of!(Upscale, color), 0x18);
        assert_eq!(offset_of!(Upscale, depth), 0x48);
        assert_eq!(offset_of!(Upscale, motion), 0x78);
        assert_eq!(offset_of!(Upscale, exposure), 0xa8);
        assert_eq!(offset_of!(Upscale, reactive), 0xd8);
        assert_eq!(offset_of!(Upscale, jitter), 0x168);
        assert_eq!(offset_of!(Upscale, render), 0x178);
        assert_eq!(offset_of!(Upscale, upscale), 0x180);
        assert_eq!(offset_of!(Upscale, frame_time_delta), 0x190);
        assert_eq!(offset_of!(Upscale, camera_near), 0x19c);
        assert_eq!(offset_of!(Upscale, flags), 0x1ac);
    }

    #[test]
    fn ffx_missing_jitter_phase_count_is_answered() {
        // the SDK's values: 8 at 1x, 18 at 1.5x, 32 at 2x
        assert_eq!(phase_count(2560, 2560), 8);
        assert_eq!(phase_count(1706, 2560), 18);
        assert_eq!(phase_count(1280, 2560), 32);
        assert_eq!(phase_count(0, 2560), 8);
        assert_eq!(phase_count(2560, 0), 1);
        let mut slot = 0i32;
        let query = QueryJitterPhaseCount {
            header: Header {
                kind: QUERY_JITTER_PHASE_COUNT,
                next: std::ptr::null(),
            },
            render_width: 1280,
            display_width: 2560,
            phase_count: &raw mut slot,
        };
        // a refusal leaves nothing: ours goes in and the call reads as done
        assert_eq!(answer_phase_count(&query, ERROR), OK);
        assert_eq!(slot, 32);
        // success with a zero count is no answer either
        slot = 0;
        assert_eq!(answer_phase_count(&query, OK), OK);
        assert_eq!(slot, 32);
        // an answer of the DLL's own stays
        slot = 5;
        assert_eq!(answer_phase_count(&query, OK), OK);
        assert_eq!(slot, 5);
        // no answer slot: nothing to write, the code stays
        let empty = QueryJitterPhaseCount {
            phase_count: std::ptr::null_mut(),
            ..query
        };
        assert_eq!(answer_phase_count(&empty, ERROR), ERROR);
    }

    #[test]
    fn ffx_halton_jitter_matches_fidelityfx() {
        assert_eq!(offset_of!(QueryJitterOffset, index), 0x10);
        assert_eq!(offset_of!(QueryJitterOffset, x), 0x18);
        // index 0 is sample 1: (1/2, 1/3) less a half
        assert_eq!(halton_offset(0, 18), [0.0, 1.0 / 3.0 - 0.5]);
        assert_eq!(halton_offset(1, 18), [0.25 - 0.5, 2.0 / 3.0 - 0.5]);
        // the ring repeats, also for negative indices
        assert_eq!(halton_offset(18, 18), halton_offset(0, 18));
        assert_eq!(halton_offset(-1, 18), halton_offset(17, 18));
        assert_eq!(halton_offset(5, 0), halton_offset(0, 1));
        for i in 0..18 {
            let [x, y] = halton_offset(i, 18);
            assert!((-0.5..0.5).contains(&x) && (-0.5..0.5).contains(&y));
        }
        // without the switch the DLL's answer stays
        let (mut x, mut y) = (0.125f32, -0.25f32);
        let query = QueryJitterOffset {
            header: Header { kind: QUERY_JITTER_OFFSET, next: std::ptr::null() },
            index: 3,
            phase_count: 18,
            x: &raw mut x,
            y: &raw mut y,
        };
        if jitter_answer() == JitterAnswer::Title {
            assert_eq!(answer_jitter_offset(&query, OK), OK);
            assert_eq!((x, y), (0.125, -0.25));
        }
        assert_eq!(our_offset(JitterAnswer::Title, 3, 18), None);
        assert_eq!(
            our_offset(JitterAnswer::Halton, 3, 18),
            Some(halton_offset(3, 18))
        );
    }

    #[test]
    fn ffx_jitter_is_none_unless_set() {
        assert_eq!(JitterAnswer::parse(None), JitterAnswer::None);
        assert_eq!(JitterAnswer::parse(Some(" none ")), JitterAnswer::None);
        assert_eq!(JitterAnswer::parse(Some("halton")), JitterAnswer::Halton);
        for title in ["title", "0", ""] {
            assert_eq!(JitterAnswer::parse(Some(title)), JitterAnswer::Title, "{title:?}");
        }
    }

    #[test]
    fn ffx_no_jitter_answers_one_phase_at_offset_zero() {
        for index in [-1, 0, 7, 17, 18] {
            assert_eq!(our_offset(JitterAnswer::None, index, 18), Some([0.0, 0.0]));
        }
        let mut slot = 18;
        let query = QueryJitterPhaseCount {
            header: Header {
                kind: QUERY_JITTER_PHASE_COUNT,
                next: std::ptr::null(),
            },
            phase_count: &raw mut slot,
            render_width: 1280,
            display_width: 1920,
        };
        // the DLL's own ring of 18 becomes 1, also when it answered nothing
        assert_eq!(answer_phase_count_as(&query, OK, JitterAnswer::None), OK);
        assert_eq!(slot, 1);
        slot = 0;
        assert_eq!(answer_phase_count_as(&query, ERROR, JitterAnswer::None), OK);
        assert_eq!(slot, 1);
        // the other answers keep the DLL's ring
        slot = 18;
        assert_eq!(answer_phase_count_as(&query, OK, JitterAnswer::Halton), OK);
        assert_eq!(slot, 18);
    }

    #[test]
    fn ffx_hooks_only_present_exports() {
        let mut loader = Loader::default();
        assert!(hook_address(&loader, "ffxDispatch").is_none());
        loader.exports = [1; 5];
        assert!(
            NAMES
                .iter()
                .all(|name| hook_address(&loader, name).is_some())
        );
        assert!(hook_address(&loader, "ffxGetVersion").is_none());
    }

    #[test]
    fn ffx_uses_callback_only_for_handled_upscale_and_forwards_other_calls() {
        extern "system" fn create_original(
            context: Context,
            _: *mut Header,
            _: *const c_void,
        ) -> u32 {
            // SAFETY: this test passes a reference to a local handle slot.
            unsafe { *context = 0x1234 as _ };
            OK
        }
        extern "system" fn destroy_original(_: Context, _: *const c_void) -> u32 {
            OK
        }
        extern "system" fn configure_original(_: Context, _: *const Header) -> u32 {
            12
        }
        extern "system" fn query_original(_: Context, _: *mut Header) -> u32 {
            13
        }
        extern "system" fn dispatch_original(_: Context, _: *const Header) -> u32 {
            14
        }

        let exports = [
            create_original as *const () as usize,
            destroy_original as *const () as usize,
            configure_original as *const () as usize,
            query_original as *const () as usize,
            dispatch_original as *const () as usize,
        ];
        let base = 7;
        *REAL.write().unwrap() = Loader { base, exports };
        let mut create_desc = CreateUpscale {
            header: Header {
                kind: CREATE_UPSCALE,
                next: std::ptr::null(),
            },
            flags: 1 << 3,
        };
        let mut context = std::ptr::null_mut();
        let alloc = std::ptr::null();
        assert_eq!(
            dynamic_export(base, "ffxDispatch"),
            Some(dispatch as *const () as usize)
        );
        assert_eq!(dynamic_export(base + 1, "ffxDispatch"), None);
        assert_eq!(create(&mut context, &mut create_desc.header, alloc), OK);
        assert_eq!(configure(&mut context, &create_desc.header), 12);
        assert_eq!(query(&mut context, &mut create_desc.header), 13);
        assert_eq!(dispatch(&mut context, &create_desc.header), 14);
        register_upscaler(|up| {
            up.context.is_some_and(|c| c.reversed_depth) && up.command_list == 0x5678
        })
        .expect("the test installs the callback once");

        // SAFETY: the descriptor contains only numbers and nullable raw pointers.
        let mut frame: Upscale = unsafe { std::mem::zeroed() };
        frame.header.kind = DISPATCH_UPSCALE;
        assert_eq!(dispatch(&mut context, &frame.header), 14);
        frame.list = 0x5678 as _;
        assert_eq!(dispatch(&mut context, &frame.header), OK);
        assert_eq!(destroy(&mut context, alloc), OK);
        assert_eq!(dispatch(&mut context, &frame.header), 14);
        forget_loader(base);
        assert_eq!(dynamic_export(base, "ffxDispatch"), None);
    }

    #[test]
    fn ffx_decode_passes_dispatch_metadata() {
        // SAFETY: the descriptor contains only numbers and nullable raw pointers.
        let mut desc: Upscale = unsafe { std::mem::zeroed() };
        desc.list = 0x99 as _;
        desc.reactive.resource = 0x100 as _;
        desc.output.resource = 0x200 as _;
        desc.render = [1280, 720];
        desc.upscale = [1920, 1080];
        desc.jitter = [0.25, -0.5];
        desc.reset = 1;
        desc.camera_fov = 1.0;
        desc.frame_time_delta = 33.0;
        let context = context_from_flags(1 << 3);
        let input = desc.decode(Some(context));
        assert_eq!(input.command_list, 0x99);
        assert_eq!(input.reactive.id, 0x100);
        assert_eq!(input.output.id, 0x200);
        assert_eq!(input.render_size, [1280, 720]);
        assert_eq!(input.upscale_size, [1920, 1080]);
        assert_eq!(input.jitter, [0.25, -0.5]);
        assert_eq!(input.vertical_fov_radians, 1.0);
        assert_eq!(input.frame_time_ms, 33.0);
        assert!(input.reset && input.context.unwrap().reversed_depth);
        assert_ne!(context.id, context_from_flags(1 << 3).id);
    }
}
