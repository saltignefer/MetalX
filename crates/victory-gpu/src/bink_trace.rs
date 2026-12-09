//! Decoder-output identity for the opt-in Metal Bink handoff trace.

use std::collections::HashMap;
use std::ops::RangeInclusive;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const EXTENT: [u32; 2] = [2560, 1440];
// BINKFRAMEPLANE order is Y, cR (V), cB (U).
const PLANES: [&str; 3] = ["Y", "V", "U"];

fn plane_extent(index: usize) -> [u32; 2] {
    if index == 0 {
        EXTENT
    } else {
        EXTENT.map(|axis| axis / 2)
    }
}

pub(crate) fn matches_extent(name: &str, extent: [u32; 2]) -> bool {
    PLANES
        .iter()
        .position(|&plane| plane == name)
        .is_some_and(|index| plane_extent(index) == extent)
}

static WINDOW: LazyLock<Option<RangeInclusive<u64>>> = LazyLock::new(|| {
    let value = std::env::var("VICTORY_METAL_BINK_HANDOFF").ok()?;
    let parsed = value.split_once("..").and_then(|(first, last)| {
        let first = first.parse::<u64>().ok()?;
        let last = last.parse::<u64>().ok()?;
        (first > 0 && first <= last && last - first < 128).then_some(first..=last)
    });
    if parsed.is_none() {
        tracing::warn!(
            value,
            "Expected VICTORY_METAL_BINK_HANDOFF=first..last (up to 128 3D presents)"
        );
    }
    parsed
});

pub(crate) fn active() -> bool {
    WINDOW
        .as_ref()
        .is_some_and(|window| window.contains(&crate::backend::metal_render::three_d_frame_count()))
}

// Layout of Bink2Scarlett's public BINK prefix and registered BINKFRAMEBUFFERS.
// Bink writes the buffer index at +0x14 of the buffer set and each 16-byte plane at +0x18.
#[repr(C)]
#[derive(Clone, Copy)]
struct Movie {
    width: u32,
    height: u32,
    frames: u32,
    frame_num: u32,
    last_frame_num: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Plane {
    buffer: usize,
    allocate: u32,
    pitch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FrameBuffers {
    total: u32,
    luma_width: u32,
    luma_height: u32,
    chroma_width: u32,
    chroma_height: u32,
    index: u32,
    frames: [[Plane; 5]; 3],
}

const _: () = assert!(std::mem::size_of::<Plane>() == 16);
const _: () = assert!(std::mem::offset_of!(FrameBuffers, frames) == 24);
const _: () = assert!(std::mem::size_of::<FrameBuffers>() == 0x108);

#[derive(Clone, Copy, Debug)]
pub(crate) struct DecoderPlane {
    movie: usize,
    registration: usize,
    movie_frame: u32,
    buffer_index: u32,
    address: usize,
    pitch: u32,
    extent: [u32; 2],
    fingerprint: blake3::Hash,
    first: u8,
}

#[derive(Clone, Copy)]
struct Registration {
    id: usize,
    buffers: usize,
    decoded: [Option<[DecoderPlane; 3]>; 3],
    async_pending: bool,
}

static MOVIES: LazyLock<Mutex<HashMap<usize, Registration>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub(crate) fn bound_plane(name: &str, address: usize, extent: [u32; 2]) -> Option<DecoderPlane> {
    if address == 0 || !active() {
        return None;
    }
    let plane = PLANES.iter().position(|&plane| plane == name)?;
    let movies = MOVIES.lock().unwrap_or_else(|e| e.into_inner());
    let mut matches = movies
        .values()
        .flat_map(|registration| registration.decoded.iter().flatten())
        .map(|planes| planes[plane])
        .filter(|p| p.address == address && p.extent == extent);
    let first = matches.next()?;
    matches.next().is_none().then_some(first)
}

impl DecoderPlane {
    pub(crate) fn fingerprint_matches(&self, fingerprint: blake3::Hash) -> bool {
        self.fingerprint == fingerprint
    }

    pub(crate) fn log_binding(&self, frame: u64, plane: &str, fingerprint_matches: Option<bool>) {
        tracing::info!(frame, plane, movie = self.movie, registration = self.registration,
            movie_frame = self.movie_frame, buffer_index = self.buffer_index,
            decoder_address = self.address, decoder_pitch = self.pitch,
            decoder_fingerprint = %self.fingerprint,
            fingerprint_matches,
            "Metal Bink decoder address match");
    }
}

pub(crate) fn read_memory(address: usize, output: &mut [u8]) -> bool {
    if address == 0 {
        return false;
    }
    // SAFETY: Windows validates the source range and receives our writable output slice.
    unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const _,
            output.as_mut_ptr().cast(),
            output.len(),
            std::ptr::null_mut(),
        ) != 0
    }
}

fn read_record<T: Copy>(address: usize) -> Option<T> {
    let mut value = std::mem::MaybeUninit::<T>::zeroed();
    // SAFETY: these Bink records are integer-only with no padding.
    // The memory read initializes every byte before we return a value.
    let bytes = unsafe {
        &mut *std::ptr::slice_from_raw_parts_mut(
            value.as_mut_ptr().cast(),
            std::mem::size_of::<T>(),
        )
    };
    read_memory(address, bytes).then(|| unsafe { value.assume_init() })
}

fn observe(movie: usize, result: i32, asynchronous: bool) {
    if !active() {
        return;
    }
    let Some(registration) = MOVIES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&movie)
        .copied()
    else {
        return;
    };
    let Some(header) = read_record::<Movie>(movie) else {
        return;
    };
    if [header.width, header.height] != EXTENT
        || !(1..=header.frames).contains(&header.frame_num)
        || header.last_frame_num != header.frame_num
    {
        return;
    }
    let Some(set) = read_record::<FrameBuffers>(registration.buffers) else {
        return;
    };
    if set.index >= set.total
        || set.total as usize > set.frames.len()
        || set.luma_width < EXTENT[0]
        || set.luma_height < EXTENT[1]
        || set.chroma_width < EXTENT[0] / 2
        || set.chroma_height < EXTENT[1] / 2
    {
        return;
    }
    let index = set.index as usize;
    let mut scratch = Vec::new();
    let mut planes = Vec::with_capacity(3);
    for (i, plane) in set.frames[index][..3].iter().enumerate() {
        let extent = plane_extent(i);
        let [width, height] = extent.map(|x| x as usize);
        let pitch = plane.pitch as usize;
        if !(width..=8192).contains(&pitch) {
            return;
        }
        scratch.resize((height - 1) * pitch + width, 0);
        if !read_memory(plane.buffer, &mut scratch) {
            return;
        }
        let mut hash = blake3::Hasher::new();
        for row in scratch.chunks(pitch) {
            hash.update(&row[..width]);
        }
        planes.push(DecoderPlane {
            movie,
            registration: registration.id,
            movie_frame: header.frame_num,
            buffer_index: set.index,
            address: plane.buffer,
            pitch: plane.pitch,
            extent,
            fingerprint: hash.finalize(),
            first: scratch[0],
        });
    }
    let planes: [DecoderPlane; 3] = planes.try_into().expect("three Bink color planes");
    {
        let mut movies = MOVIES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(current) = movies.get_mut(&movie).filter(|r| r.id == registration.id) else {
            return;
        };
        current.decoded[index] = Some(planes);
    }
    for (plane, p) in PLANES.into_iter().zip(planes) {
        tracing::info!(movie, registration = p.registration, movie_frame = p.movie_frame,
            movie_frames = header.frames, last_movie_frame = header.last_frame_num,
            presents_3d = crate::backend::metal_render::three_d_frame_count(),
            buffer_index = p.buffer_index, plane, address = p.address, pitch = p.pitch,
            extent = ?p.extent, fingerprint = %p.fingerprint, first = p.first, result, asynchronous,
            "Bink decoder output");
    }
}

type Register = unsafe extern "system" fn(usize, usize);
type Close = unsafe extern "system" fn(usize);
type Decode = unsafe extern "system" fn(usize) -> i32;
type Start = unsafe extern "system" fn(usize, *const u32, i32) -> i32;
type Wait = unsafe extern "system" fn(usize, i32) -> i32;

static REGISTER: AtomicUsize = AtomicUsize::new(0);
static CLOSE: AtomicUsize = AtomicUsize::new(0);
static DECODE: AtomicUsize = AtomicUsize::new(0);
static START: AtomicUsize = AtomicUsize::new(0);
static WAIT: AtomicUsize = AtomicUsize::new(0);

extern "system" fn register(movie: usize, buffers: usize) {
    // SAFETY: the title passes the original export's arguments unchanged.
    let real: Register = unsafe { std::mem::transmute(REGISTER.load(Ordering::Relaxed)) };
    unsafe { real(movie, buffers) };
    if movie != 0 && buffers != 0 {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
        MOVIES.lock().unwrap_or_else(|e| e.into_inner()).insert(
            movie,
            Registration {
                id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
                buffers,
                decoded: [None; 3],
                async_pending: false,
            },
        );
    }
}

extern "system" fn close(movie: usize) {
    MOVIES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&movie);
    // SAFETY: the title passes the original export's arguments unchanged.
    let real: Close = unsafe { std::mem::transmute(CLOSE.load(Ordering::Relaxed)) };
    unsafe { real(movie) };
}

extern "system" fn decode(movie: usize) -> i32 {
    // SAFETY: the title passes the original export's arguments unchanged.
    let real: Decode = unsafe { std::mem::transmute(DECODE.load(Ordering::Relaxed)) };
    let result = unsafe { real(movie) };
    if result == 0 {
        observe(movie, result, false);
    }
    result
}

extern "system" fn start(movie: usize, threads: *const u32, count: i32) -> i32 {
    // SAFETY: the title passes the original export's arguments unchanged.
    let real: Start = unsafe { std::mem::transmute(START.load(Ordering::Relaxed)) };
    let result = unsafe { real(movie, threads, count) };
    if result == 1
        && let Some(registration) = MOVIES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(&movie)
    {
        registration.async_pending = true;
    }
    result
}

extern "system" fn wait(movie: usize, timeout: i32) -> i32 {
    // SAFETY: the title passes the original export's arguments unchanged.
    let real: Wait = unsafe { std::mem::transmute(WAIT.load(Ordering::Relaxed)) };
    let result = unsafe { real(movie, timeout) };
    let completed = result == 1
        && MOVIES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(&movie)
            .is_some_and(|r| std::mem::take(&mut r.async_pending));
    if completed {
        observe(movie, result, true);
    }
    result
}

pub fn wrap_import(name: &str, address: usize) -> usize {
    if WINDOW.is_none() || address == 0 {
        return address;
    }
    let (real, wrapper) = match name {
        "BinkRegisterFrameBuffers" => (&REGISTER, register as Register as usize),
        "BinkClose" => (&CLOSE, close as Close as usize),
        "BinkDoFrame" => (&DECODE, decode as Decode as usize),
        "BinkDoFrameAsyncMulti" => (&START, start as Start as usize),
        "BinkDoFrameAsyncWait" => (&WAIT, wait as Wait as usize),
        _ => return address,
    };
    match real.compare_exchange(0, address, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => wrapper,
        Err(bound) if bound == address => wrapper,
        Err(_) => address,
    }
}
