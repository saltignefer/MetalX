//! Buffer views as the Metal backend sees them: the byte window of title
//! memory a shader resource or unordered access view of a buffer covers,
//! read from the view description words victory keeps (descriptor.rs
//! `View`, which are the D3D12 view description structs as words).
//!
//! Pure functions (no Windows, no Metal): tested natively through
//! `metal-backend/tools/views-test` and the tests below.

use super::metal_map::format_props;
use crate::descriptor::View;

/// `D3D12_SRV_DIMENSION_BUFFER` / `D3D12_UAV_DIMENSION_BUFFER`.
const DIMENSION_BUFFER: u32 = 1;
/// `D3D12_BUFFER_SRV_FLAG_RAW` / `D3D12_BUFFER_UAV_FLAG_RAW`.
const FLAG_RAW: u32 = 1;

/// The bytes of a buffer a view covers, relative to the buffer's start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub offset: u64,
    pub bytes: u64,
    /// A typed buffer view (format conversion on load/store): the DXGI
    /// format, which needs a texture buffer view on Metal. `None` for raw
    /// and structured buffers, which are plain memory.
    pub typed_format: Option<u32>,
}

/// Element size and typed-ness of a buffer view: structured (the stride),
/// raw (4-byte words) or typed (the format's size).
fn element(format: u32, stride: u32, flags: u32) -> Option<(u64, Option<u32>)> {
    if stride > 0 {
        return Some((u64::from(stride), None));
    }
    if flags & FLAG_RAW != 0 {
        return Some((4, None));
    }
    let props = format_props(format as i32)?;
    if props.compressed || props.block_size_bytes == 0 {
        return None;
    }
    Some((u64::from(props.block_size_bytes), Some(format)))
}

/// `D3D12_SHADER_RESOURCE_VIEW_DESC` as words: format, dimension,
/// component mapping, then (8-aligned) `Buffer { FirstElement: u64,
/// NumElements, StructureByteStride, Flags }`. `None` if it is not a
/// buffer view or its format has no element size.
pub fn srv_window(words: &[u32]) -> Option<Window> {
    if words.len() < 9 || words[1] != DIMENSION_BUFFER {
        return None;
    }
    let first = u64::from(words[4]) | u64::from(words[5]) << 32;
    let (size, typed_format) = element(words[0], words[7], words[8])?;
    Some(Window { offset: first.checked_mul(size)?, bytes: u64::from(words[6]) * size, typed_format })
}

/// `D3D12_UNORDERED_ACCESS_VIEW_DESC` as words: format, dimension, then
/// (8-aligned) `Buffer { FirstElement: u64, NumElements,
/// StructureByteStride, CounterOffsetInBytes: u64, Flags }`.
pub fn uav_window(words: &[u32]) -> Option<Window> {
    if words.len() < 9 || words[1] != DIMENSION_BUFFER {
        return None;
    }
    let first = u64::from(words[2]) | u64::from(words[3]) << 32;
    let (size, typed_format) = element(words[0], words[5], words[8])?;
    Some(Window { offset: first.checked_mul(size)?, bytes: u64::from(words[4]) * size, typed_format })
}

/// `window` cut to a buffer of `width` bytes, so a descriptor entry never
/// reaches title memory past the resource it views (the Metal side of
/// `VICTORY_RAW_VIEW_CLAMP`, `descriptor::raw_view`). `None` when the
/// window starts at or past the buffer's end: the entry shows nothing.
pub fn clamp_to_buffer(window: Window, width: u64) -> Option<Window> {
    let left = width.checked_sub(window.offset).filter(|&left| left > 0)?;
    Some(Window { bytes: window.bytes.min(left), ..window })
}

/// The title memory a buffer view reads, before any wrapper is found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Request {
    /// The view reads nothing: its entry is null.
    Null,
    /// `bytes` (nonzero) of title memory at `va`, untyped.
    Range { va: u64, bytes: u64 },
}

/// Why a view reads no plain range (`metal_heap::Missing` by name).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoRange {
    /// A texture, sampler or texture-placed view.
    NotYet,
    /// A typed buffer view of `bytes` at `va` in DXGI `format`.
    Typed { va: u64, bytes: u64, format: u32 },
    /// A description that cannot be read, or an address that wraps.
    Unreadable,
}

/// What clamping a resource view to its buffer did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Clamp {
    Whole,
    /// The window ran past the buffer and was cut to it.
    Cut,
    /// The window starts at or past the buffer's end: the entry is null.
    Past,
}

/// The checked and clamped arithmetic of a buffer view's entry
/// (`metal_heap::entry_named`), without a wrapper lookup or a counter:
/// the title range it reads. `named` is the memory and width of the buffer
/// a shader or unordered view names (read under the views lock); `clamp`:
/// `VICTORY_RAW_VIEW_CLAMP`. Reads no resource.
pub(crate) fn buffer_request(view: &View, named: Option<(u64, u64)>, clamp: bool) -> (Result<Request, NoRange>, Clamp) {
    match view {
        View::Constant(address, size) => (request(*address, Window { offset: 0, bytes: u64::from(*size), typed_format: None }), Clamp::Whole),
        View::Shader(_, desc) => resource_request(named, desc.as_ref().map(|d| srv_window(d)), clamp),
        View::Unordered(_, _counter, desc) => resource_request(named, desc.as_ref().map(|d| uav_window(d)), clamp),
        View::Placed(unordered, _resource, desc) => {
            let window = if *unordered { uav_window(&desc[..10]) } else { srv_window(&desc[..10]) };
            let Some(window) = window else { return (Err(NoRange::Unreadable), Clamp::Whole) };
            (request(placed_address(desc), window), Clamp::Whole)
        }
        View::Sampler(_) | View::ConsoleSampler(_) => (Err(NoRange::NotYet), Clamp::Whole),
    }
}

/// A view of a buffer resource: its memory is the title's (the address
/// the title sees is the pointer victory gave it).
fn resource_request(named: Option<(u64, u64)>, window: Option<Option<Window>>, clamp: bool) -> (Result<Request, NoRange>, Clamp) {
    let Some((data, width)) = named else {
        return (Err(NoRange::NotYet), Clamp::Whole); // a texture
    };
    let window = match window {
        // No description: the whole buffer, raw.
        None => Window { offset: 0, bytes: width, typed_format: None },
        Some(Some(w)) => w,
        Some(None) => return (Err(NoRange::Unreadable), Clamp::Whole),
    };
    // Never past the resource: what lies behind it is other title memory.
    if !clamp {
        return (request(data, window), Clamp::Whole);
    }
    let Some(cut) = clamp_to_buffer(window, width) else {
        return (Ok(Request::Null), Clamp::Past);
    };
    let clamped = if cut.bytes < window.bytes { Clamp::Cut } else { Clamp::Whole };
    (request(data, cut), clamped)
}

fn request(base: u64, window: Window) -> Result<Request, NoRange> {
    let va = base.checked_add(window.offset).ok_or(NoRange::Unreadable)?;
    if let Some(format) = window.typed_format {
        return Err(NoRange::Typed { va, bytes: window.bytes, format });
    }
    if window.bytes == 0 {
        return Ok(Request::Null);
    }
    Ok(Request::Range { va, bytes: window.bytes })
}

/// The title address of a view of placed memory: words 10 and 11 of the
/// view description (descriptor.rs `placed_of`).
pub fn placed_address(desc: &[u32; 16]) -> u64 {
    u64::from(desc[10]) | u64::from(desc[11]) << 32
}

/// Whether a view of placed memory (`View::Placed`'s view description)
/// views a texture: any view dimension (word 1, SRV and UAV alike) other
/// than a buffer's. The Metal slot of such a view is a texture entry
/// (`MetalBackend::encode_slot_indexed`), never a buffer one.
pub fn placed_texture(desc: &[u32; 16]) -> bool {
    desc[1] != DIMENSION_BUFFER
}

/// The unsigned twin of a 16-bit float or signed buffer view
/// ([`super::metal_map::half_twin_format`]): `view` as a shader is shown it
/// where it moves the buffer's 16-bit channels as unsigned integers
/// (`victory_shader::emit::HostShader::half_views`), the same memory in the
/// unsigned format of the same layout. `None` for every other view, whose
/// own serves: an unsigned one already carries the bits; a texture view is
/// left alone (no program moves halves through one).
pub fn half_view(view: &View) -> Option<View> {
    let twin = |desc: &mut [u32]| -> Option<()> {
        desc[0] = super::metal_map::half_twin_format(desc[0] as i32)? as u32;
        Some(())
    };
    match view {
        View::Shader(resource, Some(desc)) if desc[1] == DIMENSION_BUFFER => {
            let mut desc = *desc;
            twin(&mut desc)?;
            Some(View::Shader(*resource, Some(desc)))
        }
        View::Unordered(resource, counter, Some(desc)) if desc[1] == DIMENSION_BUFFER => {
            let mut desc = *desc;
            twin(&mut desc)?;
            Some(View::Unordered(*resource, *counter, Some(desc)))
        }
        View::Placed(unordered, resource, desc) if resource[0] == DIMENSION_BUFFER && desc[1] == DIMENSION_BUFFER => {
            let mut desc = *desc;
            twin(&mut desc)?;
            Some(View::Placed(*unordered, *resource, desc))
        }
        _ => None,
    }
}

/// The format of `view`, a buffer view through which a shader moves 16-bit
/// channels as unsigned integers, if those integers are not what the
/// console gives: a format of wider channels, a normalised one or a signed
/// 8-bit one, whose values the console converts to and from halves. `None`
/// for the formats the integers serve exactly (16 bits a channel of any
/// kind, through [`half_view`] where needed, and unsigned channels of fewer
/// bits; the title's are 16-bit unsigned) and for any other view.
pub fn half_inexact(view: &View) -> Option<u32> {
    // R16G16B16A16, R16G16 and R16 (float, unsigned, signed), then
    // R10G10B10A2, R8G8B8A8, R8G8 and R8 unsigned.
    const EXACT: [u32; 13] = [10, 12, 14, 34, 36, 38, 54, 57, 59, 25, 30, 50, 62];
    let format = match view {
        View::Shader(_, Some(desc)) | View::Unordered(_, _, Some(desc)) if desc[1] == DIMENSION_BUFFER => desc[0],
        View::Placed(_, resource, desc) if resource[0] == DIMENSION_BUFFER && desc[1] == DIMENSION_BUFFER => desc[0],
        _ => return None,
    };
    (!EXACT.contains(&format)).then_some(format)
}

/// Twin slots a Metal view heap keeps past the title's own: as many as
/// [`HalfTwins::new`] is given. The face network's programs move halves
/// through a few dozen views; the bound keeps a title that moves them
/// through ever new slots from growing the heap.
pub const HALF_TWINS: u32 = 4096;

/// Where a Metal view heap keeps the unsigned twins ([`half_view`]) of its
/// title slots: slots past the title's `first`, one per title slot that
/// needs one, given out once and kept (a twin a submission in flight still
/// reads is never handed to another slot). A shader reaches the twin of
/// title slot `title` at `title` plus [`HalfTwins::bias`]
/// (`victory_shader::emit::USER_HALF_TWIN`).
#[derive(Debug)]
pub struct HalfTwins {
    first: u32,
    capacity: u32,
    by_title: std::collections::HashMap<u32, u32>,
    /// Per twin slot, the descriptor record whose twin it holds.
    written: std::collections::HashMap<u32, [u32; 2]>,
    /// `by_title` and the bound, readable without the heaps lock.
    given: std::sync::Arc<TwinSnapshot>,
}

impl HalfTwins {
    pub fn new(first: u32, capacity: u32) -> Self {
        Self {
            first,
            capacity,
            by_title: std::collections::HashMap::new(),
            written: std::collections::HashMap::new(),
            given: std::sync::Arc::new(TwinSnapshot::new(first)),
        }
    }

    /// What [`Self::slot`] has answered, for readers without the heaps lock.
    pub fn snapshot(&self) -> std::sync::Arc<TwinSnapshot> {
        self.given.clone()
    }

    /// Whether twin slot `at` holds the twin of the view in record `key`
    /// (the caller checks the record still holds that view).
    pub fn holds(&self, at: u32, key: [u32; 2]) -> bool {
        self.written.get(&at) == Some(&key)
    }

    /// Notes what twin slot `at` was given: the twin of the view in record
    /// `key`, or (`None`) an entry to make again next time.
    pub fn wrote(&mut self, at: u32, key: Option<[u32; 2]>) {
        match key {
            Some(key) => self.written.insert(at, key),
            None => self.written.remove(&at),
        };
    }

    /// The heap slot of the twin of title slot `title`: the one it has, else
    /// the next free one; `None` once all are given out (the shader then
    /// reads the title's own view, as before twins).
    pub fn slot(&mut self, title: u32) -> Option<u32> {
        if let Some(&at) = self.by_title.get(&title) {
            return Some(at);
        }
        let given = u32::try_from(self.by_title.len()).ok()
            .filter(|&n| n < self.capacity)
            .and_then(|n| self.first.checked_add(n));
        let Some(at) = given else {
            // `by_title` only grows: no title slot without a twin gets one again.
            self.given.close();
            return None;
        };
        self.by_title.insert(title, at);
        self.given.give(title, at);
        Some(at)
    }

    /// What a shader adds to `title`'s slot to reach its twin at `twin`
    /// (modulo 2^32, as the shader adds).
    pub fn bias(title: u32, twin: u32) -> u32 {
        twin.wrapping_sub(title)
    }
}

const TWIN_PAGE: usize = 1024;
/// Pages for 2^21 title slots, past D3D12's largest view heap (10^6).
const TWIN_PAGES_MAX: usize = (1 << 21) / TWIN_PAGE;

/// The answers [`HalfTwins::slot`] has given, published as it gives them
/// (under the heaps lock) and read without it
/// (`MetalBackend::classify_half_twin`). Both only grow: a title slot keeps
/// its twin for the heap's life, and once the twins run out no title slot
/// without one gets one, so a published answer is the locked answer forever.
#[derive(Debug)]
pub struct TwinSnapshot {
    /// Per title slot below the twins' first slot, its twin, 0 while none
    /// (a twin slot is never 0: it lies past the title's). Title slots past
    /// the pages are never answered here.
    pages: Box<[std::sync::OnceLock<Box<[std::sync::atomic::AtomicU32]>>]>,
    closed: std::sync::atomic::AtomicBool,
}

impl TwinSnapshot {
    fn new(first: u32) -> Self {
        Self {
            pages: (0..(first as usize).div_ceil(TWIN_PAGE).min(TWIN_PAGES_MAX)).map(|_| std::sync::OnceLock::new()).collect(),
            closed: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn give(&self, title: u32, at: u32) {
        let title = title as usize;
        let Some(page) = self.pages.get(title / TWIN_PAGE) else { return };
        let page = page.get_or_init(|| (0..TWIN_PAGE).map(|_| std::sync::atomic::AtomicU32::new(0)).collect());
        page[title % TWIN_PAGE].store(at, std::sync::atomic::Ordering::Release);
    }

    fn close(&self) {
        self.closed.store(true, std::sync::atomic::Ordering::Release);
    }

    /// What [`HalfTwins::slot`] answers for `title` from now on:
    /// `Some(Some(at))` its twin, `Some(None)` none left; `None` while only
    /// the heaps lock can say (no twin given yet, twins left).
    pub fn given(&self, title: u32) -> Option<Option<u32>> {
        use std::sync::atomic::Ordering;
        // Closed before reading the slot: every twin given before the close
        // is seen, and none is given after it.
        let closed = self.closed.load(Ordering::Acquire);
        let title = title as usize;
        // Past the pages nothing is published.
        let page = self.pages.get(title / TWIN_PAGE)?;
        let at = page.get().map_or(0, |page| page[title % TWIN_PAGE].load(Ordering::Acquire));
        if at != 0 {
            Some(Some(at))
        } else {
            closed.then_some(None)
        }
    }
}

/// `MetalBackend::classify_half_twin`'s answer for title slot `index` of a
/// heap of `count` title slots, whose view needs a twin (`half`), read from
/// `twins` without the heaps lock; `None` when only the lock can say. Where
/// it answers, it is what the locked path answers: no twin past the title's
/// slots or for a view that needs none, else the twin [`HalfTwins::slot`]
/// gave or the bound's 0.
pub fn twin_without_lock(twins: &TwinSnapshot, count: u32, index: u32, half: bool) -> Option<u32> {
    if index >= count || !half {
        return Some(0);
    }
    twins.given(index).map(|at| at.unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    // DXGI formats used below.
    const R32_TYPELESS: u32 = 39;
    const R32_UINT: u32 = 42;
    const R16G16B16A16_FLOAT: u32 = 10;
    const UNKNOWN: u32 = 0;
    const BC1_UNORM: u32 = 71;

    /// The union starts at word 4: three words, then 8-byte alignment.
    fn srv(format: u32, first: u64, n: u32, stride: u32, flags: u32) -> [u32; 10] {
        [format, DIMENSION_BUFFER, 0x1688, 0, first as u32, (first >> 32) as u32, n, stride, flags, 0]
    }

    fn uav(format: u32, first: u64, n: u32, stride: u32, flags: u32) -> [u32; 10] {
        [format, DIMENSION_BUFFER, first as u32, (first >> 32) as u32, n, stride, 0, 0, flags, 0]
    }

    #[test]
    fn structured_raw_and_typed_srvs() {
        // structured: 1000 elements of 48 bytes from element 10
        assert_eq!(
            srv_window(&srv(UNKNOWN, 10, 1000, 48, 0)),
            Some(Window { offset: 480, bytes: 48_000, typed_format: None })
        );
        // raw: 4-byte words
        assert_eq!(
            srv_window(&srv(R32_TYPELESS, 256, 64, 0, FLAG_RAW)),
            Some(Window { offset: 1024, bytes: 256, typed_format: None })
        );
        // typed: the format's size, and it is reported as typed
        assert_eq!(
            srv_window(&srv(R16G16B16A16_FLOAT, 2, 3, 0, 0)),
            Some(Window { offset: 16, bytes: 24, typed_format: Some(R16G16B16A16_FLOAT) })
        );
    }

    #[test]
    fn uav_layout_differs_from_srv() {
        assert_eq!(
            uav_window(&uav(R32_UINT, 4, 8, 0, 0)),
            Some(Window { offset: 16, bytes: 32, typed_format: Some(R32_UINT) })
        );
        assert_eq!(
            uav_window(&uav(UNKNOWN, 1 << 33, 2, 16, 0)),
            Some(Window { offset: 16 << 33, bytes: 32, typed_format: None })
        );
    }

    #[test]
    fn element_offsets_cannot_wrap() {
        assert_eq!(srv_window(&srv(R32_TYPELESS, u64::MAX, 1, 0, FLAG_RAW)), None);
        assert_eq!(uav_window(&uav(UNKNOWN, u64::MAX, 1, 16, 0)), None);
    }

    #[test]
    fn not_buffers_or_no_size() {
        let mut texture = srv(R32_UINT, 0, 1, 0, 0);
        texture[1] = 4; // TEXTURE2D
        assert_eq!(srv_window(&texture), None);
        // a typed view of a compressed format has no element size
        assert_eq!(srv_window(&srv(BC1_UNORM, 0, 1, 0, 0)), None);
        assert_eq!(uav_window(&[0; 4]), None);
    }

    /// The unsigned twin of a 16-bit float or signed format has its layout
    /// and maps to the Metal pixel format of unsigned channels of the same
    /// size; every other format has none.
    #[test]
    fn half_twins_are_unsigned_formats_of_the_same_layout() {
        use super::super::metal_map::{MtlPixelFormat as P, half_twin_format, map_pixel_format};
        for (format, unsigned, pixel) in [
            (10, 12, P::RGBA16Uint),
            (14, 12, P::RGBA16Uint),
            (34, 36, P::RG16Uint),
            (38, 36, P::RG16Uint),
            (54, 57, P::R16Uint),
            (59, 57, P::R16Uint),
        ] {
            assert_eq!(half_twin_format(format), Some(unsigned), "format {format}");
            assert_eq!(map_pixel_format(unsigned), Some(pixel), "format {format}");
            assert_eq!(
                format_props(format).unwrap().block_size_bytes,
                format_props(unsigned).unwrap().block_size_bytes,
                "format {format}"
            );
        }
        // The unsigned formats themselves, normalised 16-bit formats, and
        // wider and narrower ones.
        for other in [0, 12, 36, 57, 11, 13, 35, 37, 56, 58, 42, 17, 30, 61, 41] {
            assert_eq!(half_twin_format(other), None, "format {other}");
        }
    }

    /// Only buffer views in a 16-bit float or signed format are shown as
    /// another view, and that one covers the same bytes.
    #[test]
    fn only_16_bit_float_and_signed_buffer_views_get_an_unsigned_twin() {
        let words = |format: u32, dimension: u32| [format, dimension, 5768, 0, 0, 0, 64, 0, 0, 0];
        assert_eq!(
            half_view(&View::Unordered(7, 0, Some(words(R16G16B16A16_FLOAT, DIMENSION_BUFFER)))),
            Some(View::Unordered(7, 0, Some(words(12, DIMENSION_BUFFER))))
        );
        assert_eq!(
            half_view(&View::Shader(7, Some(words(54, DIMENSION_BUFFER)))),
            Some(View::Shader(7, Some(words(57, DIMENSION_BUFFER))))
        );
        let mut placed = [0u32; 16];
        placed[..10].copy_from_slice(&srv(38, 2, 64, 0, 0));
        placed[10] = 0x1234_0000;
        let mut twin = placed;
        twin[0] = 36;
        let memory = [DIMENSION_BUFFER, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        assert_eq!(half_view(&View::Placed(false, memory, placed)), Some(View::Placed(false, memory, twin)));
        assert_eq!(srv_window(&placed[..10]).map(|w| (w.offset, w.bytes)), srv_window(&twin[..10]).map(|w| (w.offset, w.bytes)));
        // The title's kind (unsigned buffers), a texture view, a view
        // without a description, a constant buffer: the title's own.
        assert_eq!(half_view(&View::Unordered(7, 0, Some(words(12, DIMENSION_BUFFER)))), None);
        assert_eq!(half_view(&View::Shader(7, Some(words(57, DIMENSION_BUFFER)))), None);
        assert_eq!(half_view(&View::Unordered(7, 0, Some(words(10, 4)))), None);
        assert_eq!(half_view(&View::Shader(7, None)), None);
        assert_eq!(half_view(&View::Constant(0x1000, 256)), None);
    }

    /// The buffer views through which the integers a shader moves halves as
    /// are not what the console gives are named; the title's are not.
    #[test]
    fn views_whose_values_the_console_would_convert_are_named() {
        let words = |format: u32, dimension: u32| [format, dimension, 5768, 0, 0, 0, 64, 0, 0, 0];
        for exact in [10, 12, 14, 34, 36, 38, 54, 57, 59, 25, 30, 50, 62] {
            let view = View::Unordered(7, 0, Some(words(exact, DIMENSION_BUFFER)));
            assert_eq!(half_inexact(&view), None, "format {exact}");
        }
        for inexact in [41, 42, 11, 28, 64, 0] {
            let view = View::Shader(7, Some(words(inexact, DIMENSION_BUFFER)));
            assert_eq!(half_inexact(&view), Some(inexact));
        }
        assert_eq!(half_inexact(&View::Shader(7, Some(words(41, 4)))), None);
        assert_eq!(half_inexact(&View::Constant(0x1000, 256)), None);
    }

    /// Twin slots lie past the title's, one per title slot and kept, up to
    /// the bound; the bias takes a title slot to its twin, from either side.
    #[test]
    fn twin_slots_are_bounded_and_kept() {
        let mut twins = HalfTwins::new(1000, 3);
        assert_eq!(twins.slot(7), Some(1000));
        assert_eq!(twins.slot(999), Some(1001));
        assert_eq!(twins.slot(7), Some(1000), "a title slot keeps its twin");
        assert_eq!(twins.slot(3), Some(1002));
        assert_eq!(twins.slot(4), None, "past the bound: the title's own view");
        assert_eq!(twins.slot(999), Some(1001), "the twins given out stay");
        for (title, twin) in [(7u32, 1000u32), (999, 1001), (3, 1002)] {
            assert_eq!(title.wrapping_add(HalfTwins::bias(title, twin)), twin);
        }
        // A twin is made again unless its slot holds the same record's.
        assert!(!twins.holds(1000, [5, 1]));
        twins.wrote(1000, Some([5, 1]));
        assert!(twins.holds(1000, [5, 1]));
        assert!(!twins.holds(1000, [5, 2]), "another record in the title slot");
        assert!(!twins.holds(1001, [5, 1]), "another twin slot");
        twins.wrote(1000, Some([6, 1]));
        assert!(!twins.holds(1000, [5, 1]));
        twins.wrote(1000, None);
        assert!(!twins.holds(1000, [6, 1]), "an entry that could not be made is made again");
        // A heap that fills the slot numbers has no room for twins.
        let mut full = HalfTwins::new(u32::MAX, 2);
        assert_eq!(full.slot(0), Some(u32::MAX));
        assert_eq!(full.slot(1), None);
        assert_eq!(full.snapshot().given(0), Some(Some(u32::MAX)));
        assert_eq!(full.snapshot().given(1), Some(None), "no room: closed");
    }

    /// The lock-free twin answer (`classify_half_twin`) is
    /// the locked one wherever it answers: never a twin the locked path
    /// would not give, never "none" for a slot that has one.
    #[test]
    fn twin_snapshot_answers_as_the_lock_or_not_at_all() {
        let count = 3000;
        let mut twins = HalfTwins::new(count + 1, 5);
        let snapshot = twins.snapshot();
        let locked = |twins: &mut HalfTwins, index: u32, half: bool| -> u32 {
            if index >= count || !half { 0 } else { twins.slot(index).unwrap_or(0) }
        };
        // Nothing given yet: only views that need no twin, and slots past the
        // title's, are answered.
        assert_eq!(twin_without_lock(&snapshot, count, 7, true), None);
        assert_eq!(twin_without_lock(&snapshot, count, 7, false), Some(0));
        assert_eq!(twin_without_lock(&snapshot, count, count, true), Some(0));
        let order = [7u32, 2047, 7, 1024, 0, 2999, 1500, 7, 2047, 12, 13];
        for (step, &index) in order.iter().enumerate() {
            for probe in [7u32, 2047, 1024, 0, 2999, 1500, 12, 13, 4000] {
                for half in [false, true] {
                    if let Some(answer) = twin_without_lock(&snapshot, count, probe, half) {
                        let mut copy = HalfTwins::new(count + 1, 5);
                        for &earlier in &order[..step] { copy.slot(earlier); }
                        assert_eq!(answer, locked(&mut copy, probe, half), "step {step}: slot {probe} half {half}");
                    }
                }
            }
            let at = locked(&mut twins, index, true);
            assert_eq!(twin_without_lock(&snapshot, count, index, true), Some(at), "published as given");
        }
        // Five given (7, 2047, 1024, 0, 2999), then 1500 found none: closed.
        assert_eq!(twin_without_lock(&snapshot, count, 1500, true), Some(0));
        assert_eq!(twin_without_lock(&snapshot, count, 13, true), Some(0));
        assert_eq!(twin_without_lock(&snapshot, count, 2047, true), Some(count + 2));
    }

    /// Readers racing the lock holder that gives twins out see either
    /// nothing or the final answer, and never "none" for a slot given one
    /// before the twins ran out.
    #[test]
    fn twin_snapshot_is_never_stale_under_races() {
        use std::sync::{Arc, Mutex};
        let count = 5000u32;
        let twins = Arc::new(Mutex::new(HalfTwins::new(count + 1, 64)));
        let snapshot = twins.lock().unwrap().snapshot();
        let order: Vec<u32> = (0..200u32).map(|i| i.wrapping_mul(2_654_435_761) % count).collect();
        let writer = {
            let (twins, order) = (twins.clone(), order.clone());
            std::thread::spawn(move || for index in order { twins.lock().unwrap().slot(index); })
        };
        let readers: Vec<_> = (0..4).map(|_| {
            let (snapshot, order) = (snapshot.clone(), order.clone());
            std::thread::spawn(move || {
                let mut seen = Vec::new();
                for _ in 0..200 {
                    for &index in &order {
                        if let Some(at) = twin_without_lock(&snapshot, count, index, true) { seen.push((index, at)); }
                    }
                }
                seen
            })
        }).collect();
        writer.join().unwrap();
        let mut twins = twins.lock().unwrap();
        for reader in readers {
            for (index, at) in reader.join().unwrap() {
                assert_eq!(at, twins.slot(index).unwrap_or(0), "slot {index}");
            }
        }
    }

    #[test]
    fn buffer_windows_stay_inside_their_buffer() {
        let raw = |offset, bytes| Window { offset, bytes, typed_format: None };
        assert_eq!(clamp_to_buffer(raw(0, 256), 1024), Some(raw(0, 256)), "inside: unchanged");
        assert_eq!(clamp_to_buffer(raw(768, 512), 1024), Some(raw(768, 256)), "the tail is cut");
        assert_eq!(clamp_to_buffer(raw(1024, 16), 1024), None, "a start at the end");
        assert_eq!(clamp_to_buffer(raw(1040, 16), 1024), None, "a start past the end");
        assert_eq!(clamp_to_buffer(raw(16, 16), 0), None, "an empty buffer");
        assert_eq!(clamp_to_buffer(raw(u64::MAX, 16), 1024), None, "no wrap");
        assert_eq!(clamp_to_buffer(raw(0, u64::MAX), 1024), Some(raw(0, 1024)));
        let typed = Window { offset: 16, bytes: 64, typed_format: Some(R32_UINT) };
        assert_eq!(
            clamp_to_buffer(typed, 48),
            Some(Window { offset: 16, bytes: 32, typed_format: Some(R32_UINT) }),
            "typed views keep their format"
        );
        // A raw SRV from its description words, past a 100-byte buffer.
        let window = srv_window(&srv(R32_TYPELESS, 28, 16, 0, FLAG_RAW)).unwrap();
        assert_eq!(clamp_to_buffer(window, 100), None);
        let window = srv_window(&srv(R32_TYPELESS, 24, 16, 0, FLAG_RAW)).unwrap();
        assert_eq!(clamp_to_buffer(window, 100), Some(raw(96, 4)), "the last dword");
    }

    #[test]
    fn placed_address_words() {
        let mut d = [0u32; 16];
        d[10] = 0x1234_5000;
        d[11] = 0x7;
        assert_eq!(placed_address(&d), 0x7_1234_5000);
    }

    #[test]
    fn placed_views_of_textures_are_any_dimension_but_a_buffer() {
        let placed = |words: [u32; 10]| {
            let mut d = [0u32; 16];
            d[..10].copy_from_slice(&words);
            d
        };
        // Buffer SRV and UAV descriptions: a buffer entry.
        assert!(!placed_texture(&placed(srv(R32_TYPELESS, 0, 16, 0, FLAG_RAW))));
        assert!(!placed_texture(&placed(uav(UNKNOWN, 0, 16, 16, 0))));
        // Texture dimensions (1D 2, 2D 4, 2D array 5, 3D 8, cube 9 for an SRV).
        for dimension in [2, 3, 4, 5, 6, 7, 8, 9, 10] {
            let mut srv_words = srv(R32_UINT, 0, 1, 0, 0);
            srv_words[1] = dimension;
            assert!(placed_texture(&placed(srv_words)), "{dimension}");
            // Neither window reads bytes from such a description.
            assert_eq!(srv_window(&srv_words), None);
            assert_eq!(uav_window(&srv_words), None);
        }
    }
}
