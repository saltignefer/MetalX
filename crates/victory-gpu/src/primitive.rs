//! Console primitive types the host lacks. A rectangle list gives three
//! corners per rectangle, the second the one between the other two, and
//! the hardware adds the fourth at `v0 + v2 - v1` (the title's
//! full-screen rectangles come as top left, bottom left, bottom right); on
//! the host each rectangle becomes two triangles, with the fourth vertex
//! made from the other three on the CPU.
//!
//! shortcut: the fourth vertex is computed from vertex inputs, not from
//! vertex shader outputs as the hardware does; that is the same for vertex
//! shaders linear in their inputs (blits, 2D quads). Inputs in formats
//! [`components`] does not know keep the first vertex's value, and so do
//! components past the end of the vertex (an element that reaches into the
//! next one, which the layout allows).
//!
//! A pipeline the title makes for rectangles completes them on the GPU
//! instead, in a geometry stage (`victory_shader::emit::rect_list_gs`):
//! from the vertex shader's outputs, whichever vertex the corner is, for
//! direct, indexed and indirect draws alike. This expansion is what is
//! left for a pipeline that could not get that stage.

use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ListExpansion {
    Fan,
    Loop,
    Quads,
    QuadStrip,
}

impl ListExpansion {
    pub(crate) fn from_topology(topology: u32) -> Option<Self> {
        Some(match topology {
            6 => Self::Fan,
            18 => Self::Loop,
            19 => Self::Quads,
            20 => Self::QuadStrip,
            _ => return None,
        })
    }

    pub(crate) fn host_topology(self) -> u32 {
        if self == Self::Loop { 2 } else { 4 }
    }

    pub(crate) fn index_count(self, count: u32) -> Option<u32> {
        let indices = match self {
            Self::Fan => count.saturating_sub(2).checked_mul(3)?,
            Self::Loop if count >= 2 => count.checked_mul(2)?,
            Self::Loop => 0,
            Self::Quads => (count / 4).checked_mul(6)?,
            Self::QuadStrip => (count / 2).saturating_sub(1).checked_mul(6)?,
        };
        // The D3D12 index view stores its byte size as a UINT.
        indices.checked_mul(4)?;
        Some(indices)
    }

    pub(crate) fn emit(self, count: u32, mut vertex: impl FnMut(u32) -> u32, mut push: impl FnMut(u32)) {
        let mut emit = |slots: &[u32]| {
            for &slot in slots {
                push(vertex(slot));
            }
        };
        match self {
            Self::Fan => {
                for i in 1..count.saturating_sub(1) {
                    emit(&[0, i, i + 1]);
                }
            }
            Self::Loop if count >= 2 => {
                for i in 0..count - 1 {
                    emit(&[i, i + 1]);
                }
                emit(&[count - 1, 0]);
            }
            Self::Loop => {}
            Self::Quads => {
                for i in (0..count / 4).map(|i| i * 4) {
                    emit(&[i, i + 1, i + 2, i, i + 2, i + 3]);
                }
            }
            Self::QuadStrip => {
                for i in (0..(count / 2).saturating_sub(1)).map(|i| i * 2) {
                    emit(&[i, i + 1, i + 3, i, i + 3, i + 2]);
                }
            }
        }
    }
}

impl ListExpansion {
    /// The source indices per expanded unit when an indirect draw can use a
    /// list expanded once from its start (`IndirectKind::Expanded`): a
    /// quad's 4 or a strip step's 2. A fan's centre and a loop's closing
    /// edge depend on each record's first index, so they cannot.
    pub(crate) fn indirect_unit(self) -> Option<u32> {
        match self {
            Self::Quads => Some(4),
            Self::QuadStrip => Some(2),
            Self::Fan | Self::Loop => None,
        }
    }
}

/// The most source indices (or vertices) one indirect quad draw expands: a
/// list of 384 KiB at most, staged with the draw. A larger view keeps the
/// old triangle draw and is counted.
const EXPANDED_SOURCE_LIMIT: u32 = 1 << 16;
/// The vertices expanded for an indirect vertex draw with no vertex buffer
/// to bound it.
const EXPANDED_UNBOUNDED_VERTICES: u32 = 1 << 12;

/// The list an indirect quad list or strip draws from: `source` indices (or
/// vertices from 0) expanded into `indices`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpandedList {
    pub(crate) source: u32,
    pub(crate) indices: u32,
}

impl ExpandedList {
    /// An index view of `count` indices.
    pub(crate) fn of_view(expansion: ListExpansion, count: u32) -> Option<Self> {
        if count > EXPANDED_SOURCE_LIMIT {
            return None;
        }
        Self::of(expansion, count)
    }

    /// Vertices up to the end of the longest bound vertex buffer, given as
    /// `(size, stride)`: no record can read a vertex past it.
    pub(crate) fn of_vertices(expansion: ListExpansion, views: impl Iterator<Item = (u32, u32)>) -> Option<Self> {
        let vertices = views
            .filter(|&(size, stride)| size != 0 && stride != 0)
            .map(|(size, stride)| size / stride)
            .max()
            .unwrap_or(EXPANDED_UNBOUNDED_VERTICES);
        Self::of(expansion, vertices.min(EXPANDED_SOURCE_LIMIT))
    }

    fn of(expansion: ListExpansion, source: u32) -> Option<Self> {
        expansion.indirect_unit()?;
        let indices = expansion.index_count(source)?;
        (indices != 0).then_some(Self { source, indices })
    }
}

/// Indirect draws by the topology bound when they were recorded: triangle
/// list, triangle strip, rectangles, quad list, quad strip, fan, line loop,
/// any other; then quad draws expanded, and quad draws left as triangles
/// (`ExpandedList` refused, or the indices could not be read).
static INDIRECT_TOPOLOGIES: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const EXPANDED: usize = 8;
const REFUSED: usize = 9;

/// Count an indirect draw recorded with `topology`.
pub(crate) fn note_indirect_topology(topology: u32, expansion: Option<ListExpansion>) {
    let slot = match (topology, expansion) {
        (4, _) => 0,
        (5, _) => 1,
        (17, _) => 2,
        (_, Some(ListExpansion::Quads)) => 3,
        (_, Some(ListExpansion::QuadStrip)) => 4,
        (_, Some(ListExpansion::Fan)) => 5,
        (_, Some(ListExpansion::Loop)) => 6,
        _ => 7,
    };
    INDIRECT_TOPOLOGIES[slot].fetch_add(1, Ordering::Relaxed);
    if expansion.is_some_and(|e| e.indirect_unit().is_some()) {
        INDIRECT_TOPOLOGIES[EXPANDED].fetch_add(1, Ordering::Relaxed);
    }
}

/// An indirect quad draw left as triangles.
pub(crate) fn note_expanded_refused() {
    INDIRECT_TOPOLOGIES[EXPANDED].fetch_sub(1, Ordering::Relaxed);
    INDIRECT_TOPOLOGIES[REFUSED].fetch_add(1, Ordering::Relaxed);
}

/// Totals since the start, in the order of [`INDIRECT_TOPOLOGIES`].
pub(crate) fn indirect_topologies() -> [u64; 10] {
    std::array::from_fn(|i| INDIRECT_TOPOLOGIES[i].load(Ordering::Relaxed))
}

fn index_range(format: u32, size: u32, first: u32, count: u32) -> Option<(usize, usize, usize)> {
    let width = match format {
        57 => 2usize,
        42 => 4,
        _ => return None,
    };
    let offset = (first as usize).checked_mul(width)?;
    let len = (count as usize).checked_mul(width)?;
    (offset.checked_add(len)? <= size as usize).then_some((offset, len, width))
}

fn read_index(bytes: &[u8], width: usize, index: u32) -> u32 {
    let at = index as usize * width;
    if width == 2 {
        u32::from(u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap()))
    } else {
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    }
}

#[cfg(windows)]
pub(crate) struct TitleIndices {
    address: usize,
    len: usize,
    width: usize,
}

#[cfg(windows)]
impl TitleIndices {
    pub(crate) fn new(address: u64, size: u32, format: u32, first: u32, count: u32) -> Option<Self> {
        let (offset, len, width) = index_range(format, size, first, count)?;
        let base = usize::try_from(address).ok()?;
        if base == 0 || !base.is_multiple_of(width) {
            return None;
        }
        let address = base.checked_add(offset)?;
        address.checked_add(len)?;
        Some(Self { address, len, width })
    }

    pub(crate) fn read(&self) -> Option<impl Fn(u32) -> u32 + use<>> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(self.len).ok()?;
        bytes.resize(self.len, 0);
        let _mapping = crate::watch::title_memory_reading_range(self.address, self.len);
        if !crate::host::read_into(self.address as *const u8, &mut bytes) {
            return None;
        }
        let width = self.width;
        Some(move |i| read_index(&bytes, width, i))
    }
}

/// Expands `rects` rectangles of `stride`-byte vertices from `src` into six
/// vertices each in `dst`: `(v0, v1, v2)` and `(v0, v2, v3)`, so both
/// triangles turn the same way. `elements` are (byte offset, format).
pub(crate) fn expand_rects(src: &[u8], dst: &mut [u8], stride: usize, elements: &[(u32, u32)]) {
    for (rect, out) in src
        .chunks_exact(3 * stride)
        .zip(dst.chunks_exact_mut(6 * stride))
    {
        let v = |i: usize| &rect[i * stride..(i + 1) * stride];
        for (slot, i) in [0, 1, 2, 0, 2].into_iter().enumerate() {
            out[slot * stride..(slot + 1) * stride].copy_from_slice(v(i));
        }
        let fourth = &mut out[5 * stride..];
        fourth.copy_from_slice(v(0));
        for &(offset, format) in elements {
            let at = offset as usize;
            let Some((n, kind)) = components(format) else {
                continue;
            };
            // Only the components inside the vertex: the rest belong to the
            // next one.
            let inside = stride.saturating_sub(at) / kind.bytes();
            for c in 0..n.min(inside) {
                let get = |i: usize| kind.read(&v(i)[at..], c);
                let value = get(0) + get(2) - get(1);
                kind.write(&mut fourth[at..], c, value);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    F32,
    F16,
    Unorm8,
    Unorm16,
}

/// Component count and kind of the vertex formats rectangles use.
fn components(format: u32) -> Option<(usize, Kind)> {
    Some(match format {
        2 => (4, Kind::F32),
        6 => (3, Kind::F32),
        16 => (2, Kind::F32),
        41 => (1, Kind::F32),
        10 => (4, Kind::F16),
        34 => (2, Kind::F16),
        54 => (1, Kind::F16),
        11 => (4, Kind::Unorm16),
        35 => (2, Kind::Unorm16),
        28 | 29 | 87 | 91 => (4, Kind::Unorm8),
        _ => return None,
    })
}

impl Kind {
    fn bytes(self) -> usize {
        match self {
            Kind::F32 => 4,
            Kind::F16 | Kind::Unorm16 => 2,
            Kind::Unorm8 => 1,
        }
    }

    fn read(self, at: &[u8], c: usize) -> f32 {
        let b = &at[c * self.bytes()..];
        match self {
            Kind::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Kind::F16 => half_to_f32(u16::from_le_bytes([b[0], b[1]])),
            Kind::Unorm16 => f32::from(u16::from_le_bytes([b[0], b[1]])) / 65535.0,
            Kind::Unorm8 => f32::from(b[0]) / 255.0,
        }
    }

    fn write(self, at: &mut [u8], c: usize, v: f32) {
        let n = self.bytes();
        let b = &mut at[c * n..(c + 1) * n];
        match self {
            Kind::F32 => b.copy_from_slice(&v.to_le_bytes()),
            Kind::F16 => b.copy_from_slice(&f32_to_half(v).to_le_bytes()),
            Kind::Unorm16 => {
                b.copy_from_slice(&((v.clamp(0.0, 1.0) * 65535.0).round() as u16).to_le_bytes())
            }
            Kind::Unorm8 => b[0] = (v.clamp(0.0, 1.0) * 255.0).round() as u8,
        }
    }
}

fn half_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let man = u32::from(h & 0x3ff);
    let bits = match (exp, man) {
        (0, 0) => sign,
        // Subnormal: scale the mantissa.
        (0, m) => {
            let v = m as f32 * 2f32.powi(-24);
            return if sign != 0 { -v } else { v };
        }
        (31, m) => sign | 0x7f80_0000 | m << 13,
        (e, m) => sign | (e + 112) << 23 | m << 13,
    };
    f32::from_bits(bits)
}

fn f32_to_half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let man = bits & 0x7f_ffff;
    if exp >= 31 {
        return sign | 0x7c00; // too large: infinity
    }
    if exp <= 0 {
        if exp < -10 {
            return sign; // below half the smallest subnormal: zero
        }
        // Half subnormals are `m * 2^-24`. An f32 in this range is still
        // normal (exponent field >= 1), so its significand has the implicit
        // leading 1; shift it into the half mantissa, rounding to even.
        let sig = (1u32 << 23) | man;
        let shift = (14 - exp) as u32;
        let halfway = 1u32 << (shift - 1);
        let q = sig >> shift;
        let r = sig & ((1u32 << shift) - 1);
        let m = q + u32::from(r > halfway || (r == halfway && (q & 1) != 0));
        return sign | m as u16;
    }
    // Rounded to nearest: a carry out of the mantissa is added into the
    // exponent (`2 - 2^-12` is 2.0); at most it reaches infinity, 0x7c00.
    let half = (exp as u32) << 10;
    sign | (half + ((man + 0x1000) >> 13)) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn console_topologies_generate_list_indices() {
        for (topology, count, host, expected) in [
            (6, 5, 4, &[0, 1, 2, 0, 2, 3, 0, 3, 4][..]),
            (18, 3, 2, &[0, 1, 1, 2, 2, 0]),
            (19, 9, 4, &[0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]),
            (20, 7, 4, &[0, 1, 3, 0, 3, 2, 2, 3, 5, 2, 5, 4]),
        ] {
            let expansion = ListExpansion::from_topology(topology).unwrap();
            let mut actual = Vec::new();
            expansion.emit(count, |i| i + 10, |i| actual.push(i));
            assert_eq!(actual, expected.iter().map(|i| i + 10).collect::<Vec<_>>());
            assert_eq!(expansion.host_topology(), host);
            assert_eq!(expansion.index_count(count), Some(expected.len() as u32));
            assert_eq!(expansion.index_count(1), Some(0));
            assert_eq!(expansion.index_count(u32::MAX), None);
        }
        assert_eq!(ListExpansion::from_topology(17), None);
    }

    /// An indirect record into a list expanded from the view's start draws
    /// what a direct draw of the same record expands, for every aligned
    /// first index (mirror of `indirect.metal`'s kinds 6-9 rewrite).
    #[test]
    fn indirect_records_into_the_expanded_list_match_direct_expansion() {
        let view: Vec<u32> = (0..23).map(|i| i * 7 % 31 + 100).collect();
        for expansion in [ListExpansion::Quads, ListExpansion::QuadStrip] {
            let per = expansion.indirect_unit().unwrap();
            let list = ExpandedList::of_view(expansion, view.len() as u32).unwrap();
            let mut expanded = Vec::new();
            expansion.emit(list.source, |i| view[i as usize], |i| expanded.push(i));
            assert_eq!(expanded.len() as u32, list.indices);
            for first in (0..view.len() as u32).step_by(per as usize) {
                for count in 0..=view.len() as u32 - first {
                    let units = if expansion == ListExpansion::QuadStrip { (count / 2).saturating_sub(1) } else { count / 4 };
                    let (start, len) = ((first / per * 6) as usize, (units * 6) as usize);
                    let mut direct = Vec::new();
                    expansion.emit(count, |i| view[(first + i) as usize], |i| direct.push(i));
                    // An empty record may start past the list: the GPU bound draws nothing.
                    let drawn = if len == 0 { &[][..] } else { &expanded[start..start + len] };
                    assert_eq!(drawn, &direct[..], "{expansion:?} first {first} count {count}");
                }
            }
        }
        assert_eq!(ExpandedList::of_view(ListExpansion::Fan, 12), None);
        assert_eq!(ExpandedList::of_view(ListExpansion::Quads, 3), None);
        assert_eq!(ExpandedList::of_view(ListExpansion::Quads, (1 << 16) + 4), None);
        let bounded = ExpandedList::of_vertices(ListExpansion::Quads, [(0, 16), (640, 16), (64, 0), (96, 32)].into_iter());
        assert_eq!(bounded, Some(ExpandedList { source: 40, indices: 60 }));
        let unbounded = ExpandedList::of_vertices(ListExpansion::QuadStrip, std::iter::empty());
        assert_eq!(unbounded, Some(ExpandedList { source: 4096, indices: 2047 * 6 }));
    }

    #[test]
    fn indexed_expansion_reads_the_requested_16_or_32_bit_indices() {
        let narrow = [1u16, 9, 8, 65535, 6, 5].map(u16::to_le_bytes);
        let wide = [1u32, 9, 8, 0x1234_ffff, 6, 5].map(u32::to_le_bytes);
        for (format, bytes, high) in [
            (57, narrow.as_flattened(), 65535),
            (42, wide.as_flattened(), 0x1234_ffff),
        ] {
            let size = bytes.len() as u32;
            let (offset, len, width) = index_range(format, size, 1, 4).unwrap();
            let mut actual = Vec::new();
            ListExpansion::Quads.emit(
                4,
                |i| read_index(&bytes[offset..offset + len], width, i),
                |i| actual.push(i),
            );
            assert_eq!(actual, [9, 8, high, 9, high, 6]);
            assert!(index_range(format, size, 3, 4).is_none());
            assert!(index_range(format, size, u32::MAX, 1).is_none());
        }
        assert!(index_range(0, 1024, 0, 4).is_none());
    }

    /// A rectangle of float2 positions and RGBA8 colors, given as top
    /// left, bottom left, bottom right: the fourth corner completes the
    /// parallelogram at the top right.
    #[test]
    fn rectangles_get_their_fourth_corner() {
        let vertex = |x: f32, y: f32, r: u8| {
            let mut v = Vec::new();
            v.extend(x.to_le_bytes());
            v.extend(y.to_le_bytes());
            v.extend([r, 0, 0, 255]);
            v
        };
        let src: Vec<u8> = [
            vertex(-1.0, 1.0, 0),
            vertex(-1.0, -1.0, 100),
            vertex(1.0, -1.0, 150),
        ]
        .concat();
        let mut dst = vec![0u8; 6 * 12];
        expand_rects(&src, &mut dst, 12, &[(0, 16), (8, 28)]);
        assert_eq!(dst[..36], src[..]);
        assert_eq!(dst[36..48], src[..12]);
        assert_eq!(dst[48..60], src[24..36]);
        assert_eq!(dst[60..], vertex(1.0, 1.0, 50)[..]);
        assert_eq!(f32_to_half(1.5), 0x3e00);
        assert_eq!(half_to_f32(0x3e00), 1.5);
        assert_eq!(half_to_f32(0xc000), -2.0);
    }

    /// A rounding that carries out of the mantissa raises the exponent
    /// (the carry used to be or-ed into an odd exponent, halving the value).
    #[test]
    fn halves_round_up_into_the_next_power_of_two() {
        assert_eq!(f32_to_half(2.0 - 2f32.powi(-12)), 0x4000);
        assert_eq!(f32_to_half(0.5 - 2f32.powi(-13)), 0x3800);
        assert_eq!(f32_to_half(65520.0), 0x7c00, "past the largest half");
        // An R16_FLOAT element at 1.0, 2^-12 and 1.0: the fourth corner is
        // 2 - 2^-12, which rounds to 2.0.
        let src: Vec<u8> = [0x3c00_u16, 0x0c00, 0x3c00]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let mut dst = vec![0u8; 6 * 2];
        expand_rects(&src, &mut dst, 2, &[(0, 54)]);
        assert_eq!(dst[10..], 0x4000_u16.to_le_bytes());
    }

    /// An element that reaches past the stride (float4 at 4 in 8-byte
    /// vertices, RGBA8 at the stride itself): the components inside get
    /// the fourth corner, the rest keep the first vertex's bytes. The old
    /// code indexed past the vertex and panicked.
    #[test]
    fn elements_past_the_stride_are_left_alone() {
        let vertex = |x: f32, y: f32| [x.to_le_bytes(), y.to_le_bytes()].concat();
        let src = [vertex(0.0, 2.0), vertex(1.0, 3.0), vertex(5.0, 7.0)].concat();
        let mut dst = vec![0u8; 6 * 8];
        expand_rects(&src, &mut dst, 8, &[(0, 16), (4, 2), (8, 28)]);
        assert_eq!(dst[..40], [&src[..], &src[..8], &src[16..]].concat()[..]);
        assert_eq!(dst[40..], vertex(4.0, 6.0)[..]);
    }

    /// `half_to_f32` reads subnormals, so an f16 rectangle output must be
    /// able to write them back instead of flushing every one to zero.
    #[test]
    fn half_subnormals_convert_in_both_directions() {
        assert_eq!(f32_to_half(2f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_half(-2f32.powi(-24)), 0x8001);
        assert_eq!(f32_to_half(2f32.powi(-23)), 0x0002);
        assert_eq!(f32_to_half(1023.0 * 2f32.powi(-24)), 0x03ff);
        // Ties go to an even mantissa: 0/1 and 1/2.
        assert_eq!(f32_to_half(2f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_half(3.0 * 2f32.powi(-25)), 0x0002);
        // Below half the smallest subnormal, and normal values, are unchanged.
        assert_eq!(f32_to_half(2f32.powi(-26)), 0x0000);
        assert_eq!(f32_to_half(1.5), 0x3e00);
        assert_eq!(half_to_f32(0x0001), 2f32.powi(-24));
    }
}
