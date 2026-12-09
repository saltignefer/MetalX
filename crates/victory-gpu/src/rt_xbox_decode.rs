//! `VICTORY_RT_XBOX_DECODE=1`: the console builder's own geometry encodings
//! (Resy, `xbox-bvh-geometry-encoding-2026-12-10.md`, from the DLL's
//! `LoadTriangles` shader), decoded on the CPU into what Metal reads.
//!
//! - The step: `stride = raw & 0x7fff`; bit 15 (`0x8000`) is a flag that
//!   swaps a meshlet triangle's first and third index.
//! - Vertex format 16 (`R32G32_FLOAT` by name) is a quantized position in 8
//!   bytes: `a = w0 >> 8`, `b = (w0 & 0xff) | ((w1 & 0xffff) << 8)`,
//!   `c = w1 >> 16`, `q = offset + scale * (a, b, c)`, with `offset`,
//!   `mode` and `scale` in the 32 bytes before the vertices; `mode` orders
//!   the axes. Given to Metal as Float3 at stride 12.
//! - Index format 53 (`R16_TYPELESS` by name) is a meshlet stream at
//!   `IB & !3`: a 12-byte header, 16-byte meshlet records, one u32 entry a
//!   triangle and a u16 table. Given to Metal as u16 triples.
//! - Every other index format (57, 42, a typeless one taken by width) is
//!   checked: an index at or past `VertexCount` refuses the geometry.
//!
//! A geometry that fails a check is refused whole (`rt_decode_rejected`):
//! it is kept empty, so the ids after it stay, and Metal never gets a
//! triangle the check did not pass. Nothing here panics on title data.
//!
//! **Order.** The decode reads title memory on the CPU when the run is
//! planned, at submission: before the GPU has run the commands recorded
//! ahead of the build in the same list, or earlier work still in flight.
//! A build whose geometry a GPU pass writes in the same frame decodes what
//! was there before that pass. With overlapping queues the read waits on
//! the lanes like a top level's instance read does
//! (`RtState::settle`, the decode's ranges in its `read_set`); a GPU
//! producer earlier in the same command buffer is not waited for. Format
//! 16 was only seen on static structures (`update=false`); the three
//! updated ones read format 6 vertices from the title (on the GPU) and only
//! their meshlet indices here. A title that rewrites those indices between
//! updates would need a compute pass before the build, as the DLL has.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use crate::rt::GeometryDesc;

/// The step's bits; the rest of the low half is the flag.
pub const STRIDE_MASK: u32 = 0x7fff;
/// Swaps a meshlet triangle's first and third index.
pub const STRIDE_FLIP: u32 = 0x8000;
/// `offset[3]`, `mode`, `scale[3]` and 4 bytes nobody reads, before the vertices.
pub const Q16_HEADER_BYTES: u64 = 32;
/// The bytes of one quantized vertex the shader reads.
pub const Q16_VERTEX_BYTES: u64 = 8;
/// What Metal is given for a decoded vertex: a Float3.
pub const FLOAT3_BYTES: u64 = 12;
/// What Metal is given for a decoded triangle: three u16s.
pub const TRIANGLE_BYTES: u64 = 6;
const MESHLET_HEADER_BYTES: u64 = 12;
const MESHLET_RECORD_BYTES: u64 = 16;
/// `H0`'s meshlet count.
pub const MESHLET_COUNT_MASK: u32 = 0x1_ffff;
/// The largest one title read the decoder makes: a count past it is
/// refused, not allocated.
pub const MAX_READ: u64 = 64 << 20;
/// `[vm-rt-vtx]` lines per class (and per class and refusal).
const LINES_PER_CLASS: u32 = 3;
/// A decoded coordinate past this (in magnitude) refuses its geometry
/// (`vertex_huge`): no title scene is that large, a garbage header is.
pub const HUGE_COORD: f32 = 1e6;
/// The most bytes one diagnostic vertex read spans (`[vm-rt-vtx]`'s boxes
/// and poison scan); a larger span is not read.
pub const DIAG_READ: u64 = 16 << 20;
/// The most vertices the poison scan reads of one geometry.
pub const POISON_VERTICES: u32 = 1 << 16;
/// `[vm-rt-vtx] poison` lines per bottom level and in all.
const POISON_LINES_PER_DEST: u32 = 3;
const POISON_LINES: u32 = 64;

/// Unset, empty and `0` are off, `1` on; `Err` carries a value it does not know.
pub fn parse(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(other.to_owned()),
    }
}

/// The run's switch, read once (a value it does not know: off, with a warning).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse(victory_flags::flag_var!("VICTORY_RT_XBOX_DECODE").as_deref()).unwrap_or_else(
            |value| {
                tracing::warn!(value, "VICTORY_RT_XBOX_DECODE not understood (0, 1): off");
                false
            },
        )
    })
}

/// The step and the flag of a title's raw stride (its low 32 bits, as the
/// DLL takes them).
pub fn split_stride(raw: u64) -> (u32, bool) {
    let raw = raw as u32;
    (raw & STRIDE_MASK, raw & STRIDE_FLIP != 0)
}

/// How a decoded geometry's indices are read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Indices {
    #[default]
    None,
    /// Checked u16s; Metal reads them from the title.
    U16,
    /// Checked u32s; Metal reads them from the title.
    U32,
    /// Format 53: expanded into staging.
    Meshlet,
}

impl Indices {
    fn size(self) -> u64 {
        match self {
            Self::U16 => 2,
            Self::U32 => 4,
            Self::None | Self::Meshlet => 0,
        }
    }
}

/// What a geometry needs of the decoder ([`GeometryDesc::xbox`]); the
/// default (`on` false) is a geometry the decoder never sees.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Decode {
    /// Decoded or checked at the run's plan.
    pub on: bool,
    /// Format 16 vertices: decoded into staging.
    pub q16: bool,
    pub indices: Indices,
    /// The title's stride, low 32 bits.
    pub raw_stride: u32,
    /// The title's DXGI formats (a class of [`vtx_line`]).
    pub vertex_format: u32,
    pub index_format: u32,
    /// Where the plan staged the decoded vertices and indices (staging
    /// offsets), once it did.
    pub staged_vertex: Option<u64>,
    pub staged_index: Option<u64>,
}

impl Decode {
    pub fn stride(&self) -> u32 {
        self.raw_stride & STRIDE_MASK
    }

    pub fn flip(&self) -> bool {
        self.raw_stride & STRIDE_FLIP != 0
    }

    pub fn meshlet(&self) -> bool {
        self.indices == Indices::Meshlet
    }
}

/// The part of title memory a check is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// The 32 bytes at `VB − 32`.
    Header,
    Vertices,
    /// The 12 bytes at `IB`.
    IndexHeader,
    Meshlets,
    Entries,
    Table,
    /// A format 57/42 index buffer.
    Indices,
}

impl Part {
    pub fn name(self) -> &'static str {
        match self {
            Self::Header => "header",
            Self::Vertices => "vertices",
            Self::IndexHeader => "index_header",
            Self::Meshlets => "meshlets",
            Self::Entries => "entries",
            Self::Table => "table",
            Self::Indices => "indices",
        }
    }
}

/// Why a geometry is refused (the first check that fails).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reject {
    /// `raw & 0x7fff` is 0: every vertex would be vertex 0.
    StrideZero,
    /// A range past [`MAX_READ`] or the address space.
    TooLarge(Part),
    /// A range not committed title memory.
    Unreadable(Part),
    /// `offset` or `scale` is NaN or infinite.
    HeaderNotFinite { offset: [f32; 3], scale: [f32; 3] },
    /// A decoded position is NaN or infinite.
    VertexNotFinite { vertex: u32 },
    /// A decoded coordinate is past [`HUGE_COORD`] in magnitude.
    VertexHuge { vertex: u32 },
    /// A triangle's meshlet `m >= meshlet_count`.
    MeshletOutOfRange {
        triangle: u32,
        meshlet: u32,
        count: u32,
    },
    /// A triangle names a vertex at or past `VertexCount`.
    IndexOutOfRange {
        triangle: u32,
        index: u32,
        vertex_count: u32,
    },
}

impl Reject {
    /// The check, for the log.
    pub fn check(&self) -> String {
        match self {
            Self::StrideZero => "stride_zero".to_owned(),
            Self::TooLarge(part) => format!("too_large:{}", part.name()),
            Self::Unreadable(part) => format!("unreadable:{}", part.name()),
            Self::HeaderNotFinite { .. } => "header_not_finite".to_owned(),
            Self::VertexNotFinite { .. } => "vertex_not_finite".to_owned(),
            Self::VertexHuge { .. } => "vertex_huge".to_owned(),
            Self::MeshletOutOfRange { .. } => "meshlet_range".to_owned(),
            Self::IndexOutOfRange { .. } => "index_range".to_owned(),
        }
    }

    /// The check and its numbers.
    pub fn detail(&self) -> String {
        match *self {
            Self::HeaderNotFinite { offset, scale } => {
                format!("header_not_finite offset={offset:?} scale={scale:?}")
            }
            Self::VertexNotFinite { vertex } => format!("vertex_not_finite vertex={vertex}"),
            Self::VertexHuge { vertex } => format!("vertex_huge vertex={vertex}"),
            Self::MeshletOutOfRange {
                triangle,
                meshlet,
                count,
            } => {
                format!("meshlet_range tri={triangle} m={meshlet} meshlet_count={count}")
            }
            Self::IndexOutOfRange {
                triangle,
                index,
                vertex_count,
            } => {
                format!("index_range tri={triangle} idx={index} vertex_count={vertex_count}")
            }
            _ => self.check(),
        }
    }
}

/// A title read: `len` bytes at `va`, `None` when not all committed.
pub type Read<'a> = dyn Fn(u64, usize) -> Option<Vec<u8>> + 'a;

fn read_part(read: &Read, va: u64, len: u64, part: Part) -> Result<Vec<u8>, Reject> {
    if len > MAX_READ || va.checked_add(len).is_none() {
        return Err(Reject::TooLarge(part));
    }
    if len == 0 {
        return Ok(Vec::new());
    }
    let bytes = read(va, len as usize).ok_or(Reject::Unreadable(part))?;
    if bytes.len() as u64 != len {
        return Err(Reject::Unreadable(part));
    }
    Ok(bytes)
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

fn f32_at(bytes: &[u8], at: usize) -> f32 {
    f32::from_bits(u32_at(bytes, at))
}

// ---------------------------------------------------------------------------
// Format 16
// ---------------------------------------------------------------------------

/// The 32 bytes at `VB − 32`: `offset` at +0, `mode` at +12, `scale` at +16.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Q16Header {
    pub offset: [f32; 3],
    pub mode: u32,
    pub scale: [f32; 3],
}

impl Q16Header {
    pub fn parse(bytes: &[u8; Q16_HEADER_BYTES as usize]) -> Self {
        Self {
            offset: [f32_at(bytes, 0), f32_at(bytes, 4), f32_at(bytes, 8)],
            mode: u32_at(bytes, 12),
            scale: [f32_at(bytes, 16), f32_at(bytes, 20), f32_at(bytes, 24)],
        }
    }

    pub fn check(&self) -> Result<(), Reject> {
        if self.offset.iter().chain(&self.scale).all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err(Reject::HeaderNotFinite {
                offset: self.offset,
                scale: self.scale,
            })
        }
    }

    /// One vertex's position, its axes in `mode`'s order.
    pub fn position(&self, w0: u32, w1: u32) -> [f32; 3] {
        let [a, b, c] = unpack(w0, w1);
        let q = [
            self.offset[0] + self.scale[0] * a as f32,
            self.offset[1] + self.scale[1] * b as f32,
            self.offset[2] + self.scale[2] * c as f32,
        ];
        match self.mode {
            0 => [q[2], q[1], q[0]],
            1 => [q[1], q[2], q[0]],
            _ => q,
        }
    }
}

/// The 24/24/16-bit fields of one quantized vertex.
pub fn unpack(w0: u32, w1: u32) -> [u32; 3] {
    [w0 >> 8, (w0 & 0xff) | ((w1 & 0xffff) << 8), w1 >> 16]
}

/// `count` vertices of `stride` bytes in `data` (from the first vertex's
/// first byte; the last needs only its 8), positions per `header`.
pub fn decode_q16(
    header: &[u8; Q16_HEADER_BYTES as usize],
    data: &[u8],
    stride: u32,
    count: u32,
) -> Result<Vec<[f32; 3]>, Reject> {
    let header = Q16Header::parse(header);
    header.check()?;
    if stride == 0 {
        return Err(Reject::StrideZero);
    }
    let mut out = Vec::with_capacity(count as usize);
    for v in 0..count {
        let at = v as usize * stride as usize;
        let word = |k: usize| {
            data.get(at + k..at + k + 4)
                .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
        };
        let (Some(w0), Some(w1)) = (word(0), word(4)) else {
            return Err(Reject::Unreadable(Part::Vertices));
        };
        let p = header.position(w0, w1);
        if !p.iter().all(|c| c.is_finite()) {
            return Err(Reject::VertexNotFinite { vertex: v });
        }
        if is_huge(p) {
            return Err(Reject::VertexHuge { vertex: v });
        }
        out.push(p);
    }
    Ok(out)
}

/// A finite position with a coordinate past [`HUGE_COORD`] in magnitude.
pub fn is_huge(p: [f32; 3]) -> bool {
    p.iter().any(|c| c.abs() > HUGE_COORD)
}

/// The bytes the vertices span: `(count − 1) * stride + 8` (0 for none).
fn q16_span(stride: u32, count: u32) -> Option<u64> {
    match count {
        0 => Some(0),
        n => u64::from(n - 1)
            .checked_mul(u64::from(stride))?
            .checked_add(Q16_VERTEX_BYTES),
    }
}

// ---------------------------------------------------------------------------
// Format 53
// ---------------------------------------------------------------------------

/// A meshlet record's vertex base: `R1`'s low 16 bits and `R0`'s bit 14 as bit 16.
pub fn vbase(r0: u32, r1: u32) -> u32 {
    (r1 & 0xffff) | ((r0 << 2) & 0x1_0000)
}

/// A triangle entry's meshlet and its three table positions past `vbase`.
pub fn entry(e: u32) -> (u32, [u32; 3]) {
    (e >> 21, [e & 0x7f, (e >> 7) & 0x7f, (e >> 14) & 0x7f])
}

/// What [`meshlet_indices`] saw, for the log.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MeshletInfo {
    pub h0: u32,
    pub h1: u32,
    pub meshlet_count: u32,
}

/// Format 53's `triangles` triangles at `ib` (already `& !3`), expanded to
/// vertex numbers (`flip`: `(i2, i1, i0)`), each checked against
/// `vertex_count`. Reads the header, the meshlet records, the triangle
/// entries and the table up to the largest position used.
pub fn meshlet_indices(
    read: &Read,
    ib: u64,
    triangles: u32,
    vertex_count: u32,
    flip: bool,
) -> Result<(Vec<[u16; 3]>, MeshletInfo), Reject> {
    let at = |off: u64, part| ib.checked_add(off).ok_or(Reject::TooLarge(part));
    let header = read_part(read, ib, MESHLET_HEADER_BYTES, Part::IndexHeader)?;
    let (h0, h1) = (u32_at(&header, 0), u32_at(&header, 4));
    let mc = h0 & MESHLET_COUNT_MASK;
    let info = MeshletInfo {
        h0,
        h1,
        meshlet_count: mc,
    };
    let records = read_part(
        read,
        at(MESHLET_HEADER_BYTES, Part::Meshlets)?,
        u64::from(mc) * MESHLET_RECORD_BYTES,
        Part::Meshlets,
    )?;
    let base = MESHLET_HEADER_BYTES + MESHLET_RECORD_BYTES * u64::from(mc);
    let entries = read_part(
        read,
        at(base, Part::Entries)?,
        u64::from(triangles) * 4,
        Part::Entries,
    )?;
    let decoded = |k: u32| -> Result<(u32, [u32; 3]), Reject> {
        let (m, local) = entry(u32_at(&entries, 4 * k as usize));
        if m >= mc {
            return Err(Reject::MeshletOutOfRange {
                triangle: k,
                meshlet: m,
                count: mc,
            });
        }
        let r = 16 * m as usize;
        Ok((vbase(u32_at(&records, r), u32_at(&records, r + 4)), local))
    };
    let mut last = 0u32;
    for k in 0..triangles {
        let (vb, local) = decoded(k)?;
        last = last.max(vb + local.iter().copied().max().unwrap_or(0));
    }
    let table_at = base + 4 * u64::from(h1);
    let table = if triangles == 0 {
        Vec::new()
    } else {
        read_part(
            read,
            at(table_at, Part::Table)?,
            2 * (u64::from(last) + 1),
            Part::Table,
        )?
    };
    let mut out = Vec::with_capacity(triangles as usize);
    for k in 0..triangles {
        let (vb, local) = decoded(k)?;
        let index = |l: u32| {
            let at = 2 * (vb + l) as usize;
            u16::from_le_bytes([table[at], table[at + 1]])
        };
        let mut tri = local.map(index);
        if let Some(&bad) = tri.iter().find(|&&i| u32::from(i) >= vertex_count) {
            return Err(Reject::IndexOutOfRange {
                triangle: k,
                index: u32::from(bad),
                vertex_count,
            });
        }
        if flip {
            tri.swap(0, 2);
        }
        out.push(tri);
    }
    Ok((out, info))
}

/// Typed indices (`size` 2 or 4 bytes each): every one below `vertex_count`.
pub fn check_indices(bytes: &[u8], size: u64, vertex_count: u32) -> Result<(), Reject> {
    let size = size as usize;
    for (n, chunk) in bytes.chunks_exact(size).enumerate() {
        let index = match size {
            2 => u32::from(u16::from_le_bytes([chunk[0], chunk[1]])),
            _ => u32::from_le_bytes(chunk.try_into().expect("4 bytes")),
        };
        if index >= vertex_count {
            return Err(Reject::IndexOutOfRange {
                triangle: (n / 3) as u32,
                index,
                vertex_count,
            });
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// One geometry
// ---------------------------------------------------------------------------

/// What the decoder gives Metal for one geometry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Decoded {
    /// Float3s, little endian (format 16).
    pub vertices: Option<Vec<u8>>,
    /// u16 triples, little endian (format 53).
    pub indices: Option<Vec<u8>>,
    pub diag: Diag,
}

/// What `[vm-rt-vtx]` shows of a decoded geometry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Diag {
    pub header: Option<[u8; Q16_HEADER_BYTES as usize]>,
    pub first: Vec<[f32; 3]>,
    /// The decoded positions' box.
    pub bounds: Option<([f32; 3], [f32; 3])>,
    pub meshlet: Option<MeshletInfo>,
    pub triangles: Vec<[u16; 3]>,
}

/// Decodes and checks `desc` (its [`Decode`] `on`), reading title memory
/// through `read`.
pub fn decode(desc: &GeometryDesc, read: &Read) -> Result<Decoded, Reject> {
    let x = &desc.xbox;
    let stride = x.stride();
    if (x.q16 || x.meshlet() || x.raw_stride != 0) && stride == 0 {
        return Err(Reject::StrideZero);
    }
    let mut out = Decoded::default();
    if x.q16 {
        let header_va = desc
            .vertex_va
            .checked_sub(Q16_HEADER_BYTES)
            .ok_or(Reject::Unreadable(Part::Header))?;
        let header: [u8; Q16_HEADER_BYTES as usize] =
            read_part(read, header_va, Q16_HEADER_BYTES, Part::Header)?
                .try_into()
                .map_err(|_| Reject::Unreadable(Part::Header))?;
        let span = q16_span(stride, desc.vertex_count).ok_or(Reject::TooLarge(Part::Vertices))?;
        if u64::from(desc.vertex_count) * FLOAT3_BYTES > MAX_READ {
            return Err(Reject::TooLarge(Part::Vertices));
        }
        let data = read_part(read, desc.vertex_va, span, Part::Vertices)?;
        let positions = decode_q16(&header, &data, stride, desc.vertex_count)?;
        out.diag.header = Some(header);
        out.diag.first = positions.iter().take(3).copied().collect();
        out.diag.bounds = positions.iter().fold(None, |b, p| {
            let (mut lo, mut hi) = b.unwrap_or((*p, *p));
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
            Some((lo, hi))
        });
        out.vertices = Some(
            positions
                .iter()
                .flatten()
                .flat_map(|c| c.to_le_bytes())
                .collect(),
        );
    }
    match x.indices {
        Indices::None => {}
        Indices::Meshlet => {
            let (triangles, info) = meshlet_indices(
                read,
                desc.index_va,
                desc.triangle_count,
                desc.vertex_count,
                x.flip(),
            )?;
            out.diag.triangles = triangles.iter().take(2).copied().collect();
            out.diag.meshlet = Some(info);
            out.indices = Some(
                triangles
                    .iter()
                    .flatten()
                    .flat_map(|i| i.to_le_bytes())
                    .collect(),
            );
        }
        typed @ (Indices::U16 | Indices::U32) => {
            let size = typed.size();
            let bytes = read_part(
                read,
                desc.index_va,
                u64::from(desc.triangle_count) * 3 * size,
                Part::Indices,
            )?;
            check_indices(&bytes, size, desc.vertex_count)?;
        }
    }
    Ok(out)
}

/// What [`decode`] reads of title memory, as `(va, len)`: `tables`, whose
/// contents say where the rest is (format 53's header and meshlet
/// records), and `reads`. Known before the decode: format 16's are fixed by
/// the descriptor (`VB − 32` through the last vertex's 8 bytes); format
/// 53's table extent comes from its header and records, as the largest
/// `vbase + 127` of any meshlet (a superset of what the decode reads).
/// `None` when a header or record range is unreadable or a size overflows:
/// the read set is then unknown.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ranges {
    pub tables: Vec<(u64, u64)>,
    pub reads: Vec<(u64, u64)>,
}

pub fn ranges(desc: &GeometryDesc, read: &Read, into: &mut Ranges) -> Option<()> {
    let x = &desc.xbox;
    if !x.on || desc.triangle_count == 0 {
        return Some(());
    }
    if x.q16 {
        let span = q16_span(x.stride(), desc.vertex_count)?;
        into.reads.push((
            desc.vertex_va.checked_sub(Q16_HEADER_BYTES)?,
            Q16_HEADER_BYTES.checked_add(span)?,
        ));
    }
    match x.indices {
        Indices::None => {}
        Indices::Meshlet => {
            let ib = desc.index_va;
            let header = read_part(read, ib, MESHLET_HEADER_BYTES, Part::IndexHeader).ok()?;
            let (h0, h1) = (u32_at(&header, 0), u32_at(&header, 4));
            let mc = h0 & MESHLET_COUNT_MASK;
            let records_len = u64::from(mc) * MESHLET_RECORD_BYTES;
            let records = read_part(
                read,
                ib.checked_add(MESHLET_HEADER_BYTES)?,
                records_len,
                Part::Meshlets,
            )
            .ok()?;
            let top = records
                .chunks_exact(16)
                .map(|r| vbase(u32_at(r, 0), u32_at(r, 4)))
                .max()
                .unwrap_or(0)
                + 0x7f;
            let base = MESHLET_HEADER_BYTES + records_len;
            into.tables.push((ib, base));
            into.reads
                .push((ib.checked_add(base)?, u64::from(desc.triangle_count) * 4));
            into.reads.push((
                ib.checked_add(base + 4 * u64::from(h1))?,
                2 * (u64::from(top) + 1),
            ));
        }
        typed @ (Indices::U16 | Indices::U32) => {
            into.reads.push((
                desc.index_va,
                u64::from(desc.triangle_count) * 3 * typed.size(),
            ));
        }
    }
    Some(())
}

/// The least common multiple of a Metal vertex stride and the platform's
/// buffer offset alignment: where a staged Float3 stream may start.
pub fn vertex_align(platform: u64) -> u64 {
    let (mut a, mut b) = (FLOAT3_BYTES, platform.max(1));
    while b != 0 {
        (a, b) = (b, a % b);
    }
    FLOAT3_BYTES / a * platform.max(1)
}

// ---------------------------------------------------------------------------
// Counters and `[vm-rt-vtx]`
// ---------------------------------------------------------------------------

static Q16_GEOMS: AtomicU64 = AtomicU64::new(0);
static MESHLET_IDX_GEOMS: AtomicU64 = AtomicU64::new(0);
static FLIP_GEOMS: AtomicU64 = AtomicU64::new(0);
static DECODE_REJECTED: AtomicU64 = AtomicU64::new(0);
static DECODE_US: AtomicU64 = AtomicU64::new(0);
static DECODE_TRIS: AtomicU64 = AtomicU64::new(0);
static DECODE_NONFINITE: AtomicU64 = AtomicU64::new(0);
static DECODE_HUGE: AtomicU64 = AtomicU64::new(0);

/// `(rt_q16_geoms, rt_meshlet_idx_geoms, rt_flip_geoms, rt_decode_rejected,
/// rt_decode_us, rt_decode_tris, rt_decode_nonfinite, rt_decode_huge)`,
/// lifetime; refits count every frame. `nonfinite` counts the refusals
/// `header_not_finite` and `vertex_not_finite`, `huge` `vertex_huge`.
pub fn counters() -> [u64; 8] {
    [
        &Q16_GEOMS,
        &MESHLET_IDX_GEOMS,
        &FLIP_GEOMS,
        &DECODE_REJECTED,
        &DECODE_US,
        &DECODE_TRIS,
        &DECODE_NONFINITE,
        &DECODE_HUGE,
    ]
    .map(|c| c.load(Ordering::Relaxed))
}

/// Adds one bottom level's decode time (CPU, at plan) and triangles.
pub fn note_cost(us: u64, triangles: u64) {
    DECODE_US.fetch_add(us, Ordering::Relaxed);
    DECODE_TRIS.fetch_add(triangles, Ordering::Relaxed);
}

/// The class a line is about: `vf<vertex format>/s<raw stride>/if<index format>`.
pub fn class(x: &Decode) -> String {
    format!(
        "vf{}/s{:#x}/if{}",
        x.vertex_format, x.raw_stride, x.index_format
    )
}

fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .fold(String::with_capacity(2 * bytes.len()), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}

/// One `[vm-rt-vtx]` line of a decoded geometry (without the tag).
pub fn vtx_line(desc: &GeometryDesc, decoded: &Decoded) -> String {
    let x = &desc.xbox;
    let mut line = format!(
        "class={} vb={:#x} ib={:#x} vertex_count={} tris={} raw_stride={:#x} stride={} flip={}",
        class(x),
        desc.vertex_va,
        desc.index_va,
        desc.vertex_count,
        desc.triangle_count,
        x.raw_stride,
        x.stride(),
        u8::from(x.flip())
    );
    let d = &decoded.diag;
    if let Some(header) = &d.header {
        let h = Q16Header::parse(header);
        let _ = write!(
            line,
            " hdr={} offset={:?} mode={} scale={:?}",
            hex(header),
            h.offset,
            h.mode,
            h.scale
        );
        let _ = write!(line, " v={:?}", d.first);
        if let Some((lo, hi)) = d.bounds {
            let _ = write!(line, " aabb={lo:?}..{hi:?}");
        }
    }
    if let Some(m) = &d.meshlet {
        let _ = write!(
            line,
            " H0={:#x} H1={:#x} meshlet_count={} t={:?}",
            m.h0, m.h1, m.meshlet_count, d.triangles
        );
    }
    line
}

/// One `[vm-rt-vtx]` line of a refused geometry (without the tag), with
/// the raw words the checks read ([`reject_raw`]).
pub fn reject_line(desc: &GeometryDesc, reject: &Reject, read: &Read) -> String {
    let x = &desc.xbox;
    format!(
        "class={} vb={:#x} ib={:#x} vertex_count={} tris={} raw_stride={:#x} reject={}{}",
        class(x),
        desc.vertex_va,
        desc.index_va,
        desc.vertex_count,
        desc.triangle_count,
        x.raw_stride,
        reject.detail(),
        reject_raw(desc, reject, read)
    )
}

/// The raw title words behind a refusal, read again for the log only: the
/// 32 bytes at `VB − 32` (format 16); `H0`, `H1` (format 53); and for the
/// triangle a meshlet or index check names, its entry `E` and, when `m` is
/// in range, its meshlet record `R0`, `R1`. Whatever cannot be read is left
/// out.
pub fn reject_raw(desc: &GeometryDesc, reject: &Reject, read: &Read) -> String {
    let x = &desc.xbox;
    let mut out = String::new();
    let word = |va: Option<u64>| va.and_then(|va| read(va, 4)).map(|b| u32_at(&b, 0));
    if x.q16
        && let Some(va) = desc.vertex_va.checked_sub(Q16_HEADER_BYTES)
        && let Some(header) = read(va, Q16_HEADER_BYTES as usize)
    {
        let _ = write!(out, " raw_hdr={}", hex(&header));
    }
    if !x.meshlet() {
        return out;
    }
    let ib = desc.index_va;
    let (Some(h0), Some(h1)) = (word(Some(ib)), word(ib.checked_add(4))) else {
        return out;
    };
    let mc = h0 & MESHLET_COUNT_MASK;
    let _ = write!(out, " raw_H0={h0:#x} raw_H1={h1:#x}");
    let triangle = match *reject {
        Reject::MeshletOutOfRange { triangle, .. } | Reject::IndexOutOfRange { triangle, .. } => triangle,
        _ => return out,
    };
    let base = MESHLET_HEADER_BYTES + MESHLET_RECORD_BYTES * u64::from(mc);
    let Some(e) = word(ib.checked_add(base + 4 * u64::from(triangle))) else {
        return out;
    };
    let _ = write!(out, " raw_E={e:#x}");
    let (m, _) = entry(e);
    if m < mc {
        let record = ib.checked_add(MESHLET_HEADER_BYTES + MESHLET_RECORD_BYTES * u64::from(m));
        if let (Some(r0), Some(r1)) = (word(record), word(record.and_then(|r| r.checked_add(4)))) {
            let _ = write!(out, " raw_R0={r0:#x} raw_R1={r1:#x} vbase={}", vbase(r0, r1));
        }
    }
    out
}

/// Whether `key` still has a line to give ([`LINES_PER_CLASS`]).
fn due(key: String) -> bool {
    static SEEN: Mutex<Option<HashMap<String, u32>>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
    let n = seen.get_or_insert_default().entry(key).or_default();
    *n += 1;
    *n <= LINES_PER_CLASS
}

/// Counts a geometry the plan decoded and logs the first of its class.
pub fn note_decoded(desc: &GeometryDesc, decoded: &Decoded) {
    let x = &desc.xbox;
    Q16_GEOMS.fetch_add(u64::from(x.q16), Ordering::Relaxed);
    MESHLET_IDX_GEOMS.fetch_add(u64::from(x.meshlet()), Ordering::Relaxed);
    FLIP_GEOMS.fetch_add(u64::from(x.flip()), Ordering::Relaxed);
    if due(class(x)) {
        tracing::info!("[vm-rt-vtx] {}", vtx_line(desc, decoded));
    }
}

/// Counts a geometry the plan refused for the bottom level at `dest` and
/// logs the first of its class and check; a typed index refusal's line
/// also names `dest` and the boxes of both vertex readings
/// ([`index_boxes`]).
pub fn note_rejected(desc: &GeometryDesc, reject: &Reject, read: &Read, dest: u64) {
    DECODE_REJECTED.fetch_add(1, Ordering::Relaxed);
    match reject {
        Reject::HeaderNotFinite { .. } | Reject::VertexNotFinite { .. } => {
            DECODE_NONFINITE.fetch_add(1, Ordering::Relaxed);
        }
        Reject::VertexHuge { .. } => {
            DECODE_HUGE.fetch_add(1, Ordering::Relaxed);
        }
        _ => {}
    }
    if due(format!("{} {}", class(&desc.xbox), reject.check())) {
        let mut line = reject_line(desc, reject, read);
        if matches!(reject, Reject::IndexOutOfRange { .. })
            && matches!(desc.xbox.indices, Indices::U16 | Indices::U32)
        {
            let _ = write!(line, " dest={dest:#x}{}", index_boxes(desc, read));
        }
        tracing::info!("[vm-rt-vtx] {line}");
    }
}

// ---------------------------------------------------------------------------
// Diagnostic vertex reads: `[vm-rt-vtx]` boxes and the poison scan
// ---------------------------------------------------------------------------

/// What a diagnostic read saw of some positions: how many, the NaN or
/// infinite ones, the finite ones past [`HUGE_COORD`] and the box of the
/// finite ones.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VertexScan {
    pub n: u32,
    pub nonfinite: u32,
    pub huge: u32,
    pub bounds: Option<([f32; 3], [f32; 3])>,
}

impl VertexScan {
    pub fn add(&mut self, p: [f32; 3]) {
        self.n += 1;
        if !p.iter().all(|c| c.is_finite()) {
            self.nonfinite += 1;
            return;
        }
        self.huge += u32::from(is_huge(p));
        let (mut lo, mut hi) = self.bounds.unwrap_or((p, p));
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
        self.bounds = Some((lo, hi));
    }

    /// A NaN, infinite or huge position was seen.
    pub fn poisoned(&self) -> bool {
        self.nonfinite != 0 || self.huge != 0
    }
}

/// A box as the log gives it (`none`: no finite position).
pub fn aabb_text(bounds: Option<([f32; 3], [f32; 3])>) -> String {
    bounds.map_or_else(|| "none".to_owned(), |(lo, hi)| format!("{lo:?}..{hi:?}"))
}

/// The positions of `count` vertices from vertex `first` at `desc`'s
/// vertex address: Float3 (format 6) at its stride, or format 16 through
/// its header ([`Q16Header::position`]; any other Metal Float3 as format
/// 6). `Err`: why they were not read
/// (`unreadable`, `too_large`, `unsupported`).
pub fn read_positions(desc: &GeometryDesc, read: &Read, first: u32, count: u32) -> Result<Vec<[f32; 3]>, &'static str> {
    let x = &desc.xbox;
    let (stride, size) = if x.q16 {
        (u64::from(x.stride()), Q16_VERTEX_BYTES)
    } else if desc.vertex_format == crate::rt::mtl_format::FLOAT3 {
        (u64::from(desc.vertex_stride), FLOAT3_BYTES)
    } else {
        return Err("unsupported");
    };
    if count == 0 {
        return Ok(Vec::new());
    }
    let span = u64::from(count - 1)
        .checked_mul(stride)
        .and_then(|s| s.checked_add(size))
        .filter(|&s| s <= DIAG_READ)
        .ok_or("too_large")?;
    let at = u64::from(first)
        .checked_mul(stride)
        .and_then(|o| desc.vertex_va.checked_add(o))
        .filter(|va| va.checked_add(span).is_some())
        .ok_or("too_large")?;
    let bytes = read(at, span as usize).filter(|b| b.len() as u64 == span).ok_or("unreadable")?;
    let header = if x.q16 {
        let va = desc.vertex_va.checked_sub(Q16_HEADER_BYTES).ok_or("unreadable")?;
        let h: [u8; Q16_HEADER_BYTES as usize] = read(va, Q16_HEADER_BYTES as usize)
            .and_then(|b| b.try_into().ok())
            .ok_or("unreadable")?;
        Some(Q16Header::parse(&h))
    } else {
        None
    };
    Ok((0..u64::from(count))
        .map(|k| {
            let at = (k * stride) as usize;
            match &header {
                Some(h) => h.position(u32_at(&bytes, at), u32_at(&bytes, at + 4)),
                None => [f32_at(&bytes, at), f32_at(&bytes, at + 4), f32_at(&bytes, at + 8)],
            }
        })
        .collect())
}

/// The boxes of a typed index geometry's vertices read two ways, for the
/// `index_range` line: (A) `VB + idx·stride`, as Metal reads them, and (B)
/// `VB + (idx − min_idx)·stride`, as if the indices were global from a base
/// shared with other geometries. ` min_idx=… max_idx=… aabb_a=… aabb_b=…`;
/// a box that cannot be read is `unreadable` (or `too_large`,
/// `unsupported`).
pub fn index_boxes(desc: &GeometryDesc, read: &Read) -> String {
    let size = desc.xbox.indices.size();
    let bytes = match read_part(read, desc.index_va, u64::from(desc.triangle_count) * 3 * size, Part::Indices) {
        Ok(bytes) if size != 0 && !bytes.is_empty() => bytes,
        _ => return " aabb_a=unreadable aabb_b=unreadable".to_owned(),
    };
    let indices: Vec<u32> = bytes
        .chunks_exact(size as usize)
        .map(|c| match c.len() {
            2 => u32::from(u16::from_le_bytes([c[0], c[1]])),
            _ => u32::from_le_bytes(c.try_into().expect("4 bytes")),
        })
        .collect();
    let (min, max) = indices.iter().fold((u32::MAX, 0), |(lo, hi), &i| (lo.min(i), hi.max(i)));
    let Some(count) = (max - min).checked_add(1) else {
        return format!(" min_idx={min} max_idx={max} aabb_a=too_large aabb_b=too_large");
    };
    let boxed = |first: u32| match read_positions(desc, read, first, count) {
        Ok(positions) => {
            let mut scan = VertexScan::default();
            for &i in &indices {
                scan.add(positions[(i - min) as usize]);
            }
            aabb_text(scan.bounds)
        }
        Err(why) => why.to_owned(),
    };
    format!(" min_idx={min} max_idx={max} aabb_a={} aabb_b={}", boxed(min), boxed(0))
}

/// `VICTORY_RT_GPU_PROBE`: the first [`POISON_VERTICES`] vertices of a
/// Float3 geometry Metal reads from the title (format 6, not decoded and
/// not empty), within [`DIAG_READ`]. `None` for any other geometry or an
/// unreadable span.
pub fn poison_scan(desc: &GeometryDesc, read: &Read) -> Option<VertexScan> {
    if desc.xbox.q16 || desc.triangle_count == 0 || desc.vertex_format != crate::rt::mtl_format::FLOAT3 {
        return None;
    }
    let stride = u64::from(desc.vertex_stride).max(1);
    let fit = (DIAG_READ - FLOAT3_BYTES) / stride + 1;
    let count = desc.vertex_count.min(POISON_VERTICES).min(u32::try_from(fit).unwrap_or(u32::MAX));
    let positions = read_positions(desc, read, 0, count).ok()?;
    let mut scan = VertexScan::default();
    positions.into_iter().for_each(|p| scan.add(p));
    Some(scan)
}

/// One `[vm-rt-vtx] poison` line (without the tag).
pub fn poison_line(dest: u64, class: &str, scan: &VertexScan) -> String {
    format!(
        "poison dest={dest:#x} class={class} nonfinite={}/{n} huge={}/{n} aabb={}",
        scan.nonfinite,
        scan.huge,
        aabb_text(scan.bounds),
        n = scan.n
    )
}

/// Logs a poisoned scan of a geometry of the bottom level at `dest`, at
/// most [`POISON_LINES_PER_DEST`] lines a bottom level and [`POISON_LINES`]
/// in all.
pub fn note_poison(dest: u64, class: &str, scan: &VertexScan) {
    static SEEN: Mutex<Option<(u32, HashMap<u64, u32>)>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
    let (total, per) = seen.get_or_insert_default();
    let n = per.entry(dest).or_default();
    if *total >= POISON_LINES || *n >= POISON_LINES_PER_DEST {
        return;
    }
    *total += 1;
    *n += 1;
    tracing::info!("[vm-rt-vtx] {}", poison_line(dest, class, scan));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt::dxgi;
    use std::collections::BTreeMap;

    /// Title memory: byte runs at addresses.
    #[derive(Default)]
    struct Memory(BTreeMap<u64, Vec<u8>>);

    impl Memory {
        fn read(&self, va: u64, len: usize) -> Option<Vec<u8>> {
            let (&base, bytes) = self.0.range(..=va).next_back()?;
            let at = usize::try_from(va - base).ok()?;
            bytes.get(at..at.checked_add(len)?).map(<[u8]>::to_vec)
        }
    }

    fn words(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn floats(f: &[f32]) -> Vec<u8> {
        f.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    fn header(offset: [f32; 3], mode: u32, scale: [f32; 3]) -> [u8; 32] {
        let mut h = floats(&offset);
        h.extend(mode.to_le_bytes());
        h.extend(floats(&scale));
        h.extend([0xee; 4]);
        h.try_into().unwrap()
    }

    /// A quantized vertex of fields `a` (24 bits), `b` (24), `c` (16).
    fn pack(a: u32, b: u32, c: u32) -> [u32; 2] {
        [(a << 8) | (b & 0xff), (b >> 8) | (c << 16)]
    }

    #[test]
    fn parse_takes_0_and_1_and_refuses_the_rest() {
        for v in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert_eq!(parse(v), Ok(false), "{v:?}");
        }
        assert_eq!(parse(Some("1")), Ok(true));
        assert_eq!(parse(Some("on")), Err("on".to_owned()));
    }

    #[test]
    fn the_flag_is_bit_15_of_the_low_half() {
        assert_eq!(split_stride(0x8008), (8, true));
        assert_eq!(split_stride(8), (8, false));
        assert_eq!(split_stride(12), (12, false));
        assert_eq!(split_stride(0x8000), (0, true));
        assert_eq!(
            split_stride(0x1_0000_800c),
            (12, true),
            "the high half is not the title's"
        );
        let d = Decode {
            raw_stride: 0x8008,
            ..Decode::default()
        };
        assert_eq!((d.stride(), d.flip()), (8, true));
    }

    #[test]
    fn fields_are_24_24_16_bits_at_their_edges() {
        assert_eq!(
            unpack(0xffff_ffff, 0xffff_ffff),
            [0xff_ffff, 0xff_ffff, 0xffff]
        );
        assert_eq!(unpack(0x0000_00ff, 0), [0, 0xff, 0], "b's low byte is w0's");
        assert_eq!(
            unpack(0, 0x0000_ffff),
            [0, 0xff_ff00, 0],
            "b's high 16 bits are w1's low half"
        );
        assert_eq!(unpack(0x0000_0100, 0), [1, 0, 0]);
        assert_eq!(unpack(0, 0x0001_0000), [0, 0, 1]);
        assert_eq!(unpack(0x8000_0000, 0x0000_8000), [0x80_0000, 0x80_0000, 0]);
        for (a, b, c) in [
            (0, 0, 0),
            (0xff_ffff, 1, 0xffff),
            (0x12_3456, 0xab_cdef, 0x7fff),
        ] {
            let [w0, w1] = pack(a, b, c);
            assert_eq!(unpack(w0, w1), [a, b, c]);
        }
    }

    #[test]
    fn mode_orders_the_axes() {
        let [w0, w1] = pack(1, 2, 3);
        let at = |mode| {
            Q16Header {
                offset: [10.0, 20.0, 30.0],
                mode,
                scale: [1.0, 0.5, 2.0],
            }
            .position(w0, w1)
        };
        let q = [11.0, 21.0, 36.0];
        assert_eq!(at(0), [q[2], q[1], q[0]]);
        assert_eq!(at(1), [q[1], q[2], q[0]]);
        assert_eq!(at(2), q);
        assert_eq!(at(7), q);
    }

    #[test]
    fn a_header_or_position_that_is_not_finite_is_refused() {
        let data = words(&pack(1, 1, 1));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for k in 0..3 {
                let mut offset = [0.0; 3];
                offset[k] = bad;
                let r = decode_q16(&header(offset, 2, [1.0; 3]), &data, 8, 1);
                assert!(
                    matches!(r, Err(Reject::HeaderNotFinite { .. })),
                    "offset {k} {bad}"
                );
                let mut scale = [1.0; 3];
                scale[k] = bad;
                let r = decode_q16(&header([0.0; 3], 2, scale), &data, 8, 1);
                assert!(
                    matches!(r, Err(Reject::HeaderNotFinite { .. })),
                    "scale {k} {bad}"
                );
            }
        }
        // Finite factors, an infinite product.
        let r = decode_q16(
            &header([0.0; 3], 2, [f32::MAX; 3]),
            &words(&pack(0xff_ffff, 0, 0)),
            8,
            1,
        );
        assert_eq!(r, Err(Reject::VertexNotFinite { vertex: 0 }));
    }

    #[test]
    fn stride_steps_over_other_attributes() {
        let mut data = words(&pack(1, 2, 3));
        data.extend([0xaa; 8]);
        data.extend(words(&pack(4, 5, 6)));
        let v = decode_q16(&header([0.0; 3], 2, [1.0; 3]), &data, 16, 2).unwrap();
        assert_eq!(v, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        assert_eq!(
            decode_q16(&header([0.0; 3], 2, [1.0; 3]), &data, 16, 3),
            Err(Reject::Unreadable(Part::Vertices))
        );
        assert_eq!(
            decode_q16(&header([0.0; 3], 2, [1.0; 3]), &data, 0, 1),
            Err(Reject::StrideZero)
        );
    }

    #[test]
    fn vbase_takes_bit_16_from_r0_bit_14() {
        assert_eq!(vbase(0, 0x1234), 0x1234);
        assert_eq!(vbase(0x4000, 0x1234), 0x1_1234);
        assert_eq!(
            vbase(0xffff_bfff, 0xffff_0005),
            0x5,
            "only R0's bit 14, only R1's low half"
        );
        assert_eq!(vbase(0xffff_ffff, 0xffff_ffff), 0x1_ffff);
        assert_eq!(entry(0xffff_ffff), (0x7ff, [0x7f; 3]));
        assert_eq!(entry((5 << 21) | (3 << 14) | (2 << 7) | 1), (5, [1, 2, 3]));
    }

    /// A format 53 stream at `ib`: meshlets `(R0, R1)`, entries, table.
    fn stream(meshlets: &[(u32, u32)], h1: u32, entries: &[u32], table: &[u16]) -> Vec<u8> {
        let mut b = words(&[
            meshlets.len() as u32 | (0xabc_0000 & !MESHLET_COUNT_MASK),
            h1,
            0x5555,
        ]);
        for &(r0, r1) in meshlets {
            b.extend(words(&[r0, r1, 0xdead, 0xbeef]));
        }
        b.extend(words(entries));
        b.resize(
            b.len() + 4 * (h1 as usize).saturating_sub(entries.len()),
            0x77,
        );
        b.extend(table.iter().flat_map(|i| i.to_le_bytes()));
        b
    }

    fn tri(m: u32, l: [u32; 3]) -> u32 {
        (m << 21) | (l[2] << 14) | (l[1] << 7) | l[0]
    }

    #[test]
    fn meshlet_indices_expand_flip_and_are_checked() {
        const IB: u64 = 0x10_0000;
        // Meshlet 0 at vbase 0, meshlet 1 at vbase 2.
        let table: Vec<u16> = vec![7, 8, 9, 10, 11, 12];
        let entries = [tri(0, [0, 1, 2]), tri(1, [0, 1, 3])];
        let mut memory = Memory::default();
        memory
            .0
            .insert(IB, stream(&[(0, 0), (0, 2)], 2, &entries, &table));
        let read = |va: u64, len: usize| memory.read(va, len);
        let (out, info) = meshlet_indices(&read, IB, 2, 13, false).unwrap();
        assert_eq!(out, [[7, 8, 9], [9, 10, 12]]);
        assert_eq!((info.meshlet_count, info.h1), (2, 2));
        let (out, _) = meshlet_indices(&read, IB, 2, 13, true).unwrap();
        assert_eq!(out, [[9, 8, 7], [12, 10, 9]], "0x8000: (i2, i1, i0)");
        assert_eq!(
            meshlet_indices(&read, IB, 2, 12, false),
            Err(Reject::IndexOutOfRange {
                triangle: 1,
                index: 12,
                vertex_count: 12
            })
        );
        // A third triangle names meshlet 2 of 2.
        memory.0.insert(
            IB,
            stream(
                &[(0, 0), (0, 2)],
                3,
                &[entries[0], entries[1], tri(2, [0, 0, 0])],
                &table,
            ),
        );
        let read = |va: u64, len: usize| memory.read(va, len);
        assert_eq!(
            meshlet_indices(&read, IB, 3, 13, false),
            Err(Reject::MeshletOutOfRange {
                triangle: 2,
                meshlet: 2,
                count: 2
            })
        );
        // A table shorter than a position: out of the buffer.
        memory
            .0
            .insert(IB, stream(&[(0, 0), (0, 2)], 2, &entries, &table[..5]));
        let read = |va: u64, len: usize| memory.read(va, len);
        assert_eq!(
            meshlet_indices(&read, IB, 2, 13, false),
            Err(Reject::Unreadable(Part::Table))
        );
        // Entries past the buffer.
        assert_eq!(
            meshlet_indices(&read, IB, 1000, 13, false),
            Err(Reject::Unreadable(Part::Entries))
        );
        // No header at all.
        assert_eq!(
            meshlet_indices(&read, 0x9000, 1, 13, false),
            Err(Reject::Unreadable(Part::IndexHeader))
        );
    }

    #[test]
    fn vbase_bit_16_reaches_the_table() {
        const IB: u64 = 0x20_0000;
        let mut table = vec![0u16; 0x1_0003];
        table[0x1_0000..].copy_from_slice(&[3, 4, 5]);
        let mut memory = Memory::default();
        memory
            .0
            .insert(IB, stream(&[(0x4000, 0)], 1, &[tri(0, [0, 1, 2])], &table));
        let read = |va: u64, len: usize| memory.read(va, len);
        assert_eq!(
            meshlet_indices(&read, IB, 1, 6, false).unwrap().0,
            [[3, 4, 5]]
        );
    }

    #[test]
    fn typed_indices_at_or_past_the_vertex_count_are_refused() {
        let u16s: Vec<u8> = [0u16, 1, 2, 2, 1, 3]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        assert_eq!(check_indices(&u16s, 2, 4), Ok(()));
        assert_eq!(
            check_indices(&u16s, 2, 3),
            Err(Reject::IndexOutOfRange {
                triangle: 1,
                index: 3,
                vertex_count: 3
            })
        );
        let u32s = words(&[0, 1, 2, 0x1_0000, 1, 2]);
        assert_eq!(check_indices(&u32s, 4, 0x1_0001), Ok(()));
        assert_eq!(
            check_indices(&u32s, 4, 0x1_0000),
            Err(Reject::IndexOutOfRange {
                triangle: 1,
                index: 0x1_0000,
                vertex_count: 0x1_0000
            })
        );
        assert_eq!(
            check_indices(&u32s, 4, 0),
            Err(Reject::IndexOutOfRange {
                triangle: 0,
                index: 0,
                vertex_count: 0
            })
        );
    }

    fn desc(
        x: Decode,
        vertex_va: u64,
        vertex_count: u32,
        index_va: u64,
        triangles: u32,
    ) -> GeometryDesc {
        GeometryDesc {
            vertex_va,
            vertex_stride: 12,
            vertex_count,
            vertex_format: crate::rt::mtl_format::FLOAT3,
            index_va,
            index_type: u16::from(x.indices != Indices::None),
            triangle_count: triangles,
            xbox: Decode { on: true, ..x },
            ..GeometryDesc::default()
        }
    }

    const Q16: Decode = Decode {
        on: true,
        q16: true,
        indices: Indices::Meshlet,
        raw_stride: 0x8008,
        vertex_format: dxgi::R32G32_FLOAT,
        index_format: dxgi::R16_TYPELESS,
        staged_vertex: None,
        staged_index: None,
    };

    /// One geometry built by hand from bytes, as the title lays it out:
    /// header at `VB − 32`, three quantized vertices at stride 8 with the
    /// flag, a meshlet stream at an `IB` whose low bits are dropped.
    #[test]
    fn a_geometry_from_bytes_end_to_end() {
        const VB: u64 = 0x4000_0020;
        const IB: u64 = 0x5000_0000;
        let mut memory = Memory::default();
        // Scales that keep the fields' edges under HUGE_COORD.
        let mut vb = header([1.0, 2.0, 3.0], 0, [0.03125, 0.0625, 2.0]).to_vec();
        for (a, b, c) in [(0, 0, 0), (2, 4, 1), (0xff_ffff, 0x80_0000, 0xffff)] {
            vb.extend(words(&pack(a, b, c)));
        }
        memory.0.insert(VB - 32, vb);
        memory
            .0
            .insert(IB, stream(&[(0, 0)], 1, &[tri(0, [0, 1, 2])], &[0, 1, 2]));
        let read = |va: u64, len: usize| memory.read(va, len);
        let d = desc(Q16, VB, 3, IB, 1);
        let out = decode(&d, &read).unwrap();
        // mode 0: (qz, qy, qx).
        let expect = [
            [3.0, 2.0, 1.0],
            [5.0, 2.25, 1.0625],
            [
                3.0 + 2.0 * 65535.0,
                2.0 + 0.0625 * 8_388_608.0,
                1.0 + 0.03125 * 16_777_215.0,
            ],
        ];
        assert_eq!(out.diag.first, expect);
        let floats: Vec<u8> = expect
            .iter()
            .flatten()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        assert_eq!(out.vertices.as_deref(), Some(&floats[..]));
        assert_eq!(
            out.indices.as_deref(),
            Some(&[2u8, 0, 1, 0, 0, 0][..]),
            "flipped: (2, 1, 0)"
        );
        assert_eq!(
            out.diag.bounds,
            Some(([3.0, 2.0, 1.0], [expect[2][0], expect[2][1], expect[2][2]]))
        );
        let line = vtx_line(&d, &out);
        assert!(line.starts_with("class=vf16/s0x8008/if53 "), "{line}");
        assert!(
            line.contains("flip=1")
                && line.contains("mode=0")
                && line.contains("H0=0xabc0001")
                && line.contains("meshlet_count=1"),
            "{line}"
        );
        // The ranges cover all of it: VB − 32 to the last vertex, IB's header, records, entries and table.
        let mut r = Ranges::default();
        ranges(&d, &read, &mut r).unwrap();
        assert_eq!(r.reads[0], (VB - 32, 32 + 2 * 8 + 8));
        assert_eq!(r.tables, [(IB, 12 + 16)]);
        assert_eq!(r.reads[1], (IB + 28, 4));
        assert_eq!(
            r.reads[2],
            (IB + 28 + 4, 2 * 128),
            "the table to vbase + 127"
        );

        // Refusals: no header before VB, a zero step, an index past the count.
        let read = |va: u64, len: usize| memory.read(va, len);
        let mut missing = Memory::default();
        missing.0.insert(VB, memory.read(VB, 24).unwrap());
        let read_missing = |va: u64, len: usize| missing.read(va, len);
        assert_eq!(
            decode(&d, &read_missing),
            Err(Reject::Unreadable(Part::Header))
        );
        assert_eq!(
            decode(
                &desc(
                    Decode {
                        raw_stride: 0x8000,
                        ..Q16
                    },
                    VB,
                    3,
                    IB,
                    1
                ),
                &read
            ),
            Err(Reject::StrideZero)
        );
        assert_eq!(
            decode(
                &desc(
                    Decode {
                        raw_stride: 0,
                        ..Q16
                    },
                    VB,
                    3,
                    IB,
                    1
                ),
                &read
            ),
            Err(Reject::StrideZero)
        );
        assert_eq!(
            decode(&desc(Q16, VB, 2, IB, 1), &read),
            Err(Reject::IndexOutOfRange {
                triangle: 0,
                index: 2,
                vertex_count: 2
            })
        );
        assert_eq!(
            decode(&desc(Q16, VB, 4, IB, 1), &read),
            Err(Reject::Unreadable(Part::Vertices)),
            "a vertex past the buffer"
        );
        assert_eq!(
            decode(&desc(Q16, VB, u32::MAX, IB, 1), &read),
            Err(Reject::TooLarge(Part::Vertices))
        );
        let reject = decode(&desc(Q16, VB, 2, IB, 1), &read).unwrap_err();
        // The raw words behind the refusal: the header at VB − 32, H0, H1, the
        // triangle's entry and its meshlet record.
        let line = reject_line(&d, &reject, &read);
        let hdr = hex(&header([1.0, 2.0, 3.0], 0, [0.03125, 0.0625, 2.0]));
        assert!(
            line.ends_with(&format!(
                "reject=index_range tri=0 idx=2 vertex_count=2 raw_hdr={hdr} raw_H0=0xabc0001 raw_H1=0x1 \
                 raw_E=0x8080 raw_R0=0x0 raw_R1=0x0 vbase=0"
            )),
            "{line}"
        );
        // A meshlet past the count: entry, no record.
        let mut bad = Memory::default();
        bad.0.insert(IB, stream(&[(0, 0)], 1, &[tri(5, [0, 1, 2])], &[0, 1, 2]));
        let bad_read = |va: u64, len: usize| bad.read(va, len);
        let x = Decode { q16: false, ..Q16 };
        let reject = decode(&desc(x, VB, 3, IB, 1), &bad_read).unwrap_err();
        assert!(matches!(reject, Reject::MeshletOutOfRange { meshlet: 5, .. }), "{reject:?}");
        let line = reject_line(&desc(x, VB, 3, IB, 1), &reject, &bad_read);
        assert!(line.ends_with(&format!(" raw_H0=0xabc0001 raw_H1=0x1 raw_E={:#x}", tri(5, [0, 1, 2]))), "{line}");
    }

    #[test]
    fn typed_geometries_are_checked_not_staged() {
        const VB: u64 = 0x6000_0000;
        const IB: u64 = 0x7000_0000;
        let mut memory = Memory::default();
        memory.0.insert(
            IB,
            [0u16, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect(),
        );
        memory.0.insert(IB + 0x100, words(&[0, 1, 2]));
        let read = |va: u64, len: usize| memory.read(va, len);
        for (indices, index_va, format) in [
            (Indices::U16, IB, dxgi::R16_UINT),
            (Indices::U32, IB + 0x100, dxgi::R32_UINT),
        ] {
            let x = Decode {
                on: true,
                indices,
                raw_stride: 12,
                vertex_format: dxgi::R32G32B32_FLOAT,
                index_format: format,
                ..Decode::default()
            };
            let out = decode(&desc(x, VB, 3, index_va, 1), &read).unwrap();
            assert_eq!((out.vertices, out.indices), (None, None), "{format}");
            assert_eq!(
                decode(&desc(x, VB, 2, index_va, 1), &read),
                Err(Reject::IndexOutOfRange {
                    triangle: 0,
                    index: 2,
                    vertex_count: 2
                }),
                "{format}"
            );
            assert_eq!(
                decode(&desc(x, VB, 3, index_va, 2), &read),
                Err(Reject::Unreadable(Part::Indices)),
                "{format}"
            );
            let mut r = Ranges::default();
            ranges(&desc(x, VB, 3, index_va, 1), &read, &mut r).unwrap();
            assert_eq!(
                r,
                Ranges {
                    tables: vec![],
                    reads: vec![(index_va, 3 * indices.size())]
                }
            );
        }
        // The flag on a typed geometry with nothing left of the step.
        let x = Decode {
            on: true,
            indices: Indices::U16,
            raw_stride: 0x8000,
            ..Decode::default()
        };
        assert_eq!(
            decode(&desc(x, VB, 3, IB, 1), &read),
            Err(Reject::StrideZero)
        );
    }

    #[test]
    fn a_huge_or_not_finite_vertex_is_refused_and_counted() {
        // 0x1_0000 · 100 = 6.5e6: finite, past the bound.
        let big = decode_q16(&header([0.0; 3], 2, [100.0; 3]), &words(&[pack(1, 1, 1), pack(0x1_0000, 0, 0)].concat()), 8, 2);
        assert_eq!(big, Err(Reject::VertexHuge { vertex: 1 }));
        assert_eq!(Reject::VertexHuge { vertex: 1 }.check(), "vertex_huge");
        assert_eq!(Reject::VertexHuge { vertex: 1 }.detail(), "vertex_huge vertex=1");
        // At the bound itself: kept.
        let edge = decode_q16(&header([-1e6, 0.0, 1e6], 2, [0.0; 3]), &words(&pack(1, 1, 1)), 8, 1);
        assert_eq!(edge, Ok(vec![[-1e6, 0.0, 1e6]]));
        assert!(!is_huge([-1e6, 0.0, 1e6]) && is_huge([0.0, -1.5e6, 0.0]));
        let d = desc(Q16, 0x5000_0000, 1, 0, 1);
        let none = |_: u64, _: usize| None;
        let before = counters();
        note_rejected(&d, &Reject::VertexHuge { vertex: 0 }, &none, 0x1000);
        note_rejected(&d, &Reject::VertexNotFinite { vertex: 0 }, &none, 0x1000);
        note_rejected(&d, &Reject::HeaderNotFinite { offset: [f32::NAN; 3], scale: [1.0; 3] }, &none, 0x1000);
        let after = counters();
        assert!(after[3] >= before[3] + 3);
        assert!(after[6] >= before[6] + 2, "nonfinite");
        assert!(after[7] > before[7], "huge");
    }

    #[test]
    fn a_scan_counts_poison_and_boxes_the_finite_positions() {
        let mut scan = VertexScan::default();
        for p in [[1.0, -2.0, 3.0], [f32::NAN, 0.0, 0.0], [-4.0, 5.0, 0.5], [0.0, f32::INFINITY, 0.0], [2e6, 0.0, 0.0]] {
            scan.add(p);
        }
        assert_eq!((scan.n, scan.nonfinite, scan.huge), (5, 2, 1));
        // The huge one is finite: in the box.
        assert_eq!(scan.bounds, Some(([-4.0, -2.0, 0.0], [2e6, 5.0, 3.0])));
        assert!(scan.poisoned());
        let mut clean = VertexScan::default();
        clean.add([1.0; 3]);
        assert!(!clean.poisoned());
        assert_eq!(aabb_text(None), "none");
        assert_eq!(
            poison_line(0xabc00, "vf6/s0xc/if57", &scan),
            "poison dest=0xabc00 class=vf6/s0xc/if57 nonfinite=2/5 huge=1/5 aabb=[-4.0, -2.0, 0.0]..[2000000.0, 5.0, 3.0]"
        );
    }

    #[test]
    fn index_boxes_read_vertices_at_idx_and_at_idx_minus_min() {
        const VB: u64 = 0x6000_0000;
        const IB: u64 = 0x7000_0000;
        // Vertices 0..6 at stride 12: vertex k is (k, 10k, -k).
        let vertices: Vec<f32> = (0..6).flat_map(|k| [k as f32, 10.0 * k as f32, -(k as f32)]).collect();
        let mut memory = Memory::default();
        memory.0.insert(VB, floats(&vertices));
        memory.0.insert(IB, [3u16, 4, 5].iter().flat_map(|i| i.to_le_bytes()).collect());
        let read = |va: u64, len: usize| memory.read(va, len);
        let x = Decode {
            on: true,
            indices: Indices::U16,
            raw_stride: 12,
            vertex_format: dxgi::R32G32B32_FLOAT,
            index_format: dxgi::R16_UINT,
            ..Decode::default()
        };
        let d = desc(x, VB, 3, IB, 1);
        assert_eq!(
            index_boxes(&d, &read),
            " min_idx=3 max_idx=5 aabb_a=[3.0, 30.0, -5.0]..[5.0, 50.0, -3.0] aabb_b=[0.0, 0.0, -2.0]..[2.0, 20.0, -0.0]"
        );
        // Past the vertices: (A) is unreadable, (B) reads from VB.
        memory.0.insert(IB, [30u16, 31, 32].iter().flat_map(|i| i.to_le_bytes()).collect());
        let read = |va: u64, len: usize| memory.read(va, len);
        let line = index_boxes(&d, &read);
        assert!(line.contains("aabb_a=unreadable aabb_b=[0.0, 0.0, -2.0]"), "{line}");
        // No indices: both unreadable; another vertex format: unsupported.
        assert_eq!(index_boxes(&desc(x, VB, 3, IB + 0x100, 1), &read), " aabb_a=unreadable aabb_b=unreadable");
        let half = GeometryDesc { vertex_format: crate::rt::mtl_format::HALF3, ..d };
        assert!(index_boxes(&half, &read).ends_with("aabb_a=unsupported aabb_b=unsupported"));
        // A span past DIAG_READ is not read.
        memory.0.insert(IB, words(&[0, 0x10_0000 * 2, 1]));
        let wide = desc(Decode { indices: Indices::U32, index_format: dxgi::R32_UINT, ..x }, VB, 3, IB, 1);
        let read = |va: u64, len: usize| memory.read(va, len);
        assert!(index_boxes(&wide, &read).ends_with("aabb_a=too_large aabb_b=too_large"));
        // Format 16 through its header: (A) at idx, (B) at idx − min.
        let mut memory = Memory::default();
        let mut bytes = header([0.0; 3], 2, [1.0; 3]).to_vec();
        bytes.extend(words(&[pack(1, 1, 1), pack(2, 2, 2), pack(3, 3, 3)].concat()));
        memory.0.insert(VB - 32, bytes);
        memory.0.insert(IB, [1u16, 2, 2].iter().flat_map(|i| i.to_le_bytes()).collect());
        let read = |va: u64, len: usize| memory.read(va, len);
        let q = desc(Decode { q16: true, raw_stride: 8, vertex_format: dxgi::R32G32_FLOAT, ..x }, VB, 3, IB, 1);
        assert_eq!(
            index_boxes(&q, &read),
            " min_idx=1 max_idx=2 aabb_a=[2.0, 2.0, 2.0]..[3.0, 3.0, 3.0] aabb_b=[1.0, 1.0, 1.0]..[2.0, 2.0, 2.0]"
        );
    }

    #[test]
    fn the_poison_scan_reads_float3_geometry_only() {
        const VB: u64 = 0x6000_0000;
        let mut memory = Memory::default();
        memory.0.insert(VB, floats(&[1.0, 2.0, 3.0, f32::NAN, 0.0, 0.0, 0.0, 3e6, 0.0]));
        let read = |va: u64, len: usize| memory.read(va, len);
        let plain = GeometryDesc {
            vertex_va: VB,
            vertex_stride: 12,
            vertex_count: 3,
            vertex_format: crate::rt::mtl_format::FLOAT3,
            triangle_count: 1,
            ..GeometryDesc::default()
        };
        let scan = poison_scan(&plain, &read).unwrap();
        assert_eq!((scan.n, scan.nonfinite, scan.huge), (3, 1, 1));
        assert_eq!(poison_scan(&GeometryDesc { triangle_count: 0, ..plain }, &read), None, "emptied");
        assert_eq!(poison_scan(&GeometryDesc { vertex_format: crate::rt::mtl_format::HALF3, ..plain }, &read), None);
        assert_eq!(poison_scan(&GeometryDesc { vertex_count: 4, ..plain }, &read), None, "unreadable");
        let q16 = GeometryDesc { xbox: Q16, ..plain };
        assert_eq!(poison_scan(&q16, &read), None, "decoded, not read from the title");
        // A geometry past the cap reads its first POISON_VERTICES.
        memory.0.insert(VB, vec![0; 12 * POISON_VERTICES as usize]);
        let read = |va: u64, len: usize| memory.read(va, len);
        let big = poison_scan(&GeometryDesc { vertex_count: u32::MAX, ..plain }, &read).unwrap();
        assert_eq!((big.n, big.poisoned()), (POISON_VERTICES, false));
    }

    #[test]
    fn staged_vertices_start_at_a_multiple_of_12_and_the_platform() {
        assert_eq!(vertex_align(4), 12);
        assert_eq!(vertex_align(16), 48);
        assert_eq!(vertex_align(256), 768);
        assert_eq!(vertex_align(0), 12);
    }
}
