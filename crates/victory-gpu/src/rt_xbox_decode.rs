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
//! - Indices of every format address `VB + stride·index` (formula A): an
//!   index may be at or past `VertexCount` (the size of the title's pool
//!   bucket, not a bound), so nothing is refused for it
//!   (`rt_decode_past_count`). The vertices the indices name, `0..=max_idx`,
//!   must be readable title memory; format 16 decodes `max_idx + 1` of them
//!   and Metal's vertex window for the others holds `max_idx + 1`.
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
use std::time::Instant;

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
/// The most vertices the poison scan reads of a geometry without indices.
pub const POISON_VERTICES: u32 = 1 << 16;
/// `[vm-rt-vtx] poison` and `refit_blowup` lines per window, each kind its
/// own ([`LineWindow`]): by time, so a slow loading window late in a run
/// still gets lines once the first frames spent a whole-run budget.
const LINES_PER_WINDOW: u32 = 16;
/// `[vm-rt-vtx] poison` lines per bottom level and window: one structure
/// poisoned every frame leaves room for the others.
const POISON_LINES_PER_DEST: u32 = 3;
/// A line window: a second, or with `VICTORY_METAL_CLOCK_DIET=1` (no clock
/// read) this many plan frames.
const LINE_WINDOW_MS: u64 = 1000;
const LINE_WINDOW_FRAMES: u64 = 30;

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

/// `VICTORY_RT_GUARD_BAD_VF6` against the decode switch: `0` off, `1` on,
/// unset or empty follows `decode` (the decoder hands the title's xbox
/// positions to Metal, and bad Float3 positions come with them); `Err`
/// carries a value it does not know.
pub fn guard_mode(value: Option<&str>, decode: bool) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("") => Ok(decode),
        Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(other.to_owned()),
    }
}

/// `VICTORY_RT_GUARD_BAD_VF6`, read once ([`guard_mode`]; a value it does not
/// know: the decode switch, with a warning): every Float3 geometry Metal
/// reads from the title is scanned at its build ([`poison_scan`]), and one
/// whose used vertices hold a NaN, infinite or huge position is built empty
/// (`rt_guard_bad_vf6`).
pub fn guard_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let decode = enabled();
        let value = victory_flags::flag_var!("VICTORY_RT_GUARD_BAD_VF6");
        guard_mode(value.as_deref(), decode).unwrap_or_else(|value| {
            tracing::warn!(
                value,
                decode,
                "VICTORY_RT_GUARD_BAD_VF6 not understood (0, 1): follows VICTORY_RT_XBOX_DECODE"
            );
            decode
        })
    })
}

/// Which bottom-level updates `VICTORY_RT_REFIT_AS_REBUILD` builds afresh
/// instead of refitting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RefitAsRebuild {
    /// Refits stay refits.
    #[default]
    Off,
    /// Every bottom-level refit is a build.
    All,
    /// The refits of a bottom level with a Float3 (format 6) geometry.
    Vf6,
}

impl RefitAsRebuild {
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim) {
            None | Some("" | "0") => Ok(Self::Off),
            Some("1") => Ok(Self::All),
            Some("vf6") => Ok(Self::Vf6),
            Some(other) => Err(other.to_owned()),
        }
    }

    /// Whether an update of `raw` is built afresh.
    pub fn rebuilds(self, raw: &[crate::rt::Geometry]) -> bool {
        match self {
            Self::Off => false,
            Self::All => true,
            Self::Vf6 => raw.iter().any(|g| {
                matches!(&g.shape, crate::rt::Shape::Triangles(t) if t.vertex_format == crate::rt::dxgi::R32G32B32_FLOAT)
            }),
        }
    }
}

/// `VICTORY_RT_REFIT_AS_REBUILD` (`0`, `1` every refit, `vf6`), read once
/// (a value it does not know: off, with a warning).
pub fn refit_as_rebuild() -> RefitAsRebuild {
    static MODE: OnceLock<RefitAsRebuild> = OnceLock::new();
    *MODE.get_or_init(|| {
        RefitAsRebuild::parse(victory_flags::flag_var!("VICTORY_RT_REFIT_AS_REBUILD").as_deref()).unwrap_or_else(|value| {
            tracing::warn!(value, "VICTORY_RT_REFIT_AS_REBUILD not understood (0, 1, vf6): off");
            RefitAsRebuild::Off
        })
    })
}

/// `desc` (classified by [`GeometryDesc::classify_xbox`], format 53 at
/// `IB & !3` as `LoadTriangles` reads it) for a build that is an update
/// (`update`): `ReloadTriangles` reads format 53's stream from `IB` as
/// given, so an unaligned one is taken there. Anything else as it was.
pub fn for_build(mut desc: GeometryDesc, geometry: &crate::rt::Geometry, update: bool) -> GeometryDesc {
    if let crate::rt::Shape::Triangles(t) = &geometry.shape
        && update
        && desc.xbox.meshlet()
        && desc.triangle_count != 0
    {
        desc.index_va = t.index_va;
    }
    desc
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
/// vertex numbers (`flip`: `(i2, i1, i0)`). Reads the header, the meshlet
/// records, the triangle entries and the table up to the largest position
/// used.
pub fn meshlet_indices(
    read: &Read,
    ib: u64,
    triangles: u32,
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
        if flip {
            tri.swap(0, 2);
        }
        out.push(tri);
    }
    Ok((out, info))
}

/// Typed indices (`size` 2 or 4 bytes each) as numbers.
pub fn parse_indices(bytes: &[u8], size: u64) -> Vec<u32> {
    match size {
        2 => bytes.chunks_exact(2).map(|c| u32::from(u16::from_le_bytes([c[0], c[1]]))).collect(),
        4 => bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes"))).collect(),
        _ => Vec::new(),
    }
}

/// The largest of typed indices (`None` for none).
pub fn index_max(bytes: &[u8], size: u64) -> Option<u32> {
    parse_indices(bytes, size).into_iter().max()
}

/// The vertices formula A reads for indices up to `max_idx`: `max_idx + 1`
/// (`None` past `u32`).
pub fn used_vertices(max_idx: u32) -> Option<u32> {
    max_idx.checked_add(1)
}

/// The largest index `desc`'s triangles name, read from title memory
/// (format 53 expanded, typed ones as they are); `Ok(None)` without
/// indices.
pub fn indices_max(desc: &GeometryDesc, read: &Read) -> Result<Option<u32>, Reject> {
    let x = &desc.xbox;
    match x.indices {
        Indices::None => Ok(None),
        Indices::Meshlet => {
            let (triangles, _) = meshlet_indices(read, desc.index_va, desc.triangle_count, false)?;
            Ok(triangles.iter().flatten().max().map(|&i| u32::from(i)))
        }
        typed @ (Indices::U16 | Indices::U32) => {
            let size = typed.size();
            let bytes = read_part(read, desc.index_va, u64::from(desc.triangle_count) * 3 * size, Part::Indices)?;
            Ok(index_max(&bytes, size))
        }
    }
}

/// At recording: how many vertices Metal's window of `desc` must hold
/// when the decoder is on for it and Metal reads its vertices from the
/// title (not format 16) through indices: `max_idx + 1` of the indices as
/// they are now. `None`: as the descriptor says (`VertexCount`).
pub fn window_vertices(desc: &GeometryDesc, read: &Read) -> Option<u32> {
    let x = &desc.xbox;
    if !x.on || x.q16 || x.indices == Indices::None || desc.triangle_count == 0 {
        return None;
    }
    used_vertices(indices_max(desc, read).ok()??)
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
    /// With indices: `max_idx + 1`, the vertices formula A reads (decoded
    /// for format 16, Metal's vertex window otherwise).
    pub used: Option<u32>,
    /// An index at or past `VertexCount` (`rt_decode_past_count`).
    pub past: bool,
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
/// through `read`. The indices first: their largest says how many vertices
/// are read (formula A, `VB + stride·index`).
pub fn decode(desc: &GeometryDesc, read: &Read) -> Result<Decoded, Reject> {
    let x = &desc.xbox;
    let stride = x.stride();
    if (x.q16 || x.meshlet() || x.raw_stride != 0) && stride == 0 {
        return Err(Reject::StrideZero);
    }
    let mut out = Decoded::default();
    let max_idx = match x.indices {
        Indices::None => None,
        Indices::Meshlet => {
            let (triangles, info) = meshlet_indices(read, desc.index_va, desc.triangle_count, x.flip())?;
            out.diag.triangles = triangles.iter().take(2).copied().collect();
            out.diag.meshlet = Some(info);
            out.indices = Some(triangles.iter().flatten().flat_map(|i| i.to_le_bytes()).collect());
            triangles.iter().flatten().max().map(|&i| u32::from(i))
        }
        typed @ (Indices::U16 | Indices::U32) => {
            let size = typed.size();
            let bytes = read_part(read, desc.index_va, u64::from(desc.triangle_count) * 3 * size, Part::Indices)?;
            index_max(&bytes, size)
        }
    };
    let used = match max_idx {
        Some(max) => used_vertices(max).ok_or(Reject::TooLarge(Part::Vertices))?,
        None => desc.vertex_count,
    };
    out.used = max_idx.map(|_| used);
    out.past = max_idx.is_some_and(|max| max >= desc.vertex_count);
    if x.q16 {
        let header_va = desc
            .vertex_va
            .checked_sub(Q16_HEADER_BYTES)
            .ok_or(Reject::Unreadable(Part::Header))?;
        let header: [u8; Q16_HEADER_BYTES as usize] =
            read_part(read, header_va, Q16_HEADER_BYTES, Part::Header)?
                .try_into()
                .map_err(|_| Reject::Unreadable(Part::Header))?;
        let span = q16_span(stride, used).ok_or(Reject::TooLarge(Part::Vertices))?;
        if u64::from(used) * FLOAT3_BYTES > MAX_READ {
            return Err(Reject::TooLarge(Part::Vertices));
        }
        let data = read_part(read, desc.vertex_va, span, Part::Vertices)?;
        let positions = decode_q16(&header, &data, stride, used)?;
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
    } else if max_idx.is_some() {
        // Metal reads these from the title: committed memory through the
        // largest index's vertex.
        let span = desc.vertex_bytes_for(used).ok_or(Reject::TooLarge(Part::Vertices))?;
        read_part(read, desc.vertex_va, span, Part::Vertices)?;
    }
    Ok(out)
}

/// What [`decode`] reads of title memory, as `(va, len)`: `tables`, whose
/// contents say where the rest is, and `reads`. The indices are tables
/// (format 53's header, meshlet records, entries and table up to the
/// largest `vbase + 127`, a superset of what the decode reads; a typed
/// index buffer): their largest index says how far the vertices are read
/// (formula A), `VB − 32` through vertex `max_idx`'s 8 bytes for format 16,
/// `VB` through its position for the others. Without indices, or with
/// indices that cannot be read (the decode refuses those before reading a
/// vertex), the vertices to `VertexCount`. `None` when a header or record
/// range is unreadable or a size overflows: the read set is then unknown.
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
            into.tables
                .push((ib.checked_add(base)?, u64::from(desc.triangle_count) * 4));
            into.tables.push((
                ib.checked_add(base + 4 * u64::from(h1))?,
                2 * (u64::from(top) + 1),
            ));
        }
        typed @ (Indices::U16 | Indices::U32) => {
            into.tables.push((
                desc.index_va,
                u64::from(desc.triangle_count) * 3 * typed.size(),
            ));
        }
    }
    let max_idx = indices_max(desc, read).ok().flatten();
    let used = max_idx.and_then(used_vertices).unwrap_or(desc.vertex_count);
    if x.q16 {
        let span = q16_span(x.stride(), used)?;
        into.reads.push((
            desc.vertex_va.checked_sub(Q16_HEADER_BYTES)?,
            Q16_HEADER_BYTES.checked_add(span)?,
        ));
    } else if max_idx.is_some() {
        into.reads.push((desc.vertex_va, desc.vertex_bytes_for(used)?));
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
static DECODE_PAST: AtomicU64 = AtomicU64::new(0);
static GUARD_BAD_VF6: AtomicU64 = AtomicU64::new(0);
static BAD_REFS: AtomicU64 = AtomicU64::new(0);
/// [`BAD_REFS`] since the frame profile last took it.
static BAD_REFS_FRAME: AtomicU64 = AtomicU64::new(0);
static REFIT_REBUILDS: AtomicU64 = AtomicU64::new(0);
static REFIT_BLOWUP: AtomicU64 = AtomicU64::new(0);
/// The frame whose run plans now: the `[vm-rt-vtx]` lines name it.
static PLAN_FRAME: AtomicU64 = AtomicU64::new(0);

/// A refit's used-vertex box past this many times its build's (diagonal):
/// `rt_refit_blowup`.
pub const REFIT_BLOWUP_FACTOR: f32 = 4.0;

/// A used-vertex box: low and high corner.
pub type Aabb = ([f32; 3], [f32; 3]);

/// The frame a run plans for, before its plan.
pub fn set_plan_frame(frame: u64) {
    PLAN_FRAME.store(frame, Ordering::Relaxed);
}

/// A bottom-level update `VICTORY_RT_REFIT_AS_REBUILD` built afresh.
pub fn note_refit_rebuild() {
    REFIT_REBUILDS.fetch_add(1, Ordering::Relaxed);
}

/// `(rt_refit_rebuilds, rt_refit_blowup)`, lifetime.
pub fn refit_counters() -> [u64; 2] {
    [&REFIT_REBUILDS, &REFIT_BLOWUP].map(|c| c.load(Ordering::Relaxed))
}

fn diagonal((lo, hi): Aabb) -> f32 {
    (0..3).map(|k| (hi[k] - lo[k]) * (hi[k] - lo[k])).sum::<f32>().sqrt()
}

/// A box as the bits of its six floats (a registry entry keeps it, `Eq`).
pub fn box_bits((lo, hi): Aabb) -> [u32; 6] {
    [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]].map(f32::to_bits)
}

fn box_of(bits: [u32; 6]) -> Aabb {
    let f = bits.map(f32::from_bits);
    ([f[0], f[1], f[2]], [f[3], f[4], f[5]])
}

/// Whether one of a build's boxes is a single point (vertices the GPU had
/// not written when the plan read them): no size to compare a refit with.
pub fn flat(boxes: &[(usize, Aabb)]) -> bool {
    boxes.iter().any(|&(_, b)| diagonal(b) == 0.0)
}

/// What a refit's used-vertex boxes came to against its build's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Growth {
    /// The largest geometry's diagonal against its build's, ×100 (0: none
    /// compared).
    pub ratio: u32,
    /// A geometry past [`REFIT_BLOWUP_FACTOR`] times its build's.
    pub blown: bool,
}

/// Under the probe: a refit of the bottom level at `dest` from `source`,
/// whose last full build had the boxes `built` ([`box_bits`], by geometry
/// index), now with the used-vertex boxes `boxes`. Each geometry past
/// [`REFIT_BLOWUP_FACTOR`] times its build's counts `rt_refit_blowup` (each
/// refit again, not once per geometry) and logs a `[vm-rt-vtx]
/// refit_blowup` line ([`LINES_PER_WINDOW`] a window). A build box of one
/// point is not compared ([`flat`]).
pub fn refit_growth(dest: u64, source: u64, built: &[(usize, [u32; 6])], boxes: &[(usize, Aabb)]) -> Growth {
    static LINES: Mutex<LineWindow> = Mutex::new(LineWindow::new());
    let mut growth = Growth::default();
    for &(index, now) in boxes {
        let Some(&(_, then)) = built.iter().find(|(i, _)| *i == index) else { continue };
        let then = box_of(then);
        let (was, is) = (diagonal(then), diagonal(now));
        if was <= 0.0 || !was.is_finite() {
            continue;
        }
        // A refit box whose diagonal overflows (finite vertices near
        // f32::MAX, as the poison lines show) is infinite, never NaN: the
        // largest blow-up. `as` saturates: it and any huge ratio read
        // u32::MAX.
        growth.ratio = growth.ratio.max((is / was * 100.0) as u32);
        if is > was * REFIT_BLOWUP_FACTOR {
            growth.blown = true;
            REFIT_BLOWUP.fetch_add(1, Ordering::Relaxed);
            if let Some(dropped) = LINES.lock().unwrap_or_else(PoisonError::into_inner).take(line_window(), None) {
                tracing::info!(
                    "[vm-rt-vtx] refit_blowup frame={} dest={dest:#x} source={source:#x} geometry={index} diag={was}->{is} build={} refit={} dropped={dropped}",
                    PLAN_FRAME.load(Ordering::Relaxed),
                    aabb_text(Some(then)),
                    aabb_text(Some(now)),
                );
            }
        }
    }
    growth
}

/// The window a `[vm-rt-vtx]` line falls in: seconds since the first line,
/// or with the clock diet [`LINE_WINDOW_FRAMES`] plan frames.
fn line_window() -> u64 {
    static EPOCH: OnceLock<Option<Instant>> = OnceLock::new();
    match EPOCH.get_or_init(|| crate::clock_diet::start(true)) {
        Some(epoch) => epoch.elapsed().as_millis() as u64 / LINE_WINDOW_MS,
        None => PLAN_FRAME.load(Ordering::Relaxed) / LINE_WINDOW_FRAMES,
    }
}

/// How many `[vm-rt-vtx]` lines of one kind a window gives: at most
/// [`LINES_PER_WINDOW`], and [`POISON_LINES_PER_DEST`] about one bottom
/// level. What it holds back is counted for the next line it gives.
#[derive(Debug)]
struct LineWindow {
    window: Option<u64>,
    lines: u32,
    per_dest: Option<HashMap<u64, u32>>,
    dropped: u64,
}

impl LineWindow {
    const fn new() -> Self {
        Self { window: None, lines: 0, per_dest: None, dropped: 0 }
    }

    /// A line in `window`, about the bottom level `dest` if any: `Some`
    /// (the lines held back since the last one given) when it is given.
    fn take(&mut self, window: u64, dest: Option<u64>) -> Option<u64> {
        if self.window != Some(window) {
            self.window = Some(window);
            self.lines = 0;
            self.per_dest = None;
        }
        let per_dest = self.per_dest.get_or_insert_default();
        let held = dest.map_or(0, |d| per_dest.get(&d).copied().unwrap_or(0));
        if self.lines >= LINES_PER_WINDOW || held >= POISON_LINES_PER_DEST {
            self.dropped += 1;
            return None;
        }
        self.lines += 1;
        if let Some(d) = dest {
            per_dest.insert(d, held + 1);
        }
        Some(std::mem::take(&mut self.dropped))
    }
}

/// `(rt_q16_geoms, rt_meshlet_idx_geoms, rt_flip_geoms, rt_decode_rejected,
/// rt_decode_us, rt_decode_tris, rt_decode_nonfinite, rt_decode_huge,
/// rt_decode_past_count, rt_guard_bad_vf6, rt_blas_bad_refs)`, lifetime;
/// refits count every frame. `nonfinite` counts the refusals
/// `header_not_finite` and `vertex_not_finite`, `huge` `vertex_huge`;
/// `past_count` the decoded geometries with `max_idx >= VertexCount`;
/// `guard_bad_vf6` the geometries `VICTORY_RT_GUARD_BAD_VF6` built empty;
/// `blas_bad_refs` the bottom-level builds with a poisoned Float3 geometry
/// ([`note_bad_ref`]).
pub fn counters() -> [u64; 11] {
    [
        &Q16_GEOMS,
        &MESHLET_IDX_GEOMS,
        &FLIP_GEOMS,
        &DECODE_REJECTED,
        &DECODE_US,
        &DECODE_TRIS,
        &DECODE_NONFINITE,
        &DECODE_HUGE,
        &DECODE_PAST,
        &GUARD_BAD_VF6,
        &BAD_REFS,
    ]
    .map(|c| c.load(Ordering::Relaxed))
}

/// A bottom level built or updated with a Float3 geometry whose used
/// vertices are poisoned (counted only while a scan runs: the probe or
/// `VICTORY_RT_GUARD_BAD_VF6`).
pub fn note_bad_ref() {
    BAD_REFS.fetch_add(1, Ordering::Relaxed);
    BAD_REFS_FRAME.fetch_add(1, Ordering::Relaxed);
}

/// The bad refs since the last take: the frame profile's `rt_blas_bad_refs`.
pub fn take_bad_refs() -> u64 {
    BAD_REFS_FRAME.swap(0, Ordering::Relaxed)
}

/// A geometry `VICTORY_RT_GUARD_BAD_VF6` built empty.
pub fn note_guarded() {
    GUARD_BAD_VF6.fetch_add(1, Ordering::Relaxed);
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
        Reject::MeshletOutOfRange { triangle, .. } => triangle,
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

/// Counts a geometry the plan decoded and logs the first of its class; a
/// geometry with an index past `VertexCount` also gives a `past` line, the
/// first of its class, with the boxes of both vertex readings
/// ([`index_boxes`], typed indices).
pub fn note_decoded(desc: &GeometryDesc, decoded: &Decoded, read: &Read) {
    let x = &desc.xbox;
    Q16_GEOMS.fetch_add(u64::from(x.q16), Ordering::Relaxed);
    MESHLET_IDX_GEOMS.fetch_add(u64::from(x.meshlet()), Ordering::Relaxed);
    FLIP_GEOMS.fetch_add(u64::from(x.flip()), Ordering::Relaxed);
    DECODE_PAST.fetch_add(u64::from(decoded.past), Ordering::Relaxed);
    if due(class(x)) {
        tracing::info!("[vm-rt-vtx] {}", vtx_line(desc, decoded));
    }
    if decoded.past && due(format!("{} past", class(x))) {
        let boxes = if matches!(x.indices, Indices::U16 | Indices::U32) { index_boxes(desc, read) } else { String::new() };
        tracing::info!(
            "[vm-rt-vtx] past class={} vb={:#x} vertex_count={} used={}{boxes}",
            class(x),
            desc.vertex_va,
            desc.vertex_count,
            decoded.used.unwrap_or(0)
        );
    }
}

/// Counts a geometry the plan refused for the bottom level at `dest` and
/// logs the first of its class and check.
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
        tracing::info!("[vm-rt-vtx] {} dest={dest:#x}", reject_line(desc, reject, read));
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
    // Stride 0 names one vertex `count` times: no bound on the copies.
    if stride == 0 {
        return Err("unsupported");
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
/// `past` line: (A) `VB + idx·stride`, as Metal reads them, and (B)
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

/// `VICTORY_RT_GPU_PROBE` and `VICTORY_RT_GUARD_BAD_VF6`: the vertices a
/// Float3 geometry Metal reads from the title (format 6, not decoded and
/// not empty) is built from, each once: those its indices name (format 53's
/// from `staged`, the decoded triangles; typed ones read from the title),
/// or without indices the first [`POISON_VERTICES`]. Index and vertex reads
/// within [`DIAG_READ`]; `None` for any other geometry, a span past that or
/// an unreadable one.
pub fn poison_scan(desc: &GeometryDesc, read: &Read, staged: Option<&[u8]>) -> Option<VertexScan> {
    if desc.xbox.q16 || desc.triangle_count == 0 || desc.vertex_format != crate::rt::mtl_format::FLOAT3 {
        return None;
    }
    let indices = if desc.xbox.meshlet() {
        Some(parse_indices(staged?, 2))
    } else {
        let size = match desc.index_type {
            0 => 0,
            1 => 2,
            _ => 4,
        };
        if size == 0 {
            None
        } else {
            let len = u64::from(desc.triangle_count) * 3 * size;
            if len > DIAG_READ {
                return None;
            }
            Some(parse_indices(&read_part(read, desc.index_va, len, Part::Indices).ok()?, size))
        }
    };
    scan_used(desc, read, indices.as_deref())
}

/// [`poison_scan`] over `indices` (each vertex once), or without them the
/// first [`POISON_VERTICES`] within [`DIAG_READ`].
pub fn scan_used(desc: &GeometryDesc, read: &Read, indices: Option<&[u32]>) -> Option<VertexScan> {
    let mut scan = VertexScan::default();
    let Some(indices) = indices else {
        let stride = u64::from(desc.vertex_stride).max(1);
        let fit = (DIAG_READ - FLOAT3_BYTES) / stride + 1;
        let count = desc.vertex_count.min(POISON_VERTICES).min(u32::try_from(fit).unwrap_or(u32::MAX));
        read_positions(desc, read, 0, count).ok()?.into_iter().for_each(|p| scan.add(p));
        return Some(scan);
    };
    let (Some(&min), Some(&max)) = (indices.iter().min(), indices.iter().max()) else {
        return Some(scan);
    };
    let count = (max - min).checked_add(1)?;
    let positions = read_positions(desc, read, min, count).ok()?;
    let mut seen = vec![false; positions.len()];
    for &i in indices {
        let k = (i - min) as usize;
        if !std::mem::replace(&mut seen[k], true) {
            scan.add(positions[k]);
        }
    }
    Some(scan)
}

/// One `[vm-rt-vtx] poison` line (without the tag): of the `n` used
/// vertices, the NaN or infinite and the huge ones.
pub fn poison_line(dest: u64, class: &str, scan: &VertexScan) -> String {
    format!(
        "poison dest={dest:#x} class={class} nonfinite_used={}/{n} huge_used={}/{n} aabb={}",
        scan.nonfinite,
        scan.huge,
        aabb_text(scan.bounds),
        n = scan.n
    )
}

/// Logs a poisoned scan of a geometry of the bottom level at `dest`, at
/// most [`POISON_LINES_PER_DEST`] lines a bottom level and
/// [`LINES_PER_WINDOW`] in all a window ([`LineWindow`]).
pub fn note_poison(dest: u64, class: &str, scan: &VertexScan) {
    static LINES: Mutex<LineWindow> = Mutex::new(LineWindow::new());
    let Some(dropped) = LINES.lock().unwrap_or_else(PoisonError::into_inner).take(line_window(), Some(dest)) else { return };
    tracing::info!(
        "[vm-rt-vtx] {} frame={} dropped={dropped}",
        poison_line(dest, class, scan),
        PLAN_FRAME.load(Ordering::Relaxed)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_follows_decode_unless_set() {
        assert_eq!(guard_mode(None, true), Ok(true));
        assert_eq!(guard_mode(Some(" "), true), Ok(true));
        assert_eq!(guard_mode(None, false), Ok(false));
        assert_eq!(guard_mode(Some("0"), true), Ok(false));
        assert_eq!(guard_mode(Some("1"), false), Ok(true));
        assert_eq!(guard_mode(Some("1"), true), Ok(true));
        assert!(guard_mode(Some("yes"), true).is_err());
    }

    #[test]
    fn refit_as_rebuild_parses_and_picks_float3() {
        assert_eq!(RefitAsRebuild::parse(None), Ok(RefitAsRebuild::Off));
        assert_eq!(RefitAsRebuild::parse(Some("0")), Ok(RefitAsRebuild::Off));
        assert_eq!(RefitAsRebuild::parse(Some("1")), Ok(RefitAsRebuild::All));
        assert_eq!(RefitAsRebuild::parse(Some(" vf6 ")), Ok(RefitAsRebuild::Vf6));
        assert!(RefitAsRebuild::parse(Some("2")).is_err());
        let tri = |vertex_format| crate::rt::Geometry {
            flags: 0,
            shape: crate::rt::Shape::Triangles(crate::rt::Triangles { vertex_format, ..Default::default() }),
        };
        assert!(RefitAsRebuild::Vf6.rebuilds(&[tri(16), tri(dxgi::R32G32B32_FLOAT)]));
        assert!(!RefitAsRebuild::Vf6.rebuilds(&[tri(16)]));
        assert!(RefitAsRebuild::All.rebuilds(&[tri(16)]));
        assert!(!RefitAsRebuild::Off.rebuilds(&[tri(dxgi::R32G32B32_FLOAT)]));
    }

    /// A refit's box past four times its build's counts, with the ratio;
    /// one within it, a flat build box and a geometry the build had no box
    /// for do not.
    #[test]
    fn refit_growth_counts_a_refit_blowup() {
        let dest = 0xdead_0000;
        let unit = ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
        let built = [(0, box_bits(unit)), (2, box_bits(([1.0; 3], [1.0; 3])))];
        let before = refit_counters()[1];
        let g = refit_growth(dest, dest, &built, &[(0, ([0.0; 3], [2.0, 2.0, 2.0]))]);
        assert_eq!(g, Growth { ratio: 200, blown: false });
        assert_eq!(refit_counters()[1], before);
        let g = refit_growth(dest, dest, &built, &[(0, ([-10.0; 3], [10.0; 3])), (1, unit), (2, unit)]);
        assert_eq!(g, Growth { ratio: 2000, blown: true });
        assert_eq!(refit_counters()[1], before + 1);
        // Vertices near f32::MAX: the diagonal overflows, the refit is blown.
        let g = refit_growth(dest, dest, &built, &[(0, ([-3.0e38; 3], [3.0e38; 3]))]);
        assert_eq!(g, Growth { ratio: u32::MAX, blown: true });
        assert_eq!(refit_counters()[1], before + 2);
        assert!(flat(&[(0, unit), (1, ([3.0; 3], [3.0; 3]))]));
        assert!(!flat(&[(0, unit)]));
        assert_eq!(box_of(box_bits(unit)), unit);
    }

    /// A window gives [`LINES_PER_WINDOW`] lines, [`POISON_LINES_PER_DEST`]
    /// about one bottom level; the next window gives them again and its
    /// first line carries what the last held back.
    #[test]
    fn line_window_caps_each_window() {
        let mut w = LineWindow::new();
        let given = (0..3 + POISON_LINES_PER_DEST).filter(|_| w.take(7, Some(0xa)).is_some()).count() as u32;
        assert_eq!(given, POISON_LINES_PER_DEST, "per bottom level");
        let given = (0..2 * LINES_PER_WINDOW as u64).filter(|&d| w.take(7, Some(0x100 + d)).is_some()).count() as u32;
        assert_eq!(given, LINES_PER_WINDOW - POISON_LINES_PER_DEST, "per window");
        assert_eq!(w.take(7, None), None);
        // Held back since the last line given: the second loop's rest and the last.
        let held = 2 * LINES_PER_WINDOW - (LINES_PER_WINDOW - POISON_LINES_PER_DEST) + 1;
        assert_eq!(w.take(8, Some(0xa)), Some(u64::from(held)), "a new window, with the count held back");
        assert_eq!(w.take(8, Some(0xa)), Some(0));
    }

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
        let (out, info) = meshlet_indices(&read, IB, 2, false).unwrap();
        assert_eq!(out, [[7, 8, 9], [9, 10, 12]]);
        assert_eq!((info.meshlet_count, info.h1), (2, 2));
        let (out, _) = meshlet_indices(&read, IB, 2, true).unwrap();
        assert_eq!(out, [[9, 8, 7], [12, 10, 9]], "0x8000: (i2, i1, i0)");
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
            meshlet_indices(&read, IB, 3, false),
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
            meshlet_indices(&read, IB, 2, false),
            Err(Reject::Unreadable(Part::Table))
        );
        // Entries past the buffer.
        assert_eq!(
            meshlet_indices(&read, IB, 1000, false),
            Err(Reject::Unreadable(Part::Entries))
        );
        // No header at all.
        assert_eq!(
            meshlet_indices(&read, 0x9000, 1, false),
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
            meshlet_indices(&read, IB, 1, false).unwrap().0,
            [[3, 4, 5]]
        );
    }

    #[test]
    fn typed_indices_parse_and_give_their_largest() {
        let u16s: Vec<u8> = [0u16, 1, 2, 2, 1, 3].iter().flat_map(|i| i.to_le_bytes()).collect();
        assert_eq!(parse_indices(&u16s, 2), [0, 1, 2, 2, 1, 3]);
        assert_eq!(index_max(&u16s, 2), Some(3));
        let u32s = words(&[0, 1, 2, 0x1_0000, 1, 2]);
        assert_eq!(index_max(&u32s, 4), Some(0x1_0000));
        assert_eq!(index_max(&[], 2), None);
        assert_eq!(used_vertices(2047), Some(2048));
        assert_eq!(used_vertices(u32::MAX), None);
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
        assert_eq!(r.reads, [(VB - 32, 32 + 2 * 8 + 8)], "through vertex max_idx = 2");
        assert_eq!(
            r.tables,
            [(IB, 12 + 16), (IB + 28, 4), (IB + 28 + 4, 2 * 128)],
            "header and records, entries, the table to vbase + 127: they say how far the vertices go"
        );

        // Refusals: no header before VB, a zero step, an index past the count.
        let read = |va: u64, len: usize| memory.read(va, len);
        let mut missing = Memory::default();
        missing.0.insert(VB, memory.read(VB, 24).unwrap());
        missing.0.insert(IB, memory.read(IB, 12 + 16 + 4 + 6).unwrap());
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
        // Formula A: an index past VertexCount reads VB + stride·index; the
        // decode takes max_idx + 1 vertices whatever the count says.
        let past = decode(&desc(Q16, VB, 2, IB, 1), &read).unwrap();
        assert_eq!((past.used, past.past), (Some(3), true));
        assert_eq!(past.vertices, out.vertices, "the same three vertices");
        let under = decode(&desc(Q16, VB, u32::MAX, IB, 1), &read).unwrap();
        assert_eq!((under.used, under.past, under.vertices.map(|v| v.len())), (Some(3), false, Some(36)), "max_idx + 1, not VertexCount");
        assert_eq!((out.used, out.past), (Some(3), false));
        // An index past what is readable: refused.
        memory.0.insert(IB, stream(&[(0, 0)], 1, &[tri(0, [0, 1, 2])], &[0, 1, 3]));
        let read = |va: u64, len: usize| memory.read(va, len);
        assert_eq!(decode(&desc(Q16, VB, 4, IB, 1), &read), Err(Reject::Unreadable(Part::Vertices)), "a vertex past the buffer");
        let reject = decode(&desc(Q16, VB, 4, IB, 1), &read).unwrap_err();
        // The raw words behind the refusal: the header at VB − 32, H0, H1.
        let line = reject_line(&d, &reject, &read);
        let hdr = hex(&header([1.0, 2.0, 3.0], 0, [0.03125, 0.0625, 2.0]));
        assert!(line.ends_with(&format!("reject=unreadable:vertices raw_hdr={hdr} raw_H0=0xabc0001 raw_H1=0x1")), "{line}");
        // The read set reaches vertex max_idx = 3 (32 + 3·8 + 8).
        let mut r = Ranges::default();
        ranges(&desc(Q16, VB, 2, IB, 1), &read, &mut r).unwrap();
        assert_eq!(r.reads, [(VB - 32, 32 + 3 * 8 + 8)]);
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
        memory.0.insert(VB, vec![0; 3 * 12]);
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
            assert_eq!((out.vertices, out.indices, out.used, out.past), (None, None, Some(3), false), "{format}");
            // Formula A: index 2 of a VertexCount of 2 is kept, its vertex readable.
            let past = decode(&desc(x, VB, 2, index_va, 1), &read).unwrap();
            assert_eq!((past.used, past.past), (Some(3), true), "{format}");
            // A vertex the indices name past what is readable: refused.
            assert_eq!(
                decode(&desc(x, VB + 12, 2, index_va, 1), &read),
                Err(Reject::Unreadable(Part::Vertices)),
                "{format}"
            );
            assert_eq!(window_vertices(&desc(x, VB, 2, index_va, 1), &read), Some(3), "{format}");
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
                    tables: vec![(index_va, 3 * indices.size())],
                    reads: vec![(VB, 2 * 12 + 12)]
                },
                "the indices as a table, the vertices through max_idx"
            );
            // Past VertexCount: the read set follows max_idx, not the count.
            let mut r = Ranges::default();
            ranges(&desc(x, VB, 1, index_va, 1), &read, &mut r).unwrap();
            assert_eq!(r.reads, [(VB, 2 * 12 + 12)], "{format}");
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
            "poison dest=0xabc00 class=vf6/s0xc/if57 nonfinite_used=2/5 huge_used=1/5 aabb=[-4.0, -2.0, 0.0]..[2000000.0, 5.0, 3.0]"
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
        let scan = poison_scan(&plain, &read, None).unwrap();
        assert_eq!((scan.n, scan.nonfinite, scan.huge), (3, 1, 1));
        assert_eq!(poison_scan(&GeometryDesc { triangle_count: 0, ..plain }, &read, None), None, "emptied");
        assert_eq!(poison_scan(&GeometryDesc { vertex_format: crate::rt::mtl_format::HALF3, ..plain }, &read, None), None);
        assert_eq!(poison_scan(&GeometryDesc { vertex_count: 4, ..plain }, &read, None), None, "unreadable");
        let q16 = GeometryDesc { xbox: Q16, ..plain };
        assert_eq!(poison_scan(&q16, &read, None), None, "decoded, not read from the title");
        // A geometry past the cap reads its first POISON_VERTICES.
        memory.0.insert(VB, vec![0; 12 * POISON_VERTICES as usize]);
        let read = |va: u64, len: usize| memory.read(va, len);
        let big = poison_scan(&GeometryDesc { vertex_count: u32::MAX, ..plain }, &read, None).unwrap();
        assert_eq!((big.n, big.poisoned()), (POISON_VERTICES, false));
    }

    /// With indices only the vertices they name count, each once: garbage
    /// in a vertex no triangle uses is not poison, a used one is, past
    /// `VertexCount` too (formula A).
    #[test]
    fn the_poison_scan_counts_used_vertices_only() {
        const VB: u64 = 0x6000_0000;
        const IB: u64 = 0x7000_0000;
        // Vertex 1 is pool garbage (−1.7e38), vertex 3 NaN, 0, 2, 4 clean.
        let mut memory = Memory::default();
        memory.0.insert(VB, floats(&[0.0, 0.0, 0.0, -1.7e38, 1.0, 1.0, 1.0, 2.0, 3.0, f32::NAN, 0.0, 0.0, 4.0, 4.0, 4.0]));
        let u16s = |i: &[u16]| -> Vec<u8> { i.iter().flat_map(|i| i.to_le_bytes()).collect() };
        memory.0.insert(IB, u16s(&[0, 2, 4, 4, 2, 0]));
        let read = |va: u64, len: usize| memory.read(va, len);
        let indexed = GeometryDesc {
            vertex_va: VB,
            vertex_stride: 12,
            vertex_count: 3,
            vertex_format: crate::rt::mtl_format::FLOAT3,
            index_va: IB,
            index_type: 1,
            triangle_count: 2,
            ..GeometryDesc::default()
        };
        let clean = poison_scan(&indexed, &read, None).unwrap();
        assert_eq!((clean.n, clean.nonfinite, clean.huge, clean.poisoned()), (3, 0, 0, false), "1 and 3 unused");
        memory.0.insert(IB, u16s(&[0, 1, 2, 2, 3, 4]));
        let read = |va: u64, len: usize| memory.read(va, len);
        let bad = poison_scan(&indexed, &read, None).unwrap();
        assert_eq!((bad.n, bad.nonfinite, bad.huge), (5, 1, 1));
        assert!(poison_line(0x10, "vf6/s0xc/if57", &bad).contains("nonfinite_used=1/5 huge_used=1/5"));
        // u32 indices; one vertex named twice counts once.
        memory.0.insert(IB, words(&[4, 4, 1]));
        let read = |va: u64, len: usize| memory.read(va, len);
        let u32s = poison_scan(&GeometryDesc { index_type: 2, triangle_count: 1, ..indexed }, &read, None).unwrap();
        assert_eq!((u32s.n, u32s.huge), (2, 1));
        // Format 53: the staged (decoded) triangles, never the title's stream.
        let meshlet = GeometryDesc { xbox: Decode { on: true, indices: Indices::Meshlet, ..Decode::default() }, ..indexed };
        assert_eq!(poison_scan(&meshlet, &read, None), None, "nothing staged");
        let staged = u16s(&[0, 2, 4]);
        assert!(!poison_scan(&meshlet, &read, Some(&staged)).unwrap().poisoned());
        let staged = u16s(&[0, 3, 4]);
        assert_eq!(poison_scan(&meshlet, &read, Some(&staged)).unwrap().nonfinite, 1);
        // Indices past what is readable: no scan.
        memory.0.insert(IB, u16s(&[0, 1, 9]));
        let read = |va: u64, len: usize| memory.read(va, len);
        assert_eq!(poison_scan(&GeometryDesc { triangle_count: 1, ..indexed }, &read, None), None);
    }

    #[test]
    fn staged_vertices_start_at_a_multiple_of_12_and_the_platform() {
        assert_eq!(vertex_align(4), 12);
        assert_eq!(vertex_align(16), 48);
        assert_eq!(vertex_align(256), 768);
        assert_eq!(vertex_align(0), 12);
    }
}
