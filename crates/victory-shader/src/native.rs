//! Native GFX10 programs that the console compiler stores in a `DXIL` part.
//!
//! An `XDAT` index after the program header lists blobs stored around the
//! bitcode; one or more of them hold native programs, zlib-packed (a vertex
//! shader can carry two: compiled for use with and without a geometry
//! shader). Layout as observed in shipped titles (index offsets are relative
//! to the part data):
//!
//! ```text
//! +0x18 "XDAT"  u32 entry count, u32 (0x24 seen), then per entry:
//!               u32 kind, u32 offset, u32 size
//! kind 0x0d     "XBCH" u32 version (3), u64 packed size, u64 unpacked size,
//!               zlib stream
//! unpacked      "FSSM" u32 version (0x101), u64 payload size, payload
//! payload +0x00 u64 graphics slot count (6)
//!         +0x08 u64 record offsets: LS HS ES GS VS PS (0x08..0x30),
//!               mesh 0x48, compute 0x60; unused ones are 0xDEADBEEF_DEADBEEF
//! record  +0x00 u64 code offset, +0x08 u64 code size (payload-relative),
//!         +0x14 u32 flags: bit 5 wave32 (else wave64)
//!         +0x28 u64 root layout table, +0x30 u64 used-resource table
//!               (payload-relative), +0x38 u32 and +0x3c u32 their counts
//!         +0x50 u32 bits 0-9 VGPRs used, bits 20-27 SGPRs used
//! layout  20 B: u32 root type, u32 table offset (dwords), u32 user SGPRs,
//!               u32 base register, u8 first user-data dword, u8 root slot,
//!               u16 0
//! used    20 B: u8 resource type, u8 root type, u16 0, u32 table offset
//!               (dwords), u32 lower bound, u32 stride, u8 descriptor
//!               dwords, u8 first user-data dword, u8 root slot, u8 0
//! ```
//!
//! Stage data follows the record; offsets from its end (E = record + 0x54):
//!
//! ```text
//! PS  E+0x24  32 inputs of 8 B: u8 usage, u8 signature row, u8 channel
//!             mask, u8 attribute (v_interp `attr`), u8 default, u8 second
//!             row (of a packed pair), u8 parameter slot, u8 flags (bit 0
//!             flat, 1 linear, 3 fp16, 4 fp16 packed); E+0x124 u32 count
//!     E+0x134 u32 SPI_PS_INPUT_ADDR, E+0x138 u32 DB_SHADER_CONTROL
//!     E+0x148 u32 export patch size (dwords), E+0x14c 8 patches, one per
//!             MRT: u32 code offset (dwords, -1 none), then the export code
//!             for each color format in 10 slots of 10 dwords (ZERO, 32_R,
//!             32_GR, 32_AR, FP16, UNORM16, SNORM16, UINT16, SINT16, 32_ABGR)
//! VS  E+0x24  32 inputs of 5 B: u8 usage, u8 row, u8 channel mask, u8 VGPR
//!             of channel 0 (channel k in VGPR + k), u8 highest channel;
//!             E+0xc4 u32 count
//!     E+0xc8  32 outputs of 6 B: u8 usage, u8 row, u8 parameter (`exp
//!             param<n>`), u8 row again, u8 slot, u8 flags (bit 0 fp16,
//!             bit 1 two fp16 values per dword); E+0x188 u32 count
//! CS  E+0x24  u32 COMPUTE_PGM_RSRC2, E+0x28 u32 x3 thread-group size
//! MS  E+0xc8  outputs as VS, E+0x188 count; the param byte's bit 7 marks a
//!             per-primitive output (`PSG1` row); the 3 bytes more are the
//!             second row of a packed pair, a slot, flags (bit 0 fp16, bit 1
//!             two fp16 elements packed)
//!     E+0x18c u32 SPI_VS_OUT_CONFIG, SPI_SHADER_POS_FORMAT,
//!             PA_CL_VS_OUT_CNTL, VGT_STRMOUT_CONFIG, SPI_SHADER_PGM_RSRC2_GS,
//!             VGT_GS_OUT_PRIM_TYPE, VGT_GS_INSTANCE_CNT, SPI_SHADER_IDX_FORMAT
//!     E+0x448 u16 thread-group size in lanes, u16 maximum vertices,
//!             u16 maximum primitives, u8 user SGPRs, u8 output topology
//!             (2 triangles); code follows at E+0x45c
//! record +0x4c u32 LDS bytes (`lds_byte_size`; mesh programs read it here)
//! ```
//!
//! Rows are registers of the container's signature parts (`ISG1`, `OSG1`).
//! Merged stages keep their stage data in another layout (not read).
//!
//! Other kinds seen: 0x07 program header + bitcode (or a stub when stripped),
//! 0x0a `xbop` (compiler options), 0x0e a table not decoded yet, 0x10 and
//! 0x12 16-byte blobs (0x10 is the shader hash).
//! Unknown versions are rejected so a format change shows up as an error.

use crate::ShaderError::{self, Malformed};
use crate::dxbc::{u32_at, u64_at};

pub mod pieces;

const XDAT_OFFSET: usize = 0x18;
const MAX_XDAT_ENTRIES: usize = 64;
const KIND_NATIVE: u32 = 0x0d;
const XBCH_VERSION: u32 = 3;
const XBCH_HEADER: usize = 0x18;
const FSSM_VERSION: u32 = 0x101;
const FSSM_HEADER: usize = 0x10;
const GRAPHICS_SLOT_COUNT: u64 = 6;
/// Where each stage's record offset sits in the FSSM payload.
const SLOTS: [(HwStage, usize); 8] = [
    (HwStage::Ls, 0x08),
    (HwStage::Hs, 0x10),
    (HwStage::Es, 0x18),
    (HwStage::Gs, 0x20),
    (HwStage::Vs, 0x28),
    (HwStage::Ps, 0x30),
    (HwStage::Ms, 0x48),
    (HwStage::Cs, 0x60),
];
const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
const RECORD_SIZE: u64 = 0x54;
const RECORD_FLAGS: usize = 0x14;
const FLAG_WAVE32: u32 = 1 << 5;
const RECORD_REGS: usize = 0x50;
const RECORD_LAYOUT: usize = 0x28;
const RECORD_USED: usize = 0x30;
const RECORD_COUNTS: usize = 0x38;
/// The record's format version (high half, [`STAGE_INFO_VERSION`]) and PAL hardware stage
/// (low byte, [`pal_stage`]).
const RECORD_STAGE_INFO: usize = 0x40;
const STAGE_INFO_VERSION: u32 = 0x0002;
/// The stage's entry FLOAT_MODE (bits 12-19 of its PGM_RSRC1) in the low byte, the rest
/// zero, where [`RECORD_STAGE_INFO`] vouches for the record ([`record_float_mode`]).
const RECORD_FLOAT_MODE: usize = 0x44;
const ENTRY_SIZE: u64 = 20;
const MAX_SEMANTICS: u32 = 32;
const PS_INPUTS: usize = 0x24;
const PS_INPUT_COUNT: usize = 0x124;
const PS_INPUT_ADDR: usize = 0x134;
const PS_DB_SHADER_CONTROL: usize = 0x138;
const PS_PATCH_SIZE: usize = 0x148;
const PS_PATCHES: usize = 0x14c;
const PATCH_SLOT_DWORDS: usize = 10;
/// The variant that exports every channel as a raw 32-bit value.
const PATCH_FULL: usize = 9;
const PATCH_BYTES: usize = 4 + 10 * PATCH_SLOT_DWORDS * 4;
const MRTS: usize = 8;
const VS_INPUTS: usize = 0x24;
const VS_INPUT_COUNT: usize = 0xc4;
const VS_OUTPUTS: usize = 0xc8;
const VS_OUTPUT_COUNT: usize = 0x188;
const CS_RSRC2: usize = 0x24;
const CS_THREADS: usize = 0x28;
const RECORD_LDS: usize = 0x4c;
const MS_CLIP_CNTL: usize = 0x194;
const MS_INFO: usize = 0x448;
/// Unpacked blobs are a few KiB; refuse to allocate for absurd sizes.
const MAX_UNPACKED: u64 = 16 << 20;

/// Hardware shader stage a native program runs as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HwStage {
    Ls,
    Hs,
    Es,
    Gs,
    Vs,
    Ps,
    /// Mesh shader.
    Ms,
    Cs,
}

impl HwStage {
    /// The SGPR holding user-data dword `index`: merged stages (and mesh
    /// shaders, which run as one) have 8 system SGPRs first.
    pub fn user_sgpr(self, index: u8) -> u8 {
        match self {
            HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs | HwStage::Ms => index + 8,
            HwStage::Vs | HwStage::Ps | HwStage::Cs => index,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeProgram {
    pub stage: HwStage,
    /// Runs as 64 lanes per wave (else 32); sizes lane masks.
    pub wave64: bool,
    /// VGPRs the program uses (v0 up to this), the bound of indexed access.
    pub vgprs: u16,
    /// Where the root signature's parameters arrive (user SGPRs).
    pub layout: Vec<RootParam>,
    /// The descriptors the program reads, by root parameter.
    pub used: Vec<UsedResource>,
    pub io: StageIo,
    /// GFX10 machine code, as stored.
    pub code: Vec<u8>,
    /// The entry FLOAT_MODE its FSSM stage record carries ([`record_float_mode`]); `None`
    /// where the record does not vouch for one, and for every program not read from FSSM.
    pub float_mode: Option<u8>,
}

impl NativeProgram {
    /// The code with each render target's export patched for its full
    /// 32-bit format, so exports carry the shader's values unconverted (as
    /// the console does at pipeline creation for that format).
    pub fn patched_code(&self) -> Vec<u8> {
        let mut code = self.code.clone();
        if let StageIo::Ps { patches, .. } = &self.io {
            for p in patches {
                let at = p.offset as usize * 4;
                for (i, word) in p.code.iter().enumerate() {
                    code[at + 4 * i..at + 4 * i + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        code
    }
}

/// What a semantic is, as the stage data names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Usage {
    Generic,
    ClipDistance,
    Other(u8),
}

impl Usage {
    fn from_raw(raw: u8) -> Self {
        match raw {
            6 => Usage::Generic,
            7 => Usage::ClipDistance,
            n => Usage::Other(n),
        }
    }
}

/// A pixel shader input: what `v_interp` of attribute `attr` reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PsInput {
    pub usage: Usage,
    /// Register in the input signature.
    pub row: u8,
    pub mask: u8,
    pub attr: u8,
    pub flat: bool,
    pub fp16: bool,
    /// Two 16-bit values per dword ([`VsOutput::pack2`]); `row2` is the
    /// second element's register.
    pub pack2: bool,
    pub row2: u8,
}

impl PsInput {
    /// The first `row` of an input that no vertex parameter feeds: its
    /// `SPI_PS_INPUT_CNTL` names the constant offset (OFFSET 0x20) and
    /// DEFAULT_VAL says the value. Rows 252 to 255 are those four values,
    /// so that the row alone says it; real rows are below 32 and never name
    /// a signature element here.
    pub const CONSTANT_ROWS: u8 = 252;

    /// The row of the input that is the constant DEFAULT_VAL `value` names.
    pub fn constant_row(value: u8) -> u8 {
        Self::CONSTANT_ROWS + (value & 3)
    }

    /// DEFAULT_VAL of the input at `row`, if it is a constant: 0 reads
    /// (0, 0, 0, 0), 1 (0, 0, 0, 1), 2 (1, 1, 1, 0) and 3 (1, 1, 1, 1), by
    /// the register's documentation and Mesa's `AC_EXP_PARAM_DEFAULT_VAL_*`.
    pub fn default_value(row: u8) -> Option<u8> {
        row.checked_sub(Self::CONSTANT_ROWS)
    }

    /// Channel `ch` of the constant DEFAULT_VAL `value` names.
    pub fn default_channel(value: u8, ch: u8) -> f32 {
        let one = match value & 3 {
            0 => false,
            1 => ch == 3,
            2 => ch < 3,
            _ => true,
        };
        if one { 1.0 } else { 0.0 }
    }
}

/// A vertex attribute the fetch shader loads: channel k into VGPR `vgpr + k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsInput {
    pub usage: Usage,
    pub row: u8,
    pub mask: u8,
    pub vgpr: u8,
}

/// `RootType::Other` code of the layout entry for the address a vertex
/// program made from loose pieces ([`crate::pieces`]) gets in s0 and s1: a
/// table of 16-byte vertex buffer descriptors, one per input slot, which the
/// program loads its buffers from to fetch its own attributes.
pub const VERTEX_BUFFERS: u32 = 0x200;

/// `RootType::Other` code of a layout entry that owns no user SGPR and marks a
/// pixel program made from loose pieces: the translation takes what the pieces
/// added only for a program with an entry in the 0x200 range, and a pixel
/// program has no vertex buffer table to say so.
pub const PIXEL_PIECES: u32 = 0x201;

/// The same mark for a compute program made from loose pieces, which has no
/// vertex buffer table either.
pub const COMPUTE_PIECES: u32 = 0x202;

/// An element of the input layout that a vertex program fetches itself
/// ([`VERTEX_BUFFERS`]): `bytes` bytes of each vertex of buffer `slot`, from
/// byte `offset`, in DXGI `format`. Its channels are row `row` of the input
/// signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsFetch {
    pub row: u8,
    pub slot: u32,
    pub offset: u32,
    pub bytes: u32,
    pub format: u32,
}

/// What `exp param<param>` of a vertex shader writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsOutput {
    pub usage: Usage,
    /// Register in the output signature.
    pub row: u8,
    pub param: u8,
    /// 16-bit values, one per dword (low half) unless `pack2`: then two per
    /// dword, channel c of this row in dword c / 2 (odd channels in the
    /// high half), then a second 16-bit row from the next whole dword (the
    /// next 16-bit row of the signature no entry names).
    pub fp16: bool,
    pub pack2: bool,
}

/// The export code of one render target for its full 32-bit format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportPatch {
    pub mrt: u8,
    /// Where it goes in the code, in dwords.
    pub offset: u32,
    pub code: Vec<u32>,
}

/// Inputs and outputs, for the stages whose stage data is read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum StageIo {
    #[default]
    None,
    Vs {
        inputs: Vec<VsInput>,
        outputs: Vec<VsOutput>,
        /// The input layout's elements, for a program that fetches its
        /// attributes itself (empty where a fetch shader does).
        fetch: Vec<VsFetch>,
    },
    Ps {
        inputs: Vec<PsInput>,
        /// `SPI_PS_INPUT_ADDR`: which system values arrive in VGPRs.
        input_addr: u32,
        /// `DB_SHADER_CONTROL`: depth export, kill.
        db_shader_control: u32,
        patches: Vec<ExportPatch>,
    },
    Cs(ComputeIo),
    Ms(MeshIo),
}

/// A mesh program's outputs and limits. It runs as one hardware NGG stage:
/// lane n of the group (`threads` lanes) exports vertex n (`exp pos`,
/// `exp param`) and primitive n (`exp prim`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshIo {
    /// `exp param<n>` targets; `param` bit 7 set: a per-primitive output,
    /// `row` then a row of the primitive signature (`PSG1`).
    pub outputs: Vec<VsOutput>,
    /// `PA_CL_VS_OUT_CNTL`: which clip and cull distances `pos1+` carry.
    pub clip_cntl: u32,
    /// Thread-group size in lanes (the HLSL group rounded up to waves).
    pub threads: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
    pub lds_bytes: u32,
}

/// A compute program's dispatch settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeIo {
    /// `COMPUTE_PGM_RSRC2`: user SGPRs, which system SGPRs and VGPRs
    /// follow them, LDS size.
    pub rsrc2: u32,
    /// Thread-group size (`numthreads`).
    pub threads: [u32; 3],
}

impl ComputeIo {
    /// User SGPRs before the system ones.
    pub fn user_sgprs(&self) -> u8 {
        (self.rsrc2 >> 1 & 0x1F) as u8
    }

    /// The SGPR of each enabled thread-group id component, in order after
    /// the user SGPRs, then the thread-group info SGPR if enabled.
    pub fn system_sgprs(&self) -> ([Option<u8>; 3], Option<u8>) {
        let mut next = self.user_sgprs();
        let mut take = |bit: u32| {
            (self.rsrc2 >> bit & 1 != 0).then(|| {
                next += 1;
                next - 1
            })
        };
        let ids = [take(7), take(8), take(9)];
        (ids, take(10))
    }

    /// SGPRs the hardware initializes: the user SGPRs, the enabled system
    /// ones, then the scratch wave offset when scratch is enabled (bit 0).
    /// The ones above hold whatever the previous wave left.
    pub fn initialized_sgprs(&self) -> u8 {
        let (ids, info) = self.system_sgprs();
        let end = ids.into_iter().chain([info]).flatten().map(|s| s + 1).max();
        end.unwrap_or(0).max(self.user_sgprs()) + (self.rsrc2 & 1) as u8
    }

    /// Thread id components in v0, v1, v2 (1 to 3).
    pub fn thread_id_vgprs(&self) -> u8 {
        (self.rsrc2 >> 11 & 3) as u8 + 1
    }

    /// LDS bytes per thread group (512-byte granules).
    pub fn lds_bytes(&self) -> u32 {
        (self.rsrc2 >> 15 & 0x1FF) * 512
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RootType {
    Constants,
    /// A 64-bit buffer address.
    Descriptor,
    /// The 32-bit heap address of a descriptor table range.
    Table,
    /// A sampler the root signature fixes.
    ImmediateSampler,
    /// The 32-bit address of the CBV/SRV/UAV heap (SM 6.6 dynamic resources).
    ResourceHeap,
    /// The 32-bit address of the sampler heap.
    SamplerHeap,
    Other(u32),
}

impl RootType {
    fn from_raw(raw: u32) -> Self {
        match raw {
            0 => RootType::Constants,
            1 => RootType::Descriptor,
            3 => RootType::Table,
            4 => RootType::ImmediateSampler,
            5 => RootType::ResourceHeap,
            6 => RootType::SamplerHeap,
            n => RootType::Other(n),
        }
    }
}

/// One root parameter (or table range) and the user SGPRs holding it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootParam {
    pub root: RootType,
    /// Of the range within its table.
    pub table_offset_dwords: u32,
    /// User SGPRs from `user_data` on.
    pub sgprs: u32,
    /// Shader register of the first descriptor (`b`/`t`/`u`/`s` number).
    pub base_register: u32,
    /// First user-data dword ([`HwStage::user_sgpr`]).
    pub user_data: u8,
    /// Index of the parameter in the root signature.
    pub slot: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceType {
    Srv,
    Sampler,
    Cbv,
    Uav,
    Other(u8),
}

/// A descriptor range the program reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsedResource {
    pub kind: ResourceType,
    pub root: RootType,
    pub table_offset_dwords: u32,
    /// Shader register of the first descriptor read.
    pub lower_bound: u32,
    pub stride: u32,
    /// Size of the descriptor (4 or 8).
    pub dwords: u8,
    pub user_data: u8,
    pub slot: u8,
}

thread_local! {
    static NATIVE_PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Calls of [`native_programs`] on this thread so far: the tests of callers
/// that must parse (and inflate) a container's program once read it.
#[doc(hidden)]
pub fn native_parses() -> usize {
    NATIVE_PARSES.with(std::cell::Cell::get)
}

/// The native programs in a `DXIL` part's data, or in a part of ours that
/// holds a program a title passed as loose pieces ([`crate::pieces`]); empty
/// for the PC layout.
pub fn native_programs(part: &[u8]) -> Result<Vec<NativeProgram>, ShaderError> {
    NATIVE_PARSES.with(|n| n.set(n.get() + 1));
    if part.starts_with(crate::pieces::MAGIC) {
        return Ok(vec![crate::pieces::program(part)?]);
    }
    if part.get(XDAT_OFFSET..XDAT_OFFSET + 4) != Some(b"XDAT") {
        return Ok(Vec::new());
    }
    let count = u32_at(part, XDAT_OFFSET + 4)? as usize;
    if count > MAX_XDAT_ENTRIES {
        return Err(Malformed("implausible XDAT entry count"));
    }
    let mut out = Vec::new();
    for i in 0..count {
        let at = XDAT_OFFSET + 12 + 12 * i;
        if u32_at(part, at)? != KIND_NATIVE {
            continue;
        }
        let offset = u32_at(part, at + 4)?.into();
        let size = u32_at(part, at + 8)?.into();
        let blob = bytes(part, offset, size).ok_or(Malformed("XDAT entry out of bounds"))?;
        out.extend(programs(&unpack(blob)?)?);
    }
    Ok(out)
}

fn unpack(blob: &[u8]) -> Result<Vec<u8>, ShaderError> {
    if blob.get(0..4) != Some(b"XBCH") {
        return Err(Malformed("native blob lacks XBCH magic"));
    }
    if u32_at(blob, 4)? != XBCH_VERSION {
        return Err(Malformed("unknown XBCH version"));
    }
    let packed = u64_at(blob, 8)?;
    let unpacked = u64_at(blob, 16)?;
    if unpacked > MAX_UNPACKED {
        return Err(Malformed("implausible XBCH unpacked size"));
    }
    let stream =
        bytes(blob, XBCH_HEADER as u64, packed).ok_or(Malformed("XBCH stream out of bounds"))?;
    let out = inflate_zlib_exact(stream, unpacked as usize)
        .ok_or(Malformed("XBCH stream does not inflate to its stated size"))?;
    Ok(out)
}

/// Inflates a zlib stream incrementally up to `expected` bytes, rejecting
/// truncated, corrupt, under-filled, or oversized streams without eagerly
/// allocating the full declared size up front.
fn inflate_zlib_exact(source: &[u8], expected: usize) -> Option<Vec<u8>> {
    let mut state = zlib_rs::Inflate::new(true, 15);
    let mut out = Vec::new();
    let (mut in_pos, mut out_pos) = (0usize, 0usize);
    loop {
        if out_pos == expected {
            let mut extra = [0u8; 1];
            let status = state
                .decompress(
                    &source[in_pos..],
                    &mut extra,
                    zlib_rs::InflateFlush::NoFlush,
                )
                .ok()?;
            return (status == zlib_rs::Status::StreamEnd
                && state.total_out() as usize == expected)
                .then_some(out);
        }
        if out_pos == out.len() {
            let next_len = if out.is_empty() {
                expected.min(source.len().saturating_mul(4).max(4096))
            } else {
                out.len().saturating_mul(2).min(expected)
            };
            out.resize(next_len, 0);
        }
        let status = state
            .decompress(
                &source[in_pos..],
                &mut out[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            )
            .ok()?;
        let next_in = state.total_in() as usize;
        let next_out = state.total_out() as usize;
        match status {
            zlib_rs::Status::StreamEnd => {
                out.truncate(next_out);
                return (next_out == expected).then_some(out);
            }
            zlib_rs::Status::Ok if next_in != in_pos || next_out != out_pos => {
                in_pos = next_in;
                out_pos = next_out;
            }
            zlib_rs::Status::Ok | zlib_rs::Status::BufError => return None,
        }
    }
}

fn programs(fssm: &[u8]) -> Result<Vec<NativeProgram>, ShaderError> {
    if fssm.get(0..4) != Some(b"FSSM") {
        return Err(Malformed("native blob lacks FSSM magic"));
    }
    if u32_at(fssm, 4)? != FSSM_VERSION {
        return Err(Malformed("unknown FSSM version"));
    }
    let payload = &fssm[FSSM_HEADER.min(fssm.len())..];
    if u64_at(fssm, 8)? != payload.len() as u64 {
        return Err(Malformed("FSSM payload size disagrees"));
    }
    if u64_at(payload, 0)? != GRAPHICS_SLOT_COUNT {
        return Err(Malformed("unexpected FSSM slot count"));
    }
    let mut out = Vec::new();
    for (stage, at) in SLOTS {
        let start = u64_at(payload, at)?;
        if start == ABSENT {
            continue;
        }
        let record =
            bytes(payload, start, RECORD_SIZE).ok_or(Malformed("FSSM record out of bounds"))?;
        let code = bytes(payload, u64_at(record, 0)?, u64_at(record, 8)?)
            .ok_or(Malformed("native code out of bounds"))?;
        let vgprs = (u32_at(record, RECORD_REGS)? & 0x3FF) as u16;
        if vgprs > 256 {
            return Err(Malformed("implausible VGPR count"));
        }
        let table = |at: usize, count_at: usize| -> Result<&[u8], ShaderError> {
            let len = ENTRY_SIZE * u64::from(u32_at(record, count_at)?);
            if len == 0 {
                return Ok(&[]);
            }
            bytes(payload, u64_at(record, at)?, len)
                .ok_or(Malformed("FSSM root table out of bounds"))
        };
        let layout = table(RECORD_LAYOUT, RECORD_COUNTS)?
            .as_chunks::<{ ENTRY_SIZE as usize }>()
            .0
            .iter()
            .map(|e| RootParam {
                root: RootType::from_raw(le32(e, 0)),
                table_offset_dwords: le32(e, 4),
                sgprs: le32(e, 8),
                base_register: le32(e, 12),
                user_data: e[16],
                slot: e[17],
            })
            .collect();
        let used = table(RECORD_USED, RECORD_COUNTS + 4)?
            .as_chunks::<{ ENTRY_SIZE as usize }>()
            .0
            .iter()
            .map(|e| UsedResource {
                kind: match e[0] {
                    0 => ResourceType::Srv,
                    1 => ResourceType::Sampler,
                    2 => ResourceType::Cbv,
                    3 => ResourceType::Uav,
                    n => ResourceType::Other(n),
                },
                root: RootType::from_raw(e[1].into()),
                table_offset_dwords: le32(e, 4),
                lower_bound: le32(e, 8),
                stride: le32(e, 12),
                dwords: e[16],
                user_data: e[17],
                slot: e[18],
            })
            .collect();
        // The record is in bounds, so its end is too.
        let stage_data = &payload[(start + RECORD_SIZE) as usize..];
        let io = match stage {
            HwStage::Ps => ps_io(stage_data, code.len())?,
            HwStage::Vs => vs_io(stage_data)?,
            HwStage::Cs => StageIo::Cs(ComputeIo {
                rsrc2: u32_at(stage_data, CS_RSRC2)?,
                threads: [
                    u32_at(stage_data, CS_THREADS)?,
                    u32_at(stage_data, CS_THREADS + 4)?,
                    u32_at(stage_data, CS_THREADS + 8)?,
                ],
            }),
            HwStage::Ms => ms_io(stage_data, u32_at(record, RECORD_LDS)?)?,
            _ => StageIo::None,
        };
        out.push(NativeProgram {
            stage,
            wave64: u32_at(record, RECORD_FLAGS)? & FLAG_WAVE32 == 0,
            vgprs,
            layout,
            used,
            io,
            code: code.to_vec(),
            float_mode: record_float_mode(record, stage)?,
        });
    }
    Ok(out)
}

/// The PAL hardware stage number FSSM records name `stage` by.
fn pal_stage(stage: HwStage) -> u32 {
    match stage {
        HwStage::Ls => 0,
        HwStage::Hs => 1,
        HwStage::Es => 2,
        HwStage::Gs => 3,
        HwStage::Vs => 4,
        HwStage::Ps => 5,
        HwStage::Cs => 6,
        HwStage::Ms => 7,
    }
}

/// The entry FLOAT_MODE of `stage`'s FSSM `record`: only where the record's stage info
/// carries format version 2 and names `stage`, and the mode word fits a byte (every
/// FSSM blob of the title does; a record made up with zeros there has none).
fn record_float_mode(record: &[u8], stage: HwStage) -> Result<Option<u8>, ShaderError> {
    let info = u32_at(record, RECORD_STAGE_INFO)?;
    let mode = u32_at(record, RECORD_FLOAT_MODE)?;
    let vouched = info >> 16 == STAGE_INFO_VERSION && info & 0xff == pal_stage(stage);
    Ok((vouched && mode & !0xff == 0).then_some(mode as u8))
}

/// The entries of `size` bytes from `at`, with their count at `count_at`.
fn semantics(data: &[u8], at: usize, size: usize, count_at: usize) -> Result<&[u8], ShaderError> {
    let count = u32_at(data, count_at)?;
    if count > MAX_SEMANTICS {
        return Err(Malformed("implausible semantic count"));
    }
    data.get(at..at + size * count as usize)
        .ok_or(Malformed("stage data out of bounds"))
}

fn ps_io(data: &[u8], code_len: usize) -> Result<StageIo, ShaderError> {
    let inputs = semantics(data, PS_INPUTS, 8, PS_INPUT_COUNT)?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|e| PsInput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            mask: e[2] & 0xf,
            attr: e[3],
            flat: e[7] & 1 != 0,
            fp16: e[7] & 8 != 0,
            pack2: e[7] & 0x10 != 0,
            row2: e[5],
        })
        .collect();
    let size = u32_at(data, PS_PATCH_SIZE)? as usize;
    if size > PATCH_SLOT_DWORDS {
        return Err(Malformed("implausible export patch size"));
    }
    let mut patches = Vec::new();
    for mrt in 0..MRTS {
        let at = PS_PATCHES + mrt * PATCH_BYTES;
        let offset = u32_at(data, at)?;
        if offset == u32::MAX {
            continue;
        }
        if (offset as usize + size) * 4 > code_len {
            return Err(Malformed("export patch outside the code"));
        }
        let full = at + 4 + PATCH_FULL * PATCH_SLOT_DWORDS * 4;
        let code = (0..size)
            .map(|i| u32_at(data, full + 4 * i))
            .collect::<Result<_, _>>()?;
        patches.push(ExportPatch {
            mrt: mrt as u8,
            offset,
            code,
        });
    }
    Ok(StageIo::Ps {
        inputs,
        input_addr: u32_at(data, PS_INPUT_ADDR)?,
        db_shader_control: u32_at(data, PS_DB_SHADER_CONTROL)?,
        patches,
    })
}

fn vs_io(data: &[u8]) -> Result<StageIo, ShaderError> {
    let inputs = semantics(data, VS_INPUTS, 5, VS_INPUT_COUNT)?
        .as_chunks::<5>()
        .0
        .iter()
        .map(|e| VsInput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            mask: e[2] & 0xf,
            vgpr: e[3],
        })
        .collect();
    let outputs = semantics(data, VS_OUTPUTS, 6, VS_OUTPUT_COUNT)?
        .as_chunks::<6>()
        .0
        .iter()
        .map(|e| VsOutput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            param: e[2],
            fp16: e[5] & 1 != 0,
            pack2: e[5] & 2 != 0,
        })
        .collect();
    Ok(StageIo::Vs {
        inputs,
        outputs,
        fetch: Vec::new(),
    })
}

fn ms_io(data: &[u8], lds_bytes: u32) -> Result<StageIo, ShaderError> {
    let StageIo::Vs { outputs, .. } = vs_io(data)? else {
        unreachable!()
    };
    let info = data
        .get(MS_INFO..MS_INFO + 8)
        .ok_or(Malformed("stage data out of bounds"))?;
    let half = |at: usize| u32::from(u16::from_le_bytes([info[at], info[at + 1]]));
    Ok(StageIo::Ms(MeshIo {
        outputs,
        clip_cntl: u32_at(data, MS_CLIP_CNTL)?,
        threads: half(0),
        max_vertices: half(2),
        max_primitives: half(4),
        topology: info[7],
        lds_bytes,
    }))
}

/// For entries already sized by `as_chunks`.
/// Bytes of one metadata record ([`records`]).
const RECORD: usize = 32;

/// What the 32-byte records of a program's metadata say: the record stream
/// of the metadata pieces a title passes loose ([`pieces`]), the same stream
/// another compiler's `ACCC` parts carry (VIctory upstream); only the header
/// before the records differs.
pub(crate) struct Records {
    /// One entry per root parameter that arrives in user SGPRs.
    pub(crate) layout: Vec<RootParam>,
    /// One entry per 0x41 record, in the records' order.
    pub(crate) used: Vec<UsedResource>,
    /// A 0x42 record declares a sampler (class 3): one the code takes from
    /// the sampler heap, which no 0x41 record describes.
    pub(crate) heap_sampler: bool,
    /// A 0x42 record whose byte 8 is 2 and whose class is not a sampler, and
    /// that no table record of its register backs: a view the code takes from
    /// the resource heap, which no 0x41 record places either.
    pub(crate) heap_view: bool,
}

/// What [`records`] accepts beyond what an `ACCC` part ever held.
#[derive(Clone, Copy)]
pub(crate) struct RecordRules {
    /// Take root constants (root type 0), each as one user SGPR until
    /// [`size_constants`] has run; otherwise they are refused.
    pub(crate) constants: bool,
    /// Take each record's stride (bytes 16..20, as in FSSM's used entries);
    /// otherwise 0.
    pub(crate) strides: bool,
}

/// Reads metadata records from the first one: every 0x41, skipping 0x42,
/// up to the 0x43 that ends them. Any other tag is refused. Layout of a
/// record (offsets in bytes):
///
/// ```text
/// 0x41  a resource the code reads: u8 resource type (as FSSM's used
///       entries), u8 root type, u16 0, u32 table offset (dwords), u32
///       register, u32 stride or view dimension, u8 descriptor dwords, u8
///       user-data dword, u8 root slot, u8 0, u32 -1, u32 0
/// 0x42  a view declaration: u32 0, u8 1 (2 for a view from the heap), u8
///       class (0 SRV, 1 UAV, 3 sampler), u8 resource kind (DXIL's), u8 0,
///       u32 register
/// 0x43  the shader hash (16 B); the last record
/// ```
pub(crate) fn records(data: &[u8], rules: RecordRules) -> Result<Records, ShaderError> {
    let mut layout: Vec<RootParam> = Vec::new();
    let mut used = Vec::new();
    let mut heap_sampler = false;
    let mut heap_view = false;
    for e in data.as_chunks::<RECORD>().0 {
        match e[0] {
            0x41 => {}
            0x42 => {
                // A sampler declaration (class 3 is DXIL's sampler class)
                // that no table record of its register backs.
                heap_sampler |= e[9] == 3
                    && !used.iter().any(|u: &UsedResource| {
                        u.kind == ResourceType::Sampler
                            && u.root == RootType::Table
                            && u.lower_bound == le32(e, 12)
                    });
                // Byte 8 of 2 is a view taken from the heap (inferred: every
                // program that reads the heap's base has one, and no other
                // program has) when no table record of its register backs it.
                let class = match e[9] {
                    0 => Some(ResourceType::Srv),
                    1 => Some(ResourceType::Uav),
                    2 => Some(ResourceType::Cbv),
                    _ => None,
                };
                heap_view |= e[8] == 2
                    && e[9] != 3
                    && !used.iter().any(|u: &UsedResource| {
                        Some(u.kind) == class
                            && u.root == RootType::Table
                            && u.lower_bound == le32(e, 12)
                    });
                continue;
            }
            0x43 => break,
            _ => return Err(Malformed("unknown FSPX metadata record")),
        }
        let root = RootType::from_raw(e[5].into());
        let u = UsedResource {
            kind: match e[4] {
                0 => ResourceType::Srv,
                1 => ResourceType::Sampler,
                2 => ResourceType::Cbv,
                3 => ResourceType::Uav,
                n => ResourceType::Other(n),
            },
            root,
            table_offset_dwords: le32(e, 8),
            lower_bound: le32(e, 12),
            stride: if rules.strides { le32(e, 16) } else { 0 },
            dwords: e[20],
            user_data: e[21],
            slot: e[22],
        };
        let sgprs = match root {
            RootType::Table => 1,
            RootType::Descriptor => 2,
            // The code holds its words; no user data.
            RootType::ImmediateSampler => 0,
            // Sized below, once every parameter's first dword is known.
            RootType::Constants if rules.constants => 1,
            _ => return Err(Malformed("an FSPX resource of an unknown root type")),
        };
        if sgprs > 0 && !layout.iter().any(|p| p.slot == u.slot) {
            layout.push(RootParam {
                root,
                table_offset_dwords: 0,
                sgprs,
                base_register: u.lower_bound,
                user_data: u.user_data,
                slot: u.slot,
            });
        }
        used.push(u);
    }
    Ok(Records {
        layout,
        used,
        heap_sampler,
        heap_view,
    })
}

/// Gives each root constants parameter of `layout` its user SGPRs. A record
/// names the parameter's first user-data dword and not how many it has, so
/// it is taken to run up to the next parameter's first dword, or to the end
/// of the `user_sgprs` when it is the last (one dword in every program
/// seen). Also refuses a layout that reaches past the user SGPRs.
pub(crate) fn size_constants(
    layout: &mut [RootParam],
    user_sgprs: u32,
) -> Result<(), ShaderError> {
    for i in 0..layout.len() {
        let first = u32::from(layout[i].user_data);
        if layout[i].root == RootType::Constants {
            // The nearest parameter above this one bounds it.
            let end = layout
                .iter()
                .map(|p| u32::from(p.user_data))
                .filter(|&d| d > first)
                .min()
                .unwrap_or(user_sgprs);
            layout[i].sgprs = end.saturating_sub(first);
        }
        if layout[i].sgprs == 0 || first + layout[i].sgprs > user_sgprs {
            return Err(Malformed("a root parameter outside the user SGPRs"));
        }
    }
    Ok(())
}

fn le32(entry: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(entry[at..at + 4].try_into().unwrap())
}

/// `data[offset..offset + len]` with untrusted 64-bit bounds.
fn bytes(data: &[u8], offset: u64, len: u64) -> Option<&[u8]> {
    let start = usize::try_from(offset).ok()?;
    data.get(start..start.checked_add(usize::try_from(len).ok()?)?)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const VS_CODE: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    const PS_CODE: [u8; 4] = [9, 10, 11, 12];
    const VGPRS: u32 = 28;

    fn slot(stage: HwStage) -> usize {
        SLOTS.iter().find(|s| s.0 == stage).unwrap().1
    }

    /// Stage data: no semantics, and every export patch absent.
    const STAGE_DATA: usize = PS_PATCHES + MRTS * PATCH_BYTES;

    fn empty_stage_data() -> Vec<u8> {
        let mut data = vec![0; STAGE_DATA];
        for mrt in 0..MRTS {
            let at = PS_PATCHES + mrt * PATCH_BYTES;
            data[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        }
        data
    }

    /// Where a one-program blob's stage data starts.
    fn stage_data_at(blob: &[u8], stage: HwStage) -> usize {
        FSSM_HEADER
            + u64_at(blob, FSSM_HEADER + slot(stage)).unwrap() as usize
            + RECORD_SIZE as usize
    }

    /// FSSM blob with `programs` as (stage, code) pairs.
    fn fssm(programs: &[(HwStage, &[u8])]) -> Vec<u8> {
        let mut payload = GRAPHICS_SLOT_COUNT.to_le_bytes().to_vec();
        payload.resize(slot(HwStage::Cs) + 8, 0);
        for (_, at) in SLOTS {
            payload[at..at + 8].copy_from_slice(&ABSENT.to_le_bytes());
        }
        for &(stage, code) in programs {
            let slot = slot(stage);
            let record = payload.len() as u64;
            payload[slot..slot + 8].copy_from_slice(&record.to_le_bytes());
            let code_at = record + RECORD_SIZE + STAGE_DATA as u64;
            payload.extend_from_slice(&code_at.to_le_bytes());
            payload.extend_from_slice(&(code.len() as u64).to_le_bytes());
            let flags = if stage == HwStage::Ps { FLAG_WAVE32 } else { 0 };
            payload.extend_from_slice(&[0; 4]);
            payload.extend_from_slice(&flags.to_le_bytes());
            payload.resize(record as usize + RECORD_REGS, 0);
            payload.extend_from_slice(&(VGPRS | 31 << 20).to_le_bytes());
            payload.extend_from_slice(&empty_stage_data());
            payload.extend_from_slice(code);
        }
        let mut out = b"FSSM".to_vec();
        out.extend_from_slice(&FSSM_VERSION.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    fn xbch(unpacked: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; zlib_rs::compress_bound(unpacked.len())];
        let (stream, rc) =
            zlib_rs::compress_slice(&mut buf, unpacked, zlib_rs::DeflateConfig::new(6));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        let mut out = b"XBCH".to_vec();
        out.extend_from_slice(&XBCH_VERSION.to_le_bytes());
        out.extend_from_slice(&(stream.len() as u64).to_le_bytes());
        out.extend_from_slice(&(unpacked.len() as u64).to_le_bytes());
        out.extend_from_slice(stream);
        out
    }

    /// `DXIL` part data: program header, XDAT index, then the blobs.
    fn part(blobs: &[(u32, &[u8])]) -> Vec<u8> {
        let mut out = vec![0u8; XDAT_OFFSET];
        out.extend_from_slice(b"XDAT");
        out.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x24u32.to_le_bytes());
        let mut offset = out.len() + 12 * blobs.len();
        for (kind, blob) in blobs {
            for v in [*kind, offset as u32, blob.len() as u32] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            offset += blob.len();
        }
        for (_, blob) in blobs {
            out.extend_from_slice(blob);
        }
        out
    }

    /// Writes the stage info and FLOAT_MODE words of a one-program blob's `stage` record.
    fn set_stage_info(blob: &mut [u8], stage: HwStage, info: u32, mode: u32) {
        let record = stage_data_at(blob, stage) - RECORD_SIZE as usize;
        blob[record + RECORD_STAGE_INFO..][..4].copy_from_slice(&info.to_le_bytes());
        blob[record + RECORD_FLOAT_MODE..][..4].copy_from_slice(&mode.to_le_bytes());
    }

    /// FSSM blob of the pixel program `words`.
    fn pixel_blob(words: &[u32], input_addr: u32) -> Vec<u8> {
        let code: Vec<_> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
        let mut blob = fssm(&[(HwStage::Ps, &code)]);
        let at = stage_data_at(&blob, HwStage::Ps) + PS_INPUT_ADDR;
        blob[at..at + 4].copy_from_slice(&input_addr.to_le_bytes());
        blob
    }

    fn pixel_container(words: &[u32], input_addr: u32, targets: &[u32]) -> Vec<u8> {
        pixel_container_of(&pixel_blob(words, input_addr), targets)
    }

    /// A pixel program `words` writing one float target, its FSSM record vouching for the
    /// entry FLOAT_MODE word `mode` (version 2, PAL stage 5).
    pub(crate) fn pixel_container_with_float_mode(words: &[u32], mode: u32) -> Vec<u8> {
        let mut blob = pixel_blob(words, 0);
        set_stage_info(&mut blob, HwStage::Ps, 0x0002_0005, mode);
        pixel_container_of(&blob, &[3])
    }

    /// A container of the FSSM `blob` with `targets` (component types) as its outputs.
    fn pixel_container_of(blob: &[u8], targets: &[u32]) -> Vec<u8> {
        let dxil = part(&[(KIND_NATIVE, &xbch(blob))]);

        let mut osg = Vec::new();
        let name = 8 + 32 * targets.len() as u32;
        for word in [targets.len() as u32, 8] {
            osg.extend(word.to_le_bytes());
        }
        for (index, &comp) in targets.iter().enumerate() {
            let index = index as u32;
            for word in [0, name, index, 64, comp, index, 1, 0] {
                osg.extend(word.to_le_bytes());
            }
        }
        osg.extend(b"SV_Target\0");
        crate::dxbc::build(&[(crate::FourCC::DXIL, &dxil), (crate::FourCC::OSG1, &osg)])
    }

    #[test]
    fn pixel_integer_target_mask_matches_the_uint_signature_and_preserves_bits() {
        use crate::emit::{translate, translate_pixel_with_integer_targets,
            translate_rectangle_pixel, translate_rectangle_pixel_with_integer_targets};

        let words = [
            0x7e00_02f2, // v_mov_b32 v0, 1.0
            0x7e02_02ff, 0x7fc0_1234, // v_mov_b32 v1, arbitrary uint bits
            0xf800_1001, 0, // exp mrt0 v0, off, off, off vm
            0xf800_1811, 1, // exp mrt1 v1, off, off, off done vm
            0xbf81_0000,
        ];
        let float = pixel_container(&words, 0, &[3, 3]);
        let uint = pixel_container(&words, 0, &[3, 1]);
        let plain = translate(&float).unwrap().dxil;
        let declared_uint = translate(&uint).unwrap().dxil;
        let specialized = translate_pixel_with_integer_targets(&float, 0b10).unwrap().dxil;
        assert_eq!(specialized, declared_uint);
        assert_ne!(specialized, plain);
        assert_eq!(translate_pixel_with_integer_targets(&float, 0b100).unwrap().dxil, plain);
        assert_eq!(
            translate_rectangle_pixel_with_integer_targets(&float, 0b10).unwrap().dxil,
            translate_rectangle_pixel(&uint).unwrap().dxil
        );
    }

    #[test]
    fn pixel_fixed_position_packs_integer_x_and_y_without_guest_sv_position() {
        let words = [0xf800_1801, 0, 0xbf81_0000]; // exp mrt0.x v0
        let fixed = pixel_container(&words, 1 << 15, &[1]);
        let shader = crate::emit::translate(&fixed).unwrap();
        let container = crate::Container::parse(&shader.dxil).unwrap();
        let isg = container.part(crate::FourCC::ISG1).unwrap().data;
        assert_eq!(u32_at(isg, 0).unwrap(), 1);
        assert_eq!(u32_at(isg, 20).unwrap(), 1); // SV_Position
        assert_eq!(u32_at(isg, 24).unwrap(), 3); // float
        assert_eq!(&isg[32..34], &[0b11, 0b11]); // both XY declared and read
    }

    #[test]
    fn finds_graphics_programs() {
        let native = xbch(&fssm(&[(HwStage::Vs, &VS_CODE), (HwStage::Ps, &PS_CODE)]));
        let data = part(&[(0x0a, b"xbop"), (KIND_NATIVE, &native)]);
        let found = native_programs(&data).unwrap();
        assert_eq!(
            found,
            [
                NativeProgram {
                    stage: HwStage::Vs,
                    wave64: true,
                    vgprs: 28,
                    layout: vec![],
                    used: vec![],
                    io: StageIo::Vs {
                        inputs: vec![],
                        outputs: vec![],
                        fetch: vec![],
                    },
                    code: VS_CODE.to_vec(),
                    float_mode: None,
                },
                NativeProgram {
                    stage: HwStage::Ps,
                    wave64: false,
                    vgprs: 28,
                    layout: vec![],
                    used: vec![],
                    io: StageIo::Ps {
                        inputs: vec![],
                        input_addr: 0,
                        db_shader_control: 0,
                        patches: vec![],
                    },
                    code: PS_CODE.to_vec(),
                    float_mode: None,
                },
            ]
        );
    }

    #[test]
    fn reads_root_tables() {
        let mut blob = fssm(&[(HwStage::Ps, &PS_CODE)]);
        let record = FSSM_HEADER + u64_at(&blob, FSSM_HEADER + slot(HwStage::Ps)).unwrap() as usize;
        let tables = (blob.len() - FSSM_HEADER) as u64;
        // A table range in s9 (root slot 1), and an SRV read from it.
        for v in [3u32, 2, 1, 5] {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        blob.extend_from_slice(&[9, 1, 0, 0, 0, 3, 0, 0]);
        for v in [2u32, 5, 4] {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        blob.extend_from_slice(&[8, 9, 1, 0]);
        let payload = (blob.len() - FSSM_HEADER) as u64;
        blob[8..16].copy_from_slice(&payload.to_le_bytes());
        blob[record + RECORD_LAYOUT..][..8].copy_from_slice(&tables.to_le_bytes());
        blob[record + RECORD_USED..][..8].copy_from_slice(&(tables + ENTRY_SIZE).to_le_bytes());
        blob[record + RECORD_COUNTS..][..8].copy_from_slice(&[1, 0, 0, 0, 1, 0, 0, 0]);

        let p = &native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).unwrap()[0];
        assert_eq!(
            p.layout,
            [RootParam {
                root: RootType::Table,
                table_offset_dwords: 2,
                sgprs: 1,
                base_register: 5,
                user_data: 9,
                slot: 1
            }]
        );
        assert_eq!(
            p.used,
            [UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 2,
                lower_bound: 5,
                stride: 4,
                dwords: 8,
                user_data: 9,
                slot: 1
            }]
        );

        blob[record + RECORD_COUNTS] = 9;
        assert!(native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).is_err());
    }

    #[test]
    fn reads_pixel_io_and_applies_the_full_export_patch() {
        let code = [0xBF80_0000u32; 4]; // s_nop
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut blob = fssm(&[(HwStage::Ps, &bytes)]);
        let e = stage_data_at(&blob, HwStage::Ps);
        // TEXCOORD in row 1 (xy), read as attr0, flat.
        blob[e + PS_INPUTS..][..8].copy_from_slice(&[6, 1, 3, 0, 0, 0, 1, 1]);
        blob[e + PS_INPUT_COUNT..][..4].copy_from_slice(&1u32.to_le_bytes());
        blob[e + PS_INPUT_ADDR..][..4].copy_from_slice(&2u32.to_le_bytes());
        blob[e + PS_PATCH_SIZE..][..4].copy_from_slice(&2u32.to_le_bytes());
        // MRT1 at dword 1: the 32_ABGR variant is `exp mrt1 v0-v3 done`.
        let patch = e + PS_PATCHES + PATCH_BYTES;
        blob[patch..][..4].copy_from_slice(&1u32.to_le_bytes());
        let full = patch + 4 + PATCH_FULL * PATCH_SLOT_DWORDS * 4;
        blob[full..][..8].copy_from_slice(&[0x1f, 0x18, 0, 0xf8, 0, 1, 2, 3]);

        let p = &native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).unwrap()[0];
        let StageIo::Ps {
            inputs,
            input_addr,
            patches,
            ..
        } = &p.io
        else {
            panic!("{:?}", p.io)
        };
        let input = PsInput {
            usage: Usage::Generic,
            row: 1,
            mask: 3,
            attr: 0,
            flat: true,
            fp16: false,
            pack2: false,
            row2: 0,
        };
        assert_eq!((&inputs[..], *input_addr), (&[input][..], 2));
        assert_eq!(patches.len(), 1);
        assert_eq!((patches[0].mrt, patches[0].offset), (1, 1));
        let patched = p.patched_code();
        assert_eq!(patched[..4], p.code[..4]);
        assert_eq!(patched[4..12], [0x1f, 0x18, 0, 0xf8, 0, 1, 2, 3]);
        assert_eq!(patched[12..], p.code[12..]);

        blob[patch..][..4].copy_from_slice(&3u32.to_le_bytes());
        assert!(native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).is_err());
    }

    #[test]
    fn finds_mesh_and_compute_programs() {
        for stage in [HwStage::Ms, HwStage::Cs] {
            let data = part(&[(KIND_NATIVE, &xbch(&fssm(&[(stage, &VS_CODE)])))]);
            let found = native_programs(&data).unwrap();
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].stage, stage);
        }
    }

    #[test]
    fn reads_mesh_outputs_and_limits() {
        let mut blob = fssm(&[(HwStage::Ms, &VS_CODE)]);
        let e = stage_data_at(&blob, HwStage::Ms);
        // param0 is row 1 per vertex, param2 row 0 of the primitive signature.
        blob[e + VS_OUTPUTS..][..12].copy_from_slice(&[6, 1, 0, 0, 0, 0, 6, 0, 0x82, 0, 0, 0]);
        blob[e + VS_OUTPUT_COUNT..][..4].copy_from_slice(&2u32.to_le_bytes());
        blob[e + MS_CLIP_CNTL..][..4].copy_from_slice(&0x0040_000Fu32.to_le_bytes());
        // 128 lanes, 128 vertices, 64 primitives, 13 user SGPRs, triangles.
        blob[e + MS_INFO..][..8].copy_from_slice(&[0x80, 0, 0x80, 0, 0x40, 0, 13, 2]);
        let record = e - RECORD_SIZE as usize;
        blob[record + RECORD_LDS..][..4].copy_from_slice(&16u32.to_le_bytes());
        let p = &native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).unwrap()[0];
        let out = |row, param| VsOutput {
            usage: Usage::Generic,
            row,
            param,
            fp16: false,
            pack2: false,
        };
        assert_eq!(
            p.io,
            StageIo::Ms(MeshIo {
                outputs: vec![out(1, 0), out(0, 0x82)],
                clip_cntl: 0x0040_000F,
                threads: 128,
                max_vertices: 128,
                max_primitives: 64,
                topology: 2,
                lds_bytes: 16,
            })
        );
    }

    #[test]
    fn reads_the_entry_float_mode_only_where_the_record_vouches_for_it() {
        let read = |stage: HwStage, info: u32, mode: u32| {
            let code = if stage == HwStage::Ps { &PS_CODE[..] } else { &VS_CODE[..] };
            let mut blob = fssm(&[(stage, code)]);
            set_stage_info(&mut blob, stage, info, mode);
            native_programs(&part(&[(KIND_NATIVE, &xbch(&blob))])).unwrap()[0].float_mode
        };
        assert_eq!(read(HwStage::Cs, 0x0002_0306, 0xC0), Some(0xC0));
        assert_eq!(read(HwStage::Cs, 0x0002_0306, 0xCC), Some(0xCC));
        assert_eq!(read(HwStage::Cs, 0x0002_0306, 0), Some(0));
        assert_eq!(read(HwStage::Cs, 0x0001_0306, 0xC0), None, "format version 1");
        assert_eq!(read(HwStage::Cs, 0x0002_0105, 0xC0), None, "a pixel record");
        assert_eq!(read(HwStage::Cs, 0x0002_0307, 0xC0), None, "a mesh record");
        assert_eq!(read(HwStage::Cs, 0x0002_0306, 0x1C0), None, "a mode past a byte");
        assert_eq!(read(HwStage::Cs, 0x0002_0306, 0x8000_00C0), None, "a mode past a byte");
        assert_eq!(read(HwStage::Cs, 0, 0xC0), None, "no stage info");
        for (stage, pal) in [
            (HwStage::Vs, 4),
            (HwStage::Ps, 5),
            (HwStage::Cs, 6),
            (HwStage::Ms, 7),
        ] {
            assert_eq!(read(stage, 0x0002_0000 | pal, 0xC0), Some(0xC0), "{stage:?}");
            assert_eq!(read(stage, 0x0002_0000 | (pal ^ 1), 0xC0), None, "{stage:?}");
        }
    }

    #[test]
    fn compute_dispatch_settings() {
        // 5 user SGPRs, group id x and y, thread ids in v0-v1, 1 KiB LDS.
        let cs = ComputeIo {
            rsrc2: 0x1098A,
            threads: [16, 16, 1],
        };
        assert_eq!(cs.user_sgprs(), 5);
        assert_eq!(cs.system_sgprs(), ([Some(5), Some(6), None], None));
        assert_eq!((cs.thread_id_vgprs(), cs.lds_bytes()), (2, 1024));
        // 6 user SGPRs, all three group ids, v0-v2, no LDS.
        let cs = ComputeIo {
            rsrc2: 0x138C,
            threads: [8, 8, 1],
        };
        assert_eq!(cs.system_sgprs(), ([Some(6), Some(7), Some(8)], None));
        assert_eq!((cs.thread_id_vgprs(), cs.lds_bytes()), (3, 0));
    }

    #[test]
    fn initialized_sgprs_covers_user_system_and_scratch() {
        // 5 user SGPRs, group ids x and y (s5, s6), no scratch: s0..=s6.
        let cs = ComputeIo {
            rsrc2: 0x1098A,
            threads: [16, 16, 1],
        };
        assert_eq!(cs.initialized_sgprs(), 7);
        // All three group ids after 6 user SGPRs, plus the info SGPR: s0..=s9.
        let cs = ComputeIo {
            rsrc2: 0x78C,
            threads: [8, 8, 1],
        };
        assert_eq!(cs.initialized_sgprs(), 10);
        // The same with scratch enabled adds the wave offset: s0..=s10.
        let cs = ComputeIo {
            rsrc2: 0x78D,
            threads: [8, 8, 1],
        };
        assert_eq!(cs.initialized_sgprs(), 11);
    }

    #[test]
    fn reads_every_native_blob() {
        let es = xbch(&fssm(&[(HwStage::Es, &VS_CODE)]));
        let vs = xbch(&fssm(&[(HwStage::Vs, &VS_CODE)]));
        let data = part(&[(0x12, &[0; 16]), (KIND_NATIVE, &es), (KIND_NATIVE, &vs)]);
        let stages: Vec<_> = native_programs(&data)
            .unwrap()
            .iter()
            .map(|p| p.stage)
            .collect();
        assert_eq!(stages, [HwStage::Es, HwStage::Vs]);
    }

    #[test]
    fn pc_layout_has_none() {
        assert!(native_programs(&[0u8; 64]).unwrap().is_empty());
        assert!(
            native_programs(&part(&[(0x0a, b"xbop")]))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn rejects_corrupt_blobs() {
        let good = xbch(&fssm(&[(HwStage::Ls, &VS_CODE)]));
        let corrupt = |at: usize, byte: u8| {
            let mut blob = good.clone();
            blob[at] = byte;
            native_programs(&part(&[(KIND_NATIVE, &blob)]))
        };
        assert!(corrupt(4, 9).is_err(), "unknown version");
        assert!(corrupt(16, 0xFF).is_err(), "stated size");
        assert!(corrupt(XBCH_HEADER + 2, 0xFF).is_err(), "zlib stream");
        assert!(native_programs(&part(&[(KIND_NATIVE, &good[..20])])).is_err());

        let mut bad_record = fssm(&[(HwStage::Ls, &VS_CODE)]);
        let at = FSSM_HEADER + slot(HwStage::Ls);
        bad_record[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(native_programs(&part(&[(KIND_NATIVE, &xbch(&bad_record))])).is_err());
    }

    #[test]
    fn rejects_truncated_oversized_and_bad_checksum_xbch_streams() {
        let plain = fssm(&[(HwStage::Vs, &VS_CODE)]);
        let good = xbch(&plain);
        assert_eq!(unpack(&good).unwrap(), plain);

        // Truncated zlib stream (drop last byte, update packed length).
        let mut truncated = good[..good.len() - 1].to_vec();
        let new_packed = (truncated.len() - XBCH_HEADER) as u64;
        truncated[8..16].copy_from_slice(&new_packed.to_le_bytes());
        assert!(unpack(&truncated).is_err());

        // Stated unpacked size smaller than the inflated output.
        let mut oversized = good.clone();
        oversized[16..24].copy_from_slice(&((plain.len() - 1) as u64).to_le_bytes());
        assert!(unpack(&oversized).is_err());

        // Stated unpacked size larger than the inflated output.
        let mut underfilled = good.clone();
        underfilled[16..24].copy_from_slice(&((plain.len() + 1) as u64).to_le_bytes());
        assert!(unpack(&underfilled).is_err());

        // Corrupt Adler-32 trailer.
        let mut bad_adler = good.clone();
        *bad_adler.last_mut().unwrap() ^= 1;
        assert!(unpack(&bad_adler).is_err());
    }

    /// One 32-byte record with the fields [`records`] reads.
    fn record(tag: u8, kind: u8, root: u8, fields: [u32; 3], tail: [u8; 3]) -> [u8; 32] {
        let mut e = [0u8; 32];
        e[0] = tag;
        e[4] = kind;
        e[5] = root;
        e[8..12].copy_from_slice(&fields[0].to_le_bytes());
        e[12..16].copy_from_slice(&fields[1].to_le_bytes());
        e[16..20].copy_from_slice(&fields[2].to_le_bytes());
        e[20..23].copy_from_slice(&tail);
        e
    }

    const STRICT: RecordRules = RecordRules {
        constants: false,
        strides: false,
    };
    const PIECES: RecordRules = RecordRules {
        constants: true,
        strides: true,
    };

    #[test]
    fn records_read_resources_up_to_the_hash() {
        let mut recs = Vec::new();
        recs.extend_from_slice(&record(0x41, 0, 3, [4, 7, 99], [1, 0, 2]));
        // a view declaration is skipped
        recs.extend_from_slice(&record(0x42, 1, 3, [0, 7, 0], [0, 0, 0]));
        recs.extend_from_slice(&record(0x41, 3, 1, [0, 2, 55], [2, 2, 3]));
        recs.extend_from_slice(&record(0x41, 9, 4, [0, 5, 0], [0, 0, 1]));
        recs.extend_from_slice(&record(0x43, 0, 0, [0; 3], [0; 3]));
        // nothing after the hash record is looked at
        recs.extend_from_slice(&record(0x77, 0, 0, [0; 3], [0; 3]));
        let r = records(&recs, STRICT).unwrap();
        assert_eq!(r.used.len(), 3);
        assert!(r.used.iter().all(|u| u.stride == 0));
        assert_eq!(r.used[0].kind, ResourceType::Srv);
        assert_eq!(r.used[1].kind, ResourceType::Uav);
        assert_eq!(r.used[2].root, RootType::ImmediateSampler);
        // the immediate sampler owns no user SGPR
        assert_eq!(r.layout.len(), 2);
        assert_eq!((r.layout[0].root, r.layout[0].sgprs), (RootType::Table, 1));
        assert_eq!((r.layout[1].root, r.layout[1].sgprs), (RootType::Descriptor, 2));
        assert!(!r.heap_sampler);
        // the pieces' rules keep each record's stride
        let r = records(&recs, PIECES).unwrap();
        assert_eq!(r.used[0].stride, 99);
        assert_eq!(r.used[1].stride, 55);
    }

    #[test]
    fn records_refuse_unknown_tags_and_strict_root_constants() {
        let consts = record(0x41, 2, 0, [0, 0, 4], [1, 0, 0]);
        assert!(matches!(
            records(&consts, STRICT),
            Err(Malformed("an FSPX resource of an unknown root type"))
        ));
        let r = records(&consts, PIECES).unwrap();
        assert_eq!((r.layout[0].root, r.layout[0].sgprs), (RootType::Constants, 1));
        let odd = record(0x44, 0, 0, [0; 3], [0; 3]);
        assert!(matches!(
            records(&odd, PIECES),
            Err(Malformed("unknown FSPX metadata record"))
        ));
        // a short tail is not a record
        let mut short = record(0x41, 0, 3, [0, 1, 0], [1, 0, 0]).to_vec();
        short.extend_from_slice(&[0x99; 31]);
        assert_eq!(records(&short, PIECES).unwrap().used.len(), 1);
        assert!(records(&[], PIECES).unwrap().used.is_empty());
    }

    #[test]
    fn a_sampler_declaration_without_a_table_record_is_a_heap_sampler() {
        let mut decl = record(0x42, 0, 0, [0, 4, 0], [0; 3]);
        decl[9] = 3;
        assert!(records(&decl, PIECES).unwrap().heap_sampler);
        // a table record for that sampler register backs the declaration
        let mut backed = record(0x41, 1, 3, [0, 4, 0], [1, 0, 0]).to_vec();
        backed.extend_from_slice(&decl);
        assert!(!records(&backed, PIECES).unwrap().heap_sampler);
        // a declaration of another class is no sampler
        decl[9] = 1;
        assert!(!records(&decl, PIECES).unwrap().heap_sampler);
    }

    #[test]
    fn root_constants_are_sized_to_the_next_parameter() {
        let mut recs = Vec::new();
        recs.extend_from_slice(&record(0x41, 2, 0, [0, 0, 0], [1, 3, 0]));
        recs.extend_from_slice(&record(0x41, 0, 3, [0, 0, 0], [1, 6, 1]));
        recs.extend_from_slice(&record(0x41, 2, 0, [0, 1, 0], [1, 7, 2]));
        let mut r = records(&recs, PIECES).unwrap();
        size_constants(&mut r.layout, 9).unwrap();
        let sizes: Vec<_> = r.layout.iter().map(|p| (p.user_data, p.sgprs)).collect();
        assert_eq!(sizes, [(3, 3), (6, 1), (7, 2)]);
        // a parameter past the user SGPRs is refused
        let mut r = records(&recs, PIECES).unwrap();
        assert!(size_constants(&mut r.layout, 6).is_err());
    }
}
