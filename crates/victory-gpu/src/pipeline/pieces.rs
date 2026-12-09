//! Pipelines the title makes from loose pieces (Kemerd/VIctory-NVIDIA-RT,
//! GPL-3.0, "Pipelines from pieces"): device methods 0x218 (compute) and
//! 0x1c8 (graphics). Without the switch these slots answer as a miss of the
//! console's pipeline cache (`deserialize_graphics_x`), and the title makes
//! the pipeline from its stream instead. Their descriptions name a root
//! signature of ours and then pieces that lie apart in title memory, each as
//! an address and a length (`victory_shader::pieces` has the layouts of the
//! pieces themselves, and how they were worked out):
//!
//! ```text
//! compute, 0x48 bytes           graphics, 0x108 bytes
//! +0x00 root signature          +0x00 root signature
//! +0x08 packet (0x1c bytes)     +0x08 packet
//! +0x18 0x14 bytes, not read    +0x18 state piece
//! +0x28 code                    +0x28 pixel code, +0x38 pixel metadata
//! +0x38 metadata                +0x48 vertex code, +0x58 vertex metadata
//!                               +0x68 20 words, zero in every call seen
//! ```
//!
//! Switches, each read once:
//!
//! * `VICTORY_PIPELINE_PIECES=1` makes pipelines from pieces. Off by default.
//! * `VICTORY_PIPELINE_PIECES_ONLY` says which kind: `graphics` (the default,
//!   as upstream's launcher sets it: compute from pieces draws a grey world
//!   until its layout is right), `compute`, or `all`.
//! * `VICTORY_PIPELINE_PIECES_REFUSE_UNTRANSLATED=0` hands out a pipeline
//!   whose stage does not translate. By default every stage is translated
//!   when the pipeline is made and the pipeline is refused there if one does
//!   not: a pipeline handed out that never gets a host pipeline (D3D12 or
//!   Metal) drops all its draws, and the title, told it exists, never falls
//!   back to the one it makes from its stream. Stages that failed are listed
//!   beside the pipeline cache (`pieces-untranslated.bin`, keyed by the
//!   translator's identity) so a later run refuses them without translating.
//!
//! A refused description answers as with the switch off, so the renderer
//! falls back to the title's own pipeline.
//!
//! Where the bytes are: all of it is in title memory when the method is
//! called, and stays the title's. The packet and the state piece (under
//! 1 KiB together) are read to the stack, parsed and dropped. Each stage's
//! code and metadata are read once, straight into the container that
//! [`Shader`] then keeps, and from there on the pipeline is one like any
//! other: `hand_out` makes the object, and the Metal backend and the D3D12
//! host take its graphics state from the same [`m::PipelineStateInput`]
//! (`host::GraphicsState::from_input`).
//!
//! The containers are ours, so their hashes are not the title's: the hash a
//! pipeline is cached by (the host library, the translation cache, the Metal
//! shader manifest and `used-graphics-recipes.v1`) stays the container's,
//! which the same pieces always give again, and the title's own key of the
//! program (`Shader::is`, [`super::known`]) is what the layer's lists of
//! stock hashes match.

use std::borrow::Cow;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use victory_shader::ShaderError;
use victory_shader::pieces::{self, Draft, Graphics, Refusal, Registers};

use super::{Shader, shader_of};
use crate::backend::metal_render_map as m;
use crate::object::{HRESULT, Iid, This};

/// Whether `VICTORY_PIPELINE_PIECES=1` is set: the switch that makes
/// pipelines from the pieces of the console's two creation methods.
pub(crate) fn asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| std::env::var("VICTORY_PIPELINE_PIECES").is_ok_and(|v| v == "1"))
}

/// The two kinds of pipeline made from pieces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Compute,
    Graphics,
}

/// How a run makes pipelines from pieces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Switches {
    /// `VICTORY_PIPELINE_PIECES_ONLY`.
    only: Option<String>,
    /// Translate the stages at creation and refuse the pipeline if one does
    /// not translate.
    refuse: bool,
}

impl Switches {
    /// The run's, from the environment.
    fn run() -> &'static Switches {
        static RUN: OnceLock<Switches> = OnceLock::new();
        RUN.get_or_init(|| Switches {
            only: std::env::var("VICTORY_PIPELINE_PIECES_ONLY").ok(),
            refuse: !std::env::var("VICTORY_PIPELINE_PIECES_REFUSE_UNTRANSLATED").is_ok_and(|v| v == "0"),
        })
    }

    /// Whether pipelines of `kind` are made from pieces. Graphics only
    /// unless asked otherwise: compute from pieces stays off, and a value
    /// not understood keeps that default.
    fn allows(&self, kind: Kind) -> bool {
        match self.only.as_deref().map(str::trim) {
            Some("all" | "both") => true,
            Some("compute") => kind == Kind::Compute,
            _ => kind == Kind::Graphics,
        }
    }
}

/// Reads title memory at `src` into `dst`, all of it or nothing (false).
/// Nothing of the title's lies in the first 64 KiB.
pub(crate) fn read_title(src: *const u8, dst: &mut [u8]) -> bool {
    if (src as usize) < 0x1_0000 {
        return false;
    }
    #[cfg(windows)]
    {
        crate::host::read_into(src, dst)
    }
    // Tests off Windows: the "title memory" is the test's own.
    #[cfg(not(windows))]
    {
        // SAFETY: a test passes the address of `dst.len()` bytes of its own.
        unsafe { std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len()) };
        true
    }
}

/// A piece of a description: where it is in title memory and how long.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct Pair {
    address: u64,
    len: u64,
}

/// The description method 0x218 takes. What follows it in title memory is
/// the title's own, so no more than this is read.
#[repr(C)]
#[derive(Debug, Default)]
struct ComputeDesc {
    root: u64,
    packet: Pair,
    /// 0x14 bytes of pipeline metadata nothing here needs; another length
    /// would be another format.
    pipeline: Pair,
    code: Pair,
    metadata: Pair,
}
const _: () = assert!(size_of::<ComputeDesc>() == 0x48);

/// The description method 0x1c8 takes: the pixel stage before the vertex
/// stage (all four of its words zero where the pipeline has none), then
/// words that were zero in every call seen. They would be more stages, so a
/// description with any of them set is refused rather than drawn with two
/// stages of three.
#[repr(C)]
#[derive(Debug, Default)]
struct GraphicsDesc {
    root: u64,
    packet: Pair,
    state: Pair,
    pixel_code: Pair,
    pixel_metadata: Pair,
    vertex_code: Pair,
    vertex_metadata: Pair,
    rest: [u64; 20],
}
const _: () = assert!(size_of::<GraphicsDesc>() == 0x108);

/// A description read where the title has it; `None` if its first `least`
/// bytes are not there. What is not there of the rest reads as zero.
fn described<T: Default>(desc: *const u8, least: usize) -> Option<T> {
    let mut d = T::default();
    // SAFETY: the description structures are integers without padding, so
    // any bytes are a value of theirs; the slice is exactly `d`.
    let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut d).cast::<u8>(), size_of::<T>()) };
    let (must, rest) = bytes.split_at_mut(least.min(size_of::<T>()));
    if !read_title(desc, must) {
        return None;
    }
    if !rest.is_empty() && !read_title(desc.wrapping_add(must.len()), rest) {
        rest.fill(0);
    }
    Some(d)
}

/// A piece's length, if it is one a piece of its kind can have.
fn len(piece: Pair, most: usize) -> Result<usize, Refusal> {
    if piece.address < 0x1_0000 || piece.len == 0 || piece.len > most as u64 {
        return Err("a piece with no address or an implausible length");
    }
    Ok(piece.len as usize)
}

/// Reads all of a piece into `to`, which has its length.
fn read(piece: Pair, to: &mut [u8]) -> Result<(), Refusal> {
    if !read_title(piece.address as *const u8, to) {
        return Err("a piece that is not all there to read");
    }
    Ok(())
}

/// Whether a container made from pieces records its stage's entry FLOAT_MODE:
/// under any translation that reads it, `VICTORY_SHADER_F16_PACKED=1`
/// ([`victory_shader::emit::f16_packed_on`]), `VICTORY_SHADER_AGX_FP16_SAT_OPT`
/// (`fp16`/`all`, [`victory_shader::emit::agx_fp16_sat_opt`]), or
/// `VICTORY_SHADER_F16_NEAREST_NATIVE=1`
/// ([`victory_shader::emit::f16_nearest_native_on`]).
pub(crate) fn records_entry_mode(f16_packed: bool, f16_nearest_native: bool) -> bool {
    f16_packed || f16_nearest_native
}

/// `draft` with its stage's entry FLOAT_MODE (bits 12-19 of the packet's
/// PGM_RSRC1) recorded when `record` ([`records_entry_mode`]).
/// It goes into the container, so every key made from the container (the
/// translation cache, the host library, the Metal manifest, warm seeds) keys
/// on it; with both switches off the container stays as it was, byte for byte.
pub(crate) fn with_entry_mode(mut draft: Draft, record: bool) -> Draft {
    if record {
        draft.record_float_mode();
    }
    draft
}

/// A stage's container, whole: the code and the metadata read from title
/// memory into their places in `draft`, and the two checked against each
/// other.
fn filled(draft: Draft, code: Pair, metadata: Pair) -> Result<Vec<u8>, Refusal> {
    let record = records_entry_mode(
        victory_shader::emit::f16_packed_on() || victory_shader::emit::agx_fp16_sat_opt().fp16(),
        victory_shader::emit::f16_nearest_native_on(),
    );
    let mut draft = with_entry_mode(draft, record);
    read(code, &mut draft.bytes[draft.code.clone()])?;
    read(metadata, &mut draft.bytes[draft.metadata.clone()])?;
    pieces::check(&draft.bytes).map_err(|e| match e {
        ShaderError::Malformed(why) => why,
        ShaderError::Unsupported { what, .. } => what,
        _ => "pieces that do not parse",
    })?;
    Ok(draft.bytes)
}

/// The root signature a description names must be an object of ours. It is
/// not used further: as with every other pipeline, the root signature in
/// force at a draw is the command list's.
fn rooted(root: u64) -> Result<(), Refusal> {
    if crate::root::is_ours(root as This) {
        Ok(())
    } else {
        Err("a description whose first word is not a root signature of ours")
    }
}

/// The container of the compute program `d` describes.
fn compute_container(d: &ComputeDesc) -> Result<Vec<u8>, Refusal> {
    if d.packet.len != pieces::COMPUTE_PACKET as u64 || d.pipeline.len != pieces::COMPUTE_PIPELINE_PIECE as u64 {
        return Err("a compute description whose first pieces are not 0x1c and 0x14 bytes");
    }
    let mut packet = [0u8; pieces::COMPUTE_PACKET];
    len(d.packet, packet.len())?;
    read(d.packet, &mut packet)?;
    let draft = pieces::compute(&packet, len(d.code, pieces::MAX_CODE)?, len(d.metadata, pieces::MAX_METADATA)?)?;
    filled(draft, d.code, d.metadata)
}

/// Whether `container` is one made from pieces (it has their part).
pub(crate) fn is_pieces(container: &[u8]) -> bool {
    victory_shader::Container::parse(container).is_ok_and(|c| c.part(victory_shader::FourCC::PIECES).is_some())
}

/// The list of containers from pieces that did not translate, kept beside
/// the pipeline library.
const UNTRANSLATED: &str = "pieces-untranslated.bin";

/// The pipeline cache folder, once the run has one.
static FOLDER: OnceLock<PathBuf> = OnceLock::new();

/// Keeps the list of stages that did not translate, and the index of the
/// title's programs ([`super::known`]), in `dir`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn use_folder(dir: &Path) {
    let _ = FOLDER.set(dir.to_owned());
    if super::known::recording() {
        super::known::load(dir);
    }
}

/// Writes what the run noted ([`super::known`]) to the pipeline cache.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn save() {
    if let Some(dir) = FOLDER.get()
        && super::known::recording()
    {
        super::known::save(dir);
    }
}

/// The keys in the file `path` (32 bytes each, a torn end ignored); empty
/// if there is no such file.
fn load_untranslated(path: &Path) -> HashSet<[u8; 32]> {
    let bytes = std::fs::read(path).unwrap_or_default();
    bytes.as_chunks::<32>().0.iter().copied().collect()
}

/// Adds `key` to the file `path`. Only ever appended to, under a lock: the
/// workers that translate write from several threads.
fn append_untranslated(path: &Path, key: &[u8; 32]) {
    use std::io::Write;
    static WRITING: Mutex<()> = Mutex::new(());
    let _writing = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let written = path
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::OpenOptions::new().create(true).append(true).open(path))
        .and_then(|mut f| f.write_all(key));
    if let Err(e) = written {
        tracing::warn!(error = %e, "the list of pieces that did not translate was not written");
    }
}

/// The keys known from earlier runs (and this one).
fn untranslated() -> &'static RwLock<HashSet<[u8; 32]>> {
    static KNOWN: OnceLock<RwLock<HashSet<[u8; 32]>>> = OnceLock::new();
    KNOWN.get_or_init(|| {
        let keys = FOLDER
            .get()
            .filter(|_| asked() && Switches::run().refuse)
            .map(|dir| load_untranslated(&dir.join(UNTRANSLATED)))
            .unwrap_or_default();
        if !keys.is_empty() {
            tracing::info!(stages = keys.len(), "pieces that did not translate in earlier runs are refused");
        }
        RwLock::new(keys)
    })
}

/// A failed translation of `container` (any thread): one from pieces is
/// kept for this run and the next, which refuse it at creation.
pub(crate) fn note_untranslated(container: &[u8]) {
    if !asked() || !Switches::run().refuse || !is_pieces(container) {
        return;
    }
    let key = crate::shader_cache::untranslated_key(container);
    if !untranslated().write().unwrap_or_else(|e| e.into_inner()).insert(key) {
        return;
    }
    if let Some(dir) = FOLDER.get() {
        append_untranslated(&dir.join(UNTRANSLATED), &key);
    }
}

/// Refuses a description with a stage that did not translate before. Title
/// thread: an empty list costs nothing, otherwise one BLAKE3 per stage.
fn refuse_untranslated<'a>(stages: impl Iterator<Item = &'a [u8]>) -> Result<(), Refusal> {
    let known = untranslated().read().unwrap_or_else(|e| e.into_inner());
    if known.is_empty() {
        return Ok(());
    }
    for stage in stages {
        if known.contains(&crate::shader_cache::untranslated_key(stage)) {
            return Err("a stage that did not translate in an earlier run of this translator");
        }
    }
    Ok(())
}

/// Translates `shaders` now, on the title's thread, and refuses the pipeline
/// when one of them does not translate. The shader cache makes a stage seen
/// before cost a lookup; a new one is translated here instead of on a
/// worker, once.
fn refuse_failed(switches: &Switches, shaders: &[Arc<Shader>]) -> Result<(), Refusal> {
    if switches.refuse && shaders.iter().any(|s| s.translation().is_none()) {
        return Err("a stage that does not translate");
    }
    Ok(())
}

/// Device methods 0x218 and 0x1c8 with `VICTORY_PIPELINE_PIECES=1`: the
/// answer of a pipeline made from the pieces `desc` names, or `None` when
/// the description is refused (its reason is logged once) or the switch is
/// unset, and the method answers as without the switch.
pub(crate) fn made(kind: Kind, desc: *const u8, iid: *const Iid, out: *mut This) -> Option<HRESULT> {
    if !asked() {
        return None;
    }
    let made = match kind {
        Kind::Compute => compute(Switches::run(), desc, iid, out),
        Kind::Graphics => graphics(Switches::run(), desc, iid, out),
    };
    match made {
        Ok(answer) => Some(answer),
        Err(why) => {
            // (a handful of reasons at most: each is a string of the
            // parsers', so the list stays short)
            static REFUSED: Mutex<Vec<&str>> = Mutex::new(Vec::new());
            let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
            if !refused.contains(&why) {
                refused.push(why);
                tracing::warn!(
                    ?kind,
                    "a pipeline is not made from its pieces, the title makes its own: {why} (logged once for this reason)"
                );
            }
            None
        }
    }
}

/// The kind of pipeline the run leaves to the title.
const KIND_LEFT: Refusal = "a kind of pipeline left to the title (VICTORY_PIPELINE_PIECES_ONLY)";

/// Device method 0x218: a compute pipeline from the pieces `desc` names,
/// or why it is not made.
fn compute(switches: &Switches, desc: *const u8, iid: *const Iid, out: *mut This) -> Result<HRESULT, Refusal> {
    if !switches.allows(Kind::Compute) {
        return Err(KIND_LEFT);
    }
    let d: ComputeDesc = described(desc, size_of::<ComputeDesc>()).ok_or("a description that is not there to read")?;
    rooted(d.root)?;
    let container = compute_container(&d)?;
    refuse_untranslated(std::iter::once(container.as_slice()))?;
    let shader = shader_of("compute", Cow::Owned(container));
    refuse_failed(switches, std::slice::from_ref(&shader))?;
    Ok(handed(vec![shader], None, iid, out))
}

/// Refuses a description whose words after the vertex stage are not zero.
/// They are room for five more stage slots of four words (a guess, no
/// capture had any set), and which stage a slot is was not captured either,
/// so each refusal names the slot and the first call of each logs its words.
fn other_stages(rest: &[u64; 20]) -> Result<(), Refusal> {
    let Some(slot) = rest.chunks(4).position(|w| w.iter().any(|&v| v != 0)) else {
        return Ok(());
    };
    let why = [
        "a graphics description with a stage in its first extra slot (+0x68)",
        "a graphics description with a stage in its second extra slot (+0x88)",
        "a graphics description with a stage in its third extra slot (+0xa8)",
        "a graphics description with a stage in its fourth extra slot (+0xc8)",
        "a graphics description with a stage in its fifth extra slot (+0xe8)",
    ][slot.min(4)];
    static SEEN: Mutex<[bool; 5]> = Mutex::new([false; 5]);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !std::mem::replace(&mut seen[slot.min(4)], true) {
        let w = &rest[slot * 4..slot * 4 + 4];
        tracing::warn!(
            words = format_args!("{:#x} {:#x} {:#x} {:#x}", w[0], w[1], w[2], w[3]),
            "a pipeline from pieces is not made: {why} (logged once for this slot)"
        );
    }
    Err(why)
}

/// The containers of the stages `d` describes, vertex first, and the
/// pipeline's state.
type Parts = (Vec<(&'static str, Vec<u8>)>, m::PipelineStateInput);

fn graphics_parts(d: &GraphicsDesc) -> Result<Parts, Refusal> {
    other_stages(&d.rest)?;
    // A pixel stage is there whole or not at all.
    let pixel = [d.pixel_code, d.pixel_metadata];
    let has_pixel = pixel.iter().any(|p| p.address != 0 || p.len != 0);
    // The packet and the state piece, on the stack.
    let (mut packet, mut state) = ([0u8; pieces::MAX_PACKET], [0u8; pieces::MAX_STATE]);
    let packet = &mut packet[..len(d.packet, pieces::MAX_PACKET)?];
    let state = &mut state[..len(d.state, pieces::MAX_STATE)?];
    read(d.packet, packet)?;
    read(d.state, state)?;
    let g = Graphics::parse(packet, state, has_pixel).inspect_err(|why| unparsed(why, packet, state))?;
    // The state before any code is read: most refusals are decided here.
    let host = state_of(&g)?;
    let stage = |code: Pair, metadata: Pair, draft: fn(&Graphics, usize, usize) -> Result<Draft, Refusal>| {
        let draft = draft(&g, len(code, pieces::MAX_CODE)?, len(metadata, pieces::MAX_METADATA)?)?;
        filled(draft, code, metadata)
    };
    let mut stages = vec![("vertex", stage(d.vertex_code, d.vertex_metadata, Graphics::vertex)?)];
    if has_pixel {
        stages.push(("pixel", stage(d.pixel_code, d.pixel_metadata, Graphics::pixel)?));
    }
    Ok((stages, host))
}

/// Device method 0x1c8: a graphics pipeline from the pieces `desc` names,
/// or why it is not made.
fn graphics(switches: &Switches, desc: *const u8, iid: *const Iid, out: *mut This) -> Result<HRESULT, Refusal> {
    if !switches.allows(Kind::Graphics) {
        return Err(KIND_LEFT);
    }
    // (what is not there of the words after the stages reads as zero)
    let d: GraphicsDesc = described(desc, 0x68).ok_or("a description that is not there to read")?;
    rooted(d.root)?;
    let (stages, state) = graphics_parts(&d)?;
    refuse_untranslated(stages.iter().map(|(_, bytes)| bytes.as_slice()))?;
    let shaders: Vec<Arc<Shader>> = stages.into_iter().map(|(stage, bytes)| shader_of(stage, Cow::Owned(bytes))).collect();
    refuse_failed(switches, &shaders)?;
    Ok(handed(shaders, Some(state), iid, out))
}

/// Hands out the pipeline object, with the host's graphics state made from
/// `state` (the Metal backend takes it back as the same input).
fn handed(shaders: Vec<Arc<Shader>>, state: Option<m::PipelineStateInput>, iid: *const Iid, out: *mut This) -> HRESULT {
    #[cfg(windows)]
    let graphics = state.map(|s| Box::new(super::host::GraphicsState::from_input(&s)));
    #[cfg(not(windows))]
    let _ = state;
    super::hand_out(
        shaders,
        #[cfg(windows)]
        graphics,
        iid,
        out,
    )
}

/// Says once per reason what the registers of a packet that does not parse
/// hold. Log only: nothing is kept.
fn unparsed(why: &Refusal, packet: &[u8], state: &[u8]) {
    static SEEN: Mutex<Vec<&str>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.contains(why) {
        return;
    }
    seen.push(why);
    tracing::warn!(
        registers = %Graphics::describe(packet, state),
        "a graphics packet is not parsed: {why} (logged once for this reason)"
    );
}

/// A register value this module has no host state for.
fn unknown(what: Refusal, register: &'static str, value: u32) -> Refusal {
    static SEEN: Mutex<Vec<&str>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&what) {
        seen.push(what);
        tracing::warn!(
            register,
            value = format_args!("{value:#x}"),
            "a pipeline from pieces is not made: {what} (logged once for this reason)"
        );
    }
    what
}

/// D3D12 and DXGI numbers the state is written in (`metal_render_map`
/// keeps D3D12's raw values).
mod d3d {
    pub(super) const BLEND_ZERO: i32 = 1;
    pub(super) const BLEND_ONE: i32 = 2;
    pub(super) const BLEND_SRC_COLOR: i32 = 3;
    pub(super) const BLEND_INV_SRC_COLOR: i32 = 4;
    pub(super) const BLEND_SRC_ALPHA: i32 = 5;
    pub(super) const BLEND_INV_SRC_ALPHA: i32 = 6;
    pub(super) const BLEND_DEST_ALPHA: i32 = 7;
    pub(super) const BLEND_INV_DEST_ALPHA: i32 = 8;
    pub(super) const BLEND_DEST_COLOR: i32 = 9;
    pub(super) const BLEND_INV_DEST_COLOR: i32 = 10;
    pub(super) const BLEND_BLEND_FACTOR: i32 = 14;
    pub(super) const BLEND_INV_BLEND_FACTOR: i32 = 15;
    pub(super) const BLEND_SRC1_COLOR: i32 = 16;
    pub(super) const BLEND_INV_SRC1_COLOR: i32 = 17;
    pub(super) const BLEND_SRC1_ALPHA: i32 = 18;
    pub(super) const BLEND_INV_SRC1_ALPHA: i32 = 19;
    pub(super) const BLEND_OP_ADD: i32 = 1;
    pub(super) const BLEND_OP_SUBTRACT: i32 = 2;
    pub(super) const BLEND_OP_REV_SUBTRACT: i32 = 3;
    pub(super) const BLEND_OP_MIN: i32 = 4;
    pub(super) const BLEND_OP_MAX: i32 = 5;
    pub(super) const LOGIC_OP_NOOP: i32 = 4;
    pub(super) const FILL_SOLID: i32 = 3;
    pub(super) const CULL_NONE: i32 = 1;
    pub(super) const CULL_FRONT: i32 = 2;
    pub(super) const CULL_BACK: i32 = 3;
    pub(super) const COMPARISON_LESS: i32 = 2;
    pub(super) const COMPARISON_ALWAYS: i32 = 8;
    pub(super) const STENCIL_KEEP: i32 = 1;
    pub(super) const STENCIL_ZERO: i32 = 2;
    pub(super) const STENCIL_REPLACE: i32 = 3;
    pub(super) const STENCIL_INCR_SAT: i32 = 4;
    pub(super) const STENCIL_DECR_SAT: i32 = 5;
    pub(super) const STENCIL_INVERT: i32 = 6;
    pub(super) const STENCIL_INCR: i32 = 7;
    pub(super) const STENCIL_DECR: i32 = 8;
    pub(super) const PER_VERTEX: i32 = 0;
    pub(super) const UNKNOWN: i32 = 0;
    pub(super) const D32_FLOAT_S8X24_UINT: i32 = 20;
    pub(super) const D32_FLOAT: i32 = 40;
    pub(super) const D24_UNORM_S8_UINT: i32 = 45;
    pub(super) const D16_UNORM: i32 = 55;
}

/// The depth-stencil view format for the state piece's depth format byte,
/// `None` for one that has no depth-stencil format. D3D12 has four of those
/// and a pipeline's must be one of them. The same bits are also named by the
/// typeless and shader-view formats of their families, which a title may
/// give for the texture it renders depth into, so those map to the member of
/// the family that is a depth-stencil format. The console's 16-bit depth
/// with 8-bit stencil (118, and its two view formats) is the 24-bit one on
/// the host, as for the title's textures.
fn depth_format_of(format: u8) -> Option<i32> {
    Some(match crate::resource::pc_format(format.into()) {
        0 => d3d::UNKNOWN,
        // R32G8X24_TYPELESS, D32_FLOAT_S8X24_UINT, R32_FLOAT_X8X24_TYPELESS, X32_TYPELESS_G8X24_UINT
        19..=22 => d3d::D32_FLOAT_S8X24_UINT,
        // R32_TYPELESS, D32_FLOAT, R32_FLOAT (as a depth texture's view)
        39..=41 => d3d::D32_FLOAT,
        // R24G8_TYPELESS, D24_UNORM_S8_UINT, R24_UNORM_X8_TYPELESS, X24_TYPELESS_G8_UINT
        44..=47 => d3d::D24_UNORM_S8_UINT,
        // R16_TYPELESS, D16_UNORM and R16_UNORM
        53 | 55 | 56 => d3d::D16_UNORM,
        _ => return None,
    })
}

/// D3D12's defaults, as `host::GraphicsState::default` has them.
fn default_state() -> m::PipelineStateInput {
    let target = m::RtBlend {
        blend_enable: false,
        logic_op_enable: false,
        src_blend: d3d::BLEND_ONE,
        dest_blend: d3d::BLEND_ZERO,
        blend_op: d3d::BLEND_OP_ADD,
        src_blend_alpha: d3d::BLEND_ONE,
        dest_blend_alpha: d3d::BLEND_ZERO,
        blend_op_alpha: d3d::BLEND_OP_ADD,
        logic_op: d3d::LOGIC_OP_NOOP,
        render_target_write_mask: 0xf,
    };
    let keep = m::StencilFaceDesc {
        fail_op: d3d::STENCIL_KEEP,
        depth_fail_op: d3d::STENCIL_KEEP,
        pass_op: d3d::STENCIL_KEEP,
        func: d3d::COMPARISON_ALWAYS,
    };
    m::PipelineStateInput {
        blend: m::BlendDesc {
            alpha_to_coverage: false,
            independent_blend_enable: false,
            render_targets: [target; 8],
        },
        rasterizer: m::RasterizerDesc {
            fill_mode: d3d::FILL_SOLID,
            cull_mode: d3d::CULL_BACK,
            front_counter_clockwise: false,
            depth_bias: 0,
            depth_bias_clamp: 0.0,
            slope_scaled_depth_bias: 0.0,
            depth_clip_enable: true,
            multisample_enable: false,
            antialiased_line_enable: false,
            forced_sample_count: 0,
            conservative_raster_enable: false,
        },
        depth_stencil: m::DepthStencilDesc {
            depth_enable: true,
            depth_write_mask: true,
            depth_func: d3d::COMPARISON_LESS,
            stencil_enable: false,
            stencil_read_mask: 0xff,
            stencil_write_mask: 0xff,
            front: keep,
            back: keep,
        },
        rtv_formats: [0; 8],
        num_render_targets: 0,
        dsv_format: d3d::UNKNOWN,
        sample_count: 1,
        primitive_topology_type: 0,
        strip_cut: 0,
        elements: Vec::new(),
    }
}

/// The host's graphics state for a packet's registers and its state piece.
///
/// The registers are the console GPU's own, and nothing in a description
/// says what the title asked for in D3D12 terms, so each field is mapped by
/// the hardware's definition of it and a value outside what that covers
/// refuses the pipeline: a pipeline that draws with the wrong state is
/// worse than one that is missing.
fn state_of(g: &Graphics) -> Result<m::PipelineStateInput, Refusal> {
    let r: &Registers = &g.registers;
    let mut s = default_state();

    // Render targets and the depth buffer: DXGI numbers, as in a stream.
    s.num_render_targets = u32::from(g.targets);
    for (to, &format) in s.rtv_formats.iter_mut().zip(&g.target_formats) {
        *to = crate::resource::target_format(crate::resource::pc_format(format.into())) as i32;
    }
    let Some(depth_format) = depth_format_of(g.depth_format) else {
        return Err(unknown(
            "a depth format that is not handled",
            "the state piece's depth format",
            g.depth_format.into(),
        ));
    };
    s.dsv_format = depth_format;
    // 3 triangles; 19 the console's rectangles, which the host draws as
    // triangles (D3D12 with its rectangle geometry stage, Metal by expanding
    // them), as for a stream that names them.
    s.primitive_topology_type = i32::from(g.topology);

    // The input layout: every element in slot 0, per vertex, at the byte
    // offset the piece gives, under its semantic name and index (the names
    // are plain semantics, checked by the parser; Metal finds each attribute
    // by name and index too).
    s.elements = g
        .elements
        .iter()
        .map(|e| m::InputElement {
            semantic_name: e.name.clone(),
            semantic_index: e.index,
            format: crate::resource::pc_format(e.format) as i32,
            input_slot: 0,
            aligned_byte_offset: e.offset,
            slot_class: d3d::PER_VERTEX,
            instance_step_rate: 0,
        })
        .collect();

    // CB_COLOR_CONTROL: DISABLE_DUAL_QUAD (bit 0), ENABLE_1FRAG_PS_INVOKE
    // (1), DEGAMMA_ENABLE (3), MODE (4-6: 1 normal, 0 no colour written)
    // and ROP3 (16-23: 0xcc copies the source). DISABLE_DUAL_QUAD only turns
    // the render backend's blend optimisations off; what is drawn is the
    // same, so it maps to nothing.
    let cc = r.cb_color_control;
    if cc & !0x00ff_0071 != 0 {
        return Err(unknown(
            if cc & 2 != 0 {
                "CB_COLOR_CONTROL ENABLE_1FRAG_PS_INVOKE (bit 1)"
            } else if cc & 8 != 0 {
                "CB_COLOR_CONTROL DEGAMMA_ENABLE (bit 3)"
            } else {
                "CB_COLOR_CONTROL bits outside its documented fields"
            },
            "CB_COLOR_CONTROL",
            cc,
        ));
    }
    if cc >> 16 != 0xcc {
        return Err(unknown("CB_COLOR_CONTROL ROP3 (bits 16-23) other than copy", "CB_COLOR_CONTROL", cc));
    }
    let colour = match cc >> 4 & 7 {
        1 => true,
        0 => false,
        _ => {
            return Err(unknown(
                "CB_COLOR_CONTROL MODE (bits 4-6) other than disabled and normal",
                "CB_COLOR_CONTROL",
                cc,
            ));
        }
    };
    // CB_BLENDn_CONTROL: colour source (bits 0-4), function (5-7) and
    // destination (8-12), the same for alpha from bit 16, separate alpha
    // (29), enable (30). CB_TARGET_MASK: four write bits a target.
    //
    // The numbering is Mesa's `BlendOp` of gfx6-gfx10.3
    // (src/amd/registers/gfx103.json; gfx11 renumbers 11 and up). 11 and 12
    // (BOTH_SRC_ALPHA, BOTH_INV_SRC_ALPHA) are Direct3D 9's, which Mesa never
    // sets, and 19 and 20 (the constant's alpha) need D3D12's ALPHA_FACTOR,
    // which only some devices have and Metal's blend colour does not split
    // out: all four stay refused. The constant is the title's
    // OMSetBlendFactor, which the Metal backend sets as the blend colour.
    let factor = |v: u32| match v {
        // zero, one, source colour and its inverse, source alpha and its
        // inverse, destination alpha and its inverse, destination colour
        // and its inverse, source alpha saturated
        0..=10 => Some(v as i32 + 1),
        // constant colour and its inverse
        13 => Some(d3d::BLEND_BLEND_FACTOR),
        14 => Some(d3d::BLEND_INV_BLEND_FACTOR),
        // the second colour export: colour and alpha, and their inverses
        15 => Some(d3d::BLEND_SRC1_COLOR),
        16 => Some(d3d::BLEND_INV_SRC1_COLOR),
        17 => Some(d3d::BLEND_SRC1_ALPHA),
        18 => Some(d3d::BLEND_INV_SRC1_ALPHA),
        _ => None,
    };
    // The alpha channel has no colour to blend with: the hardware reads a
    // colour factor there as the alpha of the same operand, while D3D12 (and
    // Metal, through it) refuses the colour factors in the alpha slots.
    let for_alpha = |b: Option<i32>| {
        b.map(|b| match b {
            d3d::BLEND_SRC_COLOR => d3d::BLEND_SRC_ALPHA,
            d3d::BLEND_INV_SRC_COLOR => d3d::BLEND_INV_SRC_ALPHA,
            d3d::BLEND_DEST_COLOR => d3d::BLEND_DEST_ALPHA,
            d3d::BLEND_INV_DEST_COLOR => d3d::BLEND_INV_DEST_ALPHA,
            d3d::BLEND_SRC1_COLOR => d3d::BLEND_SRC1_ALPHA,
            d3d::BLEND_INV_SRC1_COLOR => d3d::BLEND_INV_SRC1_ALPHA,
            other => other,
        })
    };
    let function = |v: u32| match v {
        0 => Some(d3d::BLEND_OP_ADD),
        1 => Some(d3d::BLEND_OP_SUBTRACT),
        2 => Some(d3d::BLEND_OP_MIN),
        3 => Some(d3d::BLEND_OP_MAX),
        4 => Some(d3d::BLEND_OP_REV_SUBTRACT),
        _ => None,
    };
    for (n, to) in s.blend.render_targets.iter_mut().enumerate() {
        let v = r.cb_blend_control[n];
        to.render_target_write_mask = if colour { r.cb_target_mask >> (4 * n) & 0xf } else { 0 };
        if v & 1 << 30 == 0 {
            continue;
        }
        // With one set of factors for both, alpha takes colour's (as alpha
        // factors, see `for_alpha`).
        let alpha = if v & 1 << 29 != 0 { v >> 16 } else { v };
        let fields = (
            factor(v & 0x1f),
            factor(v >> 8 & 0x1f),
            function(v >> 5 & 7),
            for_alpha(factor(alpha & 0x1f)),
            for_alpha(factor(alpha >> 8 & 0x1f)),
            function(alpha >> 5 & 7),
        );
        let (Some(src), Some(dst), Some(op), Some(src_alpha), Some(dst_alpha), Some(op_alpha)) = fields else {
            return Err(unknown("a blend factor or function that is not handled", "CB_BLEND_CONTROL", v));
        };
        // Dual-source blending: D3D12 wants the program to write SV_Target0
        // and SV_Target1 and one render target bound, and the Metal backend
        // takes the same form (its dual-source fragment variant, on colour
        // 0 when the program writes outputs 0 and 1). The pixel stage
        // declares SV_Target<n> for every export of SPI_SHADER_COL_FORMAT,
        // so the second export is SV_Target1; only that form is taken, on
        // target 0.
        let dual = |b: i32| {
            matches!(
                b,
                d3d::BLEND_SRC1_COLOR | d3d::BLEND_INV_SRC1_COLOR | d3d::BLEND_SRC1_ALPHA | d3d::BLEND_INV_SRC1_ALPHA
            )
        };
        if [src, dst, src_alpha, dst_alpha].into_iter().any(dual) {
            let exports = g.colour_exports();
            if n != 0 || g.targets != 1 || exports & 0xf == 0 || exports & 0xf0 == 0 || exports >> 8 != 0 {
                return Err(unknown(
                    "dual-source blending other than on the only render target, fed by exactly two colour exports",
                    "CB_BLEND_CONTROL",
                    v,
                ));
            }
        }
        // (bits 13-15 and 31, the latter the raster operation's switch,
        // were set or clear without any other change)
        to.blend_enable = true;
        (to.src_blend, to.dest_blend, to.blend_op) = (src, dst, op);
        (to.src_blend_alpha, to.dest_blend_alpha, to.blend_op_alpha) = (src_alpha, dst_alpha, op_alpha);
    }
    // One description for all targets where they agree, as the title's
    // other pipelines have it.
    let first = (r.cb_blend_control[0], s.blend.render_targets[0].render_target_write_mask);
    let same = (0..8).all(|n| (r.cb_blend_control[n], s.blend.render_targets[n].render_target_write_mask) == first);
    s.blend.independent_blend_enable = !same;

    // PA_SU_SC_MODE_CNTL: cull front (bit 0), cull back (1), FACE (2);
    // every other bit as in all calls seen (filled polygons, no offset in
    // use: the three dwords of the offset were zero, or the packet was
    // refused).
    let raster = r.pa_su_sc_mode_cntl;
    if raster & !7 != 0x0020_1a40 {
        return Err(unknown("a polygon mode that is not handled", "PA_SU_SC_MODE_CNTL", raster));
    }
    s.rasterizer.cull_mode = match raster & 3 {
        0 => d3d::CULL_NONE,
        1 => d3d::CULL_FRONT,
        2 => d3d::CULL_BACK,
        _ => return Err(unknown("culling of both faces", "PA_SU_SC_MODE_CNTL", raster)),
    };
    // FACE 0: counter-clockwise front faces, as the hardware defines it.
    s.rasterizer.front_counter_clockwise = raster & 4 == 0;
    // PA_CL_CLIP_CNTL: the D3D clip space, with or without the depth clip
    // (near and far together).
    s.rasterizer.depth_clip_enable = match r.pa_cl_clip_cntl {
        0x0008_0000 => true,
        0x0c08_0000 => false,
        v => return Err(unknown("a clip control that is not handled", "PA_CL_CLIP_CNTL", v)),
    };

    // DB_DEPTH_CONTROL: stencil enable (bit 0), depth enable (1), depth
    // write (2), depth function (4-6), back face stencil (7), stencil
    // function (8-10), back face stencil function (20-22). Bit 3 is the
    // depth bounds test, which needs bounds no one sets for these.
    let depth = r.db_depth_control;
    if depth & !0x0070_07f7 != 0 {
        return Err(unknown("a depth control bit that is not handled", "DB_DEPTH_CONTROL", depth));
    }
    // The hardware counts comparisons from never (0) to always (7), D3D12
    // from 1.
    let compare = |v: u32| (v & 7) as i32 + 1;
    let d = &mut s.depth_stencil;
    d.depth_enable = depth & 2 != 0;
    d.depth_write_mask = depth & 4 != 0;
    d.depth_func = compare(depth >> 4);
    d.stencil_enable = depth & 1 != 0;
    if depth & 1 != 0 {
        // DB_STENCILREFMASK: read mask (bits 8-15), write mask (16-23), the
        // value operations add (24-31); D3D12 has one of each for both
        // faces and adds 1. The reference is the draw's.
        let masks = r.db_stencilrefmask;
        if masks != r.db_stencilrefmask_bf || masks >> 24 != 1 {
            return Err(unknown("stencil masks that differ by face", "DB_STENCILREFMASK", masks));
        }
        d.stencil_read_mask = (masks >> 8) as u8;
        d.stencil_write_mask = (masks >> 16) as u8;
        // DB_STENCIL_CONTROL: fail, pass, depth fail, four bits each, then
        // the same for back faces.
        let operation = |v: u32| match v & 0xf {
            0 => Some(d3d::STENCIL_KEEP),
            1 => Some(d3d::STENCIL_ZERO),
            3 => Some(d3d::STENCIL_REPLACE),
            5 => Some(d3d::STENCIL_INCR_SAT),
            6 => Some(d3d::STENCIL_DECR_SAT),
            7 => Some(d3d::STENCIL_INVERT),
            8 => Some(d3d::STENCIL_INCR),
            9 => Some(d3d::STENCIL_DECR),
            _ => None,
        };
        let face = |ops: u32, func: u32| {
            Some(m::StencilFaceDesc {
                fail_op: operation(ops)?,
                pass_op: operation(ops >> 4)?,
                depth_fail_op: operation(ops >> 8)?,
                func: compare(func),
            })
        };
        let ops = r.db_stencil_control;
        let front = face(ops, depth >> 8);
        // Without the back face's own state, back faces take the front's.
        let back = if depth & 0x80 != 0 { face(ops >> 12, depth >> 20) } else { front };
        let (Some(front), Some(back)) = (front, back) else {
            return Err(unknown("a stencil operation that is not handled", "DB_STENCIL_CONTROL", ops));
        };
        (d.front, d.back) = (front, back);
    }
    Ok(s)
}

#[cfg(test)]
#[path = "pieces_tests.rs"]
mod tests;
