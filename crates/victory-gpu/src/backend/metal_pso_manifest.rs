//! Full-descriptor, switch-independent runtime graphics PSO manifest (`pso-manifest.v2`).
//!
//! Records D3D12 / live draw facts for every observed graphics PSO — including
//! `masked = true` twins, depthless twins, and non-archiveable depth-only,
//! fragmentless, and rectangle pipelines — so subsequent boots can prewarm
//! them behind `metal_splash_gate` and `victory warm --metal` can replay them
//! directly without depending on `v2.d3d12PipelineCache`.
//!
//! Gated at runtime behind `VICTORY_METAL_PSO_MANIFEST=1` (default OFF so
//! off == base cleanly for A/B verification).

use std::collections::{HashMap, HashSet};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::metal_graphics_variant::GraphicsVariant;
use super::metal_graphics_recipes::trimmed_warm;
use super::metal_render_map::{
    BlendDesc, DepthStencilDesc, InputElement, PipelineStateInput, RasterizerDesc, RtBlend,
    StencilFaceDesc,
};

const HEADER: &[u8; 8] = b"VPSOM\x02\r\n";
const MAX_RECORD_BYTES: usize = 64 * 1024;
const MAX_ELEMENTS: usize = 64;
const MAX_SEMANTIC_BYTES: usize = 1024;
const MAX_ENTRIES: usize = 65_536;

const FLAG_HAS_PIXEL: u8 = 1 << 0;
const FLAG_VARIANT_RECTS: u8 = 1 << 1;
const FLAG_MASKED: u8 = 1 << 2;
const FLAG_DEPTHLESS: u8 = 1 << 3;
const FLAG_ARCHIVEABLE: u8 = 1 << 4;
const FLAG_TRIMMED: u8 = 1 << 5;
const ALL_FLAGS: u8 =
    FLAG_HAS_PIXEL | FLAG_VARIANT_RECTS | FLAG_MASKED | FLAG_DEPTHLESS | FLAG_ARCHIVEABLE | FLAG_TRIMMED;

/// Parses `VICTORY_METAL_PSO_MANIFEST` (default OFF).
pub(super) fn parse_enabled(value: Option<&str>) -> bool {
    let Some(raw) = value else {
        return false;
    };
    matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true")
}

/// Cached process-wide `VICTORY_METAL_PSO_MANIFEST` switch (default OFF).
#[cfg_attr(not(windows), allow(dead_code))]
#[inline]
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_enabled(std::env::var("VICTORY_METAL_PSO_MANIFEST").ok().as_deref());
        if on {
            tracing::info!("VICTORY_METAL_PSO_MANIFEST=1: full-descriptor runtime PSO manifest enabled");
        }
        on
    })
}

/// Primary geometry stage of a recorded graphics PSO.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub(super) enum PrimaryStage {
    Vertex = 0,
    Mesh = 1,
}

impl PrimaryStage {
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Mesh => "mesh",
        }
    }

    fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            0 => Some(Self::Vertex),
            1 => Some(Self::Mesh),
            _ => None,
        }
    }
}

/// Switch-independent D3D12/live facts for one observed graphics PSO.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct GraphicsManifestEntry {
    pub primary_hash: [u8; 32],
    pub primary_stage: PrimaryStage,
    pub pixel_hash: Option<[u8; 32]>,
    pub input: PipelineStateInput,
    pub variant: GraphicsVariant,
    pub masked: bool,
    pub depthless: bool,
    /// A trimmed twin (`VICTORY_METAL_TBDR_TRIM_COLOR`): warmed only while it is on.
    pub trimmed: bool,
    pub archiveable: bool,
    pub first_frame: u32,
    pub draw_count: u32,
}

impl GraphicsManifestEntry {
    /// Deterministic BLAKE3 key over all descriptor fields (excluding
    /// `first_frame` and `draw_count`), using bit-exact float encodings.
    /// Whether a run warms it: a depthless twin only with `allow_depthless`
    /// (`OMIT_UNUSED_DS`), a trimmed twin only with `allow_trimmed`
    /// (`TBDR_TRIM_COLOR` not `0`).
    pub(super) fn warms(&self, allow_depthless: bool, allow_trimmed: bool) -> bool {
        (allow_depthless || !self.depthless) && (allow_trimmed || !self.trimmed)
    }

    pub(super) fn descriptor_key(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(512);
        encode_descriptor_fields(self, &mut buf);
        *blake3::hash(&buf).as_bytes()
    }
}

/// Deterministic BLAKE3 hash of every field of [`PipelineStateInput`].
pub(super) fn input_state_key(input: &PipelineStateInput) -> [u8; 32] {
    let mut buf = Vec::with_capacity(384);
    encode_pipeline_state_input(input, &mut buf);
    *blake3::hash(&buf).as_bytes()
}

fn push_bool(out: &mut Vec<u8>, value: bool) {
    out.push(u8::from(value));
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_i32(out: &mut Vec<u8>, value: i32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(out: &mut Vec<u8>, value: f32) {
    push_u32(out, value.to_bits());
}

fn encode_rt_blend(rt: &RtBlend, out: &mut Vec<u8>) {
    let RtBlend {
        blend_enable,
        logic_op_enable,
        src_blend,
        dest_blend,
        blend_op,
        src_blend_alpha,
        dest_blend_alpha,
        blend_op_alpha,
        logic_op,
        render_target_write_mask,
    } = *rt;
    push_bool(out, blend_enable);
    push_bool(out, logic_op_enable);
    push_i32(out, src_blend);
    push_i32(out, dest_blend);
    push_i32(out, blend_op);
    push_i32(out, src_blend_alpha);
    push_i32(out, dest_blend_alpha);
    push_i32(out, blend_op_alpha);
    push_i32(out, logic_op);
    push_u32(out, render_target_write_mask);
}

fn encode_stencil_face(face: &StencilFaceDesc, out: &mut Vec<u8>) {
    let StencilFaceDesc {
        fail_op,
        depth_fail_op,
        pass_op,
        func,
    } = *face;
    push_i32(out, fail_op);
    push_i32(out, depth_fail_op);
    push_i32(out, pass_op);
    push_i32(out, func);
}

fn encode_pipeline_state_input(input: &PipelineStateInput, out: &mut Vec<u8>) {
    let PipelineStateInput {
        blend,
        rasterizer,
        depth_stencil,
        rtv_formats,
        num_render_targets,
        dsv_format,
        sample_count,
        primitive_topology_type,
        strip_cut,
        elements,
    } = input;

    let BlendDesc {
        alpha_to_coverage,
        independent_blend_enable,
        render_targets,
    } = blend;
    push_bool(out, *alpha_to_coverage);
    push_bool(out, *independent_blend_enable);
    for rt in render_targets {
        encode_rt_blend(rt, out);
    }

    let RasterizerDesc {
        fill_mode,
        cull_mode,
        front_counter_clockwise,
        depth_bias,
        depth_bias_clamp,
        slope_scaled_depth_bias,
        depth_clip_enable,
        multisample_enable,
        antialiased_line_enable,
        forced_sample_count,
        conservative_raster_enable,
    } = *rasterizer;
    push_i32(out, fill_mode);
    push_i32(out, cull_mode);
    push_bool(out, front_counter_clockwise);
    push_i32(out, depth_bias);
    push_f32(out, depth_bias_clamp);
    push_f32(out, slope_scaled_depth_bias);
    push_bool(out, depth_clip_enable);
    push_bool(out, multisample_enable);
    push_bool(out, antialiased_line_enable);
    push_u32(out, forced_sample_count);
    push_bool(out, conservative_raster_enable);

    let DepthStencilDesc {
        depth_enable,
        depth_write_mask,
        depth_func,
        stencil_enable,
        stencil_read_mask,
        stencil_write_mask,
        front,
        back,
    } = *depth_stencil;
    push_bool(out, depth_enable);
    push_bool(out, depth_write_mask);
    push_i32(out, depth_func);
    push_bool(out, stencil_enable);
    out.push(stencil_read_mask);
    out.push(stencil_write_mask);
    encode_stencil_face(&front, out);
    encode_stencil_face(&back, out);

    for &fmt in rtv_formats {
        push_i32(out, fmt);
    }
    push_u32(out, *num_render_targets);
    push_i32(out, *dsv_format);
    push_u32(out, *sample_count);
    push_i32(out, *primitive_topology_type);
    push_i32(out, *strip_cut);

    let elem_count = elements.len().min(MAX_ELEMENTS);
    push_u32(out, elem_count as u32);
    for elem in &elements[..elem_count] {
        let InputElement {
            semantic_name,
            semantic_index,
            format,
            input_slot,
            aligned_byte_offset,
            slot_class,
            instance_step_rate,
        } = elem;
        let name_bytes = semantic_name.as_bytes();
        let name_len = name_bytes.len().min(MAX_SEMANTIC_BYTES);
        push_u32(out, name_len as u32);
        out.extend_from_slice(&name_bytes[..name_len]);
        push_u32(out, *semantic_index);
        push_i32(out, *format);
        push_u32(out, *input_slot);
        push_u32(out, *aligned_byte_offset);
        push_i32(out, *slot_class);
        push_u32(out, *instance_step_rate);
    }
}

fn encode_descriptor_fields(entry: &GraphicsManifestEntry, out: &mut Vec<u8>) {
    let mut flags = 0u8;
    if entry.pixel_hash.is_some() {
        flags |= FLAG_HAS_PIXEL;
    }
    if entry.variant.rects {
        flags |= FLAG_VARIANT_RECTS;
    }
    if entry.masked {
        flags |= FLAG_MASKED;
    }
    if entry.depthless {
        flags |= FLAG_DEPTHLESS;
    }
    if entry.trimmed {
        flags |= FLAG_TRIMMED;
    }
    if entry.archiveable {
        flags |= FLAG_ARCHIVEABLE;
    }
    out.push(flags);
    out.push(entry.primary_stage as u8);
    out.extend_from_slice(&entry.primary_hash);
    if let Some(pixel_hash) = entry.pixel_hash {
        out.extend_from_slice(&pixel_hash);
    }
    encode_pipeline_state_input(&entry.input, out);
    push_u32(out, entry.variant.depth);
    push_u32(out, entry.variant.stencil);
    for color in entry.variant.colors {
        push_u32(out, color);
    }
    for stride in entry.variant.strides {
        push_u32(out, stride);
    }
}

fn encode_entry(entry: &GraphicsManifestEntry, out: &mut Vec<u8>) {
    encode_descriptor_fields(entry, out);
    push_u32(out, entry.first_frame);
    push_u32(out, entry.draw_count);
}

struct Reader<'a> {
    data: &'a [u8],
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.data.len() < n {
            return None;
        }
        let (head, tail) = self.data.split_at(n);
        self.data = tail;
        Some(head)
    }

    fn read_u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn read_bool(&mut self) -> Option<bool> {
        match self.read_u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    fn read_u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn read_i32(&mut self) -> Option<i32> {
        Some(i32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn read_f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.read_u32()?))
    }

    fn read_hash(&mut self) -> Option<[u8; 32]> {
        self.take(32)?.try_into().ok()
    }

    fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

fn decode_rt_blend(r: &mut Reader<'_>) -> Option<RtBlend> {
    Some(RtBlend {
        blend_enable: r.read_bool()?,
        logic_op_enable: r.read_bool()?,
        src_blend: r.read_i32()?,
        dest_blend: r.read_i32()?,
        blend_op: r.read_i32()?,
        src_blend_alpha: r.read_i32()?,
        dest_blend_alpha: r.read_i32()?,
        blend_op_alpha: r.read_i32()?,
        logic_op: r.read_i32()?,
        render_target_write_mask: r.read_u32()?,
    })
}

fn decode_stencil_face(r: &mut Reader<'_>) -> Option<StencilFaceDesc> {
    Some(StencilFaceDesc {
        fail_op: r.read_i32()?,
        depth_fail_op: r.read_i32()?,
        pass_op: r.read_i32()?,
        func: r.read_i32()?,
    })
}

fn decode_pipeline_state_input(r: &mut Reader<'_>) -> Option<PipelineStateInput> {
    let alpha_to_coverage = r.read_bool()?;
    let independent_blend_enable = r.read_bool()?;
    let mut render_targets = Vec::with_capacity(8);
    for _ in 0..8 {
        render_targets.push(decode_rt_blend(r)?);
    }
    let blend = BlendDesc {
        alpha_to_coverage,
        independent_blend_enable,
        render_targets: render_targets.try_into().ok()?,
    };

    let rasterizer = RasterizerDesc {
        fill_mode: r.read_i32()?,
        cull_mode: r.read_i32()?,
        front_counter_clockwise: r.read_bool()?,
        depth_bias: r.read_i32()?,
        depth_bias_clamp: r.read_f32()?,
        slope_scaled_depth_bias: r.read_f32()?,
        depth_clip_enable: r.read_bool()?,
        multisample_enable: r.read_bool()?,
        antialiased_line_enable: r.read_bool()?,
        forced_sample_count: r.read_u32()?,
        conservative_raster_enable: r.read_bool()?,
    };

    let depth_stencil = DepthStencilDesc {
        depth_enable: r.read_bool()?,
        depth_write_mask: r.read_bool()?,
        depth_func: r.read_i32()?,
        stencil_enable: r.read_bool()?,
        stencil_read_mask: r.read_u8()?,
        stencil_write_mask: r.read_u8()?,
        front: decode_stencil_face(r)?,
        back: decode_stencil_face(r)?,
    };

    let mut rtv_formats = [0i32; 8];
    for slot in &mut rtv_formats {
        *slot = r.read_i32()?;
    }
    let num_render_targets = r.read_u32()?;
    let dsv_format = r.read_i32()?;
    let sample_count = r.read_u32()?;
    let primitive_topology_type = r.read_i32()?;
    let strip_cut = r.read_i32()?;

    let elem_count = r.read_u32()? as usize;
    if elem_count > MAX_ELEMENTS {
        return None;
    }
    let mut elements = Vec::with_capacity(elem_count);
    for _ in 0..elem_count {
        let name_len = r.read_u32()? as usize;
        if name_len > MAX_SEMANTIC_BYTES {
            return None;
        }
        let name_bytes = r.take(name_len)?;
        let semantic_name = std::str::from_utf8(name_bytes).ok()?.to_owned();
        elements.push(InputElement {
            semantic_name,
            semantic_index: r.read_u32()?,
            format: r.read_i32()?,
            input_slot: r.read_u32()?,
            aligned_byte_offset: r.read_u32()?,
            slot_class: r.read_i32()?,
            instance_step_rate: r.read_u32()?,
        });
    }

    Some(PipelineStateInput {
        blend,
        rasterizer,
        depth_stencil,
        rtv_formats,
        num_render_targets,
        dsv_format,
        sample_count,
        primitive_topology_type,
        strip_cut,
        elements,
    })
}

fn decode_entry(payload: &[u8]) -> Option<GraphicsManifestEntry> {
    let mut r = Reader::new(payload);
    let flags = r.read_u8()?;
    if flags & !ALL_FLAGS != 0 {
        return None;
    }
    let primary_stage = PrimaryStage::from_byte(r.read_u8()?)?;
    let primary_hash = r.read_hash()?;
    let pixel_hash = if flags & FLAG_HAS_PIXEL != 0 {
        Some(r.read_hash()?)
    } else {
        None
    };
    let input = decode_pipeline_state_input(&mut r)?;
    let depth = r.read_u32()?;
    let stencil = r.read_u32()?;
    let mut colors = [0u32; 8];
    for c in &mut colors {
        *c = r.read_u32()?;
    }
    let mut strides = [0u32; 32];
    for s in &mut strides {
        *s = r.read_u32()?;
    }
    let variant = GraphicsVariant {
        strides,
        colors,
        depth,
        stencil,
        rects: flags & FLAG_VARIANT_RECTS != 0,
    };
    let first_frame = r.read_u32()?;
    let draw_count = r.read_u32()?;
    if !r.is_empty() {
        return None;
    }
    Some(GraphicsManifestEntry {
        primary_hash,
        primary_stage,
        pixel_hash,
        input,
        variant,
        masked: flags & FLAG_MASKED != 0,
        depthless: flags & FLAG_DEPTHLESS != 0,
        trimmed: flags & FLAG_TRIMMED != 0,
        archiveable: flags & FLAG_ARCHIVEABLE != 0,
        first_frame,
        draw_count,
    })
}

type PairStateKey = ([u8; 32], Option<[u8; 32]>, [u8; 32]);

#[derive(Clone, Default, Debug)]
struct ManifestStore {
    entries: HashMap<[u8; 32], GraphicsManifestEntry>,
    by_pair_state: HashMap<PairStateKey, Vec<[u8; 32]>>,
}

impl ManifestStore {
    fn insert(&mut self, mut entry: GraphicsManifestEntry) -> bool {
        let key = entry.descriptor_key();
        if let Some(existing) = self.entries.get_mut(&key) {
            let old_first = existing.first_frame;
            existing.first_frame = existing.first_frame.min(entry.first_frame);
            existing.draw_count = existing.draw_count.saturating_add(entry.draw_count.max(1));
            // Do not mark dirty merely for incrementing `draw_count` so clean warm
            // runs with zero new PSOs never rewrite `pso-manifest.v2` on disk.
            return existing.first_frame != old_first;
        }
        if self.entries.len() >= MAX_ENTRIES {
            return false;
        }
        entry.draw_count = entry.draw_count.max(1);
        let state_key = (entry.primary_hash, entry.pixel_hash, input_state_key(&entry.input));
        self.entries.insert(key, entry);
        self.by_pair_state.entry(state_key).or_default().push(key);
        true
    }

    fn sorted_from_keys(&self, keys: &[[u8; 32]]) -> Vec<GraphicsManifestEntry> {
        let mut items: Vec<([u8; 32], &GraphicsManifestEntry)> = keys
            .iter()
            .filter_map(|key| self.entries.get(key).map(|entry| (*key, entry)))
            .collect();
        items.sort_by_key(|(key, entry)| (entry.first_frame, *key));
        items.into_iter().map(|(_, entry)| entry.clone()).collect()
    }

    #[cfg(test)]
    fn entries_for_pair(
        &self,
        primary_hash: [u8; 32],
        pixel_hash: Option<[u8; 32]>,
    ) -> Vec<GraphicsManifestEntry> {
        let keys: Vec<[u8; 32]> = self
            .entries
            .iter()
            .filter(|(_, e)| e.primary_hash == primary_hash && e.pixel_hash == pixel_hash)
            .map(|(k, _)| *k)
            .collect();
        self.sorted_from_keys(&keys)
    }

    fn entries_for_state(
        &self,
        primary_hash: [u8; 32],
        pixel_hash: Option<[u8; 32]>,
        input: &PipelineStateInput,
    ) -> Vec<GraphicsManifestEntry> {
        let key = (primary_hash, pixel_hash, input_state_key(input));
        match self.by_pair_state.get(&key) {
            Some(keys) => self.sorted_from_keys(keys),
            None => Vec::new(),
        }
    }

    fn all_entries(&self) -> Vec<GraphicsManifestEntry> {
        let mut items: Vec<([u8; 32], &GraphicsManifestEntry)> =
            self.entries.iter().map(|(key, entry)| (*key, entry)).collect();
        items.sort_by_key(|(key, entry)| {
            (entry.first_frame, entry.primary_hash, entry.pixel_hash, *key)
        });
        items.into_iter().map(|(_, entry)| entry.clone()).collect()
    }

    fn wanted_hashes(&self, allow_depthless: bool) -> HashSet<[u8; 32]> {
        let mut hashes = HashSet::new();
        for entry in self.entries.values() {
            if !entry.warms(allow_depthless, trimmed_warm()) {
                continue;
            }
            hashes.insert(entry.primary_hash);
            if let Some(pixel) = entry.pixel_hash {
                hashes.insert(pixel);
            }
        }
        hashes
    }

    fn encode(&self) -> Vec<u8> {
        let mut contents = HEADER.to_vec();
        let mut payload = Vec::with_capacity(512);
        let mut items: Vec<([u8; 32], &GraphicsManifestEntry)> =
            self.entries.iter().map(|(key, entry)| (*key, entry)).collect();
        items.sort_by_key(|(key, entry)| {
            (entry.first_frame, entry.primary_hash, entry.pixel_hash, *key)
        });
        for (_, entry) in items {
            payload.clear();
            encode_entry(entry, &mut payload);
            if payload.len() > MAX_RECORD_BYTES {
                continue;
            }
            let start = contents.len();
            contents.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            contents.extend_from_slice(&payload);
            let checksum = blake3::hash(&contents[start..]);
            contents.extend_from_slice(&checksum.as_bytes()[..4]);
        }
        contents
    }

    fn decode(contents: &[u8]) -> Self {
        let mut store = Self::default();
        let Some(mut rest) = contents.strip_prefix(HEADER) else {
            return store;
        };
        while rest.len() >= 4 {
            let len = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
            if len == 0 || len > MAX_RECORD_BYTES {
                break;
            }
            let record_len = match 4usize.checked_add(len).and_then(|n| n.checked_add(4)) {
                Some(n) if n <= rest.len() => n,
                _ => break,
            };
            let record = &rest[..record_len];
            rest = &rest[record_len..];
            let (data, checksum) = record.split_at(record_len - 4);
            if &blake3::hash(data).as_bytes()[..4] != checksum {
                continue;
            }
            if let Some(entry) = decode_entry(&data[4..]) {
                store.insert(entry);
            }
        }
        store
    }
}

struct Current {
    store: ManifestStore,
    dirty: bool,
    last_attempt: Instant,
}

/// Persistent runtime PSO manifest (`<cache_dir>/metal/pso-manifest.v2`).
pub(super) struct PsoManifest {
    path: Option<PathBuf>,
    previous_run: ManifestStore,
    current: Mutex<Current>,
    writer: Mutex<()>,
}

impl PsoManifest {
    pub(super) fn open(path: Option<PathBuf>) -> Self {
        let previous_run = match path.as_deref().map(crate::read_file) {
            Some(Ok(contents)) => ManifestStore::decode(&contents),
            Some(Err(error)) if error.kind() != io::ErrorKind::NotFound => {
                tracing::warn!(%error, ?path, "Metal PSO manifest could not be read");
                ManifestStore::default()
            }
            _ => ManifestStore::default(),
        };
        Self {
            path,
            current: Mutex::new(Current {
                store: previous_run.clone(),
                dirty: false,
                last_attempt: Instant::now(),
            }),
            previous_run,
            writer: Mutex::new(()),
        }
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn record(&self, entry: GraphicsManifestEntry) {
        if self.path.is_some() {
            let mut current = self.current.lock().unwrap_or_else(|e| e.into_inner());
            current.dirty |= current.store.insert(entry);
        }
    }

    #[cfg(test)]
    pub(super) fn entries_for_pair(
        &self,
        primary_hash: [u8; 32],
        pixel_hash: Option<[u8; 32]>,
    ) -> Vec<GraphicsManifestEntry> {
        self.previous_run.entries_for_pair(primary_hash, pixel_hash)
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn entries_for_state(
        &self,
        primary_hash: [u8; 32],
        pixel_hash: Option<[u8; 32]>,
        input: &PipelineStateInput,
    ) -> Vec<GraphicsManifestEntry> {
        self.previous_run
            .entries_for_state(primary_hash, pixel_hash, input)
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn all_entries(&self) -> Vec<GraphicsManifestEntry> {
        self.previous_run.all_entries()
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn wanted_hashes(&self, allow_depthless: bool) -> HashSet<[u8; 32]> {
        self.previous_run.wanted_hashes(allow_depthless)
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn flush(&self, force: bool) {
        let Some(path) = self.path.as_deref() else {
            return;
        };
        let _writer = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        let contents = {
            let mut current = self.current.lock().unwrap_or_else(|e| e.into_inner());
            if !current.dirty
                || (!force && current.last_attempt.elapsed() < Duration::from_secs(30))
            {
                return;
            }
            current.last_attempt = Instant::now();
            current.dirty = false;
            current.store.encode()
        };
        if let Err(error) = save(path, &contents) {
            self.current.lock().unwrap_or_else(|e| e.into_inner()).dirty = true;
            tracing::warn!(%error, path = %path.display(), "Metal PSO manifest save failed");
        }
    }
}

fn save(path: &Path, contents: &[u8]) -> io::Result<()> {
    let dir = path.parent().unwrap();
    crate::make_dir(dir)?;
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    temp.write_all(contents)?;
    temp.persist(path)?;
    Ok(())
}

/// Decides which stages `warm_metal` runs based on `emit_only`
/// (`VICTORY_SHADER_DIRECT_MSL_EMIT_ONLY=1`) and `--pso-workers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WarmExecutionPlan {
    pub emit_only: bool,
    pub worker_count: Option<usize>,
}

impl WarmExecutionPlan {
    pub(super) fn new(emit_only: bool, pso_workers: Option<usize>) -> Self {
        Self {
            emit_only,
            worker_count: pso_workers,
        }
    }

    /// True only when full Metal PSO + binary archive compilation is requested.
    /// Under `EMIT_ONLY=1`, skips `Device::first()` and all `MTLBinaryArchive`s.
    pub(super) fn opens_metal_device(self) -> bool {
        !self.emit_only && self.worker_count.is_some()
    }

    /// Under `EMIT_ONLY=1`, compute `.vmsl` emission finishes on CPU shader
    /// workers; no Metal compute PSO job is enqueued.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn enqueues_compute_pso(self) -> bool {
        !self.emit_only && self.worker_count.is_some()
    }

    /// Graphics warm jobs run on worker threads in both `EMIT_ONLY=1` (pure
    /// CPU DXIL + MSC + `.vmsl` emission) and full `warm --metal` (Metal PSOs).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn spawns_graphics_workers(self) -> bool {
        self.worker_count.is_some()
    }
}

/// One `(variant, compact)` CPU preparation step in `GraphicsWarmJob::emit_only`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EmitAttempt {
    pub variant: GraphicsVariant,
    pub compact: bool,
}

/// Computes every `(variant, compact)` pair `GraphicsWarmJob::emit_only` must
/// prepare in Pass 1 so Pass 3 (`compile` -> `try_rect_fallback` -> `make_graphics`)
/// can never encounter a freshly printed `.vmsl` lacking a `.dmsl.metallib`:
/// - For `variant.rects`, prepares both `rects = true` and the `rects = false`
///   triangle fallback (preserving integer target formats in `variant.colors`).
/// - When proactive mesh compaction is active (`proactive_compact`), prepares
///   both the compacted pair (`compact = true`) and the standalone fallback
///   (`compact = false`).
pub(super) fn emit_only_attempts(
    variant: GraphicsVariant,
    proactive_compact: bool,
) -> Vec<EmitAttempt> {
    let mut attempts = Vec::with_capacity(2);
    if variant.rects {
        attempts.push(EmitAttempt { variant, compact: false });
        attempts.push(EmitAttempt {
            variant: GraphicsVariant { rects: false, ..variant },
            compact: false,
        });
    } else {
        if proactive_compact {
            attempts.push(EmitAttempt { variant, compact: true });
        }
        attempts.push(EmitAttempt { variant, compact: false });
    }
    attempts
}

/// Replays every entry in `manifest` (sorted by `first_frame` ascending) whose
/// primary (and optional pixel) shader containers are present in `lookup`,
/// skipping `depthless` twins unless `allow_depthless` (`OMIT_UNUSED_DS`) is active.
pub(super) fn replay_manifest_entries<E>(
    manifest: &PsoManifest,
    allow_depthless: bool,
    mut lookup: impl FnMut(&[u8; 32]) -> Option<Vec<u8>>,
    mut submit: impl FnMut(GraphicsManifestEntry, Vec<u8>, Option<Vec<u8>>) -> Result<bool, E>,
) -> Result<usize, E> {
    let mut replayed = 0usize;
    for entry in manifest.all_entries() {
        if !entry.warms(allow_depthless, trimmed_warm()) {
            continue;
        }
        let Some(primary) = lookup(&entry.primary_hash) else {
            continue;
        };
        let pixel = match entry.pixel_hash {
            Some(hash) => match lookup(&hash) {
                Some(bytes) => Some(bytes),
                None => continue,
            },
            None => None,
        };
        if submit(entry, primary, pixel)? {
            replayed += 1;
        }
    }
    Ok(replayed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_input(seed: i32) -> PipelineStateInput {
        let mut render_targets = [RtBlend {
            blend_enable: false,
            logic_op_enable: false,
            src_blend: 2,
            dest_blend: 1,
            blend_op: 1,
            src_blend_alpha: 2,
            dest_blend_alpha: 1,
            blend_op_alpha: 1,
            logic_op: 4,
            render_target_write_mask: 0xf,
        }; 8];
        render_targets[0] = RtBlend {
            blend_enable: true,
            logic_op_enable: false,
            src_blend: 5 + seed,
            dest_blend: 6,
            blend_op: 1,
            src_blend_alpha: 2,
            dest_blend_alpha: 7,
            blend_op_alpha: 2,
            logic_op: 3,
            render_target_write_mask: 0x7,
        };
        render_targets[3].logic_op_enable = true;
        render_targets[3].logic_op = 9;
        PipelineStateInput {
            blend: BlendDesc {
                alpha_to_coverage: true,
                independent_blend_enable: true,
                render_targets,
            },
            rasterizer: RasterizerDesc {
                fill_mode: 3,
                cull_mode: 2,
                front_counter_clockwise: true,
                depth_bias: -4 + seed,
                depth_bias_clamp: 0.25,
                slope_scaled_depth_bias: -1.5,
                depth_clip_enable: false,
                multisample_enable: true,
                antialiased_line_enable: true,
                forced_sample_count: 4,
                conservative_raster_enable: true,
            },
            depth_stencil: DepthStencilDesc {
                depth_enable: true,
                depth_write_mask: true,
                depth_func: 4,
                stencil_enable: true,
                stencil_read_mask: 0xaa,
                stencil_write_mask: 0x55,
                front: StencilFaceDesc {
                    fail_op: 1,
                    depth_fail_op: 2,
                    pass_op: 3,
                    func: 4,
                },
                back: StencilFaceDesc {
                    fail_op: 5,
                    depth_fail_op: 6,
                    pass_op: 7,
                    func: 8,
                },
            },
            rtv_formats: [28, 10, 87, 0, 0, 0, 0, 0],
            num_render_targets: 3,
            dsv_format: 40,
            sample_count: 1,
            primitive_topology_type: 3,
            strip_cut: 2,
            elements: vec![
                InputElement {
                    semantic_name: "POSITION".to_owned(),
                    semantic_index: 0,
                    format: 6,
                    input_slot: 0,
                    aligned_byte_offset: 0,
                    slot_class: 0,
                    instance_step_rate: 0,
                },
                InputElement {
                    semantic_name: "TEXCOORD".to_owned(),
                    semantic_index: 2,
                    format: 16,
                    input_slot: 1,
                    aligned_byte_offset: 12,
                    slot_class: 1,
                    instance_step_rate: 1,
                },
            ],
        }
    }

    fn sample_variant(rects: bool, depth: u32) -> GraphicsVariant {
        let mut strides = [0u32; 32];
        strides[0] = 32;
        strides[1] = 16;
        strides[17] = 64;
        GraphicsVariant {
            strides,
            colors: [80, 115, 0, 0, 0, 0, 0, 0],
            depth,
            stencil: if depth != 0 { 260 } else { 0 },
            rects,
        }
    }

    #[test]
    fn switch_is_off_by_default() {
        assert!(!parse_enabled(None));
        for off in ["", "0", "off", "OFF", "false", "no", "2"] {
            assert!(!parse_enabled(Some(off)), "{off:?}");
        }
        for on in ["1", " 1 ", "on", "ON", "true", "True"] {
            assert!(parse_enabled(Some(on)), "{on:?}");
        }
    }

    /// `VICTORY_METAL_TBDR_TRIM_COLOR`'s twins carry their own flag: saved and
    /// read back, and warmed only while the switch is on.
    #[test]
    fn trimmed_twins_round_trip_and_warm_only_when_on() {
        let entry = GraphicsManifestEntry {
            primary_hash: [0x11; 32],
            primary_stage: PrimaryStage::Vertex,
            pixel_hash: Some([0x33; 32]),
            input: sample_input(0),
            variant: sample_variant(false, 252),
            masked: false,
            depthless: false,
            trimmed: true,
            archiveable: true,
            first_frame: 3,
            draw_count: 1,
        };
        let mut out = Vec::new();
        encode_entry(&entry, &mut out);
        assert_eq!(decode_entry(&out), Some(entry.clone()));
        assert_ne!(entry.descriptor_key(), GraphicsManifestEntry { trimmed: false, ..entry.clone() }.descriptor_key());
        assert!(entry.warms(false, true) && !entry.warms(true, false));
        let both = GraphicsManifestEntry { depthless: true, ..entry.clone() };
        assert!(both.warms(true, true) && !both.warms(false, true) && !both.warms(true, false));
        let plain = GraphicsManifestEntry { trimmed: false, ..entry };
        assert!(plain.warms(false, false));
    }

    #[test]
    fn binary_codec_round_trips_all_fields_and_sorts_by_first_frame() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pso-manifest.v2");
        let manifest = PsoManifest::open(Some(path.clone()));

        let vs_hash = [0x11; 32];
        let ms_hash = [0x22; 32];
        let ps_hash = [0x33; 32];

        let e_vertex_masked = GraphicsManifestEntry {
            primary_hash: vs_hash,
            primary_stage: PrimaryStage::Vertex,
            pixel_hash: Some(ps_hash),
            input: sample_input(0),
            variant: sample_variant(false, 252),
            masked: true,
            depthless: false,
            trimmed: false,
            archiveable: true,
            first_frame: 12,
            draw_count: 1,
        };
        let e_vertex_rect = GraphicsManifestEntry {
            primary_hash: vs_hash,
            primary_stage: PrimaryStage::Vertex,
            pixel_hash: Some(ps_hash),
            input: sample_input(0),
            variant: sample_variant(true, 0),
            masked: false,
            depthless: false,
            trimmed: false,
            archiveable: false,
            first_frame: 2,
            draw_count: 3,
        };
        let e_vertex_depthless = GraphicsManifestEntry {
            primary_hash: vs_hash,
            primary_stage: PrimaryStage::Vertex,
            pixel_hash: Some(ps_hash),
            input: sample_input(0),
            variant: sample_variant(false, 0),
            masked: false,
            depthless: true,
            trimmed: false,
            archiveable: true,
            first_frame: 5,
            draw_count: 1,
        };
        let e_mesh_depth_only = GraphicsManifestEntry {
            primary_hash: ms_hash,
            primary_stage: PrimaryStage::Mesh,
            pixel_hash: None,
            input: PipelineStateInput {
                elements: Vec::new(),
                num_render_targets: 0,
                rtv_formats: [0; 8],
                ..sample_input(1)
            },
            variant: GraphicsVariant {
                strides: [0; 32],
                colors: [0; 8],
                depth: 252,
                stencil: 0,
                rects: false,
            },
            masked: false,
            depthless: false,
            trimmed: false,
            archiveable: false,
            first_frame: 1,
            draw_count: 7,
        };

        manifest.record(e_vertex_masked.clone());
        manifest.record(e_vertex_rect.clone());
        manifest.record(e_vertex_depthless.clone());
        manifest.record(e_mesh_depth_only.clone());
        // Recording the same descriptor again with an earlier frame updates min(first_frame) and draw_count.
        manifest.record(GraphicsManifestEntry {
            first_frame: 4,
            draw_count: 2,
            ..e_vertex_masked.clone()
        });
        manifest.flush(true);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);

        let replay = PsoManifest::open(Some(path));
        let for_pair = replay.entries_for_pair(vs_hash, Some(ps_hash));
        assert_eq!(for_pair.len(), 3);
        assert_eq!(for_pair[0], e_vertex_rect);
        assert_eq!(
            for_pair[1],
            GraphicsManifestEntry {
                first_frame: 4,
                draw_count: 3,
                ..e_vertex_masked
            }
        );
        assert_eq!(for_pair[2], e_vertex_depthless);

        let for_state = replay.entries_for_state(vs_hash, Some(ps_hash), &sample_input(0));
        assert_eq!(for_state, for_pair);
        assert!(
            replay
                .entries_for_state(vs_hash, Some(ps_hash), &sample_input(9))
                .is_empty()
        );

        let mesh_entries = replay.entries_for_pair(ms_hash, None);
        assert_eq!(mesh_entries, vec![e_mesh_depth_only.clone()]);

        let all = replay.all_entries();
        assert_eq!(all.len(), 4);
        assert_eq!(all[0], e_mesh_depth_only);
        assert_eq!(all[1], e_vertex_rect);
        assert_eq!(all[2].first_frame, 4);
        assert_eq!(all[3], e_vertex_depthless);

        let wanted = replay.wanted_hashes(true);
        assert_eq!(wanted, HashSet::from([vs_hash, ms_hash, ps_hash]));
    }

    #[test]
    fn corrupt_record_and_truncated_tail_recover_valid_entries() {
        let mut store = ManifestStore::default();
        let e1 = GraphicsManifestEntry {
            primary_hash: [0x01; 32],
            primary_stage: PrimaryStage::Vertex,
            pixel_hash: Some([0x02; 32]),
            input: sample_input(0),
            variant: sample_variant(false, 252),
            masked: false,
            depthless: false,
            trimmed: false,
            archiveable: true,
            first_frame: 1,
            draw_count: 1,
        };
        let e2 = GraphicsManifestEntry {
            primary_hash: [0x03; 32],
            primary_stage: PrimaryStage::Mesh,
            pixel_hash: None,
            input: sample_input(2),
            variant: sample_variant(false, 0),
            masked: false,
            depthless: false,
            trimmed: false,
            archiveable: false,
            first_frame: 2,
            draw_count: 4,
        };
        let e3 = GraphicsManifestEntry {
            primary_hash: [0x04; 32],
            primary_stage: PrimaryStage::Vertex,
            pixel_hash: Some([0x05; 32]),
            input: sample_input(3),
            variant: sample_variant(true, 0),
            masked: false,
            depthless: false,
            trimmed: false,
            archiveable: false,
            first_frame: 3,
            draw_count: 2,
        };
        store.insert(e1.clone());
        store.insert(e2.clone());
        store.insert(e3.clone());

        let mut bytes = store.encode();
        // Flip a payload byte in record 1 (keeping its length prefix intact so records 2 and 3 still decode).
        bytes[HEADER.len() + 12] ^= 0xff;
        // Append a truncated tail record.
        bytes.extend_from_slice(&[0x40, 0x00, 0x00, 0x00, 1, 2, 3]);

        let decoded = ManifestStore::decode(&bytes);
        let entries = decoded.all_entries();
        assert_eq!(entries, vec![e2, e3]);

        // Bad magic or short file yields empty manifest cleanly.
        bytes[5] = 99;
        assert!(ManifestStore::decode(&bytes).all_entries().is_empty());
        assert!(ManifestStore::decode(&bytes[..4]).all_entries().is_empty());
    }

    #[test]
    fn draw_count_only_increment_does_not_dirty_or_rewrite_manifest() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pso-manifest.v2");

        let entry = GraphicsManifestEntry {
            primary_hash: [0xaa; 32],
            primary_stage: PrimaryStage::Vertex,
            pixel_hash: Some([0xbb; 32]),
            input: sample_input(0),
            variant: sample_variant(false, 252),
            masked: false,
            depthless: false,
            trimmed: false,
            archiveable: true,
            first_frame: 5,
            draw_count: 1,
        };

        let first = PsoManifest::open(Some(path.clone()));
        first.record(entry.clone());
        first.flush(true);
        assert!(path.exists());

        // Re-open in a warm run and remove the file on disk so any rewrite is immediately observable.
        let warm = PsoManifest::open(Some(path.clone()));
        std::fs::remove_file(&path).unwrap();
        assert!(!path.exists());

        // Re-recording the same entry with equal or later `first_frame` increments
        // `draw_count` in memory without dirtying or rewriting `pso-manifest.v2`.
        warm.record(GraphicsManifestEntry { first_frame: 5, draw_count: 1, ..entry.clone() });
        warm.record(GraphicsManifestEntry { first_frame: 12, draw_count: 2, ..entry.clone() });
        warm.flush(true);
        assert!(!path.exists(), "draw_count-only increment rewrote pso-manifest.v2");

        // An earlier `first_frame` DOES dirty and persist (carrying the accumulated `draw_count`).
        warm.record(GraphicsManifestEntry { first_frame: 2, draw_count: 1, ..entry.clone() });
        warm.flush(true);
        assert!(path.exists());

        let reloaded = PsoManifest::open(Some(path));
        let all = reloaded.all_entries();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].first_frame, 2);
        assert_eq!(all[0].draw_count, 5);
    }

    #[test]
    fn emit_only_attempts_cover_rect_integer_fallback_and_compaction_standalone_fallback() {
        // 1. Standard non-rect, non-compact variant: single standalone attempt.
        let standard = sample_variant(false, 252);
        assert_eq!(
            emit_only_attempts(standard, false).as_slice(),
            &[EmitAttempt { variant: standard, compact: false }]
        );

        // 2. Rect variant with integer target format (`R32Uint = 53`): Pass 1 must also
        //    emit the `rects = false` triangle fallback keeping `colors` intact so Pass 3
        //    `try_rect_fallback` never hits an uncompiled integer-target `.vmsl`.
        let rect_int = GraphicsVariant {
            colors: [53, 0, 0, 0, 0, 0, 0, 0],
            depth: 0,
            stencil: 0,
            rects: true,
            strides: [0; 32],
        };
        let rect_attempts = emit_only_attempts(rect_int, false);
        assert_eq!(
            rect_attempts.as_slice(),
            &[
                EmitAttempt { variant: rect_int, compact: false },
                EmitAttempt {
                    variant: GraphicsVariant { rects: false, ..rect_int },
                    compact: false,
                },
            ]
        );
        assert_eq!(rect_attempts[1].variant.colors, rect_int.colors);

        // 3. Proactive mesh compaction: Pass 1 must emit BOTH `compact = true` AND
        //    the `compact = false` standalone fallback so Pass 3 never misses `.dmsl.metallib`.
        let mesh_variant = GraphicsVariant {
            colors: [80, 0, 0, 0, 0, 0, 0, 0],
            depth: 252,
            stencil: 0,
            rects: false,
            strides: [0; 32],
        };
        assert_eq!(
            emit_only_attempts(mesh_variant, true).as_slice(),
            &[
                EmitAttempt { variant: mesh_variant, compact: true },
                EmitAttempt { variant: mesh_variant, compact: false },
            ]
        );
    }

    #[test]
    fn warm_plan_and_manifest_replay_respect_depthless_gate_and_missing_containers() {
        // WarmExecutionPlan invariants across emit_only and pso_workers settings.
        let emit_plan = WarmExecutionPlan::new(true, Some(8));
        assert!(!emit_plan.opens_metal_device());
        assert!(!emit_plan.enqueues_compute_pso());
        assert!(emit_plan.spawns_graphics_workers());

        let emit_no_workers = WarmExecutionPlan::new(true, None);
        assert!(!emit_no_workers.opens_metal_device());
        assert!(!emit_no_workers.enqueues_compute_pso());
        assert!(!emit_no_workers.spawns_graphics_workers());

        let full_plan = WarmExecutionPlan::new(false, Some(8));
        assert!(full_plan.opens_metal_device());
        assert!(full_plan.enqueues_compute_pso());
        assert!(full_plan.spawns_graphics_workers());

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pso-manifest.v2");

        let vs_bytes = b"DXBC_VERTEX_CONTAINER_BYTES".to_vec();
        let ms_bytes = b"DXBC_MESH_CONTAINER_BYTES".to_vec();
        let ps_bytes = b"DXBC_PIXEL_CONTAINER_BYTES".to_vec();
        let depthless_ps_bytes = b"DXBC_DEPTHLESS_ONLY_PS".to_vec();
        let vs_hash = *blake3::hash(&vs_bytes).as_bytes();
        let ms_hash = *blake3::hash(&ms_bytes).as_bytes();
        let ps_hash = *blake3::hash(&ps_bytes).as_bytes();
        let depthless_ps_hash = *blake3::hash(&depthless_ps_bytes).as_bytes();
        let missing_ps_hash = [0xee; 32];

        let writer = PsoManifest::open(Some(path.clone()));
        writer.record(GraphicsManifestEntry {
            primary_hash: ms_hash,
            primary_stage: PrimaryStage::Mesh,
            pixel_hash: None,
            input: sample_input(1),
            variant: GraphicsVariant {
                strides: [0; 32],
                colors: [0; 8],
                depth: 252,
                stencil: 0,
                rects: false,
            },
            masked: false,
            depthless: false,
            trimmed: false,
            archiveable: false,
            first_frame: 1,
            draw_count: 5,
        });
        writer.record(GraphicsManifestEntry {
            primary_hash: vs_hash,
            primary_stage: PrimaryStage::Vertex,
            pixel_hash: Some(depthless_ps_hash),
            input: sample_input(0),
            variant: sample_variant(false, 0),
            masked: false,
            depthless: true,
            trimmed: false,
            archiveable: true,
            first_frame: 3,
            draw_count: 1,
        });
        writer.record(GraphicsManifestEntry {
            primary_hash: vs_hash,
            primary_stage: PrimaryStage::Vertex,
            pixel_hash: Some(missing_ps_hash),
            input: sample_input(2),
            variant: sample_variant(false, 252),
            masked: false,
            depthless: false,
            trimmed: false,
            archiveable: true,
            first_frame: 5,
            draw_count: 1,
        });
        writer.record(GraphicsManifestEntry {
            primary_hash: vs_hash,
            primary_stage: PrimaryStage::Vertex,
            pixel_hash: Some(ps_hash),
            input: sample_input(0),
            variant: sample_variant(false, 252),
            masked: true,
            depthless: false,
            trimmed: false,
            archiveable: true,
            first_frame: 10,
            draw_count: 2,
        });
        writer.flush(true);

        let manifest = PsoManifest::open(Some(path));
        // `wanted_hashes` excludes hashes only used by depthless twins when `allow_depthless = false`.
        assert!(!manifest.wanted_hashes(false).contains(&depthless_ps_hash));
        assert!(manifest.wanted_hashes(true).contains(&depthless_ps_hash));

        let container_index: HashMap<[u8; 32], Vec<u8>> = HashMap::from([
            (vs_hash, vs_bytes),
            (ms_hash, ms_bytes),
            (ps_hash, ps_bytes),
            (depthless_ps_hash, depthless_ps_bytes),
        ]);

        // With `allow_depthless = false` (OMIT_UNUSED_DS off): skips frame 3 (depthless) and frame 5 (missing PS).
        let mut without_depthless = Vec::new();
        let count = replay_manifest_entries(
            &manifest,
            false,
            |hash| container_index.get(hash).cloned(),
            |entry, primary, pixel| -> Result<bool, ()> {
                assert!(!primary.is_empty());
                assert_eq!(pixel.is_some(), entry.pixel_hash.is_some());
                without_depthless.push((entry.first_frame, entry.masked, entry.depthless));
                Ok(true)
            },
        )
        .unwrap();
        assert_eq!(count, 2);
        assert_eq!(without_depthless, vec![(1, false, false), (10, true, false)]);

        // With `allow_depthless = true` (OMIT_UNUSED_DS on): replays frame 3 too, still skips missing PS.
        let mut with_depthless = Vec::new();
        let count = replay_manifest_entries(
            &manifest,
            true,
            |hash| container_index.get(hash).cloned(),
            |entry, primary, pixel| -> Result<bool, ()> {
                assert!(!primary.is_empty());
                assert_eq!(pixel.is_some(), entry.pixel_hash.is_some());
                with_depthless.push((entry.first_frame, entry.masked, entry.depthless));
                Ok(true)
            },
        )
        .unwrap();
        assert_eq!(count, 3);
        assert_eq!(
            with_depthless,
            vec![(1, false, false), (3, false, true), (10, true, false)]
        );
    }
}
