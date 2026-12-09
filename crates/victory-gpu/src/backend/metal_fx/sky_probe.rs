//! Sparse readbacks around the title's sky and temporal resolve dispatches.

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use victory_metal::ir::{ResourceType as ArgumentType, TopLevel};
use victory_metal::sys::{self, WMTCommandBufferStatus as Status, WMTTextureType};
use victory_shader::emit::{USER_DATA_SPACE, view_heap_limit};
use victory_shader::native::{ResourceType, RootType};

use super::{CommandBuffer, MetalBackend, Pixel, XrayReadback, create_capture_dir, pixel_bytes};
use crate::backend::metal::MetalCmd;
use crate::backend::metal_texture::ProbeTexture;
use crate::pipeline::Translated;

const MAX_FRAMES: usize = 4;
const MAX_SOURCE_WIDTH: u32 = 4096;
const MAX_READBACK_BYTES: u32 = 512 << 10;
const COLUMNS: u32 = 64;
const ROWS: u32 = 24;
const CUT_ROWS: u32 = 12;
const COMPOSITE_OUTPUT: u32 = 0x0c0;

#[path = "sky_cut.rs"]
mod sky_cut;
use sky_cut::SkyCuts;

#[derive(Clone, Copy)]
pub(in crate::backend) enum Pass {
    Sky,
    Taa,
    Composite,
}

impl Pass {
    fn bit(self) -> u8 {
        1 << self as u8
    }

    fn label(self) -> &'static str {
        match self {
            Self::Sky => "CS_SkyMain",
            Self::Taa => "CS_TAA2_Resolve",
            Self::Composite => "CS_ApplyCombinedDeferred",
        }
    }

    fn image(self, before: bool, root: u8, offset: u32) -> Option<&'static str> {
        if root != 1 {
            return None;
        }
        Some(match (self, before, offset) {
            (Self::Sky, true, 0x120) => "sky_before",
            (Self::Sky, false, 0x120) => "sky_after",
            (Self::Sky, true, 0x100) => "sky_depth",
            (Self::Sky, true, 0x020) => "sky_srv_020",
            (Self::Sky, true, 0x060) => "sky_srv_060",
            (Self::Sky, true, 0x0a0) => "sky_srv_0a0",
            (Self::Sky, true, 0x0c0) => "sky_srv_0c0",
            (Self::Taa, true, 0x0e0) => "taa_current",
            (Self::Taa, true, 0x120) => "taa_exposure_texel",
            (Self::Taa, true, 0x1c0) => "taa_history",
            (Self::Taa, false, 0x220) => "taa_history_out",
            (Self::Taa, false, 0x260) => "taa_history_packed",
            (Self::Taa, false, 0x280) => "taa_resolved",
            (Self::Composite, true, 0x040) => "composite_srv_040",
            (Self::Composite, true, 0x060) => "composite_srv_060",
            (Self::Composite, true, 0x080) => "composite_srv_080",
            (Self::Composite, true, COMPOSITE_OUTPUT) => "composite_before",
            (Self::Composite, false, COMPOSITE_OUTPUT) => "composite_after",
            _ => return None,
        })
    }
}

pub(in crate::backend) struct Selection {
    dir: PathBuf,
    frames: Vec<u64>,
    scene_origin: Option<OnceLock<u64>>,
    cut_offset: Option<u64>,
}

impl Selection {
    fn id(&self, frame: u64) -> Option<u64> {
        if let Some(origin) = &self.scene_origin {
            if super::super::metal_render::three_d_frame_count() == 0 { return None; }
            let first = origin.get_or_init(|| {
                tracing::info!(frame, "Metal sky probe scene origin");
                frame
            });
            frame.checked_sub(*first)
        } else { Some(frame) }
    }

    fn index(&self, frame: u64) -> Option<usize> {
        let id = self.id(frame)?;
        self.frames.iter().position(|&requested| requested == id)
    }

    pub(in crate::backend) fn cuts(&self) -> bool {
        self.cut_offset.is_some()
    }
}

pub(in crate::backend) fn selection(frame: u64) -> Option<&'static Selection> {
    static SELECTION: OnceLock<Option<Selection>> = OnceLock::new();
    SELECTION.get_or_init(|| {
        let dir = PathBuf::from(std::env::var_os("VICTORY_METAL_SKY_PROBE_DIR").filter(|v| !v.is_empty())?);
        let frames = std::env::var("VICTORY_METAL_SKY_PROBE_FRAMES").ok();
        let value = frames.as_deref().unwrap_or("");
        let relative = value.strip_prefix("scene+");
        let cut_offset = value.strip_prefix("cuts+").and_then(|s| s.parse::<u64>().ok());
        let frames = if cut_offset.is_some() { Some(Vec::new()) } else { parse_frames(relative.unwrap_or(value)) };
        let Some(frames) = frames else {
            tracing::warn!("VICTORY_METAL_SKY_PROBE_FRAMES needs one to four present IDs, scene+ offsets, or cuts+ an arming offset");
            return None;
        };
        if let Err(error) = create_capture_dir(&dir) {
            tracing::warn!(%error, dir = %dir.display(), "Metal sky probe directory unavailable");
            return None;
        }
        tracing::info!(?frames, ?cut_offset, dir = %dir.display(), "Metal sky probe enabled");
        let scene_origin = (relative.is_some() || cut_offset.is_some()).then(OnceLock::new);
        Some(Selection { dir, frames, scene_origin, cut_offset })
    }).as_ref().filter(|selection| match selection.cut_offset {
        Some(offset) => selection.id(frame).is_some_and(|id| id >= offset),
        None => selection.index(frame).is_some(),
    })
}

fn parse_frames(value: &str) -> Option<Vec<u64>> {
    let mut frames = Vec::with_capacity(MAX_FRAMES);
    for part in value.split(',').take(MAX_FRAMES + 1) {
        let id = part.trim().parse().ok()?;
        if id == 0 || frames.len() == MAX_FRAMES || frames.contains(&id) {
            return None;
        }
        frames.push(id);
    }
    Some(frames)
}

#[derive(Default)]
pub(in crate::backend) struct Probe {
    claimed: [u8; MAX_FRAMES],
    cut: SkyCuts,
    cut_passes: u8,
    mesh_draws: u64,
    sky_output: Option<ImageSubresource>,
    pending: Vec<Sample>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ImageSubresource {
    backing: u64,
    mip: u16,
    slice: u16,
}

impl ImageSubresource {
    fn of(texture: &ProbeTexture) -> Self {
        Self { backing: texture.backing.texture.handle(), mip: texture.levels.0, slice: texture.slices.0 }
    }
}

pub(in crate::backend) fn table_slot(layout: &TopLevel, top: &[u8], shader: &Translated, root: u8, offset: u32) -> Option<u32> {
    let layout = layout.layout.iter().find(|loc| {
        loc.kind == ArgumentType::Constant && loc.space == USER_DATA_SPACE && loc.slot == 0
    })?;
    let word = shader.host.user_data.iter().find(|word| word.root == RootType::Table && word.slot == root)?;
    let at = layout.offset as usize + word.index as usize * 4;
    let base = u32::from_le_bytes(top.get(at..at + 4)?.try_into().ok()?);
    let slot = base.wrapping_add(offset) / 32;
    let limit = view_heap_limit();
    Some(if limit == 0 { slot } else { slot.min(limit) })
}

fn composite_window(mask: u8) -> bool {
    mask == Pass::Sky.bit()
}

struct Sample {
    frame: u64,
    dir: &'static std::path::Path,
    readback: XrayReadback,
    texture: Arc<ProbeTexture>,
    level: u16,
    source_height: u32,
    bc: Option<Bc>,
}

#[derive(Clone, Copy)]
struct Bc {
    dxgi: u32,
    block_bytes: u32,
}

impl Bc {
    const EXTENT: u32 = 4;

    fn format(format: Pixel) -> Option<Self> {
        use super::super::metal_map::dxgi_format as D;
        let (dxgi, block_bytes) = match format {
            Pixel::WMTPixelFormatBC1_RGBA => (D::BC1_UNORM, 8),
            Pixel::WMTPixelFormatBC1_RGBA_sRGB => (D::BC1_UNORM_SRGB, 8),
            Pixel::WMTPixelFormatBC3_RGBA => (D::BC3_UNORM, 16),
            Pixel::WMTPixelFormatBC3_RGBA_sRGB => (D::BC3_UNORM_SRGB, 16),
            _ => return None,
        };
        Some(Self { dxgi: dxgi as u32, block_bytes })
    }

    fn row_bytes(self, width: u32) -> u32 {
        width.div_ceil(Self::EXTENT) * self.block_bytes
    }

    fn dds(self, width: u32, rows: u32, pitch: usize, bytes: &[u8]) -> Vec<u8> {
        let row_bytes = self.row_bytes(width);
        let mut out = Vec::with_capacity(148 + (row_bytes * rows) as usize);
        out.extend_from_slice(b"DDS ");
        for word in [124, 0x81007, rows * Self::EXTENT, width, row_bytes * rows, 0, 0] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out.extend_from_slice(&[0; 44]); // DDS_HEADER reserved words
        for word in [32, 4, u32::from_le_bytes(*b"DX10"), 0, 0, 0, 0, 0, 0x1000, 0, 0, 0, 0] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        for word in [self.dxgi, 3, 0, 1, 0] { // DDS_HEADER_DXT10, one Texture2D
            out.extend_from_slice(&word.to_le_bytes());
        }
        for row in bytes.chunks_exact(pitch).take(rows as usize) {
            out.extend_from_slice(&row[..row_bytes as usize]);
        }
        out
    }
}

impl Sample {
    fn save(&self, dir: &std::path::Path) {
        let rb = &self.readback;
        if let Some(bc) = self.bc {
            let mip = self.texture.levels.0 + self.level;
            let path = dir.join(format!("{}.mip{mip}.dds", rb.name));
            // SAFETY: collect calls save only after the command buffer completes.
            let bytes = unsafe {
                std::slice::from_raw_parts(rb.address as *const u8, rb.pitch as usize * rb.height as usize)
            };
            let dds = bc.dds(rb.width, rb.height, rb.pitch as usize, bytes);
            if let Err(error) = std::fs::write(&path, dds) {
                tracing::warn!(%error, path = %path.display(), "Metal sky probe BC readback failed");
            } else {
                tracing::info!(path = %path.display(), frame = self.frame, mip, width = rb.width,
                    block_rows = rb.height, source_height = self.source_height, block_bytes = bc.block_bytes,
                    "Metal sky probe saved sparse BC rows");
            }
        } else {
            let format = if rb.name == "taa_history_packed" && rb.format == Pixel::WMTPixelFormatR32Uint {
                Pixel::WMTPixelFormatRGB9E5Float
            } else {
                rb.format
            };
            rb.save_image(&dir.join(format!("{}.png", rb.name)), rb.width.min(COLUMNS), format);
        }
    }
}

impl Probe {
    pub(in crate::backend) fn note_mesh_draws(&mut self, meshes: u64) {
        self.mesh_draws += meshes;
    }

    pub(in crate::backend) fn wants(
        &self, backend: &MetalBackend, selection: &Selection, frame: u64, cmd: &MetalCmd,
    ) -> Option<Pass> {
        let pass = if cmd.shader.is("348e1e8c414c7eca") {
            Pass::Sky
        } else if cmd.shader.is("df11dcd012cd7382") {
            Pass::Taa
        } else if selection.cuts() && composite_window(self.cut_passes)
            && (cmd.shader.is("577248728544d74b") || cmd.shader.is("e9f044cc2135ac16"))
        {
            let target = self.sky_output?;
            let shader = cmd.shader.translated()?;
            let slot = table_slot(&cmd.pso.top_level, &cmd.top, shader, 1, COMPOSITE_OUTPUT)?;
            let (entry, view) = backend.probe_descriptor(cmd, slot)?;
            let texture = backend.probe_texture(view?, entry.texture_view_id)?;
            if texture.type_ != WMTTextureType::WMTTextureType2D || ImageSubresource::of(&texture) != target {
                return None;
            }
            Pass::Composite
        } else {
            return None;
        };
        let mask = if selection.cuts() {
            let active = self.cut.active(frame)
                || matches!(pass, Pass::Sky) && self.cut.starts_cut(frame, self.mesh_draws);
            if !active {
                return None;
            }
            self.cut_passes
        } else {
            self.claimed[selection.index(frame)?]
        };
        (mask & pass.bit() == 0).then_some(pass)
    }

    pub(in crate::backend) fn claim(&mut self, selection: &Selection, frame: u64, pass: Pass) {
        let mask = pass.bit();
        if selection.cuts() {
            if !self.cut.active(frame) {
                tracing::info!(frame, meshes_before_sky = self.mesh_draws, reference_meshes = self.cut.reference(), "Metal sky probe cut");
                self.cut.start(frame);
            }
            self.cut_passes |= mask;
        } else {
            self.claimed[selection.index(frame).unwrap()] |= mask;
        }
    }

    pub(in crate::backend) fn capture(
        &mut self, backend: &MetalBackend, cb: &CommandBuffer, selection: &'static Selection,
        frame: u64, cmd: &MetalCmd, pass: Pass, before: bool,
    ) {
        let start = Instant::now();
        let Some(shader) = cmd.shader.translated() else { return };
        let phase = if before { "before" } else { "after" };
        let mut samples: Vec<Sample> = Vec::new();
        for binding in shader.used.iter().filter(|b| b.root == RootType::Table).take(32) {
            let root = binding.slot;
            let offset = binding.table_offset_dwords * 4;
            let name = pass.image(before, root, offset);
            if name.is_none() && (!before || selection.cuts()) {
                continue;
            }
            if !matches!(binding.kind, ResourceType::Srv | ResourceType::Uav | ResourceType::Cbv) {
                continue;
            }
            let slot = table_slot(&cmd.pso.top_level, &cmd.top, shader, root, offset);
            let bound = slot.and_then(|slot| backend.probe_descriptor(cmd, slot));
            let entry = bound.as_ref().map(|(entry, _)| *entry).unwrap_or_default();
            let view_id = entry.texture_view_id;
            let min_lod = f32::from_bits(entry.metadata as u32);
            let texture = bound.and_then(|(_, view)| backend.probe_texture(view?, view_id));
            let shape = texture.as_ref().map(|t| [t.backing.desc.width, u64::from(t.backing.desc.height)]);
            let upload = texture.as_ref().and_then(ProbeTexture::upload_state);
            tracing::info!(
                frame, pass = pass.label(), shader = %cmd.shader.hash, phase, root, table_byte = format_args!("{offset:#x}"),
                kind = ?binding.kind, register = binding.lower_bound, ?slot, ?name, view_id,
                buffer_va = entry.gpu_va, descriptor_metadata = entry.metadata,
                resource = texture.as_ref().map(|t| t.backing.resource_key),
                backing = texture.as_ref().map(|t| t.backing.texture.handle()),
                format = texture.as_ref().map(|t| t.format.0), ?shape,
                mips = ?texture.as_ref().map(|t| t.levels), slices = ?texture.as_ref().map(|t| t.slices),
                min_lod = (entry.gpu_va == 0 && view_id != 0).then_some(min_lod),
                uploaded_from = upload.map(|s| s.2), cpu_upload_version = upload.map(|s| s.0),
                validity_generation = upload.map(|s| s.1),
                "Metal sky probe binding"
            );
            if let (Some(name), Some(texture), Some([width, height])) = (name, texture, shape) {
                if samples.iter().any(|sample| sample.readback.name == name) {
                    continue;
                }
                let Some(last) = texture.levels.1.checked_sub(1) else { continue };
                if texture.type_ != WMTTextureType::WMTTextureType2D {
                    continue;
                }
                if name == "sky_after" && selection.cuts() {
                    self.sky_output = Some(ImageSubresource::of(&texture));
                }
                let bc = Bc::format(texture.format);
                let ceil = (min_lod.ceil() as u16).min(last);
                let levels = if bc.is_some() {
                    (min_lod.floor() as u16).min(last)..=ceil.saturating_add(1).min(last)
                } else { ceil..=ceil };
                let texture = Arc::new(texture);
                for level in levels {
                    let mip = u32::from(texture.levels.0) + u32::from(level);
                    let [mut width, mut height] = [width, height].map(|v| v.checked_shr(mip).unwrap_or(0).max(1) as u32);
                    if width > MAX_SOURCE_WIDTH {
                        continue;
                    }
                    let (row_bytes, bytes_per_element, row_height) = if let Some(bc) = bc {
                        (bc.row_bytes(width), bc.block_bytes as usize, Bc::EXTENT)
                    } else if let Some(bpp) = pixel_bytes(texture.format) {
                        if name == "taa_exposure_texel" {
                            width = 1;
                            height = 1;
                        }
                        (width * bpp as u32, bpp, 1)
                    } else { continue };
                    let pitch = row_bytes.next_multiple_of(256);
                    let row_limit = if selection.cuts() { CUT_ROWS } else { ROWS };
                    let rows = height.div_ceil(row_height).min(row_limit).min(MAX_READBACK_BYTES / pitch);
                    match XrayReadback::allocate_rows(&backend.device, name, texture.format, width, rows, pitch, bytes_per_element) {
                        Ok(readback) => samples.push(Sample {
                            frame, dir: &selection.dir, readback, texture: texture.clone(), level, source_height: height, bc,
                        }),
                        Err(error) => tracing::warn!(frame, name, %error, "Metal sky probe allocation failed"),
                    }
                }
            }
        }
        if samples.is_empty() {
            return;
        }
        let result = cb.blit_encoder().and_then(|mut blit| {
            for sample in &samples {
                let rb = &sample.readback;
                let row_height = if sample.bc.is_some() { Bc::EXTENT } else { 1 };
                let source_rows = sample.source_height.div_ceil(row_height);
                for row in 0..rb.height {
                    let y = sample_coordinate(row, rb.height, source_rows) * row_height;
                    let height = row_height.min(sample.source_height - y);
                    // SAFETY: the texture and destination stay live through encoding.
                    unsafe { blit.download_plane(rb.copy(sample.texture.handle(), sample.level, 0, y, height, row)) };
                }
            }
            blit.try_finish()
        });
        if let Err(error) = result {
            tracing::warn!(frame, pass = pass.label(), phase, %error, "Metal sky probe blit failed");
            return;
        }
        let submission = victory_metal::Object::retain(cb.handle());
        let mut bytes = 0;
        let mut copies = 0;
        for mut sample in samples {
            let rb = &mut sample.readback;
            bytes += u64::from(rb.pitch) * u64::from(rb.height);
            copies += rb.height;
            rb.submission.clone_from(&submission);
            self.pending.push(sample);
        }
        tracing::info!(frame, pass = pass.label(), phase, bytes, copies,
            encode_us = start.elapsed().as_micros() as u64, "Metal sky probe queued copies");
    }

    pub(in crate::backend) fn collect(&mut self, frame: u64) {
        let cut_passes = std::mem::take(&mut self.cut_passes);
        let meshes = std::mem::take(&mut self.mesh_draws);
        self.sky_output = None;
        let mask = selection(frame).and_then(|selection| {
            if selection.cuts() {
                self.cut.finish_frame(meshes);
                self.cut.active(frame).then_some(cut_passes)
            } else {
                selection.index(frame).map(|index| self.claimed[index])
            }
        });
        if let Some(mask) = mask {
            tracing::info!(frame, sky = mask & Pass::Sky.bit() != 0, taa = mask & Pass::Taa.bit() != 0,
                composite = mask & Pass::Composite.bit() != 0, meshes, "Metal sky probe passes seen");
        }
        self.pending.retain(|sample| {
            let readback = &sample.readback;
            let Some(cb) = &readback.submission else { return false };
            // SAFETY: the readback retains the command buffer.
            match unsafe { sys::MTLCommandBuffer_status(cb.handle()) } {
                Status::WMTCommandBufferStatusCompleted => {
                    let dir = sample.dir.join(format!("frame-{:05}", sample.frame));
                    if let Err(error) = create_capture_dir(&dir) {
                        tracing::warn!(%error, dir = %dir.display(), "Metal sky probe frame directory unavailable");
                        return false;
                    }
                    let start = Instant::now();
                    sample.save(&dir);
                    tracing::info!(frame = sample.frame, name = readback.name, level = sample.level,
                        save_us = start.elapsed().as_micros() as u64, "Metal sky probe collected sample");
                    false
                }
                Status::WMTCommandBufferStatusError => {
                    tracing::warn!(frame = sample.frame, name = readback.name, "Metal sky probe source submission failed");
                    false
                }
                _ => true,
            }
        });
    }
}

pub(in crate::backend) fn sample_coordinate(index: u32, samples: u32, extent: u32) -> u32 {
    ((2 * u64::from(index) + 1) * u64::from(extent) / (2 * u64::from(samples))) as u32
}

#[cfg(test)]
#[test]
fn selection_and_sample_grid_are_bounded() {
    assert_eq!(parse_frames("6206, 6207, 6208, 6221"), Some(vec![6206, 6207, 6208, 6221]));
    for selection in ["", "0", "4,4", "1,2,3,4,5", "1,invalid"] {
        assert_eq!(parse_frames(selection), None);
    }
    assert_eq!(sample_coordinate(0, 1, 1), 0);
    assert_eq!(sample_coordinate(0, 24, 960), 20);
    assert_eq!(sample_coordinate(23, 24, 960), 940);
    assert!((0..64).all(|x| sample_coordinate(x, 64, 64) == x));
}

#[cfg(test)]
#[test]
fn composite_probe_brackets_one_write_between_sky_and_taa() {
    assert!(!composite_window(0));
    assert!(composite_window(Pass::Sky.bit()));
    assert!(!composite_window(Pass::Sky.bit() | Pass::Composite.bit()));
    assert!(!composite_window(Pass::Sky.bit() | Pass::Taa.bit()));
    assert_eq!(Pass::Composite.image(true, 1, 0x0c0), Some("composite_before"));
    assert_eq!(Pass::Composite.image(false, 1, 0x0c0), Some("composite_after"));
    assert_eq!(Pass::Composite.image(false, 1, 0x040), None);
}

#[cfg(test)]
#[test]
fn sampled_bc_rows_keep_blocks_and_drop_buffer_padding() {
    for (format, dxgi, row_bytes) in [
        (Pixel::WMTPixelFormatBC1_RGBA, 71, 24),
        (Pixel::WMTPixelFormatBC3_RGBA_sRGB, 78, 48),
    ] {
        let bc = Bc::format(format).unwrap();
        let mut rows = vec![0; 512];
        rows[..row_bytes].fill(0x12);
        rows[256..256 + row_bytes].fill(0x34);
        let dds = bc.dds(11, 2, 256, &rows);
        let word = |offset| u32::from_le_bytes(dds[offset..offset + 4].try_into().unwrap());
        assert_eq!(&dds[..4], b"DDS ");
        assert_eq!(word(12), 8);
        assert_eq!(word(16), 11);
        assert_eq!(word(128), dxgi);
        assert_eq!(&dds[148..148 + row_bytes], vec![0x12; row_bytes]);
        assert_eq!(&dds[148 + row_bytes..], vec![0x34; row_bytes]);
    }
}
