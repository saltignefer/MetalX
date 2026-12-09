//! Ordered writer evidence for the scene-entry present plane and the cut's packed light input.

use std::path::{Path, PathBuf};

use super::*;
use crate::backend::metal_fx::{XrayReadback, create_capture_dir, pixel_bytes, sky_probe};
use crate::backend::metal_render_trace::{ImageKey, ImageMatch};
use crate::descriptor::View;
use crate::pipeline::Translated;
use victory_metal::sys::WMTPixelFormat as Pixel;
use victory_shader::native::{ResourceType, RootType};

const STARTUP_PRESENTS: u64 = 3;
const CUT_ARM_FRAMES: u64 = 180;
const PASS_LIMIT: usize = 64;
const SAMPLED_PASSES: usize = 16;
const INPUT_LIMIT: usize = 4;
const SLOT_LIMIT: usize = 128;
const PENDING_LIMIT: usize = 512;
const ROWS: u32 = 12;

pub(super) fn dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let path = PathBuf::from(std::env::var_os("VICTORY_METAL_SCENE_WRITERS_DIR").filter(|v| !v.is_empty())?);
        if let Err(error) = create_capture_dir(&path) {
            tracing::warn!(dir = %path.display(), %error, "Metal scene writer directory unavailable");
            return None;
        }
        Some(path)
    }).as_deref()
}

#[derive(Clone)]
pub(super) struct Image {
    texture: Arc<MetalTexture>,
    key: ImageKey,
    format: Pixel,
}

impl Image {
    pub(super) fn new(texture: &Arc<MetalTexture>, mip: u16, slice: u16) -> Self {
        Self {
            key: ImageKey { backing: texture.texture.handle(), address: texture.guest_address(), mip, slice },
            texture: texture.clone(),
            format: texture.pixel,
        }
    }

    fn size(&self) -> [u32; 2] {
        let mip = self.key.mip;
        [(self.texture.desc.width.checked_shr(mip.into()).unwrap_or(0)).max(1) as u32,
            (self.texture.desc.height.checked_shr(mip.into()).unwrap_or(0)).max(1)]
    }

    fn label(&self) -> String {
        let [width, height] = self.size();
        format!("resource={:#x} backing={:#x} address={:#x} mip={} slice={} {}x{} format={} storage={}",
            self.texture.resource_key, self.key.backing, self.key.address, self.key.mip, self.key.slice,
            width, height, self.format.0, self.texture.pixel.0)
    }

    fn packed_light_candidate(&self) -> bool {
        matches!(self.format, Pixel::WMTPixelFormatRGB9E5Float | Pixel::WMTPixelFormatR32Uint | Pixel::WMTPixelFormatR32Float)
            && self.size() == [640, 360]
    }
}

#[derive(Default)]
pub(super) struct Probe {
    frame: u64,
    startup_planes: Vec<ImageKey>,
    cut_arm: Option<u64>,
    startup: bool,
    cuts: bool,
    sample_startup: bool,
    next_pass: usize,
    sampled_passes: usize,
    overflow: bool,
    last_unknown: Option<(usize, String)>,
    writes: Vec<Writer>,
    pending: Vec<Sample>,
}

struct Writer {
    pass: usize,
    output_index: usize,
    kind: &'static str,
    output: Image,
    detail: String,
    requested_samples: bool,
    encoded: bool,
}

struct Sample {
    frame: u64,
    pass: usize,
    label: String,
    format: Pixel,
    readback: XrayReadback,
    _texture: Option<Arc<MetalTexture>>,
    _buffer: Option<Buffer>,
    save: bool,
    valid: bool,
}

pub(super) struct Pass {
    kind: &'static str,
    detail: String,
    outputs: Vec<Image>,
    inputs: Vec<(String, Image)>,
    buffer_input: Option<BufferInput>,
    unknown: bool,
}

struct BufferInput {
    buffer: Buffer,
    offset: u64,
    pitch: u32,
    extent: [u64; 3],
    format: Pixel,
}

impl Pass {
    pub(super) fn new(kind: &'static str, detail: String) -> Self {
        Self { kind, detail, outputs: Vec::new(), inputs: Vec::new(), buffer_input: None, unknown: false }
    }

    pub(super) fn output(&mut self, probe: &Probe, image: Image) {
        if probe.targets(&image) && !self.outputs.iter().any(|out| out.key == image.key) {
            self.outputs.push(image);
        }
    }

    pub(super) fn input(&mut self, label: String, image: Image) {
        if self.inputs.len() < INPUT_LIMIT && !self.inputs.iter().any(|(_, input)| input.key == image.key) {
            self.inputs.push((label, image));
        }
    }

    pub(super) fn inline_resolve(&mut self, resolve: Self) {
        self.detail.push_str(" inline-resolve");
        self.outputs.extend(resolve.outputs);
        for (label, image) in resolve.inputs {
            self.input(label, image);
        }
    }

    pub(super) fn upscale_input(&mut self, backend: &MetalBackend, id: usize, handle: u64) {
        let textures = backend.textures.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(texture) = textures.get(&id).and_then(Option::as_ref).filter(|t| t.texture.handle() == handle) {
            self.input("color".into(), Image::new(texture, 0, 0));
        }
    }
}

impl Probe {
    pub(super) fn select(
        &mut self, frame: u64, heavy_count: u64, cut_armed: bool,
    ) -> Option<&mut Self> {
        dir()?;
        if self.frame != frame {
            self.frame = frame;
            self.startup = heavy_count < STARTUP_PRESENTS;
            self.sample_startup = heavy_count != 0;
            let cuts = cut_armed && {
                let armed = *self.cut_arm.get_or_insert(frame);
                if frame == armed {
                    tracing::info!(frame, "Metal scene writer cut capture armed");
                }
                frame.saturating_sub(armed) < CUT_ARM_FRAMES
            };
            if self.cuts && !cuts {
                tracing::info!(frame, "Metal scene writer cut capture window ended");
            }
            self.cuts = cuts;
        }
        (self.startup || self.cuts).then_some(self)
    }

    pub(super) fn note_scene_work(&mut self, meshes: u64, draws: u64) {
        // Boot still produces a rollover journal of candidate writers. Start
        // GPU sampling once real 3D work has begun in the current frame.
        self.sample_startup |= meshes != 0 || draws >= 32;
    }

    fn targets(&self, image: &Image) -> bool {
        (self.cuts && image.packed_light_candidate())
            || (self.startup && self.startup_planes.iter().any(|&plane| image.key.matches(plane) != ImageMatch::Different))
    }

    pub(super) fn compute(&self, backend: &MetalBackend, cmd: &MetalCmd) -> Pass {
        let grid = match cmd.grid {
            ComputeGrid::Direct(groups) => format!("{groups:?}"),
            ComputeGrid::Indirect(_) => "indirect".into(),
        };
        let mut pass = Pass::new("compute", format!("cs={} grid={grid}", cmd.shader.hash));
        if cmd.pso.image_stores || cmd.ambient.is_some() {
            pass.unknown = cmd.ambient.is_some();
            if let Some(shader) = cmd.shader.translated() {
                self.bindings(backend, &mut pass, cmd.heap.as_deref(), cmd.heap_slots.as_deref(),
                    shader, &cmd.pso.top_level, &cmd.top, true);
            } else {
                pass.unknown = true;
            }
        }
        pass
    }

    pub(super) fn split_compute(&self, backend: &MetalBackend, cmd: &MetalCmd) -> bool {
        (cmd.pso.image_stores || cmd.ambient.is_some()) && !self.compute(backend, cmd).outputs.is_empty()
    }

    pub(super) fn compute_batch(&self, backend: &MetalBackend, cmds: &[&MetalCmd]) -> Pass {
        let Some((first, rest)) = cmds.split_first() else { return Pass::new("compute", String::new()) };
        let mut pass = self.compute(backend, first);
        for cmd in rest {
            let other = self.compute(backend, cmd);
            if other.unknown || !other.outputs.is_empty() {
                pass.unknown = true;
                if pass.detail.len() < 2048 {
                    pass.detail.push_str("; ");
                    pass.detail.push_str(&other.detail);
                }
            }
        }
        pass
    }

    pub(super) fn operation(&self, op: &MetalOp) -> Option<Pass> {
        let mut pass = match op {
            MetalOp::ClearRtv { color, .. } => Pass::new("clear", format!("color={color:?}")),
            MetalOp::ClearRects { value: ClearValue::Color(color), scissors, .. } =>
                Pass::new("clear-rects", format!("color={color:?} rects={}", scissors.len())),
            MetalOp::Resolve { .. } => Pass::new("resolve", String::new()),
            MetalOp::CopyTexture { src_origin, dst_origin, size, .. } =>
                Pass::new("copy-texture", format!("src_origin={src_origin:?} dst_origin={dst_origin:?} size={size:?}")),
            MetalOp::CopyBufferToTexture { src, src_offset, bytes_per_row, dst_origin, size, .. } =>
                Pass::new("copy-buffer-texture", format!("src={:#x} offset={src_offset} pitch={bytes_per_row} dst_origin={dst_origin:?} size={size:?}", src.handle())),
            MetalOp::Upscale(..) => Pass::new("upscale", String::new()),
            _ => return None,
        };
        match op {
            MetalOp::ClearRtv { target, .. } | MetalOp::ClearRects { target, .. } =>
                pass.output(self, Image::new(&target.texture, target.level, target.slice)),
            MetalOp::Resolve { src, dst, plan, .. } => {
                let (mip, slice) = plan.dst_subresource();
                pass.output(self, Image::new(dst, mip, slice));
                if !pass.outputs.is_empty() {
                    pass.input("source".into(), Image::new(src, 0, plan.src_slice()));
                }
            }
            MetalOp::CopyTexture { dst, dst_mip, dst_slice, src, src_mip, src_slice, .. } => {
                pass.output(self, Image::new(dst, *dst_mip as u16, *dst_slice as u16));
                if !pass.outputs.is_empty() {
                    pass.input("source".into(), Image::new(src, *src_mip as u16, *src_slice as u16));
                }
            }
            MetalOp::CopyBufferToTexture { src, src_offset, bytes_per_row, size, dst, dst_mip, dst_slice, .. } => {
                pass.output(self, Image::new(dst, *dst_mip as u16, *dst_slice as u16));
                if let Some(image) = pass.outputs.first() {
                    pass.buffer_input = Some(BufferInput {
                        buffer: src.clone(), offset: *src_offset, pitch: *bytes_per_row,
                        extent: *size, format: self.sample_format(image),
                    });
                }
            }
            MetalOp::Upscale(op) => {
                let (dispatch, textures) = op.as_ref();
                pass.output(self, Image::new(&textures.output_texture, 0, 0));
                if !pass.outputs.is_empty() {
                    pass.detail = format!("color_resource={:#x} color_backing={:#x}", dispatch.color.id, textures.color.handle());
                }
            }
            _ => unreachable!(),
        }
        (!pass.outputs.is_empty()).then_some(pass)
    }

    pub(super) fn render<'a>(
        &self, backend: &MetalBackend, draws: impl Iterator<Item = &'a MetalDrawCmd>,
        render: &RenderPassDesc,
    ) -> Pass {
        let mut pass = Pass::new("render", String::new());
        for draw in draws {
            for (slot, (target, color)) in draw.targets.iter().zip(&render.colors).enumerate() {
                let (Some(target), Some(color)) = (target, color) else { continue };
                if color.store_action == sys::WMTStoreAction::WMTStoreActionDontCare
                    || color.store_action == sys::WMTStoreAction::WMTStoreActionMultisampleResolve {
                    continue;
                }
                if draw.pso.trace_color_writes & (1 << slot) != 0
                    || color.load_action == sys::WMTLoadAction::WMTLoadActionClear {
                    pass.output(self, Image::new(&target.texture, target.level, target.slice));
                }
            }
            let affects_target = !pass.outputs.is_empty();
            if affects_target || draw.writes_image() {
                if pass.detail.len() < 2048 {
                    use std::fmt::Write;
                    let pixel = draw.pso.pixel_shader.as_ref().map(|shader| shader.hash.as_str());
                    let _ = write!(pass.detail, " primary={} pixel={pixel:?} viewport={:?} scissor={:?}",
                        draw.pso.primary_shader.hash, draw.raster.viewport, draw.raster.scissor);
                }
                let primary = &draw.pso.primary_translation;
                self.bindings(backend, &mut pass, draw.heap.as_deref(), draw.heap_slots.as_deref(),
                    primary, &draw.pso.primary_top, &draw.primary_top, primary.image_stores);
                if let Some((shader, layout)) = draw.pso.pixel_translation.as_ref().zip(draw.pso.pixel_top.as_ref()) {
                    self.bindings(backend, &mut pass, draw.heap.as_deref(), draw.heap_slots.as_deref(),
                        shader, layout, &draw.pixel_top, shader.image_stores);
                }
            }
        }
        pass
    }

    #[allow(clippy::too_many_arguments)]
    fn bindings(
        &self, backend: &MetalBackend, pass: &mut Pass, heap: Option<&Buffer>,
        exact_slots: Option<&[u32]>, shader: &Translated, layout: &TopLevel, top: &[u8], stores: bool,
    ) {
        let Some(heap) = heap else {
            pass.unknown |= stores;
            return;
        };
        let reflected;
        let slots = if let Some(exact) = exact_slots { exact } else {
            reflected = shader.used.iter()
                .filter(|b| b.root == RootType::Table && matches!(b.kind, ResourceType::Srv | ResourceType::Uav))
                .filter_map(|b| sky_probe::table_slot(layout, top, shader, b.slot, b.table_offset_dwords * 4))
                .take(SLOT_LIMIT + 1)
                .collect::<Vec<_>>();
            &reflected
        };
        pass.unknown |= stores && (exact_slots.is_none() || slots.len() > SLOT_LIMIT);
        for &slot in slots.iter().take(SLOT_LIMIT) {
            let Some((entry, view)) = backend.probe_heap_descriptor(heap, slot) else {
                pass.unknown |= stores;
                continue;
            };
            if entry.gpu_va != 0 || entry.texture_view_id == 0 {
                continue;
            }
            let Some(view) = view else {
                pass.unknown |= stores;
                continue;
            };
            let unordered = matches!(view, View::Unordered(..) | View::Placed(true, ..));
            if (unordered && !stores) || (!unordered && pass.inputs.len() >= INPUT_LIMIT) {
                continue;
            }
            let Some(texture) = backend.probe_texture(view, entry.texture_view_id) else {
                pass.unknown |= unordered && stores;
                continue;
            };
            let (mip, _) = texture.levels;
            let (slice, slices) = texture.slices;
            let mut image = Image::new(&texture.backing, mip, slice);
            image.format = texture.format;
            if unordered {
                // UAV mips are fixed. An array view may write every exposed slice.
                pass.unknown |= slices > 16;
                let count = pass.outputs.len();
                for slice in slice..slice.saturating_add(slices.min(16)) {
                    image.key.slice = slice;
                    pass.output(self, image.clone());
                }
                if pass.outputs.len() != count {
                    use std::fmt::Write;
                    let _ = write!(pass.detail, " uav-slot{slot}={:#x}", entry.texture_view_id);
                }
            } else {
                let view_lod = (f32::from_bits(entry.metadata as u32).ceil() as u16).min(texture.levels.1.saturating_sub(1));
                image.key.mip += view_lod;
                pass.input(format!("srv-slot{slot}"), image);
            }
        }
    }

    pub(super) fn before(
        &mut self, backend: &MetalBackend, passes: &mut PassBatch<'_, '_>, info: &Pass,
    ) -> bool {
        self.next_pass += 1;
        if info.unknown {
            self.last_unknown = Some((self.next_pass, format!("{} {}", info.kind, info.detail)));
        }
        if info.outputs.is_empty() {
            return false;
        }
        if self.writes.len() + info.outputs.len() > PASS_LIMIT {
            self.overflow = true;
            return false;
        }
        let sample = (self.cuts || self.sample_startup) && self.sampled_passes < SAMPLED_PASSES
            && self.pending.len() + 2 * info.outputs.len() + info.inputs.len() + usize::from(info.buffer_input.is_some()) <= PENDING_LIMIT;
        let inputs = info.inputs.iter().map(|(name, image)| format!("{name} {}", image.label())).collect::<Vec<_>>();
        let detail = format!("{} inputs={inputs:?}", info.detail);
        self.writes.extend(info.outputs.iter().enumerate().map(|(output_index, out)| Writer {
            pass: self.next_pass, output_index, kind: info.kind, output: out.clone(),
            detail: detail.clone(), requested_samples: sample, encoded: false,
        }));
        if sample {
            self.sampled_passes += 1;
            self.read(backend, passes, info.outputs.iter().enumerate().map(|(i, image)| (format!("out{i}-before"), image))
                .chain(info.inputs.iter().map(|(name, image)| (name.clone(), image))), info.buffer_input.as_ref());
        }
        true
    }

    pub(super) fn after(
        &mut self, backend: &MetalBackend, passes: &mut PassBatch<'_, '_>, info: &Pass, encoded: bool,
    ) {
        let mut sample = false;
        for write in self.writes.iter_mut().rev().take_while(|write| write.pass == self.next_pass) {
            write.encoded = encoded;
            sample |= write.requested_samples;
        }
        if sample && encoded {
            self.read(backend, passes, info.outputs.iter().enumerate().map(|(i, image)| (format!("out{i}-after"), image)), None);
        }
    }

    fn sample_format(&self, image: &Image) -> Pixel {
        if self.cuts && image.packed_light_candidate() {
            Pixel::WMTPixelFormatRGB9E5Float
        } else {
            image.format
        }
    }

    fn read<'a>(
        &mut self, backend: &MetalBackend, passes: &mut PassBatch<'_, '_>,
        images: impl Iterator<Item = (String, &'a Image)>,
        buffer: Option<&BufferInput>,
    ) {
        let Some(order) = memory_order(&backend.device) else {
            tracing::warn!(frame = self.frame, pass = self.next_pass, "Metal scene writer ordering unavailable");
            return;
        };
        order.batch_barrier(passes);
        passes.drain();
        let cb = passes.command_buffer();
        if cb.recording_failed() {
            tracing::warn!(frame = self.frame, pass = self.next_pass, "Metal scene writer producer flush failed");
            return;
        }
        let Ok(mut blit) = cb.blit_encoder() else {
            tracing::warn!(frame = self.frame, pass = self.next_pass, "Metal scene writer readback encoder unavailable");
            return;
        };
        let start = self.pending.len();
        for (label, image) in images {
            let texture = &image.texture;
            let [width, height] = image.size();
            let pixel = texture.pixel;
            let Some(bpp) = pixel_bytes(pixel) else { continue };
            if pixel_bytes(image.format) != Some(bpp) {
                continue;
            }
            if width > 4096 || texture.desc.sample_count > 1 || texture.desc.dimension != 3 {
                continue;
            }
            let rows = height.min(ROWS);
            let pitch = (width * bpp as u32).next_multiple_of(256);
            let Ok(readback) = XrayReadback::allocate_rows(&backend.device, "scene-writer", pixel, width, rows, pitch, bpp) else {
                tracing::warn!(frame = self.frame, pass = self.next_pass, %label, "Metal scene writer allocation failed");
                continue;
            };
            let Some(metal_mip) = texture.metal_mip(u32::from(image.key.mip)) else { continue };
            for row in 0..rows {
                let y = sky_probe::sample_coordinate(row, rows, height);
                let copy = readback.copy(image.key.backing, metal_mip as u16, image.key.slice, y, 1, row);
                // SAFETY: the pending capture retains both source and destination.
                unsafe { blit.download_plane(copy) };
            }
            self.pending.push(Sample {
                frame: self.frame, pass: self.next_pass, label, format: self.sample_format(image), readback,
                _texture: Some(texture.clone()), _buffer: None, save: false, valid: false,
            });
        }
        if let Some(source) = buffer
            && let [1..=4096, 1..=4_294_967_295, 1] = source.extent
            && let Some(bpp) = pixel_bytes(source.format)
        {
            let [width, height, _] = source.extent.map(|size| size as u32);
            let bytes = width * bpp as u32;
            let pitch = bytes.next_multiple_of(256);
            let rows = height.min(ROWS);
            let end = source.offset.checked_add(u64::from(height - 1) * u64::from(source.pitch) + u64::from(bytes));
            if bytes <= source.pitch && end.is_some_and(|end| end <= source.buffer.len) && let Ok(readback) =
                XrayReadback::allocate_rows(&backend.device, "scene-writer", source.format, width, rows, pitch, bpp)
            {
                for row in 0..rows {
                    let y = sky_probe::sample_coordinate(row, rows, height);
                    let from = source.offset + u64::from(y) * u64::from(source.pitch);
                    blit.copy_buffer(&source.buffer, from, readback.buffer(), u64::from(row * pitch), bytes.into());
                }
                self.pending.push(Sample {
                    frame: self.frame, pass: self.next_pass, label: "source-buffer".into(), format: source.format, readback,
                    _texture: None, _buffer: Some(source.buffer.clone()), save: false, valid: false,
                });
            }
        }
        let finished = blit.try_finish();
        let submission = victory_metal::Object::retain(cb.handle());
        for sample in &mut self.pending[start..] {
            sample.readback.submission.clone_from(&submission);
            sample.valid = finished.is_ok();
        }
        if let Err(error) = finished {
            tracing::warn!(frame = self.frame, pass = self.next_pass, %error, "Metal scene writer readback blit failed");
        }
        order.barrier(cb);
    }

    pub(super) fn composite(&mut self, backend: &MetalBackend, cmd: &MetalCmd) {
        if !self.cuts {
            return;
        }
        let texture = cmd.shader.translated()
            .and_then(|shader| sky_probe::table_slot(&cmd.pso.top_level, &cmd.top, shader, 1, 0x40))
            .and_then(|slot| backend.probe_descriptor(cmd, slot))
            .and_then(|(entry, view)| backend.probe_texture(view?, entry.texture_view_id));
        let Some(texture) = texture else {
            tracing::info!(frame = self.frame, event = "composite-t340", status = "consumer_binding_unresolved",
                "Metal scene writer attribution");
            return;
        };
        let mut image = Image::new(&texture.backing, texture.levels.0, texture.slices.0);
        image.format = texture.format;
        self.report(self.frame, "composite-t340", &image, self.next_pass);
    }

    pub(super) fn finish(&mut self, frame: u64, presented: Option<&Arc<MetalTexture>>, heavy: bool) {
        let Some(dir) = dir() else { return };
        if let Some(presented) = presented {
            let image = Image::new(presented, 0, 0);
            if self.startup && heavy {
                self.report(frame, "present0", &image, self.next_pass);
            }
            if three_d_frame_count() < STARTUP_PRESENTS && !self.startup_planes.contains(&image.key) {
                if self.startup_planes.len() == 8 {
                    self.startup_planes.remove(0);
                }
                self.startup_planes.push(image.key);
            }
        } else if self.startup && heavy {
            tracing::info!(frame, event = "present0", status = "present_plane_unavailable",
                "Metal scene writer attribution");
        }
        self.next_pass = 0;
        self.sampled_passes = 0;
        self.overflow = false;
        self.last_unknown = None;
        self.writes.clear();
        self.pending.retain(|sample| {
            let Some(cb) = &sample.readback.submission else { return false };
            // SAFETY: the sample owns the command buffer through completion.
            match unsafe { sys::MTLCommandBuffer_status(cb.handle()) } {
                sys::WMTCommandBufferStatus::WMTCommandBufferStatusCompleted => {
                    if sample.save && sample.valid {
                        let folder = dir.join(format!("frame-{:05}", sample.frame));
                        if let Err(error) = create_capture_dir(&folder) {
                            tracing::warn!(frame = sample.frame, %error, "Metal scene writer frame directory unavailable");
                        } else {
                            let file = folder.join(format!("pass-{:04}-{}.png", sample.pass, sample.label));
                            sample.readback.save_image(&file, sample.readback.width.min(64), sample.format);
                        }
                    }
                    false
                }
                sys::WMTCommandBufferStatus::WMTCommandBufferStatusError => {
                    tracing::warn!(frame = sample.frame, pass = sample.pass, "Metal scene writer command buffer failed");
                    false
                }
                _ => true,
            }
        });
    }

    fn report(&mut self, frame: u64, event: &str, image: &Image, through: usize) {
        let mut last = None;
        let mut alias = None;
        for write in self.writes.iter().filter(|write| write.pass <= through) {
            let relation = write.output.key.matches(image.key);
            if relation == ImageMatch::Different {
                continue;
            }
            let (pass, kind, encoded) = (write.pass, write.kind, write.encoded);
            let mut queued_images = 0;
            for sample in self.pending.iter_mut().filter(|sample| sample.frame == frame && sample.pass == pass && sample.valid) {
                sample.save = true;
                queued_images += 1;
            }
            tracing::info!(frame, event, pass, kind, ?relation, encoded, requested_samples = write.requested_samples,
                queued_images, output_index = write.output_index, output = %write.output.label(),
                detail = %write.detail, "Metal scene writer candidate");
            if encoded && relation == ImageMatch::Exact {
                last = Some(pass);
            } else if encoded {
                alias = Some(pass);
            }
        }
        let unknown = self.last_unknown.as_ref().filter(|(pass, _)| *pass <= through && last.is_none_or(|last| *pass >= last));
        let status = if self.overflow { "journal_limit" }
            else if unknown.is_some() { "unresolved_shader_store" }
            else if alias.is_some_and(|alias| last.is_none_or(|last| alias >= last)) { "guest_alias_only" }
            else if last.is_some() { "last_encoded_candidate" }
            else { "no_same_frame_writer_seen" };
        tracing::info!(frame, event, through, input = %image.label(), ?last, ?alias, ?unknown, status,
            "Metal scene writer attribution");
    }
}
