use std::sync::{Arc, OnceLock};

use victory_metal::blit::ReadbackBuffer;
use victory_metal::ir::{DescriptorEntry, ResourceType as ArgumentType};
use victory_metal::texture::Texture;
use victory_shader::emit::{USER_DATA_SPACE, view_heap_limit};
use victory_shader::native::{ResourceType, RootType};

use super::super::{
    CommandBuffer, MetalBackend, MetalDrawCmd, MetalTargetRef, MetalTexture, PassBatch,
    RenderPassDesc, memory_order, sys,
};
use super::{GRID, PITCH, SAMPLES, Timeline, difference, points, unpack};
use crate::backend::metal_fx::{decode_pixel, pixel_bytes};
use crate::backend::metal_texture_view::{srv_view, view_mips};
use crate::backend::metal_views::placed_address;
use crate::bink_trace;
use crate::descriptor::View;
use crate::resource::{self, ResourceDesc};

const YUV_PLANES: &[(&str, u32)] = &[("Y", 5), ("U", 7), ("V", 6)];
const HDR_PLANES: &[(&str, u32)] = &[("I", 5), ("Ct", 6), ("Cp", 7), ("I-residual", 9)];
const MAX_PRESENT_PLANES: usize = 4;

pub(in super::super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = std::env::var("VICTORY_METAL_BINK_TRACE").as_deref() == Ok("1");
        if enabled {
            tracing::info!(?GRID, "Metal Bink trace enabled");
        }
        enabled
    })
}

fn bink_planes(draw: &MetalDrawCmd) -> Option<&'static [(&'static str, u32)]> {
    let shader = draw.pso.pixel_shader.as_ref()?;
    // PS_BinkNoAlpha, PS_Bink, PS_BinkHDRNoAlpha, PS_BinkHDR.
    [
        ("3bfe730f7e24ee1a", YUV_PLANES),
        ("e85aaf54ee791f05", YUV_PLANES),
        ("c86597c9ba836ff4", HDR_PLANES),
        ("ccd1c1c7c65f00b3", HDR_PLANES),
    ]
    .into_iter()
    .find_map(|(hash, planes)| shader.is(hash).then_some(planes))
}

#[derive(Default)]
pub(in super::super) struct Probe {
    timeline: Timeline,
    draw: Option<DrawCapture>,
}

struct DrawCapture {
    frame: u64,
    target: MetalTargetRef,
    srgb_target: Option<MetalTargetRef>,
}

impl Probe {
    pub(in super::super) fn draw(
        &mut self,
        backend: &MetalBackend,
        passes: &mut PassBatch<'_, '_>,
        pending: &mut Vec<super::super::CaptureReadback>,
        frame: u64,
        draws: &[&Arc<MetalDrawCmd>],
        pass: &RenderPassDesc,
    ) {
        if let Some(capture) = self.draw.as_mut().filter(|capture| capture.frame == frame)
            && capture.srgb_target.is_none()
        {
            capture.srgb_target = draws.iter().find_map(|draw| {
                if draw.pso.pixel_shader.as_ref()?.hash != "f9bf13c6c099ccec" {
                    return None;
                }
                // ps_srgb_write samples t72, then writes MRT0.
                let (_, entry, view) = binding(backend, draw, 72)?;
                let source = backend.probe_texture(view?, entry.texture_view_id)?;
                let target = &capture.target;
                if source.backing.texture.handle() != target.texture.texture.handle()
                    || source.levels.0 != target.level
                    || source.slices.0 != target.slice
                {
                    return None;
                }
                let output = draw.targets.first()?.as_ref()?;
                if !passes.finish_last() {
                    return None;
                }
                tracing::info!(
                    frame,
                    input_handle = source.backing.texture.handle(),
                    output_handle = output.texture.texture.handle(),
                    output_resource = output.resource,
                    level = output.level,
                    slice = output.slice,
                    "Metal Bink sRGB transfer"
                );
                Some(output.clone())
            });
        }
        let Some((index, draw, planes)) = draws
            .iter()
            .enumerate()
            .rev()
            .find_map(|(i, d)| Some((i, *d, bink_planes(d)?)))
        else {
            return;
        };
        if !self.timeline.bink_draw(frame) {
            if !bink_trace::active() || self.timeline.last_draw_capture == Some(frame) {
                return;
            }
            self.timeline.last_draw_capture = Some(frame);
        }
        let shader = draw
            .pso
            .pixel_shader
            .as_ref()
            .map(|shader| shader.hash.as_str());
        if !passes.finish_last() {
            tracing::warn!(frame, shader, "Metal Bink draw pass could not encode");
            return;
        }
        let target = draw.targets.first().and_then(Option::as_ref);
        self.draw = target.map(|t| DrawCapture {
            frame,
            target: t.clone(),
            srgb_target: None,
        });
        let draws_after = draws.len() - index - 1;
        let stored = pass
            .colors
            .first()
            .and_then(Option::as_ref)
            .is_some_and(|color| color.store_action == sys::WMTStoreAction::WMTStoreActionStore);
        tracing::info!(frame, shader, draws_after, stored, width = pass.width, height = pass.height,
            target_resource = target.map(|t| t.resource), target_handle = target.map(|t| t.texture.texture.handle()),
            level = ?target.map(|t| t.level), slice = ?target.map(|t| t.slice),
            viewport = ?draw.raster.viewport, scissor = ?draw.raster.scissor, "Metal Bink draw");

        let mut samples: Vec<_> = planes
            .iter()
            .filter_map(|&(name, register)| {
                let result = bound_plane(backend, frame, draw, name, register);
                if result.is_none() {
                    tracing::info!(
                        frame,
                        plane = name,
                        register,
                        "Metal Bink plane readback unavailable"
                    );
                }
                result
            })
            .collect();
        if let Some(t) = target.filter(|_| stored && pass.sample_count == 1)
            && let Some(rgb) = Sample::color("MRT0", &t.texture, t.level, t.slice)
        {
            samples.push(rgb);
        } else {
            tracing::info!(frame, "Metal Bink MRT0 readback unavailable");
        }
        let Some(order) = memory_order(&backend.device) else {
            return;
        };
        if samples.is_empty() {
            return;
        }
        // Use the same ordered pass boundary as local-light readbacks.
        order.batch_barrier(passes);
        passes.drain();
        if let Some(readback) = Readback::encode(backend, passes.command_buffer(), frame, samples) {
            pending.push(super::super::CaptureReadback::Bink(readback));
        }
    }

    pub(in super::super) fn present(&mut self, frame: u64, heavy: bool) -> Option<PresentCapture> {
        let draw = self.draw.take().filter(|capture| capture.frame == frame);
        let reason = self.timeline.present(frame, heavy)?;
        Some(PresentCapture {
            frame,
            reason,
            draw,
            first_heavy: self.timeline.first_heavy.or(heavy.then_some(frame)),
            last_bink: self.timeline.last_bink,
        })
    }

    pub(in super::super) fn presented_heavy(&mut self, frame: u64) {
        self.timeline.presented_heavy(frame);
    }
}

pub(in super::super) struct PresentCapture {
    frame: u64,
    reason: &'static str,
    draw: Option<DrawCapture>,
    first_heavy: Option<u64>,
    last_bink: Option<u64>,
}

impl PresentCapture {
    pub(in super::super) fn encode(
        &self,
        backend: &MetalBackend,
        cb: &CommandBuffer,
        planes: &[Arc<MetalTexture>],
    ) -> Option<Readback> {
        let samples = planes
            .iter()
            .take(MAX_PRESENT_PLANES)
            .enumerate()
            .filter_map(|(i, tex)| {
                let handle = tex.texture.handle();
                let matches = |target: &MetalTargetRef| {
                    target.texture.texture.handle() == handle
                        && target.level == 0
                        && target.slice == 0
                };
                let target_matches = self.draw.as_ref().map(|draw| matches(&draw.target));
                let srgb_target_matches = self
                    .draw
                    .as_ref()
                    .and_then(|draw| draw.srgb_target.as_ref())
                    .map(matches);
                tracing::info!(
                    frame = self.frame,
                    reason = self.reason,
                    first_heavy = self.first_heavy,
                    last_bink = self.last_bink,
                    plane = i,
                    resource = tex.resource_key,
                    handle,
                    target_matches,
                    srgb_target_matches,
                    format = tex.pixel.0,
                    width = tex.desc.width,
                    height = tex.desc.height,
                    "Metal Bink present source"
                );
                Sample::color(
                    ["Present0", "Present1", "Present2", "Present3"][i],
                    tex,
                    0,
                    0,
                )
            })
            .collect::<Vec<_>>();
        if samples.is_empty() {
            return None;
        }
        memory_order(&backend.device)?.barrier(cb);
        Readback::encode(backend, cb, self.frame, samples)
    }
}

fn binding(
    backend: &MetalBackend,
    draw: &MetalDrawCmd,
    register: u32,
) -> Option<(u32, DescriptorEntry, Option<View>)> {
    let shader = draw.pso.pixel_translation.as_ref()?;
    let binding = shader.used.iter().find(|b| {
        b.kind == ResourceType::Srv && b.root == RootType::Table && b.lower_bound == register
    })?;
    let user_data = draw.pso.pixel_top.as_ref()?.layout.iter().find(|loc| {
        loc.kind == ArgumentType::Constant && loc.space == USER_DATA_SPACE && loc.slot == 0
    })?;
    let word = shader
        .host
        .user_data
        .iter()
        .find(|w| w.root == RootType::Table && w.slot == binding.slot)?;
    let at = user_data.offset as usize + word.index as usize * 4;
    let base = u32::from_le_bytes(draw.pixel_top.get(at..at + 4)?.try_into().ok()?);
    let slot = base.wrapping_add(binding.table_offset_dwords * 4) / 32;
    let limit = view_heap_limit();
    let slot = if limit == 0 { slot } else { slot.min(limit) };
    let (entry, view) = backend.probe_heap_descriptor(draw.heap.as_deref()?, slot)?;
    let view = match view {
        Some(View::Placed(false, desc, words)) => {
            resource::existing_placed_texture(placed_address(&words), &desc)
                .map(|resource| View::Shader(resource as usize, words[..10].try_into().ok()))
        }
        view => view,
    };
    Some((slot, entry, view))
}

fn bound_plane(
    backend: &MetalBackend,
    frame: u64,
    draw: &MetalDrawCmd,
    name: &'static str,
    register: u32,
) -> Option<Sample> {
    let (slot, entry, view) = binding(backend, draw, register)?;
    let actual = view
        .as_ref()
        .and_then(|view| backend.probe_texture(view.clone(), entry.texture_view_id));
    let null = (actual.is_none() && entry.gpu_va == 0 && entry.texture_view_id != 0)
        .then(|| {
            backend
                .null_textures
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .values()
                .find(|(_, e)| e.texture_view_id == entry.texture_view_id)
                .map(|(tex, _)| tex.clone())
        })
        .flatten();
    let resource = match &view {
        Some(View::Shader(r, _)) => Some(*r),
        _ => None,
    };
    let id = entry.texture_view_id;
    tracing::info!(frame, plane = name, register, slot, heap = draw.heap.as_ref()?.handle(), id, gpu_va = entry.gpu_va,
        descriptor_metadata = entry.metadata, ?view, resource, null = null.is_some(),
        actual_view = actual.as_ref().map(|p| p.handle()).or_else(|| null.as_ref().map(Texture::handle)),
        backing = actual.as_ref().map(|p| p.backing.texture.handle()),
        subresources = ?actual.as_ref().map(|p| (p.levels, p.slices)),
        format = actual.as_ref().map(|p| p.format.0).or_else(|| null.as_ref().map(|tex| tex.pixel_format().0)),
        upload = ?actual.as_ref().and_then(|p| p.upload_state()), "Metal Bink binding");
    if let Some(actual) = actual {
        let tex = &actual.backing;
        if actual.type_ != sys::WMTTextureType::WMTTextureType2D
            || tex.desc.sample_count != 1
            || !is_r8(actual.format)
            || !is_r8(tex.pixel)
        {
            return None;
        }
        let (level, slice) = (actual.levels.0, actual.slices.0);
        if bink_trace::active() {
            observe_bound_plane(frame, name, tex, level, slice);
        }
        let guest = cpu_samples(tex.memory, &tex.desc, level, slice);
        let metal_level = tex.metal_mip(u32::from(level))? as u16;
        return Some(Sample::new(
            name,
            tex.texture.clone(),
            Some(tex.clone()),
            metal_level,
            slice,
            SampleKind::Plane(guest),
        ));
    }
    let texture =
        null.filter(|tex| is_r8(tex.pixel_format()) && tex.width() == 1 && tex.height() == 1)?;
    let guest = (|| {
        let View::Shader(r, words) = view? else {
            return None;
        };
        let tex = backend
            .textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&r)?
            .clone()?;
        let (level, slice) = if let Some(words) = words {
            let shape = srv_view(&words, tex.mips)?;
            let (levels, _) = view_mips(shape.levels, tex.mips, shape.min_lod);
            (levels.0 as u16, shape.slices.0.min(tex.slices - 1) as u16)
        } else {
            (0, 0)
        };
        cpu_samples(tex.memory, &tex.desc, level, slice)
    })();
    Some(Sample::new(
        name,
        texture,
        None,
        0,
        0,
        SampleKind::Plane(guest),
    ))
}

fn is_r8(format: sys::WMTPixelFormat) -> bool {
    matches!(
        format,
        sys::WMTPixelFormat::WMTPixelFormatR8Unorm | sys::WMTPixelFormat::WMTPixelFormatR8Uint
    )
}

fn observe_bound_plane(frame: u64, name: &str, tex: &MetalTexture, level: u16, slice: u16) {
    let Some(layout) = resource::texture_layout(&tex.desc) else {
        return;
    };
    let Some(plane) = layout.planes.first() else {
        return;
    };
    let layout = &plane.layout;
    let Some(mip) = layout.mips.get(level as usize) else {
        return;
    };
    let extent = [mip.width, mip.height];
    let memory = tex.memory;
    let origin = layout.offset(level.into(), 0, 0, slice.into()).ok();
    let address = origin
        .filter(|_| memory != 0)
        .and_then(|offset| memory.checked_add(offset as usize));
    let fingerprint = (|| {
        if !bink_trace::matches_extent(name, extent) {
            return None;
        }
        let bytes = usize::try_from(layout.size).ok()?;
        if bytes > 16 * 1024 * 1024 {
            return None;
        }
        let _mapping = crate::watch::title_memory_reading_now(memory, bytes)?;
        let mut tiled = vec![0; bytes];
        if !bink_trace::read_memory(memory, &mut tiled) {
            return None;
        }
        let row_bytes = mip.width as usize;
        let visible_bytes = row_bytes * mip.height as usize;
        let mut visible = vec![0; visible_bytes];
        layout
            .detile(
                &tiled,
                level.into(),
                slice.into(),
                &mut visible,
                row_bytes,
                visible_bytes,
            )
            .ok()?;
        Some(blake3::hash(&visible))
    })();
    let decoder = address.and_then(|addr| bink_trace::bound_plane(name, addr, extent));
    tracing::info!(
        frame, plane = name, memory, address, level, slice, ?extent,
        swizzle = layout.desc.swizzle.0, pitch_elements = mip.pitch, padded_rows = mip.rows,
        layout_bytes = layout.size, tiled_bytes = tex.tiled_size, decoder_match = decoder.is_some(),
        fingerprint = ?fingerprint.map(|hash| hash.to_hex()), "Metal Bink plane layout"
    );
    if let Some(decoder) = decoder {
        decoder.log_binding(
            frame,
            name,
            fingerprint.map(|hash| decoder.fingerprint_matches(hash)),
        );
    }
}

fn cpu_samples(
    memory: usize,
    desc: &ResourceDesc,
    level: u16,
    slice: u16,
) -> Option<[u8; SAMPLES]> {
    if memory == 0 || resource::element(desc.format) != Some((1, 1)) {
        return None;
    }
    let layout = resource::texture_layout(desc)?;
    let layout = &layout.planes.first()?.layout;
    let mip = layout.mips.get(level as usize)?;
    let len = usize::try_from(layout.size).ok()?;
    let _mapping = crate::watch::title_memory_reading_now(memory, len)?;
    if victory_metal::chunks::committed_extent(memory as u64, len as u64) != len as u64 {
        return None;
    }
    let mut samples = [0; SAMPLES];
    for (dst, [x, y]) in samples.iter_mut().zip(points([mip.width, mip.height])) {
        let offset = layout.offset(level.into(), x, y, slice.into()).ok()? as usize;
        if offset >= len {
            return None;
        }
        // SAFETY: the layout bounds the offset and the mapping guard keeps the checked range mapped.
        *dst = unsafe { (memory as *const u8).add(offset).read() };
    }
    Some(samples)
}

enum SampleKind {
    Plane(Option<[u8; SAMPLES]>),
    Color,
}

struct Sample {
    name: &'static str,
    texture: Texture,
    _backing: Option<Arc<MetalTexture>>,
    level: u16,
    slice: u16,
    extent: [u32; 2],
    kind: SampleKind,
}

impl Sample {
    fn new(
        name: &'static str,
        texture: Texture,
        backing: Option<Arc<MetalTexture>>,
        level: u16,
        slice: u16,
        kind: SampleKind,
    ) -> Self {
        let extent =
            [texture.width() as u32, texture.height() as u32].map(|size| (size >> level).max(1));
        Self {
            name,
            texture,
            _backing: backing,
            level,
            slice,
            extent,
            kind,
        }
    }

    fn color(
        name: &'static str,
        texture: &Arc<MetalTexture>,
        level: u16,
        slice: u16,
    ) -> Option<Self> {
        use sys::WMTPixelFormat as P;
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        if texture.desc.sample_count != 1
            || texture.desc.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 as u32
            || u32::from(level) >= texture.mips
            || u32::from(slice) >= texture.slices
            || !matches!(
                texture.pixel,
                P::WMTPixelFormatRGBA8Unorm
                    | P::WMTPixelFormatRGBA8Unorm_sRGB
                    | P::WMTPixelFormatBGRA8Unorm
                    | P::WMTPixelFormatBGRA8Unorm_sRGB
                    | P::WMTPixelFormatRGB10A2Unorm
                    | P::WMTPixelFormatRGBA16Float
            )
        {
            return None;
        }
        Some(Self::new(
            name,
            texture.texture.clone(),
            Some(texture.clone()),
            level,
            slice,
            SampleKind::Color,
        ))
    }
}

pub(in super::super) struct Readback {
    frame: u64,
    buffer: ReadbackBuffer,
    samples: Vec<Sample>,
    encoded: bool,
}

impl Readback {
    fn encode(
        backend: &MetalBackend,
        cb: &CommandBuffer,
        frame: u64,
        samples: Vec<Sample>,
    ) -> Option<Self> {
        let buffered = ReadbackBuffer::new(&backend.device, samples.len() * SAMPLES * PITCH)
            .and_then(|buffer| cb.blit_encoder().map(|blit| (buffer, blit)));
        let (buffer, mut blit) = buffered
            .inspect_err(|error| tracing::warn!(frame, %error, "Metal Bink readback unavailable"))
            .ok()?;
        for (sample_index, sample) in samples.iter().enumerate() {
            for (i, [x, y]) in points(sample.extent).into_iter().enumerate() {
                let offset = (sample_index * SAMPLES + i) * PITCH;
                blit.copy_from_texture_to_buffer(
                    &sample.texture,
                    sample.slice.into(),
                    sample.level.into(),
                    [x.into(), y.into(), 0],
                    [1, 1, 1],
                    buffer.buffer(),
                    offset as u64,
                    PITCH as u32,
                    PITCH as u32,
                );
            }
        }
        let encoded = blit
            .try_finish()
            .inspect_err(
                |error| tracing::warn!(frame, %error, "Metal Bink readback could not encode"),
            )
            .is_ok();
        // Keep buffers and texture allocations in the flight, including on a partial encoding failure.
        Some(Self {
            frame,
            buffer,
            samples,
            encoded,
        })
    }

    /// The command buffer containing these copies must have completed successfully.
    pub(in super::super) unsafe fn publish(&self) {
        if !self.encoded {
            return;
        }
        // SAFETY: the completed command buffer is the buffer's only writer.
        let bytes = unsafe { self.buffer.bytes() };
        for (sample, bytes) in self.samples.iter().zip(bytes.chunks_exact(SAMPLES * PITCH)) {
            let (frame, image, extent, grid) = (self.frame, sample.name, sample.extent, GRID);
            match &sample.kind {
                SampleKind::Plane(guest) => {
                    let metal = unpack(bytes, |p| p[0]);
                    let different = difference(guest.as_ref(), &metal);
                    tracing::info!(
                        frame,
                        image,
                        ?extent,
                        ?grid,
                        ?guest,
                        ?metal,
                        different,
                        "Metal Bink samples"
                    );
                }
                SampleKind::Color => {
                    let format = sample.texture.pixel_format();
                    let texel = pixel_bytes(format).expect("supported RGB readback format");
                    let rgba = unpack(bytes, |p| decode_pixel(format, &p[..texel]));
                    tracing::info!(
                        frame,
                        image,
                        ?extent,
                        ?grid,
                        format = format.0,
                        ?rgba,
                        "Metal Bink samples"
                    );
                }
            }
        }
    }
}
