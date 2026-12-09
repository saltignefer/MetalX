//! Read the CBV word that can select a depth UAV, in GPU submission order.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use victory_metal::blit::ReadbackBuffer;
use victory_metal::ir::ResourceType;
use victory_shader::emit::{USER_DATA_SPACE, USER_VIEW_COUNT, view_heap_limit};
use victory_shader::native::{ResourceType as GuestResource, RootType};

use super::{
    Buffer, CaptureReadback, DepthHeapViews, MetalBackend, MetalDrawCmd, PassBatch, memory_order,
};
use crate::backend::metal_depth_access::DepthHeapView;
use crate::descriptor::View;

const MAX_SAMPLES: u32 = 144;
const MAX_PER_FRAME: u32 = 48;
const CB_REGISTER: u32 = 19;
const CB_BYTE: u64 = 16;
const CB_ROW_END: u64 = 32;

#[derive(Default)]
pub(super) struct Trace {
    frame: u64,
    samples: u32,
    frame_samples: u32,
}

impl Trace {
    pub(super) fn select(&mut self, frame: Option<u64>) -> Option<&mut Self> {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        let frame = frame?;
        if !*ENABLED.get_or_init(|| {
            std::env::var_os("VICTORY_METAL_DEPTH_INDEX_TRACE").is_some_and(|v| v == "1")
        }) {
            return None;
        }
        if self.frame != frame {
            self.frame = frame;
            self.frame_samples = 0;
        }
        (self.samples < MAX_SAMPLES && self.frame_samples < MAX_PER_FRAME).then_some(self)
    }

    pub(super) fn before_render<'a>(
        &mut self,
        backend: &MetalBackend,
        passes: &mut PassBatch<'_, '_>,
        pending: &mut Vec<CaptureReadback>,
        depth_heaps: &HashMap<u64, Arc<DepthHeapViews>>,
        op_start: usize,
        draws: impl Iterator<Item = &'a MetalDrawCmd>,
    ) {
        if self.samples == MAX_SAMPLES || self.frame_samples == MAX_PER_FRAME {
            return;
        }
        // A pre-pass read only describes the first shader-memory writer.
        // Passes containing an earlier writer can change the CBV in flight.
        let Some((ordinal, draw)) = draws
            .enumerate()
            .find(|(_, draw)| draw.pso.writes_shader_memory)
        else {
            return;
        };
        let Some(shader) = draw.pso.pixel_shader.as_ref() else {
            return;
        };
        if draw.depth_images.writes.is_some()
            || draw.pso.primary_translation.stores
            || draw.pso.primary_translation.image_stores
            || draw
                .pso
                .pixel_translation
                .as_ref()
                .is_none_or(|pixel| pixel.stores || !pixel.image_stores)
            || !matches!(
                shader.hash.as_str(),
                "f87e29908986f4d8" | "2fd01fca16993001" | "d4f7cbbbf181e452" | "6b6db9f1a526daeb"
            )
        {
            return;
        }
        let Some(heap) = draw.heap.as_ref().map(|heap| heap.handle()) else {
            return;
        };
        let Some(views) = depth_heaps.get(&heap) else {
            return;
        };
        self.samples += 1;
        self.frame_samples += 1;
        let sample = self.samples;
        let frame = self.frame;
        let lookup_start = std::time::Instant::now();
        let Some((cb, buffer, offset)) = bound_word(backend, draw) else {
            tracing::info!(target: "victory_gpu::metal_depth", frame, sample, op_start, ordinal,
                shader = %shader.hash, heap, "MetalDepthIndexCbvUnavailable");
            return;
        };
        let lookup_us = lookup_start.elapsed().as_micros() as u64;
        let Some(order) = memory_order(&backend.device) else {
            tracing::warn!(frame, sample, reason = "ordering unavailable", "MetalDepthIndexReadbackFailed");
            return;
        };
        let readback = match ReadbackBuffer::new(&backend.device, 4) {
            Ok(readback) => readback,
            Err(error) => {
                tracing::warn!(frame, sample, %error, reason = "allocation", "MetalDepthIndexReadbackFailed");
                return;
            }
        };
        passes.drain();
        order.batch_barrier(passes);
        passes.drain();
        let command = passes.command_buffer();
        let mut blit = match command.blit_encoder() {
            Ok(blit) => blit,
            Err(error) => {
                tracing::warn!(frame, sample, %error, reason = "encoder", "MetalDepthIndexReadbackFailed");
                return;
            }
        };
        blit.copy_buffer(&buffer, offset, readback.buffer(), 0, 4);
        if let Err(error) = blit.try_finish() {
            tracing::warn!(frame, sample, %error, reason = "finish", "MetalDepthIndexReadbackFailed");
            return;
        }
        pending.push(CaptureReadback::DepthIndex(Readback {
            frame,
            sample,
            op_start,
            ordinal,
            heap,
            shader: shader.hash.clone(),
            cb,
            lookup_us,
            buffer: readback,
            _source: buffer,
            views: views.clone(),
            limit: view_heap_limit(),
        }));
    }
}

struct CbvBinding {
    slot: u32,
    address: u64,
    gpu: u64,
    wrapper: u64,
    guest: bool,
}

fn bound_word(backend: &MetalBackend, draw: &MetalDrawCmd) -> Option<(CbvBinding, Buffer, u64)> {
    let pixel = draw.pso.pixel_translation.as_ref()?;
    if pixel
        .host
        .user_data
        .iter()
        .any(|word| word.root == RootType::Other(USER_VIEW_COUNT))
    {
        return None;
    }
    let resource = pixel.used.iter().find(|view| {
        view.kind == GuestResource::Cbv
            && view.root == RootType::Table
            && view.slot == 1
            && view.lower_bound == CB_REGISTER
    })?;
    let table = pixel.host.user_data.iter().find(|word| {
        word.root == RootType::Table && word.slot == resource.slot && word.dword == 0
    })?;
    let constants = draw
        .pso
        .pixel_top
        .as_ref()?
        .layout
        .iter()
        .find(|location| {
            location.kind == ResourceType::Constant
                && location.space == USER_DATA_SPACE
                && location.slot == 0
        })?;
    let at = usize::try_from(u64::from(constants.offset) + u64::from(table.index) * 4).ok()?;
    let base = u32::from_le_bytes(draw.pixel_top.get(at..at + 4)?.try_into().ok()?);
    let slot = heap_slot(
        base.wrapping_add(resource.table_offset_dwords.wrapping_mul(4)),
        view_heap_limit(),
    );
    let (entry, view) = backend.probe_heap_descriptor(draw.heap.as_deref()?, slot)?;
    let Some(View::Constant(address, size)) = view else {
        return None;
    };
    if size > 64 << 10
        || u64::from(size).min(entry.metadata & 0xffff_ffff) < CB_ROW_END
        || entry.gpu_va == 0
    {
        return None;
    }
    let (buffer, offset) = backend.title_window_now(address, u64::from(size))?;
    if !buffer.span_live() || buffer.gpu_address.checked_add(offset) != Some(entry.gpu_va) {
        return None;
    }
    let offset = offset.checked_add(CB_BYTE)?;
    if !offset.is_multiple_of(4) || offset.checked_add(4)? > buffer.len {
        return None;
    }
    let cb = CbvBinding {
        slot,
        address,
        gpu: entry.gpu_va,
        wrapper: buffer.handle(),
        guest: buffer.guest,
    };
    Some((cb, buffer, offset))
}

fn heap_slot(byte: u32, limit: u32) -> u32 {
    let slot = byte >> 5;
    if limit == 0 { slot } else { slot.min(limit) }
}

#[test]
fn depth_index_uses_the_shader_address_wrap_before_the_heap_clamp() {
    assert_eq!(heap_slot(320, 0), 10);
    assert_eq!(heap_slot(0x0800_0003u32 << 5, 10), 3);
    assert_eq!(heap_slot(u32::MAX << 5, 10), 10);
}

pub(super) struct Readback {
    frame: u64,
    sample: u32,
    op_start: usize,
    ordinal: usize,
    heap: u64,
    shader: String,
    cb: CbvBinding,
    lookup_us: u64,
    buffer: ReadbackBuffer,
    _source: Buffer,
    views: Arc<DepthHeapViews>,
    limit: u32,
}

impl Readback {
    /// The command buffer containing the copy must have completed successfully.
    pub(super) unsafe fn publish(&self) {
        // SAFETY: required by the caller.
        let word = u32::from_le_bytes(unsafe { self.buffer.bytes() }.try_into().unwrap());
        // The analyzed stores form the byte address in a 32-bit SGPR.
        let slot = heap_slot(word << 5, self.limit);
        let mut targets = super::DepthTargets::new();
        let view = self.views.get(&slot);
        if let Some(view) = view {
            view.add_targets(&mut targets);
        }
        let depth: Vec<_> = targets
            .into_iter()
            .map(|(key, texture)| {
                (
                    texture.resource_key,
                    key.texture,
                    key.level,
                    key.slice,
                    key.plane,
                )
            })
            .collect();
        tracing::info!(target: "victory_gpu::metal_depth", frame = self.frame, sample = self.sample,
            op_start = self.op_start, ordinal = self.ordinal, shader = %self.shader, heap = self.heap,
            cb_slot = self.cb.slot, cb_va = self.cb.address, cb_gpu = self.cb.gpu,
            cb_wrapper = self.cb.wrapper, cb_guest = self.cb.guest, cb_byte = CB_BYTE,
            lookup_us = self.lookup_us,
            word, slot, shadow = view.map(|view| view.shadow), ?depth, "MetalDepthIndex");
    }
}
