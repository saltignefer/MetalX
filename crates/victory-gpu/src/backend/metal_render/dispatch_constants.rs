//! GPU-ordered constant snapshot for the isolated-dispatch profiling run.

use std::sync::OnceLock;

use victory_metal::blit::ReadbackBuffer;
use victory_metal::gpu_profile::DispatchSample;
use victory_metal::ir::ResourceType;
use victory_shader::emit::{USER_DATA_SPACE, USER_VIEW_COUNT, view_heap_limit};
use victory_shader::native::{ResourceType as GuestResource, RootType};
use victory_shader::UsedResource;

use super::{Buffer, MetalBackend, MetalCmd, PassBatch, memory_order};
use crate::descriptor::View;

const CB_BYTES: usize = 32;

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("VICTORY_METAL_GPU_PROFILE_DISPATCH_CONSTANTS").is_some_and(|v| v == "1"))
}

fn descriptor_slot(cmd: &MetalCmd, resource: &UsedResource) -> Option<u32> {
    let translated = cmd.shader.translated()?;
    if resource.root != RootType::Table || translated.host.user_data.iter().any(|word| word.root == RootType::Other(USER_VIEW_COUNT)) {
        return None;
    }
    let table = translated.host.user_data.iter().find(|word| {
        word.root == RootType::Table && word.slot == resource.slot && word.dword == 0
    })?;
    let constants = cmd.pso.top_level.layout.iter().find(|location| {
        location.kind == ResourceType::Constant && location.space == USER_DATA_SPACE && location.slot == 0
    })?;
    let at = usize::try_from(u64::from(constants.offset) + u64::from(table.index) * 4).ok()?;
    let base = u32::from_le_bytes(cmd.top.get(at..at + 4)?.try_into().ok()?);
    let index = base.wrapping_add(resource.table_offset_dwords.wrapping_mul(4)) >> 5;
    let limit = view_heap_limit();
    Some(if limit == 0 { index } else { index.min(limit) })
}

fn binding(backend: &MetalBackend, cmd: &MetalCmd, sample: DispatchSample) -> Option<(u32, Buffer, u64)> {
    let translated = cmd.shader.translated()?;
    let mut cbvs = translated.used.iter().filter(|view| view.kind == GuestResource::Cbv);
    let cbv = cbvs.next()?;
    if cbvs.next().is_some() { return None; }
    let slot = descriptor_slot(cmd, cbv)?;
    let (entry, view) = backend.probe_descriptor(cmd, slot)?;
    let Some(View::Constant(address, size)) = view else { return None; };
    if size > 64 << 10 || u64::from(size).min(entry.metadata & 0xffff_ffff) < CB_BYTES as u64 || entry.gpu_va == 0 {
        return None;
    }
    let (buffer, offset) = super::super::metal_dual_name::at(super::super::metal_dual_name::Site::Constants, false,
        || backend.title_window_now(address, u64::from(size)))?;
    if !buffer.span_live() || buffer.gpu_address.checked_add(offset) != Some(entry.gpu_va)
        || !offset.is_multiple_of(4) || offset.checked_add(CB_BYTES as u64)? > buffer.len {
        return None;
    }
    for resource in translated.used.iter().filter(|view| view.kind == GuestResource::Uav) {
        if let Some(index) = descriptor_slot(cmd, resource)
            && let Some((entry, view)) = backend.probe_descriptor(cmd, index) {
            tracing::info!("[vm-gpuprof-dispatch-view] frame={} hash={} ordinal={} register={} slot={index} view={view:?} metadata={:#x}",
                sample.frame, cmd.shader.hash, sample.ordinal, resource.lower_bound, entry.metadata);
        }
    }
    Some((slot, buffer, offset))
}

pub(super) fn capture(backend: &MetalBackend, passes: &mut PassBatch<'_, '_>, cmd: &MetalCmd, sample: DispatchSample) -> Option<Readback> {
    let (slot, source, offset) = binding(backend, cmd, sample)?;
    let order = memory_order(&backend.device)?;
    let buffer = ReadbackBuffer::new(&backend.device, CB_BYTES).ok()?;
    passes.drain();
    order.batch_barrier(passes);
    passes.drain();
    let mut blit = passes.command_buffer().blit_encoder().ok()?;
    blit.copy_buffer(&source, offset, buffer.buffer(), 0, CB_BYTES as u64);
    blit.try_finish().ok()?;
    order.batch_barrier(passes);
    Some(Readback { sample, hash: cmd.shader.hash.clone(), slot, buffer, _source: source })
}

pub(super) struct Readback {
    sample: DispatchSample,
    hash: String,
    slot: u32,
    buffer: ReadbackBuffer,
    _source: Buffer,
}

impl Readback {
    /// The command buffer containing the copy completed successfully.
    pub(super) unsafe fn publish(&self) {
        let words: [u32; CB_BYTES / 4] = std::array::from_fn(|i| {
            u32::from_le_bytes(unsafe { self.buffer.bytes() }[i * 4..i * 4 + 4].try_into().unwrap())
        });
        tracing::info!("[vm-gpuprof-dispatch-cbv] frame={} hash={} ordinal={} slot={} words={words:?}",
            self.sample.frame, self.hash, self.sample.ordinal, self.slot);
    }
}
