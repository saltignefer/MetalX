//! Blit encoder: GPU-side buffer and texture copies.
//!
//! Like [`crate::CommandBuffer::compute`], the commands are built here and
//! handed to the unix side as a linked chain in one `encodeCommands` call.
//! The encoder itself is autoreleased and stays valid while the current
//! [`crate::Pool`] lives.

use crate::sys;
use crate::texture::Texture;
use crate::{Buffer, CommandBuffer, Error, Result};
use sys::obj_handle_t;

/// Metal-owned shared storage for a GPU-to-CPU blit.
pub struct ReadbackBuffer {
    buffer: Buffer,
    contents: std::ptr::NonNull<u8>,
}

// SAFETY: Metal owns the storage. Reading it requires synchronization with GPU writes.
unsafe impl Send for ReadbackBuffer {}

impl ReadbackBuffer {
    pub fn new(device: &crate::Device, len: usize) -> Result<Self> {
        if len == 0 || len > isize::MAX as usize {
            return Err(Error("invalid readback buffer length".into()));
        }
        let mut info = sys::WMTBufferInfo {
            length: len as u64,
            options: sys::WMTResourceOptions::WMTResourceStorageModeShared,
            memory: null_next(),
            gpu_address: 0,
        };
        // SAFETY: the device is live and the bridge fills the CPU address for shared storage.
        let object = crate::Object::adopt_allocation(unsafe { sys::MTLDevice_newBuffer(device.handle(), &mut info) }, 0)
            .ok_or_else(|| Error("newBufferWithLength (readback)".into()))?;
        let contents = std::ptr::NonNull::new(info.memory.ptr.cast::<u8>())
            .ok_or_else(|| Error("no readback buffer contents".into()))?;
        // SAFETY: Metal allocated this shared range and no GPU work refers to it yet.
        // Initialize the padding that a pitched texture blit does not write.
        unsafe { contents.as_ptr().write_bytes(0, len) };
        let buffer = Buffer { object, gpu_address: info.gpu_address, len: len as u64, cpu_address: None, guest: false, guest_window: None, span_live: None,
            options: info.options, pool: false };
        Ok(Self { buffer, contents })
    }

    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// # Safety
    /// GPU writes must have completed and no writes may occur while
    /// the returned slice is borrowed.
    pub unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: Metal owns the shared storage and the caller synchronizes its access.
        unsafe { std::slice::from_raw_parts(self.contents.as_ptr(), self.buffer.len as usize) }
    }
}

/// A blit encoder for one command buffer; commands accumulate until
/// [`BlitEncoder::finish`] (also runs on drop).
pub struct BlitEncoder {
    batch: std::sync::Arc<crate::pass::BatchState>,
    target: Target,
    fences: Option<std::sync::Arc<crate::events::EncoderFences>>,
    update: Option<obj_handle_t>,
    commands: Vec<BlitCommand>,
    finished: bool,
    /// The command buffer's GPU profile, if it has one.
    profile: Option<std::sync::Arc<crate::gpu_profile::CbProfile>>,
    /// The native command buffer, kept (a Rust reference count, no bridge
    /// call) so [`Self::try_finish`] encodes against a live buffer even
    /// when the `CommandBuffer` went first.
    _command_buffer: Option<crate::Object>,
}

enum Target {
    /// An encoder open since [`CommandBuffer::blit_encoder`].
    Open(obj_handle_t),
    /// The command buffer: `VM_EncodeBlitPass` makes, fills and ends the
    /// encoder in one unix call at [`BlitEncoder::finish`]. Metal allows no
    /// other encoder while a blit is open, so making it later changes no order.
    Deferred { buffer: obj_handle_t, encode: unsafe extern "C" fn(*mut crate::pass::EncodePassParams) -> i32 },
}

/// The C command records all start with the same header. Keep the records
/// inline so a whole pass needs one allocation, then link it in place.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union BlitCommand {
    header: sys::wmtcmd_base,
    upload_plane: sys::wmtcmd_blit_copy_from_buffer_to_texture_withblitoption,
    download_plane: sys::wmtcmd_blit_copy_from_texture_to_buffer_withblitoption,
    fence: sys::wmtcmd_blit_fence_op,
    buffer_to_buffer: sys::wmtcmd_blit_copy_from_buffer_to_buffer,
    buffer_to_texture: sys::wmtcmd_blit_copy_from_buffer_to_texture,
    texture_to_texture: sys::wmtcmd_blit_copy_from_texture_to_texture,
    texture_to_buffer: sys::wmtcmd_blit_copy_from_texture_to_buffer,
}

// SAFETY: every variant starts with the C header (`wmtcmd_base`).
unsafe impl crate::pass::ChainRecord for BlitCommand {
    fn set_next(&mut self, next: *const Self) {
        // The header is at offset zero of every variant.
        self.header.next = sys::WMTMemoryPointer { ptr: next.cast_mut().cast() };
    }
}

/// The copy records, shared by [`BlitEncoder`] and [`BatchBlit`].
impl BlitCommand {
    fn copy_buffer(src: &Buffer, src_offset: u64, dst: &Buffer, dst_offset: u64, length: u64) -> Self {
        Self { buffer_to_buffer: sys::wmtcmd_blit_copy_from_buffer_to_buffer {
            type_: sys::WMTBlitCommandType::WMTBlitCommandCopyFromBufferToBuffer,
            reserved: [0; 3],
            next: null_next(),
            src: src.handle(),
            src_offset,
            dst: dst.handle(),
            dst_offset,
            copy_length: length,
        } }
    }

    #[allow(clippy::too_many_arguments)]
    fn buffer_to_texture(
        src: &Buffer,
        src_offset: u64,
        bytes_per_row: u32,
        bytes_per_image: u32,
        size: [u64; 3],
        dst: &Texture,
        slice: u32,
        level: u32,
        origin: [u64; 3],
    ) -> Self {
        Self { buffer_to_texture: sys::wmtcmd_blit_copy_from_buffer_to_texture {
            type_: sys::WMTBlitCommandType::WMTBlitCommandCopyFromBufferToTexture,
            reserved: [0; 3],
            next: null_next(),
            src: src.handle(),
            src_offset,
            bytes_per_row,
            bytes_per_image,
            size: sys::WMTSize { width: size[0], height: size[1], depth: size[2] },
            dst: dst.handle(),
            slice,
            level,
            origin: sys::WMTOrigin { x: origin[0], y: origin[1], z: origin[2] },
        } }
    }

    #[allow(clippy::too_many_arguments)]
    fn texture_to_texture(
        src: &Texture,
        src_slice: u32,
        src_level: u32,
        src_origin: [u64; 3],
        size: [u64; 3],
        dst: &Texture,
        dst_slice: u32,
        dst_level: u32,
        dst_origin: [u64; 3],
    ) -> Self {
        Self { texture_to_texture: sys::wmtcmd_blit_copy_from_texture_to_texture {
            type_: sys::WMTBlitCommandType::WMTBlitCommandCopyFromTextureToTexture,
            reserved: [0; 3],
            next: null_next(),
            src: src.handle(),
            src_slice,
            src_level,
            src_origin: sys::WMTOrigin { x: src_origin[0], y: src_origin[1], z: src_origin[2] },
            src_size: sys::WMTSize { width: size[0], height: size[1], depth: size[2] },
            dst: dst.handle(),
            dst_slice,
            dst_level,
            dst_origin: sys::WMTOrigin { x: dst_origin[0], y: dst_origin[1], z: dst_origin[2] },
        } }
    }

    #[allow(clippy::too_many_arguments)]
    fn texture_to_buffer(
        src: &Texture,
        slice: u32,
        level: u32,
        origin: [u64; 3],
        size: [u64; 3],
        dst: &Buffer,
        offset: u64,
        bytes_per_row: u32,
        bytes_per_image: u32,
    ) -> Self {
        Self { texture_to_buffer: sys::wmtcmd_blit_copy_from_texture_to_buffer {
            type_: sys::WMTBlitCommandType::WMTBlitCommandCopyFromTextureToBuffer,
            reserved: [0; 3],
            next: null_next(),
            src: src.handle(),
            slice,
            level,
            origin: sys::WMTOrigin { x: origin[0], y: origin[1], z: origin[2] },
            size: sys::WMTSize { width: size[0], height: size[1], depth: size[2] },
            dst: dst.handle(),
            offset,
            bytes_per_row,
            bytes_per_image,
        } }
    }
}

fn null_next() -> sys::WMTMemoryPointer {
    sys::WMTMemoryPointer { ptr: core::ptr::null_mut() }
}

impl CommandBuffer {
    /// A blit encoder for this command buffer (`blitCommandEncoder`).
    pub fn blit_encoder(&self) -> Result<BlitEncoder> {
        crate::pass::check_direct(&self.batch, "CommandBuffer::blit_encoder");
        let target = if let Some(encode) = crate::pass::encoder(crate::pass::PassKind::Blit) {
            Target::Deferred { buffer: self.raw_handle(), encode }
        } else {
            // SAFETY: a live command buffer; the encoder is autoreleased.
            let encoder = unsafe { sys::MTLCommandBuffer_blitCommandEncoder(self.raw_handle()) };
            if encoder == 0 {
                return Err(Error("blitCommandEncoder".into()));
            }
            Target::Open(encoder)
        };
        let (waits, update) = self.next_fence_set();
        self.record_encoder();
        let mut commands = Vec::new();
        for wait in waits.into_iter().take_while(|w| *w != 0) {
            commands.push(BlitCommand { fence: crate::events::blit_fence(wait, false) });
        }
        Ok(BlitEncoder {
            batch: self.batch.clone(), target, fences: self.fences.clone(), update, commands, finished: false,
            profile: self.gpu_profile.clone(), _command_buffer: Some(self.object.clone()),
        })
    }
}

impl BlitEncoder {
    /// `copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:`
    pub fn copy_buffer(
        &mut self,
        src: &Buffer,
        src_offset: u64,
        dst: &Buffer,
        dst_offset: u64,
        length: u64,
    ) {
        self.commands.push(BlitCommand::copy_buffer(src, src_offset, dst, dst_offset, length));
    }

    /// `copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:
    /// sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:`
    pub fn copy_from_buffer_to_texture(
        &mut self,
        src: &Buffer,
        src_offset: u64,
        bytes_per_row: u32,
        bytes_per_image: u32,
        size: [u64; 3],
        dst: &Texture,
        slice: u32,
        level: u32,
        origin: [u64; 3],
    ) {
        self.commands.push(BlitCommand::buffer_to_texture(
            src, src_offset, bytes_per_row, bytes_per_image, size, dst, slice, level, origin,
        ));
    }

    /// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:`
    pub fn copy_from_texture_to_texture(
        &mut self,
        src: &Texture,
        src_slice: u32,
        src_level: u32,
        src_origin: [u64; 3],
        size: [u64; 3],
        dst: &Texture,
        dst_slice: u32,
        dst_level: u32,
        dst_origin: [u64; 3],
    ) {
        self.commands.push(BlitCommand::texture_to_texture(
            src, src_slice, src_level, src_origin, size, dst, dst_slice, dst_level, dst_origin,
        ));
    }

    /// Copies level zero between matching 2D textures.
    pub fn copy_texture_2d(&mut self, src: &Texture, dst: &Texture, size: [u32; 2]) {
        self.copy_from_texture_to_texture(
            src, 0, 0, [0; 3], [u64::from(size[0]), u64::from(size[1]), 1], dst, 0, 0, [0; 3],
        );
    }

    /// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:`
    pub fn copy_from_texture_to_buffer(
        &mut self,
        src: &Texture,
        slice: u32,
        level: u32,
        origin: [u64; 3],
        size: [u64; 3],
        dst: &Buffer,
        offset: u64,
        bytes_per_row: u32,
        bytes_per_image: u32,
    ) {
        self.commands.push(BlitCommand::texture_to_buffer(
            src, slice, level, origin, size, dst, offset, bytes_per_row, bytes_per_image,
        ));
    }

    /// # Safety
    /// The texture and buffer handles must remain live through encoding.
    pub unsafe fn upload_plane(&mut self, mut cmd: sys::wmtcmd_blit_copy_from_buffer_to_texture_withblitoption) {
        cmd.type_ = sys::WMTBlitCommandType::WMTBlitCommandCopyFromBufferToTextureWithBlitOption;
        self.commands.push(BlitCommand { upload_plane: cmd });
    }

    /// # Safety
    /// The texture and buffer handles must remain live through encoding.
    pub unsafe fn download_plane(&mut self, mut cmd: sys::wmtcmd_blit_copy_from_texture_to_buffer_withblitoption) {
        cmd.type_ = sys::WMTBlitCommandType::WMTBlitCommandCopyFromTextureToBufferWithBlitOption;
        self.commands.push(BlitCommand { download_plane: cmd });
    }

    /// Links the command chain, hands it to the encoder, and ends encoding.
    /// A second call is a no-op; [`Drop`] calls this if it was not finished.
    pub fn finish(&mut self) {
        // Best-effort fallback for Drop. Callers that depend on the copies
        // succeeding must use try_finish.
        let _ = self.try_finish();
    }

    /// [`Self::finish`], with whether a deferred encoder could be made.
    pub fn try_finish(&mut self) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        // If the guard panics, Drop must not try to finish again during unwinding.
        self.finished = true;
        crate::pass::check_direct(&self.batch, "BlitEncoder::try_finish");
        if let Some(update) = self.update {
            self.commands.push(BlitCommand { fence: crate::events::blit_fence(update, true) });
        }
        let head: *const sys::wmtcmd_base = crate::pass::link_chain(&mut self.commands).cast();
        match self.target {
            Target::Open(encoder) => {
                if !head.is_null() {
                    // SAFETY: the chain is well formed and lives until the call returns.
                    unsafe { sys::MTLBlitCommandEncoder_encodeCommands(encoder, head) };
                }
                // SAFETY: a live encoder.
                unsafe { sys::MTLCommandEncoder_endEncoding(encoder) };
            }
            Target::Deferred { buffer, encode } => {
                let mut params = crate::pass::EncodePassParams::new(buffer, 0, head as u64, None);
                // SAFETY: the encoder keeps the command buffer
                // (`_command_buffer`); the chain lives until the call returns.
                let profile = self.profile.as_deref();
                if !unsafe { crate::gpu_profile::encode(profile, crate::pass::PassKind::Blit, encode, &mut params) } {
                    return Err(Error("blitCommandEncoder".into()));
                }
            }
        }
        // A refused deferred encoder never updates its fence. Do not make
        // the next encoder wait on it.
        if let Some(fences) = &self.fences {
            fences.recorded();
        }
        Ok(())
    }
}

impl Drop for BlitEncoder {
    fn drop(&mut self) {
        self.finish();
    }
}

/// A blit pass of a [`crate::PassBatch`]: the [`BlitEncoder`] API, queued
/// at [`BatchBlit::finish`] (also on drop). The fences are taken when it is
/// made; the batch is borrowed meanwhile, so nothing is queued in between.
pub struct BatchBlit<'b, 'cb, 'a> {
    batch: &'b mut crate::PassBatch<'cb, 'a>,
    pass: BatchBlitPass,
}

enum BatchBlitPass {
    /// The chain so far (the batch's scratch) and the fence to update last.
    Queued { commands: Vec<BlitCommand>, update: Option<obj_handle_t> },
    /// No `VM_EncodePasses`: an ordinary encoder (`None` when refused).
    Direct(Option<BlitEncoder>),
    Finished,
}

impl<'cb, 'a> crate::PassBatch<'cb, 'a> {
    /// A blit pass ([`CommandBuffer::blit_encoder`]).
    pub fn blit(&mut self) -> BatchBlit<'_, 'cb, 'a> {
        let pass = if self.queue.batching() {
            let (waits, update) = self.queue.queue_encoder();
            let mut commands = core::mem::take(&mut self.blit);
            commands.clear();
            for wait in waits.into_iter().take_while(|w| *w != 0) {
                commands.push(BlitCommand { fence: crate::events::blit_fence(wait, false) });
            }
            BatchBlitPass::Queued { commands, update }
        } else {
            let encoder = self.queue.target().blit_encoder().ok();
            if encoder.is_none() {
                self.queue.note_failure();
            }
            BatchBlitPass::Direct(encoder)
        };
        BatchBlit { batch: self, pass }
    }
}

impl<'a> BatchBlit<'_, '_, 'a> {
    fn push(&mut self, command: BlitCommand) {
        match &mut self.pass {
            BatchBlitPass::Queued { commands, .. } => commands.push(command),
            BatchBlitPass::Direct(Some(encoder)) => encoder.commands.push(command),
            BatchBlitPass::Direct(None) | BatchBlitPass::Finished => {}
        }
    }

    /// [`BlitEncoder::copy_buffer`].
    pub fn copy_buffer(&mut self, src: &'a Buffer, src_offset: u64, dst: &'a Buffer, dst_offset: u64, length: u64) {
        self.push(BlitCommand::copy_buffer(src, src_offset, dst, dst_offset, length));
    }

    /// [`BlitEncoder::copy_from_buffer_to_texture`].
    #[allow(clippy::too_many_arguments)]
    pub fn copy_from_buffer_to_texture(
        &mut self,
        src: &'a Buffer,
        src_offset: u64,
        bytes_per_row: u32,
        bytes_per_image: u32,
        size: [u64; 3],
        dst: &'a Texture,
        slice: u32,
        level: u32,
        origin: [u64; 3],
    ) {
        self.push(BlitCommand::buffer_to_texture(
            src, src_offset, bytes_per_row, bytes_per_image, size, dst, slice, level, origin,
        ));
    }

    /// [`BlitEncoder::copy_from_texture_to_texture`].
    #[allow(clippy::too_many_arguments)]
    pub fn copy_from_texture_to_texture(
        &mut self,
        src: &'a Texture,
        src_slice: u32,
        src_level: u32,
        src_origin: [u64; 3],
        size: [u64; 3],
        dst: &'a Texture,
        dst_slice: u32,
        dst_level: u32,
        dst_origin: [u64; 3],
    ) {
        self.push(BlitCommand::texture_to_texture(
            src, src_slice, src_level, src_origin, size, dst, dst_slice, dst_level, dst_origin,
        ));
    }

    /// [`BlitEncoder::copy_texture_2d`].
    pub fn copy_texture_2d(&mut self, src: &'a Texture, dst: &'a Texture, size: [u32; 2]) {
        self.copy_from_texture_to_texture(
            src, 0, 0, [0; 3], [u64::from(size[0]), u64::from(size[1]), 1], dst, 0, 0, [0; 3],
        );
    }

    /// [`BlitEncoder::copy_from_texture_to_buffer`].
    #[allow(clippy::too_many_arguments)]
    pub fn copy_from_texture_to_buffer(
        &mut self,
        src: &'a Texture,
        slice: u32,
        level: u32,
        origin: [u64; 3],
        size: [u64; 3],
        dst: &'a Buffer,
        offset: u64,
        bytes_per_row: u32,
        bytes_per_image: u32,
    ) {
        self.push(BlitCommand::texture_to_buffer(
            src, slice, level, origin, size, dst, offset, bytes_per_row, bytes_per_image,
        ));
    }

    /// Queues the pass (or, without batching, encodes it). A second call is
    /// a no-op; [`Drop`] calls this. Failures show in the batch's flush.
    pub fn finish(&mut self) {
        match core::mem::replace(&mut self.pass, BatchBlitPass::Finished) {
            BatchBlitPass::Queued { mut commands, update } => {
                if let Some(update) = update {
                    commands.push(BlitCommand { fence: crate::events::blit_fence(update, true) });
                }
                self.batch.queue.push_pass(crate::pass::OpKind::Blit, 0, 0, &commands, None);
                self.batch.blit = commands;
            }
            BatchBlitPass::Direct(Some(mut encoder)) => {
                if encoder.try_finish().is_err() {
                    self.batch.queue.note_failure();
                }
            }
            BatchBlitPass::Direct(None) | BatchBlitPass::Finished => {}
        }
    }
}

impl Drop for BatchBlit<'_, '_, '_> {
    fn drop(&mut self) {
        self.finish();
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use sys::WMTBlitCommandType as Kind;

    #[test]
    fn depth_plane_commands_and_fences_cross_the_bridge_in_one_pass() {
        thread_local! { static CALLS: RefCell<Vec<Vec<(u16, u64)>>> = const { RefCell::new(Vec::new()) }; }
        unsafe extern "C" fn capture(params: *mut crate::pass::EncodePassParams) -> i32 {
            // SAFETY: try_finish owns the chain until this callback returns.
            unsafe {
                let mut node = (*params).cmd_head as *const sys::wmtcmd_base;
                let mut seen = Vec::new();
                while let Some(header) = node.as_ref() {
                    let detail = match Kind(header.type_) {
                        Kind::WMTBlitCommandCopyFromTextureToBufferWithBlitOption =>
                            u64::from((*node.cast::<sys::wmtcmd_blit_copy_from_texture_to_buffer_withblitoption>()).options),
                        Kind::WMTBlitCommandCopyFromBufferToTextureWithBlitOption =>
                            u64::from((*node.cast::<sys::wmtcmd_blit_copy_from_buffer_to_texture_withblitoption>()).options),
                        _ => (*node.cast::<sys::wmtcmd_blit_fence_op>()).fence,
                    };
                    seen.push((header.type_, detail));
                    node = header.next.ptr.cast();
                }
                CALLS.with_borrow_mut(|calls| calls.push(seen));
                (*params).encoder = 1;
            }
            1
        }

        let mut blit = BlitEncoder {
            batch: Default::default(), target: Target::Deferred { buffer: 1, encode: capture },
            fences: None, update: Some(12), profile: None, _command_buffer: None,
            commands: vec![BlitCommand { fence: crate::events::blit_fence(10, false) }], finished: false,
        };
        // Only the callback reads these integer/POD records. It never dereferences a Metal handle.
        unsafe {
            let mut download: sys::wmtcmd_blit_copy_from_texture_to_buffer_withblitoption = core::mem::zeroed();
            download.options = 2;
            blit.download_plane(download);
            let mut upload: sys::wmtcmd_blit_copy_from_buffer_to_texture_withblitoption = core::mem::zeroed();
            upload.options = 1;
            blit.upload_plane(upload);
        }
        blit.try_finish().unwrap();
        drop(blit);
        CALLS.with_borrow_mut(|calls| assert_eq!(core::mem::take(calls), [vec![
            (Kind::WMTBlitCommandWaitForFence.0, 10),
            (Kind::WMTBlitCommandCopyFromTextureToBufferWithBlitOption.0, 2),
            (Kind::WMTBlitCommandCopyFromBufferToTextureWithBlitOption.0, 1),
            (Kind::WMTBlitCommandUpdateFence.0, 12),
        ]]));
    }
}
