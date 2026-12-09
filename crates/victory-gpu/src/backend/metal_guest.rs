//! Remappable buffer arguments recorded before a page mapping change.
//! Heap descriptors are refreshed in-place; raw root addresses and explicit
//! Metal buffer bindings must instead be resolved again on submission.

use std::sync::Arc;

use victory_metal::{Buffer, ir::DescriptorEntry, msc};

use super::metal::{ComputeGrid, MetalBackend, MetalCmd};
use super::metal_guest_args::{NULL_REASONS, NullRole, NullTally, RootRefresh, note_null_submit, null_reason, note_submit_kept, note_submit_null_root, note_submit_nulls, null_vertex_entry, patch_root, resolve_root_after_change, root_refresh, set_vertex_address};
use super::metal_guest_fallback::GuestMiss;
use super::metal_render::{MetalDrawCall, MetalDrawCmd, MetalIndirectArgs, MetalOp, PlannedOp};

/// A root argument's guest extent and the cache span used when it was
/// recorded. If that span has been withdrawn, the root's GPU address is
/// replaced before encoding. The recorded wrapper is held until the op is
/// dropped: LRU eviction skips it (it is not idle) and a remap's retirement
/// waits for it, so the submission that names it can always keep it.
#[derive(Clone)]
pub(crate) struct GuestRoot {
    va: u64,
    bytes: u64,
    at: u32,
    table: bool,
    uav: bool,
    guest: bool,
    buffer: Buffer,
}

impl GuestRoot {
    pub(crate) fn new(buffer: &Buffer, va: u64, bytes: u64, at: u32, table: bool, uav: bool) -> Self {
        Self { va, bytes, at, table, uav, guest: buffer.guest, buffer: buffer.clone() }
    }

    fn stale(&self) -> bool { !self.buffer.span_live() }

    pub(super) fn trace_binding(&self) -> (u64, u64, u32, bool, &Buffer) {
        (self.va, self.bytes, self.at, self.table, &self.buffer)
    }
}

fn stale_buffer(buffer: &Buffer) -> bool { !buffer.span_live() }

/// `VICTORY_METAL_DIRECT_PIN=sole`: a stale recorded argument resolved
/// again to a live pin held a chunk wrapper the pin's make took away.
fn note_rebound(new: &Buffer) {
    if victory_metal::chunks::Chunks::is_sole(new) {
        super::metal_frame_profile::count(super::metal_frame_profile::Counter::NameSwitchRebound, 1);
    }
}

/// `sole`: a stale recorded argument inside a live pin that keeps its old
/// chunk wrapper (not resolved again): the bytes go to the GPU under a
/// second name. Must stay 0.
fn note_unbound(va: u64, bytes: u64) {
    if victory_metal::chunks::Chunks::sole_covers(va, bytes) {
        super::metal_frame_profile::count(super::metal_frame_profile::Counter::NameSwitchUnbound, 1);
    }
}

fn stale_indirect(args: &MetalIndirectArgs) -> bool {
    stale_buffer(&args.buffer) || args.count.as_ref().is_some_and(|(b, _)| stale_buffer(b))
}

fn stale_compute(cmd: &MetalCmd) -> bool {
    cmd.guest_roots.iter().any(|r| r.stale())
        || matches!(&cmd.grid, ComputeGrid::Indirect(args) if stale_indirect(args))
}

fn stale_draw(draw: &MetalDrawCmd) -> bool {
    if draw.primary_guest_roots.iter().chain(&draw.pixel_guest_roots).any(|r| r.stale())
        || draw.vertex_buffers.iter().any(|(_, b, _)| stale_buffer(b)) {
        return true;
    }
    match &draw.call {
        MetalDrawCall::DrawIndexed { index_buffer, .. } => stale_buffer(index_buffer),
        MetalDrawCall::DrawIndexedIndirect { index_buffer, args, .. } => stale_buffer(index_buffer) || stale_indirect(args),
        MetalDrawCall::DrawIndirect { args, .. } | MetalDrawCall::DrawExpandedIndirect { args, .. } | MetalDrawCall::DrawMeshIndirect { args } => stale_indirect(args),
        _ => false,
    }
}

fn stale_op(op: &MetalOp) -> bool {
    match op {
        MetalOp::Compute(cmd) => stale_compute(cmd),
        MetalOp::Draw(draw) => stale_draw(draw),
        MetalOp::CopyBuffer { src, dst, .. } =>
            stale_buffer(src) || stale_buffer(dst),
        MetalOp::CopyBufferToTexture { src, .. } => stale_buffer(src),
        MetalOp::CopyTextureToBuffer { dst, .. } | MetalOp::WriteBuffer { dst, .. } => stale_buffer(dst),
        // Or a destination recording found no window for.
        MetalOp::Rt(run) => !run.missed.is_empty() || run.windows.iter().any(|w| stale_buffer(&w.buffer)),
        _ => false,
    }
}

/// All title wrappers named by the ops, once per handle. The returned
/// references are borrowed from the commands, not additional GPU owners.
pub(super) fn bound_spans<'a>(ops: &[&'a MetalOp]) -> Vec<&'a Buffer> {
    fn indirect<'a>(args: &'a MetalIndirectArgs, out: &mut Vec<&'a Buffer>) {
        out.push(&args.buffer);
        if let Some((buffer, _)) = &args.count { out.push(buffer); }
    }
    let mut out = Vec::new();
    for &op in ops {
        match op {
            MetalOp::Compute(cmd) => {
                out.extend(cmd.guest_roots.iter().map(|root| &root.buffer));
                if let ComputeGrid::Indirect(args) = &cmd.grid { indirect(args, &mut out); }
            }
            MetalOp::Draw(draw) => {
                out.extend(draw.primary_guest_roots.iter().chain(&draw.pixel_guest_roots).map(|root| &root.buffer));
                out.extend(draw.vertex_buffers.iter().map(|(_, buffer, _)| buffer));
                match &draw.call {
                    MetalDrawCall::DrawIndexed { index_buffer, .. } => out.push(index_buffer),
                    MetalDrawCall::DrawIndexedIndirect { index_buffer, args, .. } => {
                        out.push(index_buffer);
                        indirect(args, &mut out);
                    }
                    MetalDrawCall::DrawIndirect { args, .. } | MetalDrawCall::DrawExpandedIndirect { args, .. } | MetalDrawCall::DrawMeshIndirect { args } => indirect(args, &mut out),
                    _ => {}
                }
            }
            MetalOp::CopyBuffer { src, dst, .. } => { out.push(src); out.push(dst); }
            MetalOp::CopyBufferToTexture { src, .. } => out.push(src),
            MetalOp::CopyTextureToBuffer { dst, .. } | MetalOp::WriteBuffer { dst, .. } => out.push(dst),
            _ => {}
        }
    }
    let mut seen = std::collections::HashSet::new();
    out.retain(|buffer| buffer.guest_window.is_some() && seen.insert(buffer.handle()));
    out
}

/// Whether a recorded buffer argument is still current after a refresh.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Refresh {
    Current,
    Moved,
    /// Its mapping lock was busy: the recorded guest snapshot, held by the
    /// op and still resident, stays bound (a valid snapshot, probe T5).
    Kept,
    /// Nothing maps it now. The recorded binding stays: Metal needs a
    /// buffer there, and evicted wrappers stay resident while recorded
    /// commands still hold them.
    Failed,
}

impl MetalBackend {
    // The caller serializes submissions. All evicted wrappers still held
    // by recorded explicit buffer arguments remain resident until those
    // references are released and their final submission completes.
    pub(super) fn refresh_guest_ops<'a>(&self, ops: &[&'a MetalOp]) -> Option<Vec<PlannedOp<'a>>> {
        if self.has_guest_changes() { self.evict_guest_changes_locked(&mut self.chunks()); }
        if !ops.iter().copied().any(stale_op) { return None; }
        let mut refreshed = Vec::with_capacity(ops.len());
        let mut nulls = 0;
        let mut kept = 0;
        let mut tally = NullTally::default();
        for &op in ops {
            if stale_op(op) {
                let mut op = op.clone();
                // A range that cannot be resolved again only loses that
                // argument; one whose mapping lock is busy keeps its recorded
                // snapshot. Every command still runs, with its render targets.
                nulls += self.refresh_guest_op(&mut op, &mut kept, &mut tally);
                refreshed.push(PlannedOp::Owned(Box::new(op)));
            } else {
                refreshed.push(PlannedOp::Borrowed(op));
            }
        }
        if nulls != 0 {
            // What reads or writes an argument nothing maps leaves its bytes unwritten.
            super::metal_direct_indirect::note_drop(super::metal_direct_indirect::DropSite::Guest);
        }
        note_submit_nulls(nulls);
        note_null_submit(&tally);
        note_submit_kept(kept);
        Some(refreshed)
    }

    /// The number of arguments that could not be resolved again, each
    /// counted in `tally` by its role.
    fn refresh_guest_op(&self, op: &mut MetalOp, kept: &mut u64, tally: &mut NullTally) -> u64 {
        let held = std::cell::Cell::new(0u64);
        let failed = |r: Refresh| {
            held.set(held.get() + u64::from(r == Refresh::Kept));
            u64::from(r == Refresh::Failed)
        };
        let mut roots_kept = 0;
        let kept_roots = &mut roots_kept;
        let nulls = match op {
            MetalOp::Compute(cmd) => {
                let cmd = Arc::make_mut(cmd);
                let mut reasons = [0; NULL_REASONS];
                let (reads, uavs) = self.refresh_guest_roots(&mut cmd.guest_roots, &mut cmd.top, &mut cmd.tables, kept_roots, &mut reasons);
                tally.add_read_reasons(true, &reasons);
                let mut nulls = tally.add(NullRole::Read, true, reads) + tally.add(NullRole::Write, true, uavs);
                if let ComputeGrid::Indirect(args) = &mut cmd.grid {
                    nulls += tally.add(NullRole::Args, true, self.refresh_guest_indirect(args, kept_roots));
                }
                nulls
            }
            MetalOp::Draw(draw) => {
                let draw = Arc::make_mut(draw);
                let writes = draw.pso.writes_shader_memory || draw.writes_image();
                let mut reasons = [0; NULL_REASONS];
                let (vs_reads, vs_uavs) = self.refresh_guest_roots(&mut draw.primary_guest_roots, &mut draw.primary_top, &mut draw.primary_tables, kept_roots, &mut reasons);
                let (ps_reads, ps_uavs) = self.refresh_guest_roots(&mut draw.pixel_guest_roots, &mut draw.pixel_top, &mut draw.pixel_tables, kept_roots, &mut reasons);
                tally.add_read_reasons(writes, &reasons);
                let mut nulls = tally.add(NullRole::Read, writes, vs_reads + ps_reads) + tally.add(NullRole::Write, writes, vs_uavs + ps_uavs);
                let table = &mut draw.geometry_vertices;
                draw.vertex_buffers.retain_mut(|(binding, buffer, offset)| {
                    let refresh = self.refresh_guest_buffer(buffer, offset);
                    let slot = binding.checked_sub(msc::VERTEX_BUFFER_BIND_POINT).map(usize::from);
                    if let Some(table) = table.as_mut() && let Some(slot) = slot {
                        match refresh {
                            Refresh::Current | Refresh::Kept => {}
                            Refresh::Moved => { set_vertex_address(&mut table[..], slot, buffer.gpu_address + *offset); }
                            Refresh::Failed => { null_vertex_entry(&mut table[..], slot); }
                        }
                    }
                    // As when recording: a vertex buffer nothing maps is left unbound.
                    nulls += tally.add(NullRole::Read, writes, failed(refresh));
                    refresh != Refresh::Failed
                });
                nulls + match &mut draw.call {
                    MetalDrawCall::DrawIndexed { index_buffer, index_buffer_offset, .. } => {
                        tally.add(NullRole::Read, writes, failed(self.refresh_guest_buffer(index_buffer, index_buffer_offset)))
                    }
                    MetalDrawCall::DrawIndexedIndirect { index_buffer, index_buffer_offset, args, .. } => {
                        tally.add(NullRole::Read, writes, failed(self.refresh_guest_buffer(index_buffer, index_buffer_offset)))
                            + tally.add(NullRole::Args, writes, self.refresh_guest_indirect(args, kept_roots))
                    }
                    MetalDrawCall::DrawIndirect { args, .. } | MetalDrawCall::DrawExpandedIndirect { args, .. } | MetalDrawCall::DrawMeshIndirect { args } => {
                        tally.add(NullRole::Args, writes, self.refresh_guest_indirect(args, kept_roots))
                    }
                    _ => 0,
                }
            }
            MetalOp::CopyBuffer { src, src_offset, dst, dst_offset, .. } => {
                tally.add(NullRole::Read, true, failed(self.refresh_guest_buffer(src, src_offset)))
                    + tally.add(NullRole::Write, true, failed(self.refresh_guest_buffer(dst, dst_offset)))
            }
            // Writes only a texture.
            MetalOp::CopyBufferToTexture { src, src_offset, .. } => {
                tally.add(NullRole::Read, false, failed(self.refresh_guest_buffer(src, src_offset)))
            }
            MetalOp::CopyTextureToBuffer { dst, dst_offset, .. } | MetalOp::WriteBuffer { dst, offset: dst_offset, .. } => {
                tally.add(NullRole::Write, true, failed(self.refresh_guest_buffer(dst, dst_offset)))
            }
            // A window nothing maps now keeps its recorded, still resident
            // buffer: the encoder gets a valid handle.
            MetalOp::Rt(run) => {
                let run = Arc::make_mut(run);
                let nulls = run
                    .windows
                    .iter_mut()
                    .map(|w| failed(self.refresh_guest_buffer(&mut w.buffer, &mut w.offset)))
                    .sum();
                tally.add(NullRole::Rt, true, nulls);
                // A destination the queue-ordered remap mapped after the
                // title recorded the list: bound now, before the run
                // writes its stub or decides its compacting copy. Never
                // waits: the mapping lock may be busy (it stays missed).
                let rebound = super::metal_rt_bridge::rebind_missed(&mut run.windows, &mut run.missed, &mut run.rebound, |va, len| {
                    self.title_window_reporting(va, len, &mut GuestMiss::default(), None)
                });
                super::metal_rt_bridge::note_dest_rebinds(rebound);
                nulls
            }
            _ => 0,
        };
        *kept += held.get() + roots_kept;
        nulls
    }

    fn refresh_guest_indirect(&self, args: &mut MetalIndirectArgs, kept: &mut u64) -> u64 {
        let records = self.refresh_guest_buffer(&mut args.buffer, &mut args.offset);
        // The recorded allocation stays: a direct dispatch would read it as is.
        args.stale |= matches!(records, Refresh::Kept | Refresh::Failed);
        let mut refreshes = vec![records];
        if let Some((buffer, offset)) = &mut args.count {
            refreshes.push(self.refresh_guest_buffer(buffer, offset));
        }
        *kept += refreshes.iter().filter(|&&r| r == Refresh::Kept).count() as u64;
        refreshes.iter().filter(|&&r| r == Refresh::Failed).count() as u64
    }

    fn refresh_guest_buffer(&self, buffer: &mut Buffer, offset: &mut u64) -> Refresh {
        if !stale_buffer(buffer) { return Refresh::Current; }
        let Some((va, bytes, old_offset)) = buffer.guest_window else { return Refresh::Failed };
        let Some(bias) = offset.checked_sub(old_offset) else { return Refresh::Failed };
        let mut miss = GuestMiss::default();
        let Some((new, off)) = self.title_window_reporting(va, bytes, &mut miss, None) else {
            note_unbound(va, bytes);
            // The op holds this buffer, so a remap's retirement waits for it.
            return if root_refresh(false, miss.contended, buffer.guest, self.chunks().is_resident(buffer)) == RootRefresh::Keep {
                Refresh::Kept
            } else {
                Refresh::Failed
            };
        };
        let Some(at) = off.checked_add(bias) else { return Refresh::Failed };
        note_rebound(&new);
        *offset = at;
        *buffer = new;
        Refresh::Moved
    }

    /// Re-resolve stale roots. One whose mapping lock is busy keeps its
    /// recorded guest snapshot; one that cannot be resolved is made null,
    /// as recording binds a root it cannot wrap; returns how many, as
    /// `(reads, uavs)`, the reads also by why in `read_reasons`.
    fn refresh_guest_roots(&self, roots: &mut [GuestRoot], top: &mut [u8],
        tables: &mut [(u32, DescriptorEntry)], kept: &mut u64, read_reasons: &mut [u64; NULL_REASONS]) -> (u64, u64) {
        let mut nulls = (0, 0);
        for root in roots {
            if !root.stale() { continue; }
            let mut miss = GuestMiss::default();
            let mut attempted = false;
            let mut only_contended = true;
            let resolved = resolve_root_after_change(
                || (super::title_memory::title_memory_generation(), crate::watch::vm_generation()),
                || {
                    if attempted {
                        tracing::debug!(va = root.va, bytes = root.bytes, ?miss, "Metal: retrying a recorded root after its mapping generation changed");
                    }
                    attempted = true;
                    miss = GuestMiss::default();
                    let result = self.title_window_reporting(root.va, root.bytes, &mut miss, None);
                    // A later busy lock must not mask an earlier non-contended miss.
                    only_contended &= miss.contended;
                    result
                },
            );
            let patched = resolved.as_ref().and_then(|(buffer, offset)| buffer.gpu_address.checked_add(*offset)).is_some_and(|gpu| {
                patch_root(top, tables, root.at, root.table, gpu, DescriptorEntry::buffer(gpu, root.bytes))
            });
            match root_refresh(patched, only_contended, root.guest, self.chunks().is_resident(&root.buffer)) {
                RootRefresh::Patched => {
                    if root.uav && root.va != 0 {
                        let gpu = resolved
                            .as_ref()
                            .and_then(|(b, o)| b.gpu_address.checked_add(*o))
                            .unwrap_or(0);
                        super::metal_depth_uav_scope::note_gpu_write_range_with_gpu_va(root.va, Some(root.bytes), gpu);
                    }
                    if let Some((buffer, _)) = resolved {
                        note_rebound(&buffer);
                        root.guest = buffer.guest;
                        root.buffer = buffer;
                    }
                }
                // The recorded address stays as recorded.
                RootRefresh::Keep => {
                    note_unbound(root.va, root.bytes);
                    *kept += 1;
                }
                RootRefresh::Null => {
                    tracing::debug!(va = root.va, bytes = root.bytes, ?miss, "Metal: recorded root no longer resolvable at submission");
                    patch_root(top, tables, root.at, root.table, 0, DescriptorEntry::NULL);
                    note_submit_null_root();
                    if root.uav {
                        nulls.1 += 1;
                    } else {
                        nulls.0 += 1;
                        read_reasons[null_reason(resolved.is_some(), only_contended, root.guest, miss) as usize] += 1;
                    }
                }
            }
        }
        nulls
    }
}
