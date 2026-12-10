//! Depth access of native commands and depth-stencil attachments of targets.

use super::*;
use super::super::metal_depth_access::join_fast::{self, JoinFast, ResolveKey};

/// The depth access of a command that names the depth views in `heap`
/// (memoized by `resolution` for the submission, its parts kept across
/// submissions by `VICTORY_METAL_PART_CACHE`).
pub(super) fn resolve_depth<'k, 'a>(
    resolution: &mut part_cache::Resolution<'k, 'a>,
    depth_heaps: &'a HashMap<u64, Arc<DepthHeapViews>>,
    DepthBinding { heap, slots, scope, .. }: DepthBinding<'k>,
) -> DepthAccessId {
    let views = heap
        .and_then(|heap| depth_heaps.get_key_value(&heap.handle()))
        .map(|(&handle, views)| (handle, views.as_ref()));
    let (resolver, parts) = resolution.split();
    resolver.resolve_scoped_via(
        views,
        slots.reads.as_deref(),
        slots.writes.as_deref(),
        slots.write_kinds,
        scope,
        |scope, view| {
            let texture = view.texture();
            !depth_write_excluded(scope, texture.resource_key, texture)
        },
        &mut parts.via(depth_heaps),
    )
}

/// [`resolve_depth`], a repeat of a recent resolution taken from the
/// submission's memo (`VICTORY_METAL_JOIN_RESOLVE_FAST`, `join_fast`).
fn resolve_depth_fast<'k, 'a>(
    resolution: &mut part_cache::Resolution<'k, 'a>,
    depth_heaps: &'a HashMap<u64, Arc<DepthHeapViews>>,
    binding: DepthBinding<'k>,
    mode: JoinFast,
) -> DepthAccessId {
    if mode == JoinFast::Off {
        return resolve_depth(resolution, depth_heaps, binding);
    }
    let key = ResolveKey {
        map: depth_heaps,
        heap: binding.heap.map(Buffer::handle),
        reads: binding.slots.reads.as_deref(),
        writes: binding.slots.writes.as_deref(),
        kinds: binding.slots.write_kinds,
        scope: binding.scope,
    };
    let mut memo = std::mem::take(&mut resolution.memo);
    let id = memo.resolve(key, mode, || resolve_depth(resolution, depth_heaps, binding));
    resolution.memo = memo;
    id
}

/// The census asks whether the command writes depth only when it counts.
fn census(access: &super::super::metal_depth_access::DepthAccess<'_, &MetalTexture>, mode: JoinFast, writes: impl FnOnce() -> bool) {
    if mode == JoinFast::Off || super::super::metal_depth_sync::census_rate() != 0 {
        depth_census(access, writes());
    }
}

#[derive(Clone, Copy)]
pub(super) struct DepthBinding<'a> {
    pub(super) heap: Option<&'a Buffer>,
    pub(super) slots: &'a DepthImageSlots,
    pub(super) scope: Option<&'a DepthWriteExclusions<MetalTexture>>,
    pub(super) attachment: Option<AttachedDepth>,
}

impl<'a> DepthBinding<'a> {
    pub(super) fn for_compute(cmd: &'a MetalCmd) -> Self {
        Self { heap: cmd.heap.as_deref(), slots: &cmd.depth_images, scope: None, attachment: None }
    }
}

pub(super) fn trace_depth_shadow_marks<'k, 'a>(
    frame: Option<u64>,
    pass: &'static str,
    resolver: &mut part_cache::Resolution<'k, 'a>,
    depth_heaps: &'a HashMap<u64, Arc<DepthHeapViews>>,
    marked: &DepthTargets<'a>,
    encoded: impl Iterator<Item = DepthBinding<'k>>,
) {
    let Some(frame) = frame.filter(|_| !marked.is_empty()) else { return };
    let commands: Vec<_> = encoded.map(|binding| {
        (resolve_depth(resolver, depth_heaps, binding), binding.attachment, binding.slots.writes.is_some())
    }).collect();
    let writes_from = |resolved| {
        executed_shadow(commands.iter().filter_map(|&(id, attachment, exact)| {
            (exact == resolved).then(|| resolver.access(id, attachment, None))
        })).writes
    };
    let explicit = writes_from(true);
    let fallback = writes_from(false);
    for (key, texture) in marked {
        tracing::info!(
            target: "victory_gpu::metal_depth",
            frame, pass, reason = shadow_mark_reason(explicit.contains_key(key), fallback.contains_key(key)),
            resource = texture.resource_key, texture = key.texture, mip = key.level,
            slice = key.slice, plane = key.plane, "MetalDepthShadowMark"
        );
    }
}

/// Adds the depth access of `cmd` (its heap's views and the ambient helper's
/// depth) to `batch`, unless it ends the pass (`DepthBatch::try_extend`).
/// Across a title barrier (`after_barrier`) a depth shadow write on either
/// side ends it too: a later native consumer may need a real conversion
/// encoder between them.
pub(super) fn join_compute_depth<'k: 'a, 'a>(
    batch: &mut DepthBatch<&'a MetalTexture>,
    resolver: &mut part_cache::Resolution<'k, 'a>,
    depth_heaps: &'a HashMap<u64, Arc<DepthHeapViews>>,
    cmd: &'k MetalCmd,
    after_barrier: bool,
) -> bool {
    let mut clock = encode_phases::clock();
    let fast = join_fast::mode();
    let id = resolve_depth_fast(resolver, depth_heaps, DepthBinding::for_compute(cmd), fast);
    let ambient = cmd.ambient.as_ref().map(|ambient| {
        let mut targets = DepthTargets::new();
        ambient.add_native_depth(&mut targets);
        targets
    });
    let access = resolver.access(id, None, ambient.as_ref());
    census(&access, fast, || access.has_shadow_writes());
    encode_phases::split(&mut clock, EncodeNested::JoinResolve);
    if after_barrier && (!batch.writes().is_empty() || access.has_shadow_writes()) {
        return false;
    }
    let joined = batch.try_extend_fast(access, fast);
    encode_phases::split(&mut clock, EncodeNested::JoinExtend);
    joined
}

/// Adds the depth access of `draw` to `batch`, unless it ends the pass
/// (`DepthBatch::try_extend`). Shadow accesses of the draw's depth
/// attachment are the attachment's.
pub(super) fn join_draw_depth<'k: 'a, 'a>(
    batch: &mut DepthBatch<&'a MetalTexture>,
    resolver: &mut part_cache::Resolution<'k, 'a>,
    depth_heaps: &'a HashMap<u64, Arc<DepthHeapViews>>,
    draw: &'k MetalDrawCmd,
    scoped_slots: Option<&'k DepthImageSlots>,
) -> bool {
    let mut clock = encode_phases::clock();
    let fast = join_fast::mode();
    let binding = draw.depth_binding_with(scoped_slots);
    let id = resolve_depth_fast(resolver, depth_heaps, binding, fast);
    let access = resolver.access(id, binding.attachment, None);
    census(&access, fast, || access.has_shadow_writes() || draw.depth.is_some() && (draw.pso.depth_write || draw.pso.stencil_write));
    encode_phases::split(&mut clock, EncodeNested::JoinResolve);
    let joined = batch.try_extend_fast(access, fast);
    encode_phases::split(&mut clock, EncodeNested::JoinExtend);
    joined
}

/// One CPU-read CBV dword captured in `Mode::Shadow` for real GPU-side readback verification.
pub(super) struct ShadowProbe {
    source: Buffer,
    buffer_offset: u64,
    cb_va: u64,
    cb_byte: u32,
    cpu_word: u32,
}

/// Which TBDR CBV resolver owns a `Mode::Shadow` GPU readback batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ShadowReadbackTarget {
    DepthUavScope,
    ExactDrawSlots,
}

/// Completed GPU readback for one render pass's `Mode::Shadow` CBV verification.
pub(super) struct ShadowReadback {
    target: ShadowReadbackTarget,
    buffer: victory_metal::blit::ReadbackBuffer,
    _sources: Vec<Buffer>,
    expected: Vec<(u64, u32, u32)>, // (cb_va, cb_byte, cpu_word)
}

impl ShadowReadback {
    /// The command buffer containing these copies must have completed successfully.
    pub(super) unsafe fn publish(&self) {
        use super::super::metal_depth_uav_scope as scope;
        use super::super::metal_tbdr_exact_slots as exact;
        // SAFETY: required by the caller (completion worker after command buffer completes).
        let bytes = unsafe { self.buffer.bytes() };
        for (i, &(cb_va, cb_byte, cpu_word)) in self.expected.iter().enumerate() {
            let off = i * 4;
            let Some(slice) = bytes.get(off..off + 4) else { break };
            let gpu_word = u32::from_le_bytes(slice.try_into().unwrap());
            let matched = gpu_word == cpu_word;
            match self.target {
                ShadowReadbackTarget::DepthUavScope => {
                    scope::note_shadow_verified(matched);
                    if !matched {
                        tracing::warn!(
                            target: "victory_gpu::metal_depth",
                            cb_va,
                            cb_byte,
                            cpu_word,
                            gpu_word,
                            "MetalTbdrDepthUavShadowMismatch"
                        );
                    }
                }
                ShadowReadbackTarget::ExactDrawSlots => {
                    exact::note_shadow_readback_verified(matched);
                    if !matched {
                        tracing::warn!(
                            target: "victory_gpu::metal_depth",
                            cb_va,
                            cb_byte,
                            cpu_word,
                            gpu_word,
                            "MetalTbdrExactDrawShadowMismatch"
                        );
                    }
                }
            }
        }
    }
}

/// Per-submission CBV write-slot resolution for `VICTORY_METAL_TBDR_DEPTH_UAV_SCOPE`.
#[derive(Default)]
pub(super) struct SubmissionDepthUavScope {
    mode: super::super::metal_depth_uav_scope::Mode,
    /// Keyed by submission `op` index (`0..ops.len()`), never by raw draw pointer,
    /// so a command list re-executed after a CBV copy never reuses stale state.
    resolved: HashMap<usize, DepthImageSlots>,
    /// In `Mode::Shadow`, real GPU readback probes keyed by submission `op` index.
    shadow_probes: HashMap<usize, Vec<ShadowProbe>>,
}

fn copy_tex_to_buf_len(
    dst: &Buffer,
    dst_offset: u64,
    bytes_per_row: u32,
    bytes_per_image: u32,
    size: [u64; 3],
) -> u64 {
    let from_image = u64::from(bytes_per_image).checked_mul(size[2]).filter(|&n| n > 0);
    let from_row = u64::from(bytes_per_row).checked_mul(size[1]).filter(|&n| n > 0);
    let raw = from_image
        .or(from_row)
        .unwrap_or_else(|| dst.len.saturating_sub(dst_offset));
    let avail = dst.len.saturating_sub(dst_offset);
    if avail > 0 { raw.min(avail) } else { raw }
}

fn note_submission_buffer_gpu_va(dst: &Buffer, dst_offset: u64, len: u64) -> bool {
    use super::super::metal_depth_uav_scope as scope;
    if len == 0 {
        return true;
    }
    if dst.gpu_address == 0 {
        return false;
    }
    match dst.gpu_address.checked_add(dst_offset) {
        Some(gpu_lo) => scope::note_submission_gpu_va_range(gpu_lo, len),
        None => scope::note_submission_gpu_write_unbounded(),
    }
    true
}

impl SubmissionDepthUavScope {
    pub(super) fn build(
        backend: &MetalBackend,
        ops: &[&MetalOp],
        depth_heaps: &HashMap<u64, Arc<DepthHeapViews>>,
    ) -> Self {
        use super::super::metal_depth_uav_scope as scope;
        use crate::descriptor::View;
        let mode = scope::mode();
        if !mode.enabled() {
            return Self::default();
        }
        // Pre-collect all unique `(heap_handle, cbv_slot)` keys so `self.heaps` is
        // acquired ONCE in a short scoped batch and NEVER held across
        // `title_window_now` / `is_gpu_written` / `PendingCpuWritesSnapshot` / `read_memory`.
        let mut heaps_by_handle: HashMap<u64, &Buffer, PlanHash> = HashMap::with_hasher(PlanHash::default());
        let mut cbv_slots_by_heap: HashMap<u64, Vec<u32>, PlanHash> = HashMap::with_hasher(PlanHash::default());
        for &op in ops {
            let MetalOp::Draw(draw) = op else { continue };
            if draw.depth_images.writes.is_some() {
                continue;
            }
            let Some(queries) = draw.cbv_write_queries.as_deref() else {
                continue;
            };
            let Some(heap) = draw.heap.as_deref() else {
                continue;
            };
            let heap_handle = heap.handle();
            if !depth_heaps.contains_key(&heap_handle) {
                continue;
            }
            heaps_by_handle.entry(heap_handle).or_insert(heap);
            let slots = cbv_slots_by_heap.entry(heap_handle).or_default();
            for q in &queries.cbv_queries {
                slots.push(q.cbv_heap_slot);
            }
        }
        let mut raw_cbv_slots: HashMap<(u64, u32), Option<(victory_metal::ir::DescriptorEntry, u64, u32)>, PlanHash> =
            HashMap::with_hasher(PlanHash::default());
        if !cbv_slots_by_heap.is_empty() {
            for slots in cbv_slots_by_heap.values_mut() {
                slots.sort_unstable();
                slots.dedup();
            }
            let probe = backend.slot_probe();
            for (&heap_handle, slots) in &cbv_slots_by_heap {
                let Some(metal_heap) = probe.view_heap(heaps_by_handle.get(&heap_handle).copied()) else {
                    continue;
                };
                for &slot in slots {
                    let probed = probe
                        .view_slot(metal_heap, slot, |view| match view {
                            &View::Constant(va, size) => Some((va, size)),
                            _ => None,
                        })
                        .and_then(|(entry, range)| {
                            let (va, size) = range??;
                            Some((entry, va, size))
                        });
                    raw_cbv_slots.insert((heap_handle, slot), probed);
                }
            }
            // `probe` (`self.heaps` mutex) drops here before any off-lock queries.
        }

        let mut resolved = HashMap::new();
        let mut shadow_probes: HashMap<usize, Vec<ShadowProbe>> = HashMap::new();
        let mut cbv_memo: HashMap<(u64, u32), Option<(scope::CbvProvenance, Option<Buffer>)>> = HashMap::new();
        let mut pending_cpu: Option<PendingCpuWritesSnapshot> = None;
        let is_shadow = mode == scope::Mode::Shadow;
        for (op_idx, &op) in ops.iter().enumerate() {
            match op {
                MetalOp::WriteBuffer { dst, offset, address, bytes, .. } => {
                    scope::note_submission_gpu_write_range(*address, Some(*bytes as u64));
                    note_submission_buffer_gpu_va(dst, *offset, *bytes as u64);
                    cbv_memo.clear();
                }
                MetalOp::CopyBuffer { dst, dst_offset, len, ranges, .. } => {
                    let guest_len = ranges.dst.1.saturating_sub(ranges.dst.0);
                    scope::note_submission_gpu_write_range(ranges.dst.0, Some(guest_len));
                    note_submission_buffer_gpu_va(dst, *dst_offset, *len);
                    cbv_memo.clear();
                }
                MetalOp::CopyTextureToBuffer { dst, dst_offset, bytes_per_row, bytes_per_image, size, .. } => {
                    let copy_len = copy_tex_to_buf_len(dst, *dst_offset, *bytes_per_row, *bytes_per_image, *size);
                    let recorded_gpu_va = note_submission_buffer_gpu_va(dst, *dst_offset, copy_len);
                    if let Some((va, len, _)) = dst.guest_window {
                        scope::note_submission_gpu_write_range(va, Some(len));
                    } else if !recorded_gpu_va || (copy_len == 0 && size[0] > 0 && size[1] > 0 && size[2] > 0) {
                        scope::note_submission_gpu_write_handle(dst.handle());
                    }
                    cbv_memo.clear();
                }
                MetalOp::Rt(run) => {
                    for window in run.windows.iter() {
                        scope::note_submission_gpu_write_range(window.va, Some(window.len));
                        let recorded_gpu_va = note_submission_buffer_gpu_va(&window.buffer, window.offset, window.len);
                        if !recorded_gpu_va || !window.buffer.in_pool() {
                            scope::note_submission_gpu_write_handle(window.buffer.handle());
                        }
                    }
                    for &(va, len) in &run.missed {
                        scope::note_submission_gpu_write_range(va, Some(len));
                    }
                    cbv_memo.clear();
                }
                MetalOp::Draw(draw) => {
                    if draw.depth_images.writes.is_some() {
                        continue;
                    }
                    let Some(queries) = draw.cbv_write_queries.as_deref() else {
                        continue;
                    };
                    let Some(heap) = draw.heap.as_deref() else {
                        continue;
                    };
                    let heap_handle = heap.handle();
                    let Some(views) = depth_heaps.get(&heap_handle) else {
                        continue;
                    };
                    let pending_snap = pending_cpu.get_or_insert_with(PendingCpuWritesSnapshot::capture);
                    let mut raw_probes: Vec<(u32, u64, u64, u32, u32)> = Vec::new();
                    let outcome = scope::resolve_queries_with_obs(
                        queries,
                        views,
                        draw.depth_images.write_kinds,
                        |slot| {
                            let entry = cbv_memo.entry((heap_handle, slot)).or_insert_with(|| {
                                let (entry, va, size) = *raw_cbv_slots.get(&(heap_handle, slot))?.as_ref()?;
                                let (buffer, offset) = backend.title_window_now(va, u64::from(size))?;
                                let prov = scope::CbvProvenance {
                                    va,
                                    size,
                                    entry_len: entry.metadata & 0xffff_ffff,
                                    entry_gpu_va: entry.gpu_va,
                                    buffer_handle: buffer.handle(),
                                    buffer_gpu_va: buffer.gpu_address,
                                    buffer_offset: offset,
                                    buffer_len: buffer.len,
                                    span_live: buffer.span_live(),
                                };
                                Some((prov, is_shadow.then_some(buffer)))
                            });
                            entry.as_ref().map(|(prov, _)| *prov)
                        },
                        |va, len, handle, gpu_va| {
                            if scope::is_gpu_written(va, len, handle, gpu_va) {
                                scope::note_unknown(if scope::is_gpu_write_unbounded() {
                                    scope::UnknownReason::Unbounded
                                } else {
                                    scope::UnknownReason::TaintedRange
                                });
                                true
                            } else if pending_snap.overlaps(va, len) {
                                scope::note_unknown(scope::UnknownReason::PendingCpu);
                                true
                            } else {
                                false
                            }
                        },
                        |va| {
                            let mut bytes = [0u8; 4];
                            crate::bink_trace::read_memory(va as usize, &mut bytes)
                                .then(|| u32::from_le_bytes(bytes))
                        },
                        |q, prov, word| {
                            if is_shadow
                                && let Some(read_off) = prov.buffer_offset.checked_add(u64::from(q.cb_byte))
                            {
                                raw_probes.push((q.cbv_heap_slot, read_off, prov.va, q.cb_byte, word));
                            }
                        },
                    );
                    scope::note_checked(&outcome);
                    if let Some(narrowed) = scope::narrowed_slots(&draw.depth_images, &outcome) {
                        resolved.insert(op_idx, narrowed);
                        if is_shadow && !raw_probes.is_empty() {
                            let draw_probes: Vec<ShadowProbe> = raw_probes
                                .into_iter()
                                .filter_map(|(cbv_slot, buffer_offset, cb_va, cb_byte, cpu_word)| {
                                    let buf = cbv_memo
                                        .get(&(heap_handle, cbv_slot))
                                        .and_then(Option::as_ref)
                                        .and_then(|(_, b)| b.as_ref())?;
                                    Some(ShadowProbe {
                                        source: buf.clone(),
                                        buffer_offset,
                                        cb_va,
                                        cb_byte,
                                        cpu_word,
                                    })
                                })
                                .collect();
                            if !draw_probes.is_empty() {
                                shadow_probes.insert(op_idx, draw_probes);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        Self { mode, resolved, shadow_probes }
    }

    pub(super) fn is_enabled(&self) -> bool {
        self.mode.enabled()
    }

    pub(super) fn active_slots(&self, op_idx: usize) -> Option<&DepthImageSlots> {
        if self.mode != super::super::metal_depth_uav_scope::Mode::On {
            return None;
        }
        self.resolved.get(&op_idx)
    }

    /// Returns the narrowed slots in either `On` or `Shadow` mode (for `Shadow` split estimation).
    pub(super) fn resolved_slots(&self, op_idx: usize) -> Option<&DepthImageSlots> {
        self.resolved.get(&op_idx)
    }

    pub(super) fn is_on(&self) -> bool {
        self.mode == super::super::metal_depth_uav_scope::Mode::On
    }

    pub(super) fn is_shadow(&self) -> bool {
        self.mode == super::super::metal_depth_uav_scope::Mode::Shadow
    }

    /// In `Mode::Shadow`, issues one lightweight blit encoder before a render pass to copy
    /// every resolved CBV dword in `draw_op_indices` into a `ReadbackBuffer` for real
    /// GPU-vs-CPU verification when the command buffer completes.
    pub(super) fn record_shadow_readback(
        &self,
        backend: &MetalBackend,
        passes: &mut PassBatch,
        pending: &mut Vec<CaptureReadback>,
        draw_op_indices: &[usize],
    ) {
        if !self.is_shadow() || self.shadow_probes.is_empty() {
            return;
        }
        // Cap per-pass probes to keep shadow overhead tiny while verifying real draws.
        const MAX_PROBES_PER_PASS: usize = 64;
        let mut probes: Vec<&ShadowProbe> = Vec::new();
        for &op_idx in draw_op_indices {
            if let Some(list) = self.shadow_probes.get(&op_idx) {
                for p in list {
                    if p.buffer_offset % 4 == 0 && probes.len() < MAX_PROBES_PER_PASS {
                        probes.push(p);
                    }
                }
            }
        }
        if probes.is_empty() {
            return;
        }
        let Some(order) = super::memory_order(&backend.device) else {
            return;
        };
        let byte_len = probes.len() * 4;
        let Ok(readback) = victory_metal::blit::ReadbackBuffer::new(&backend.device, byte_len) else {
            return;
        };
        passes.drain();
        order.batch_barrier(passes);
        passes.drain();
        let command = passes.command_buffer();
        let Ok(mut blit) = command.blit_encoder() else {
            return;
        };
        let mut sources = Vec::with_capacity(probes.len());
        let mut expected = Vec::with_capacity(probes.len());
        for (idx, p) in probes.iter().enumerate() {
            blit.copy_buffer(&p.source, p.buffer_offset, readback.buffer(), (idx * 4) as u64, 4);
            sources.push(p.source.clone());
            expected.push((p.cb_va, p.cb_byte, p.cpu_word));
        }
        if blit.try_finish().is_ok() {
            pending.push(CaptureReadback::DepthUavShadow(ShadowReadback {
                target: ShadowReadbackTarget::DepthUavScope,
                buffer: readback,
                _sources: sources,
                expected,
            }));
        }
    }
}

/// Resolved exact draw-slot data for one draw op in a submission
/// (`VICTORY_METAL_TBDR_EXACT_DRAW_SLOTS`).
pub(super) struct ExactDrawEntry {
    pub(super) resolved: super::super::metal_tbdr_exact_slots::ResolvedDrawImageSlots,
    pub(super) depth_slots: DepthImageSlots,
    pub(super) samples_color_attachment: bool,
    pub(super) slot_footprints: Vec<(u32, super::super::metal_tbdr_exact_slots::SlotFootprint)>,
}

/// Per-submission exact draw-slot resolver for `VICTORY_METAL_TBDR_EXACT_DRAW_SLOTS`.
/// Runs BEFORE `plan_merge_order` so BOTH same-attachment barrier merging AND
/// `join_draw_depth` (`Split::RenderDepthConflict` / `Split::RenderSamplesClear`)
/// receive exact resolved read and write slots.
#[derive(Default)]
pub(super) struct SubmissionExactDrawSlots {
    mode: super::super::metal_tbdr_exact_slots::Mode,
    table: super::super::metal_tbdr_exact_slots::ExactDrawTable<ExactDrawEntry>,
    /// In `Mode::Shadow`, real GPU readback probes keyed by pre-plan submission `op_idx`.
    shadow_probes: HashMap<usize, Vec<ShadowProbe>, PlanHash>,
    pub(super) draws_checked: u64,
    pub(super) draws_resolved: u64,
    pub(super) draws_kept_unknown: u64,
}

fn top_constants_offset(template: &TopLevel) -> Option<usize> {
    use victory_metal::ir::ResourceType;
    use victory_shader::emit::USER_DATA_SPACE;
    template
        .layout
        .iter()
        .find(|l| l.kind == ResourceType::Constant && l.space == USER_DATA_SPACE && l.slot == 0)
        .map(|l| l.offset as usize)
}

fn read_stage_user_word(
    top: &[u8],
    constants_at: usize,
    user_data: &[victory_shader::emit::UserData],
    root: victory_shader::native::RootType,
    slot: u8,
    dword: u32,
) -> Option<u32> {
    let u = user_data
        .iter()
        .find(|u| u.root == root && u.slot == slot && u.dword == dword)?;
    let at = constants_at.checked_add((u.index as usize).checked_mul(4)?)?;
    let bytes: [u8; 4] = top.get(at..at + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn read_stage_view_count(
    top: &[u8],
    constants_at: Option<usize>,
    user_data: &[victory_shader::emit::UserData],
) -> Result<Option<u32>, super::super::metal_tbdr_exact_slots::UnresolvedWhy> {
    let want = victory_shader::native::RootType::Other(victory_shader::emit::USER_VIEW_COUNT);
    let Some(u) = user_data.iter().find(|u| u.root == want) else {
        return Ok(None);
    };
    let at = constants_at
        .and_then(|base| base.checked_add((u.index as usize).checked_mul(4)?))
        .ok_or(super::super::metal_tbdr_exact_slots::UnresolvedWhy::MissingUserData)?;
    let bytes: [u8; 4] = top
        .get(at..at + 4)
        .and_then(|b| b.try_into().ok())
        .ok_or(super::super::metal_tbdr_exact_slots::UnresolvedWhy::MissingUserData)?;
    let count = u32::from_le_bytes(bytes);
    if count == 0 {
        return Err(super::super::metal_tbdr_exact_slots::UnresolvedWhy::MissingUserData);
    }
    Ok(Some(count))
}

pub(super) fn target_footprint(target: &MetalTargetRef, is_depth: bool) -> super::super::metal_tbdr_exact_slots::AttachmentFootprint {
    use super::super::metal_tbdr_exact_slots::{AttachmentFootprint, SubresourceFootprint};
    let plane_mask = if is_depth {
        if target.texture.pixel == sys::WMTPixelFormat::WMTPixelFormatStencil8 {
            0b10
        } else if has_stencil(target.texture.pixel) {
            0b11
        } else {
            0b01
        }
    } else {
        0b01
    };
    AttachmentFootprint {
        texture_handle: target.texture.texture.handle(),
        resource_key: target.resource,
        alias_address: target.texture.alias_address(),
        byte_range: target.texture.byte_range(),
        subresource: SubresourceFootprint::single(u32::from(target.level), u32::from(target.slice), plane_mask),
        alloc_first_mip: target.texture.alloc_first_mip,
        is_depth,
    }
}

fn collect_cbv_soffset_slots(
    soffset: &super::super::metal_tbdr_exact_slots::CbvSoffset,
    depth_left: u8,
    heap_limit: Option<u32>,
    user: &mut impl FnMut(victory_shader::native::RootType, u8, u32) -> Option<u32>,
    out: &mut Vec<u32>,
) {
    use super::super::metal_depth_uav_scope as scope;
    use super::super::metal_tbdr_exact_slots as exact;
    if let exact::CbvSoffset::Cbv {
        cbv_root,
        cbv_slot,
        cbv_byte_offset,
        inner_soffset,
        ..
    } = soffset
    {
        if depth_left == 0 {
            return;
        }
        collect_cbv_soffset_slots(inner_soffset, depth_left - 1, heap_limit, user, out);
        let base = if *cbv_root == victory_shader::native::RootType::ResourceHeap {
            Some(0)
        } else {
            user(*cbv_root, *cbv_slot, 0)
        };
        if let Some(cbv_base) = base {
            out.push(scope::heap_slot(cbv_base.wrapping_add(*cbv_byte_offset), heap_limit));
        }
    }
}

fn collect_stage_cbv_slots(
    refs: &super::super::metal_tbdr_exact_slots::ExactImageRefs,
    heap_limit: Option<u32>,
    mut user: impl FnMut(victory_shader::native::RootType, u8, u32) -> Option<u32>,
    out: &mut Vec<u32>,
) {
    use super::super::metal_depth_uav_scope as scope;
    use super::super::metal_tbdr_exact_slots as exact;
    for slot_ref in &refs.refs {
        if let exact::ImageSlotRef::CbvIndexed {
            cbv_root,
            cbv_slot,
            cbv_byte_offset,
            cb_soffset,
            ..
        } = slot_ref
        {
            collect_cbv_soffset_slots(cb_soffset, 2, heap_limit, &mut user, out);
            let base = if *cbv_root == victory_shader::native::RootType::ResourceHeap {
                Some(0)
            } else {
                user(*cbv_root, *cbv_slot, 0)
            };
            if let Some(cbv_base) = base {
                out.push(scope::heap_slot(cbv_base.wrapping_add(*cbv_byte_offset), heap_limit));
            }
        }
    }
}

impl SubmissionExactDrawSlots {
    pub(super) fn build(
        backend: &MetalBackend,
        ops: &[&MetalOp],
        depth_heaps: &HashMap<u64, Arc<DepthHeapViews>>,
    ) -> Self {
        use super::super::metal_depth_uav_scope as scope;
        use super::super::metal_tbdr_exact_slots as exact;
        use crate::descriptor::View;

        let mode = exact::mode();
        if !mode.enabled() {
            return Self::default();
        }

        // Phase 1: upfront submission-wide GPU-write tainting (guest VA, physical
        // aliases, and exact Metal GPU VA byte ranges `[dst.gpu_address + dst_offset, +len)`)
        // so intra-submission reordering or command-list re-execution stays 100% sound.
        for &op in ops {
            match op {
                MetalOp::WriteBuffer { dst, offset, address, bytes, .. } => {
                    scope::note_submission_gpu_write_range(*address, Some(*bytes as u64));
                    note_submission_buffer_gpu_va(dst, *offset, *bytes as u64);
                }
                MetalOp::CopyBuffer { dst, dst_offset, len, ranges, .. } => {
                    let guest_len = ranges.dst.1.saturating_sub(ranges.dst.0);
                    scope::note_submission_gpu_write_range(ranges.dst.0, Some(guest_len));
                    note_submission_buffer_gpu_va(dst, *dst_offset, *len);
                }
                MetalOp::CopyTextureToBuffer { dst, dst_offset, bytes_per_row, bytes_per_image, size, .. } => {
                    let copy_len = copy_tex_to_buf_len(dst, *dst_offset, *bytes_per_row, *bytes_per_image, *size);
                    let recorded_gpu_va = note_submission_buffer_gpu_va(dst, *dst_offset, copy_len);
                    if let Some((va, len, _)) = dst.guest_window {
                        scope::note_submission_gpu_write_range(va, Some(len));
                    } else if !recorded_gpu_va || (copy_len == 0 && size[0] > 0 && size[1] > 0 && size[2] > 0) {
                        scope::note_submission_gpu_write_handle(dst.handle());
                    }
                }
                MetalOp::Rt(run) => {
                    for window in run.windows.iter() {
                        scope::note_submission_gpu_write_range(window.va, Some(window.len));
                        let recorded_gpu_va = note_submission_buffer_gpu_va(&window.buffer, window.offset, window.len);
                        if !recorded_gpu_va || !window.buffer.in_pool() {
                            scope::note_submission_gpu_write_handle(window.buffer.handle());
                        }
                    }
                    for &(va, len) in &run.missed {
                        scope::note_submission_gpu_write_range(va, Some(len));
                    }
                }
                MetalOp::Compute(cmd) => {
                    if cmd.pso.stores
                        && cmd.shader.translated().is_some_and(|t| {
                            t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY)
                        })
                        && cmd.shader.has_raw_memory_stores()
                    {
                        scope::note_submission_gpu_write_unbounded();
                    }
                }
                MetalOp::Draw(draw) => {
                    let primary_raw = draw.pso.primary_translation.stores
                        && draw.pso.primary_translation.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY)
                        && draw.pso.primary_shader.has_raw_memory_stores();
                    let pixel_raw = draw.pso.pixel_translation.as_deref().zip(draw.pso.pixel_shader.as_deref()).is_some_and(|(t, s)| {
                        t.stores
                            && t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY)
                            && s.has_raw_memory_stores()
                    });
                    if primary_raw || pixel_raw {
                        scope::note_submission_gpu_write_unbounded();
                    }
                }
                _ => {}
            }
        }

        let mut table: exact::ExactDrawTable<ExactDrawEntry> = exact::ExactDrawTable::new(
            ops.len(),
            ops.iter().map(|op| match op {
                MetalOp::Draw(draw) => Some(Arc::as_ptr(draw) as usize),
                _ => None,
            }),
        );
        let mut shadow_probes: HashMap<usize, Vec<ShadowProbe>, PlanHash> = HashMap::with_hasher(PlanHash::default());
        let (mut draws_checked, mut draws_resolved, mut draws_kept_unknown) = (0u64, 0u64, 0u64);
        let view_limit = victory_shader::emit::view_heap_limit();
        let raw_view_clamp = crate::descriptor::raw_view::clamp_enabled();
        let is_shadow = mode == exact::Mode::Shadow;

        struct StageSpec<'a> {
            refs: &'a exact::ExactImageRefs,
            tr: &'a crate::pipeline::Translated,
            constants_at: Option<usize>,
            heap_limit: Option<u32>,
            top_bytes: &'a [u8],
        }
        struct CandidateDraw<'a> {
            op_idx: usize,
            draw_ptr: usize,
            draw: &'a Arc<MetalDrawCmd>,
            heap_handle: u64,
            stages: [Option<StageSpec<'a>>; 2],
        }

        // Phase 2 (off-lock): filter candidate draws and collect every unique CBV
        // `(heap_handle, cbv_slot)` needed (including nested `soffset` hops).
        let mut candidates: Vec<CandidateDraw<'_>> = Vec::new();
        let mut heaps_by_handle: HashMap<u64, &Buffer, PlanHash> = HashMap::with_hasher(PlanHash::default());
        let mut cbv_slots_by_heap: HashMap<u64, Vec<u32>, PlanHash> = HashMap::with_hasher(PlanHash::default());

        for (op_idx, &op) in ops.iter().enumerate() {
            let MetalOp::Draw(draw) = op else {
                continue;
            };
            let needs_cbv = draw.depth_images.reads.is_none() || draw.depth_images.writes.is_none();
            if !needs_cbv {
                continue;
            }
            draws_checked += 1;
            let draw_ptr = Arc::as_ptr(draw) as usize;
            if table.is_poisoned_ptr(draw_ptr) {
                exact::note_unknown_why(exact::UnresolvedWhy::DuplicateDraw);
                draws_kept_unknown += 1;
                continue;
            }
            let Some(heap) = draw.heap.as_deref() else {
                exact::note_unknown_why(exact::UnresolvedWhy::HeapAbsent);
                draws_kept_unknown += 1;
                continue;
            };
            let heap_handle = heap.handle();
            if !depth_heaps.contains_key(&heap_handle) {
                exact::note_unknown_why(exact::UnresolvedWhy::ViewsUntracked);
                draws_kept_unknown += 1;
                continue;
            }

            let stage_prep = (|| -> Result<[Option<StageSpec<'_>>; 2], exact::UnresolvedWhy> {
                let primary_refs = match draw.pso.primary_translation.exact_image_refs.as_ref() {
                    Some(Ok(refs)) => refs.as_ref(),
                    Some(Err(why)) => return Err(*why),
                    None => return Err(exact::UnresolvedWhy::Decode),
                };
                let pixel_refs = match (&draw.pso.pixel_translation, &draw.pso.pixel_top) {
                    (Some(tr), Some(top)) => match tr.exact_image_refs.as_ref() {
                        Some(Ok(refs)) => Some((refs.as_ref(), tr.as_ref(), top, draw.pixel_top.as_slice())),
                        Some(Err(why)) => return Err(*why),
                        None => return Err(exact::UnresolvedWhy::Decode),
                    },
                    (None, _) => None,
                    (Some(_), None) => return Err(exact::UnresolvedWhy::MissingUserData),
                };
                let mut out: [Option<StageSpec<'_>>; 2] = [None, None];
                let raw_stages: [Option<(&exact::ExactImageRefs, &crate::pipeline::Translated, &TopLevel, &[u8])>; 2] = [
                    Some((
                        primary_refs,
                        draw.pso.primary_translation.as_ref(),
                        &draw.pso.primary_top,
                        draw.primary_top.as_slice(),
                    )),
                    pixel_refs,
                ];
                for (slot_idx, stage) in raw_stages.into_iter().enumerate() {
                    let Some((refs, tr, template, top_bytes)) = stage else {
                        continue;
                    };
                    if refs.refs.is_empty() {
                        continue;
                    }
                    let constants_at = top_constants_offset(template);
                    let user_view_count = read_stage_view_count(top_bytes, constants_at, &tr.host.user_data)?;
                    let heap_limit = scope::effective_heap_limit(view_limit, user_view_count);
                    out[slot_idx] = Some(StageSpec {
                        refs,
                        tr,
                        constants_at,
                        heap_limit,
                        top_bytes,
                    });
                }
                Ok(out)
            })();

            match stage_prep {
                Ok(stages) => {
                    heaps_by_handle.entry(heap_handle).or_insert(heap);
                    let cbv_slots = cbv_slots_by_heap.entry(heap_handle).or_default();
                    for stage in stages.iter().flatten() {
                        collect_stage_cbv_slots(
                            stage.refs,
                            stage.heap_limit,
                            |root, slot, dword| {
                                let at = stage.constants_at?;
                                read_stage_user_word(
                                    stage.top_bytes,
                                    at,
                                    &stage.tr.host.user_data,
                                    root,
                                    slot,
                                    dword,
                                )
                            },
                            cbv_slots,
                        );
                    }
                    candidates.push(CandidateDraw {
                        op_idx,
                        draw_ptr,
                        draw,
                        heap_handle,
                        stages,
                    });
                }
                Err(why) => {
                    exact::note_unknown_why(why);
                    draws_kept_unknown += 1;
                }
            }
        }

        // Phase 3 (short scoped `heaps` lock): batch-probe ONLY the unique CBV descriptor
        // slots, then IMMEDIATELY release `self.heaps` BEFORE any `title_window_now`,
        // `is_gpu_written`, `PendingCpuWritesSnapshot`, or `read_memory` calls!
        #[derive(Clone, Copy)]
        struct RawScalarSlot {
            entry: victory_metal::ir::DescriptorEntry,
            va: u64,
            bytes: u64,
            is_constant: bool,
            has_nonzero_stride: bool,
        }
        let mut raw_cbv_slots: HashMap<(u64, u32), Option<RawScalarSlot>, PlanHash> =
            HashMap::with_hasher(PlanHash::default());
        let has_cbv_to_probe = cbv_slots_by_heap.values().any(|v| !v.is_empty());
        if has_cbv_to_probe {
            for slots in cbv_slots_by_heap.values_mut() {
                slots.sort_unstable();
                slots.dedup();
            }
            let probe = backend.slot_probe();
            for (&heap_handle, slots) in &cbv_slots_by_heap {
                if slots.is_empty() {
                    continue;
                }
                let Some(metal_heap) = probe.view_heap(heaps_by_handle.get(&heap_handle).copied()) else {
                    continue;
                };
                for &cbv_slot in slots {
                    let probed = probe
                        .view_slot(metal_heap, cbv_slot, |view| {
                            let named = super::super::metal_heap::view_buffer(view);
                            exact::extract_scalar_buffer_range(view, named, raw_view_clamp)
                        })
                        .and_then(|(entry, range)| {
                            let (va, bytes, is_constant, has_nonzero_stride) = range??;
                            if !exact::is_plain_buffer_entry(entry.gpu_va, entry.texture_view_id, entry.metadata) {
                                return None;
                            }
                            Some(RawScalarSlot {
                                entry,
                                va,
                                bytes,
                                is_constant,
                                has_nonzero_stride,
                            })
                        });
                    raw_cbv_slots.insert((heap_handle, cbv_slot), probed);
                }
            }
            // `probe` (`self.heaps` mutex) drops here!
        }

        // Phase 4 (off-lock): resolve CBV provenances, check GPU + deferred CPU writes
        // (snapshot ONCE per submission + memoized per `(read_va, handle, read_gpu_va)`),
        // read CPU memory, and cross-check `known ⊆ resolved`.
        let pending_cpu = if candidates.is_empty() {
            PendingCpuWritesSnapshot::default()
        } else {
            PendingCpuWritesSnapshot::capture()
        };
        let mut cbv_memo: HashMap<(u64, u32), Option<(exact::ScalarBufferProvenance, Option<Buffer>)>, PlanHash> =
            HashMap::with_hasher(PlanHash::default());
        let mut taint_memo: HashMap<(u64, u64, u64), Option<(exact::UnresolvedWhy, Option<scope::TaintSource>)>, PlanHash> =
            HashMap::with_hasher(PlanHash::default());
        struct ResolvedCandidate<'a> {
            op_idx: usize,
            draw_ptr: usize,
            draw: &'a Arc<MetalDrawCmd>,
            heap_handle: u64,
            resolved: exact::ResolvedDrawImageSlots,
            raw_probes: Vec<(u32, u64, u64, u32, u32)>,
        }
        let mut resolved_draws: Vec<ResolvedCandidate<'_>> = Vec::with_capacity(candidates.len());
        let mut target_slots_by_heap: HashMap<u64, Vec<u32>, PlanHash> =
            HashMap::with_hasher(PlanHash::default());

        for cand in candidates {
            let mut raw_probes: Vec<(u32, u64, u64, u32, u32)> = Vec::new();
            let heap_handle = cand.heap_handle;
            let mut taint_source = None;
            let resolved_res = (|| -> Result<exact::ResolvedDrawImageSlots, exact::UnresolvedWhy> {
                let mut out_reads = Vec::new();
                let mut out_writes = Vec::new();
                let mut cbv_total = 0u32;
                for stage in cand.stages.into_iter().flatten() {
                    cbv_total += exact::resolve_stage_refs_with_obs(
                        stage.refs,
                        stage.heap_limit,
                        |root, slot, dword| {
                            let at = stage.constants_at?;
                            read_stage_user_word(
                                stage.top_bytes,
                                at,
                                &stage.tr.host.user_data,
                                root,
                                slot,
                                dword,
                            )
                        },
                        |cbv_slot| {
                            let entry = cbv_memo.entry((heap_handle, cbv_slot)).or_insert_with(|| {
                                let raw = *raw_cbv_slots.get(&(heap_handle, cbv_slot))?.as_ref()?;
                                let (buffer, offset) = backend.title_window_now(raw.va, raw.bytes)?;
                                let prov = exact::ScalarBufferProvenance {
                                    va: raw.va,
                                    size: raw.bytes,
                                    entry_len: raw.entry.metadata & 0xffff_ffff,
                                    entry_gpu_va: raw.entry.gpu_va,
                                    buffer_handle: buffer.handle(),
                                    buffer_gpu_va: buffer.gpu_address,
                                    buffer_offset: offset,
                                    buffer_len: buffer.len,
                                    span_live: buffer.span_live(),
                                    is_constant: raw.is_constant,
                                    has_nonzero_stride: raw.has_nonzero_stride,
                                };
                                Some((prov, is_shadow.then_some(buffer)))
                            });
                            entry.as_ref().map(|(prov, _)| *prov)
                        },
                        |va, len, handle, gpu_va| {
                            debug_assert_eq!(len, 4);
                            let taint = *taint_memo.entry((va, handle, gpu_va)).or_insert_with(|| {
                                if scope::is_gpu_written(va, len, handle, gpu_va) {
                                    Some((exact::UnresolvedWhy::CbvGpuTainted, scope::gpu_write_taint_source(va, len, handle, gpu_va)))
                                } else if pending_cpu.overlaps(va, len) {
                                    Some((exact::UnresolvedWhy::CbvPendingCpu, None))
                                } else {
                                    None
                                }
                            });
                            taint_source = taint.and_then(|(_, source)| source);
                            taint.map(|(why, _)| why)
                        },
                        |va| {
                            let mut bytes = [0u8; 4];
                            crate::bink_trace::read_memory(va as usize, &mut bytes)
                                .then(|| u32::from_le_bytes(bytes))
                        },
                        &mut out_reads,
                        &mut out_writes,
                        |cbv_slot, prov, cb_byte, cpu_word| {
                            if is_shadow
                                && let Some(read_off) = prov.buffer_offset.checked_add(u64::from(cb_byte))
                            {
                                raw_probes.push((cbv_slot, read_off, prov.va, cb_byte, cpu_word));
                            }
                        },
                    )?;
                }
                out_reads.sort_unstable();
                out_reads.dedup();
                out_writes.sort_unstable();
                out_writes.dedup();
                Ok(exact::ResolvedDrawImageSlots {
                    reads: out_reads,
                    writes: out_writes,
                    cbv_resolved_count: cbv_total,
                })
            })();

            match resolved_res {
                Ok(resolved) => {
                    // Soundness cross-check (`known ⊆ resolved`) at build time so
                    // `active_depth_slots` suppresses mismatched draws even when
                    // same-attachment merge planning is disabled (`options.level == 0`).
                    let missing_known_read = cand.draw.depth_images.reads.as_deref().is_some_and(|ks| {
                        ks.iter().any(|s| resolved.reads.binary_search(s).is_err())
                    });
                    let missing_known_write = cand.draw.depth_images.writes.as_deref().is_some_and(|ks| {
                        ks.iter().any(|s| resolved.writes.binary_search(s).is_err())
                    });
                    if missing_known_read || missing_known_write {
                        exact::note_unknown_why(exact::UnresolvedWhy::CrossCheckMismatch);
                        exact::note_build_cross_check_mismatch();
                        draws_kept_unknown += 1;
                        continue;
                    }
                    target_slots_by_heap
                        .entry(heap_handle)
                        .or_default()
                        .extend_from_slice(&resolved.reads);
                    resolved_draws.push(ResolvedCandidate {
                        op_idx: cand.op_idx,
                        draw_ptr: cand.draw_ptr,
                        draw: cand.draw,
                        heap_handle,
                        resolved,
                        raw_probes,
                    });
                }
                Err(why) => {
                    exact::note_unknown_why(why);
                    if why == exact::UnresolvedWhy::CbvGpuTainted
                        && let Some(source) = taint_source
                    {
                        exact::note_cbv_taint(source);
                    }
                    draws_kept_unknown += 1;
                }
            }
        }

        // Phase 5 (short scoped `heaps` lock): batch-probe ONLY the unique resolved
        // target slots' descriptor entries & resource ranges, then release `self.heaps`
        // BEFORE looking up `cached_texture_handle` (`self.textures`) or building footprints!
        enum ProbedTargetSlot {
            Footprint(exact::SlotFootprint),
            Resource {
                res: usize,
                info: exact::ResourceFootprintInfo,
                is_uav: bool,
                entry_non_null: bool,
            },
        }
        let mut raw_target_slots: HashMap<(u64, u32), ProbedTargetSlot, PlanHash> =
            HashMap::with_hasher(PlanHash::default());
        let has_targets_to_probe = target_slots_by_heap.values().any(|v| !v.is_empty());
        if has_targets_to_probe {
            for slots in target_slots_by_heap.values_mut() {
                slots.sort_unstable();
                slots.dedup();
            }
            let probe = backend.slot_probe();
            for (&heap_handle, slots) in &target_slots_by_heap {
                if slots.is_empty() {
                    continue;
                }
                let Some(metal_heap) = probe.view_heap(heaps_by_handle.get(&heap_handle).copied()) else {
                    for &slot in slots {
                        raw_target_slots.insert(
                            (heap_handle, slot),
                            ProbedTargetSlot::Footprint(exact::SlotFootprint {
                                conservative_alias_all: true,
                                ..Default::default()
                            }),
                        );
                    }
                    continue;
                };
                for &slot in slots {
                    enum ViewProbe {
                        Ignored,
                        Resource {
                            res: usize,
                            info: exact::ResourceFootprintInfo,
                            is_uav: bool,
                        },
                        Placed(exact::SlotFootprint),
                    }
                    let probed_slot = match probe.view_slot(metal_heap, slot, |view| match view {
                        View::Constant(..) | View::Sampler(_) | View::ConsoleSampler(_) => {
                            ViewProbe::Ignored
                        }
                        &View::Shader(res, _) => {
                            let (alias_address, byte_range, may_alias_memory) =
                                crate::resource::resource_footprint_range(res as crate::object::This);
                            ViewProbe::Resource {
                                res,
                                info: exact::ResourceFootprintInfo {
                                    alias_address,
                                    byte_range,
                                    texture_handle: 0,
                                    may_alias_memory,
                                },
                                is_uav: false,
                            }
                        }
                        &View::Unordered(res, _, _) => {
                            let (alias_address, byte_range, may_alias_memory) =
                                crate::resource::resource_footprint_range(res as crate::object::This);
                            ViewProbe::Resource {
                                res,
                                info: exact::ResourceFootprintInfo {
                                    alias_address,
                                    byte_range,
                                    texture_handle: 0,
                                    may_alias_memory,
                                },
                                is_uav: true,
                            }
                        }
                        &View::Placed(is_uav, res_desc, desc) => {
                            let addr = super::super::metal_views::placed_address(&desc);
                            let fp = if addr == 0 {
                                exact::SlotFootprint::default()
                            } else {
                                let range = if super::super::metal_views::placed_texture(&desc) {
                                    crate::resource::placed_bytes(&res_desc)
                                        .map(|len| (addr, addr.saturating_add(len.max(1))))
                                } else {
                                    let (req, _) = super::super::metal_views::buffer_request(
                                        view,
                                        None,
                                        false,
                                    );
                                    match req {
                                        Ok(super::super::metal_views::Request::Null) => {
                                            return ViewProbe::Placed(exact::SlotFootprint::default());
                                        }
                                        Ok(super::super::metal_views::Request::Range { va, bytes })
                                        | Err(super::super::metal_views::NoRange::Typed { va, bytes, .. }) => {
                                            Some((va, va.saturating_add(bytes.max(1))))
                                        }
                                        Err(
                                            super::super::metal_views::NoRange::NotYet
                                            | super::super::metal_views::NoRange::Unreadable,
                                        ) => None,
                                    }
                                };
                                match range {
                                    Some((lo, hi)) if hi > lo => exact::SlotFootprint {
                                        alias_address: Some(lo as usize),
                                        byte_range: Some((lo, hi)),
                                        subresource: exact::SubresourceFootprint::all_subresources(),
                                        is_uav,
                                        ..Default::default()
                                    },
                                    _ => exact::SlotFootprint {
                                        alias_address: Some(addr as usize),
                                        conservative_alias_all: true,
                                        subresource: exact::SubresourceFootprint::all_subresources(),
                                        is_uav,
                                        ..Default::default()
                                    },
                                }
                            };
                            ViewProbe::Placed(fp)
                        }
                    }) {
                        Some((_, Some(ViewProbe::Ignored))) => {
                            ProbedTargetSlot::Footprint(exact::SlotFootprint::default())
                        }
                        Some((entry, Some(ViewProbe::Resource { res, info, is_uav }))) => {
                            ProbedTargetSlot::Resource {
                                res,
                                info,
                                is_uav,
                                entry_non_null: entry != victory_metal::ir::DescriptorEntry::NULL,
                            }
                        }
                        Some((_, Some(ViewProbe::Placed(fp)))) => ProbedTargetSlot::Footprint(fp),
                        Some((entry, None)) => ProbedTargetSlot::Footprint(exact::slot_footprint_untracked(
                            entry.gpu_va,
                            entry.texture_view_id,
                            entry.metadata,
                        )),
                        None => ProbedTargetSlot::Footprint(exact::SlotFootprint {
                            conservative_alias_all: true,
                            ..Default::default()
                        }),
                    };
                    raw_target_slots.insert((heap_handle, slot), probed_slot);
                }
            }
            // `probe` (`self.heaps` mutex) drops here before `cached_texture_handle`!
        }

        // Finalize slot footprints off-lock (`cached_texture_handle` memoized per resource).
        let mut tex_handle_memo: HashMap<usize, u64, PlanHash> = HashMap::with_hasher(PlanHash::default());
        let mut slot_fp_memo: HashMap<(u64, u32), exact::SlotFootprint, PlanHash> =
            HashMap::with_capacity_and_hasher(raw_target_slots.len(), PlanHash::default());
        for (key, probed) in raw_target_slots {
            let fp = match probed {
                ProbedTargetSlot::Footprint(fp) => fp,
                ProbedTargetSlot::Resource {
                    res,
                    mut info,
                    is_uav,
                    entry_non_null,
                } => {
                    if res != 0 {
                        info.texture_handle = *tex_handle_memo
                            .entry(res)
                            .or_insert_with(|| backend.cached_texture_handle(res));
                    }
                    exact::slot_footprint_from_resource(res, info, is_uav, entry_non_null)
                }
            };
            slot_fp_memo.insert(key, fp);
        }

        for item in resolved_draws {
            let depth_slots = item.resolved.to_depth_image_slots(&item.draw.depth_images);
            let color_targets: Vec<exact::AttachmentFootprint> = item
                .draw
                .targets
                .iter()
                .flatten()
                .map(|t| target_footprint(t, false))
                .collect();
            let mut samples_color = false;
            let mut slot_footprints = Vec::with_capacity(item.resolved.reads.len());
            for &slot in &item.resolved.reads {
                let fp = slot_fp_memo
                    .get(&(item.heap_handle, slot))
                    .copied()
                    .unwrap_or(exact::SlotFootprint {
                        conservative_alias_all: true,
                        ..Default::default()
                    });
                if color_targets.iter().any(|att| exact::slot_aliases_attachment(att, &fp)) {
                    samples_color = true;
                }
                slot_footprints.push((slot, fp));
            }
            let inserted = table.insert(
                item.op_idx,
                item.draw_ptr,
                ExactDrawEntry {
                    resolved: item.resolved,
                    depth_slots,
                    samples_color_attachment: samples_color,
                    slot_footprints,
                },
            );
            if inserted {
                if is_shadow && !item.raw_probes.is_empty() {
                    let raw_count = item.raw_probes.len() as u64;
                    let draw_probes: Vec<ShadowProbe> = item
                        .raw_probes
                        .into_iter()
                        .filter_map(|(cbv_slot, buffer_offset, cb_va, cb_byte, cpu_word)| {
                            let buf = cbv_memo
                                .get(&(item.heap_handle, cbv_slot))
                                .and_then(Option::as_ref)
                                .and_then(|(_, b)| b.as_ref())?;
                            Some(ShadowProbe {
                                source: buf.clone(),
                                buffer_offset,
                                cb_va,
                                cb_byte,
                                cpu_word,
                            })
                        })
                        .collect();
                    exact::note_shadow_readback_skipped(raw_count.saturating_sub(draw_probes.len() as u64));
                    if !draw_probes.is_empty() {
                        shadow_probes.insert(item.op_idx, draw_probes);
                    }
                }
                draws_resolved += 1;
            } else {
                draws_kept_unknown += 1;
            }
        }

        Self {
            mode,
            table,
            shadow_probes,
            draws_checked,
            draws_resolved,
            draws_kept_unknown,
        }
    }

    pub(super) fn mode(&self) -> super::super::metal_tbdr_exact_slots::Mode {
        self.mode
    }

    pub(super) fn is_enabled(&self) -> bool {
        self.mode.enabled()
    }

    pub(super) fn is_on(&self) -> bool {
        self.mode == super::super::metal_tbdr_exact_slots::Mode::On
    }

    pub(super) fn is_shadow(&self) -> bool {
        self.mode == super::super::metal_tbdr_exact_slots::Mode::Shadow
    }

    pub(super) fn entry_at(&self, op_idx: usize) -> Option<&ExactDrawEntry> {
        self.table.entry_at(op_idx)
    }

    /// Suppresses exact depth-slot overrides for `op_idx` (called on `verdict.mismatch`
    /// so the encoder falls back to baseline completely for that draw).
    pub(super) fn suppress(&mut self, op_idx: usize) {
        self.table.suppress(op_idx);
        self.shadow_probes.remove(&op_idx);
    }

    pub(super) fn active_depth_slots(&self, draw: &Arc<MetalDrawCmd>) -> Option<&DepthImageSlots> {
        if !self.is_on() {
            return None;
        }
        self.table
            .entry_for_ptr(Arc::as_ptr(draw) as usize)
            .map(|e| &e.depth_slots)
    }

    pub(super) fn resolved_depth_slots(&self, draw: &Arc<MetalDrawCmd>) -> Option<&DepthImageSlots> {
        self.table
            .entry_for_ptr(Arc::as_ptr(draw) as usize)
            .map(|e| &e.depth_slots)
    }

    /// In `Mode::Shadow`, issues one lightweight blit encoder before a render pass to copy
    /// every resolved CBV dword for `draws` into a `ReadbackBuffer` for real GPU-vs-CPU
    /// verification when the command buffer completes (mismatches increment
    /// `tbdr_exact_hazard_mismatches`).
    pub(super) fn record_shadow_readback(
        &self,
        backend: &MetalBackend,
        passes: &mut PassBatch,
        pending: &mut Vec<CaptureReadback>,
        draws: &[&Arc<MetalDrawCmd>],
    ) {
        if !self.is_shadow() || self.shadow_probes.is_empty() {
            return;
        }
        use super::super::metal_tbdr_exact_slots as exact;
        const MAX_PROBES_PER_PASS: usize = 64;
        let mut probes: Vec<&ShadowProbe> = Vec::new();
        let mut skipped: u64 = 0;
        for draw in draws {
            let Some(op_idx) = self.table.op_index_for_ptr(Arc::as_ptr(*draw) as usize) else {
                continue;
            };
            if let Some(list) = self.shadow_probes.get(&op_idx) {
                for p in list {
                    if p.buffer_offset % 4 == 0 && probes.len() < MAX_PROBES_PER_PASS {
                        probes.push(p);
                    } else {
                        skipped += 1;
                    }
                }
            }
        }
        if probes.is_empty() {
            exact::note_shadow_readback_skipped(skipped);
            return;
        }
        let Some(order) = super::memory_order(&backend.device) else {
            exact::note_shadow_readback_skipped(skipped + probes.len() as u64);
            return;
        };
        let byte_len = probes.len() * 4;
        let Ok(readback) = victory_metal::blit::ReadbackBuffer::new(&backend.device, byte_len) else {
            exact::note_shadow_readback_skipped(skipped + probes.len() as u64);
            return;
        };
        passes.drain();
        order.batch_barrier(passes);
        passes.drain();
        let command = passes.command_buffer();
        let Ok(mut blit) = command.blit_encoder() else {
            exact::note_shadow_readback_skipped(skipped + probes.len() as u64);
            return;
        };
        let mut sources = Vec::with_capacity(probes.len());
        let mut expected = Vec::with_capacity(probes.len());
        for (idx, p) in probes.iter().enumerate() {
            blit.copy_buffer(&p.source, p.buffer_offset, readback.buffer(), (idx * 4) as u64, 4);
            sources.push(p.source.clone());
            expected.push((p.cb_va, p.cb_byte, p.cpu_word));
        }
        if blit.try_finish().is_ok() {
            exact::note_shadow_readback_skipped(skipped);
            pending.push(CaptureReadback::DepthUavShadow(ShadowReadback {
                target: ShadowReadbackTarget::ExactDrawSlots,
                buffer: readback,
                _sources: sources,
                expected,
            }));
        } else {
            exact::note_shadow_readback_skipped(skipped + probes.len() as u64);
        }
    }
}

/// Settles `batch` (the first settle builds its pass maps), timed with
/// `VICTORY_METAL_ENCODE_PHASES=1`.
pub(super) fn settle_timed<T: super::super::metal_depth_access::MergeTarget>(batch: &mut DepthBatch<T>) {
    let mut clock = encode_phases::clock();
    batch.settled();
    encode_phases::split(&mut clock, EncodeNested::Settle);
}

/// `VICTORY_METAL_DEPTH_CENSUS=N`: for one command in `N`, whether it writes
/// no depth and touches only clean planes or clean subresources (the
/// commands a synchronization could leave out).
pub(super) fn depth_census(access: &super::super::metal_depth_access::DepthAccess<'_, &MetalTexture>, writes: bool) {
    use super::super::metal_depth_sync::{census_rate, plan_counts::{add, Count}};
    let rate = census_rate();
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if rate == 0 || !SEEN.fetch_add(1, Ordering::Relaxed).is_multiple_of(rate) {
        return;
    }
    add(Count::CensusCommands, 1);
    let (mut planes, mut subresources, mut named) = (true, true, 0);
    for (key, texture) in access.named() {
        named += 1;
        if !writes {
            let (plane, subresource) = texture.depth_clean(key);
            planes &= plane;
            subresources &= subresource;
        }
    }
    add(Count::CensusSubresources, named);
    if !writes {
        add(Count::CensusNoWrite, 1);
        add(Count::CensusNoWriteCleanPlanes, u64::from(planes));
        add(Count::CensusNoWriteCleanSubresources, u64::from(subresources));
    }
}

pub(super) fn mark_depth_written(targets: &DepthTargets<'_>, side: DepthFreshness) {
    for (&key, texture) in targets {
        texture.depth_written(key, side);
    }
}

impl MetalTargetRef {
    pub(crate) fn rect_clear(self, rects: &[ClearRect], value: ClearValue) -> Option<MetalOp> {
        if u32::from(self.level) >= self.texture.mips || u32::from(self.slice) >= self.texture.slices {
            return None;
        }
        let desc = &self.texture.desc;
        let size = [desc.width as u32, desc.height].map(|axis| axis.checked_shr(self.level.into()).unwrap_or(0).max(1));
        let scissors = clear_scissors(rects, size);
        (!scissors.is_empty()).then_some(MetalOp::ClearRects { target: self, scissors, value })
    }

    pub(super) fn add_native_depth<'a>(&'a self, targets: &mut impl Extend<(DepthSubresource, &'a MetalTexture)>, aspects: [bool; 2]) {
        self.texture.add_native_depth(targets, self.level, self.slice, aspects);
    }

    pub(super) fn attached_depth(&self) -> AttachedDepth {
        AttachedDepth { texture: self.texture.texture.handle(), level: self.level, slice: self.slice }
    }

    /// Binds this depth-stencil target to a pass that runs ops `at..from`,
    /// clearing the planes with a value.
    pub(super) fn set_depth_clear(&self, pass: &mut RenderPassDesc, depth: Option<f32>, stencil: Option<u8>, tiles: &TilePlan<'_>, at: usize, from: usize) {
        let load = |plane, clears| if clears { sys::WMTLoadAction::WMTLoadActionClear } else { tiles.load(self, plane, at) };
        let texture = self.texture.texture.handle();
        pass.depth = Some(DepthAttachment {
            texture,
            level: self.level,
            slice: self.slice,
            load_action: load(0, depth.is_some()),
            store_action: tiles.store(self, 0, from),
            clear_depth: depth.unwrap_or(1.0),
        });
        pass.stencil = has_stencil(self.texture.pixel).then(|| StencilAttachment {
            texture,
            level: self.level,
            slice: self.slice,
            load_action: load(1, stencil.is_some()),
            store_action: tiles.store(self, 1, from),
            clear_stencil: stencil.unwrap_or(0),
        });
    }

    pub(super) fn native_depth_written(&self, aspects: [bool; 2]) {
        let mut targets = DepthTargets::new();
        self.add_native_depth(&mut targets, aspects);
        mark_depth_written(&targets, DepthFreshness::Native);
    }
}
