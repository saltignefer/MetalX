//! The per-frame pass trace (`VICTORY_METAL_PASS_TRACE`).

use super::*;

pub(super) fn pass_trace() -> Option<&'static Selection> {
    static SELECTION: OnceLock<Option<Selection>> = OnceLock::new();
    SELECTION.get_or_init(|| Selection::parse(std::env::var("VICTORY_METAL_PASS_TRACE").ok().as_deref())).as_ref()
}

pub(super) static LAST_TRACE_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

pub(crate) fn pass_trace_enabled() -> bool {
    pass_trace().is_some_and(|selection| {
        let frame = CURRENT_FRAME.load(Ordering::Relaxed).saturating_add(1);
        frame <= LAST_TRACE_FRAME.load(Ordering::Relaxed) && selection.wants(frame)
    })
}

pub(crate) fn trace_uav(handle: u64, writes: &mut Vec<WriteKey>) {
    use crate::descriptor::View;
    match crate::descriptor::view(handle) {
        Some(View::Unordered(key, ..)) if key != 0 => writes.push(WriteKey::Resource(key)),
        Some(View::Placed(true, _, desc)) if desc[1] != 1 => {
            writes.push(WriteKey::Address(super::super::metal_views::placed_address(&desc) as usize));
        }
        _ => {}
    }
}

pub(super) struct FrameTrace {
    pub(super) selection: Selection,
    pub(super) passes: Vec<(&'static str, String)>,
    pub(super) writes: std::collections::BTreeSet<WriteKey>,
    pub(super) unresolved_writes: bool,
    pub(super) has_mesh_draw: bool,
}

impl FrameTrace {
    pub(super) fn new(selection: Selection) -> Self {
        Self { selection, passes: Vec::new(), writes: Default::default(), unresolved_writes: false, has_mesh_draw: false }
    }

    pub(super) fn compute(&mut self, ops: &[&MetalOp], indirect: usize) {
        let mut hashes = Vec::new();
        let mut grids = Vec::new();
        for &op in ops {
            let MetalOp::Compute(cmd) = op else { continue };
            trace_hash(&mut hashes, &cmd.shader.hash);
            let groups = match cmd.grid { ComputeGrid::Direct(groups) => Some(groups), ComputeGrid::Indirect(_) => None };
            let dispatch = (&cmd.shader.hash, groups, cmd.pso.threadgroup, &cmd.trace_uavs);
            if grids.last() != Some(&dispatch) { grids.push(dispatch); }
            self.writes.extend(cmd.trace_uavs.iter().copied());
            self.unresolved_writes |= cmd.pso.image_stores || cmd.ambient.is_some();
        }
        self.passes.push(("compute", format!("dispatches={} indirect={indirect} cs={hashes:?} grids(shader,groups,threads,uavs)={grids:?}", ops.iter().filter(|op| matches!(op, MetalOp::Compute(_))).count())));
    }

    pub(super) fn render(&mut self, first: &MetalDrawCmd, ops: &[&MetalOp]) {
        let mut hashes = Vec::new();
        let mut raster = Vec::new();
        let (mut colors, mut depth, mut meshes) = (0, false, 0);
        for &op in ops {
            let MetalOp::Draw(draw) = op else { unreachable!() };
            let coverage = (&draw.pso.primary_shader.hash, draw.pso.pixel_shader.as_ref().map(|s| &s.hash), draw.raster.viewport, draw.raster.scissor);
            if raster.last() != Some(&coverage) { raster.push(coverage); }
            trace_hash(&mut hashes, &draw.pso.primary_shader.hash);
            if let Some(pixel) = &draw.pso.pixel_shader {
                trace_hash(&mut hashes, &pixel.hash);
            }
            meshes += usize::from(draw.pso.mesh);
            colors |= draw.pso.trace_color_writes;
            depth |= draw.pso.depth_write || draw.pso.stencil_write;
            self.writes.extend(draw.trace_uavs.iter().copied());
            self.unresolved_writes |= draw.pso.primary_translation.image_stores
                || draw.pso.pixel_translation.as_ref().is_some_and(|tr| tr.image_stores);
        }
        self.has_mesh_draw |= meshes != 0;
        let rt: Vec<_> = first.targets.iter().enumerate().filter_map(|(slot, target)| {
            let target = target.as_ref()?;
            if slot < 8 && colors & (1 << slot) != 0 {
                self.writes.insert(WriteKey::Resource(target.resource));
            }
            Some((slot, attachment_label(target)))
        }).collect();
        if depth && let Some(target) = &first.depth {
            self.writes.insert(WriteKey::Resource(target.resource));
        }
        let dsv = first.depth.as_ref().map(attachment_label);
        self.passes.push(("render", format!("rt={rt:?} dsv={dsv:?} load=load draws={} meshes={meshes} shaders={hashes:?} raster(primary,pixel,viewport,scissor)={raster:?}", ops.len())));
    }

    pub(super) fn clear(&mut self, ops: &[&MetalOp]) {
        let mut labels = Vec::new();
        let mut load = "clear";
        for &op in ops {
            let (target, label) = match op {
                MetalOp::ClearRtv { target, color } => (target, format!("color={color:?}")),
                MetalOp::ClearDsv { target, clear_depth, clear_stencil } => {
                    (target, format!("depth={clear_depth:?} stencil={clear_stencil:?}"))
                }
                MetalOp::ClearRects { target, scissors, value } => {
                    load = "load";
                    (target, format!("rects={} value={value:?}", scissors.len()))
                }
                _ => unreachable!(),
            };
            self.writes.insert(WriteKey::Resource(target.resource));
            labels.push(format!("{} {label}", attachment_label(target)));
        }
        self.passes.push(("clear", format!("attachments={labels:?} load={load}")));
    }

    pub(super) fn present(&mut self, frame: u64, planes: &[(usize, This)]) {
        if self.selection.should_trace(frame, self.has_mesh_draw) {
            if let Selection::FirstMesh(Some(first)) = self.selection {
                LAST_TRACE_FRAME.store(first.saturating_add(1), Ordering::Relaxed);
            }
            for (index, (kind, summary)) in self.passes.iter().enumerate() {
                tracing::info!(frame, pass = index + 1, kind, %summary, "Metal pass trace");
            }
            let describe_plane = |index| {
                let &(_, resource) = planes.iter().find(|(slot, _)| *slot == index)?;
                let (address, desc) = crate::resource::texture_memory(resource)?;
                let key = resource as usize;
                Some((image_label(key, desc.width, desc.height, desc.format), key, address as usize))
            };
            let plane0 = describe_plane(0);
            let plane1 = describe_plane(1);
            let plane0_written = plane0.as_ref().and_then(|&(_, key, address)| {
                plane_written(&self.writes, key, address, self.unresolved_writes)
            });
            tracing::info!(frame, plane0 = ?plane0.as_ref().map(|p| &p.0), plane1 = ?plane1.as_ref().map(|p| &p.0),
                ?plane0_written, "Metal pass trace present");
        }
        self.passes.clear();
        self.writes.clear();
        self.unresolved_writes = false;
        self.has_mesh_draw = false;
    }
}

pub(super) fn trace_hash<'a>(hashes: &mut Vec<&'a str>, hash: &'a str) {
    if hashes.len() < 8 && !hashes.contains(&hash) {
        hashes.push(hash);
    }
}

pub(super) fn attachment_label(target: &MetalTargetRef) -> String {
    let desc = &target.texture.desc;
    let width = (desc.width >> target.level).max(1);
    let height = (desc.height >> target.level).max(1);
    format!("{} mip={} slice={}", image_label(target.resource, width, height, desc.format), target.level, target.slice)
}

pub(super) fn trace_planes() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("VICTORY_METAL_TRACE_PLANES").is_some_and(|v| v == "1"))
}

// Match the texture handles in the present trace to the recorded render and copy targets.
pub(super) fn trace_texture_writes(frame: u64, ops: &[&MetalOp]) {
    for &op in ops {
        match op {
            MetalOp::Draw(draw) => {
                for target in draw.targets.iter().flatten() {
                    tracing::info!(
                        target: "victory_gpu::metal_planes", frame, dst = target.texture.texture.handle(),
                        resource = target.resource, level = target.level, slice = target.slice,
                        pipeline = %draw.pso.name, "Metal draw target"
                    );
                }
            }
            MetalOp::ClearRtv { target, color } => {
                tracing::info!(
                    target: "victory_gpu::metal_planes", frame, dst = target.texture.texture.handle(),
                    resource = target.resource, level = target.level, slice = target.slice, ?color, "Metal clear target"
                );
            }
            MetalOp::CopyTexture { dst, dst_mip, dst_slice, src, .. } => {
                tracing::info!(
                    target: "victory_gpu::metal_planes", frame, dst = dst.texture.handle(),
                    dst_mip, dst_slice, src = src.texture.handle(), "Metal texture copy target"
                );
            }
            MetalOp::CopyBufferToTexture { dst, dst_mip, dst_slice, .. } => {
                tracing::info!(
                    target: "victory_gpu::metal_planes", frame, dst = dst.texture.handle(),
                    dst_mip, dst_slice, "Metal buffer copy target"
                );
            }
            MetalOp::Upscale(upscale) => {
                tracing::info!(
                    target: "victory_gpu::metal_planes", frame, dst = upscale.1.output.handle(),
                    "Metal upscale target"
                );
            }
            _ => {}
        }
    }
}
