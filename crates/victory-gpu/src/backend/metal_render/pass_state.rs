//! Redundant-state filters of the render and compute encoders.

use super::*;

// The encoder retains these bindings until another command changes them.
pub(super) type BufferBinding = (sys::obj_handle_t, u64);
pub(super) type BufferBindings = [Option<BufferBinding>; 32];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RenderStage {
    Vertex,
    Mesh,
    Object,
}

#[derive(Clone, Copy)]
pub(super) enum RenderStateKey {
    Pipeline(sys::obj_handle_t),
    DepthStencil(sys::obj_handle_t),
    Rasterizer([u32; 7]),
    Viewport([u64; 6]),
    Scissor([u64; 4]),
    BlendFactor([u32; 4]),
    StencilRef(u8),
    PrimaryBuffer(RenderStage, u8, BufferBinding),
    FragmentBuffer(u8, BufferBinding),
}

pub(super) fn changed<T: Copy + PartialEq>(previous: &mut Option<T>, value: T) -> bool {
    if *previous == Some(value) {
        return false;
    }
    *previous = Some(value);
    true
}

/// The blend color and stencil reference a draw encodes. A command list
/// starts with both at zero (D3D12, and a new Metal render encoder), and a
/// draw records `None` for one its list never set. Draws of several lists
/// of one execute may share a pass, so `None` sets zero again rather than
/// keeping the value an earlier list's draw set.
pub(super) fn list_dynamic_state(blend_factor: Option<[f32; 4]>, stencil_ref: Option<u8>) -> [Render<'static>; 2] {
    [Render::BlendFactor(blend_factor.unwrap_or([0.0; 4])), Render::StencilRef(stencil_ref.unwrap_or(0))]
}

pub(super) struct RenderPassState {
    /// `VICTORY_METAL_OFFSET_REBIND`: a moved buffer takes `set*BufferOffset`.
    pub(super) offset_rebind: bool,
    pub(super) pipeline: Option<sys::obj_handle_t>,
    pub(super) depth_stencil: Option<sys::obj_handle_t>,
    pub(super) rasterizer: Option<[u32; 7]>,
    pub(super) viewport: Option<[u64; 6]>,
    pub(super) scissor: Option<[u64; 4]>,
    pub(super) blend_factor: Option<[u32; 4]>,
    pub(super) stencil_ref: Option<u8>,
    pub(super) primary_stage: Option<RenderStage>,
    pub(super) vertex: BufferBindings,
    pub(super) mesh: BufferBindings,
    pub(super) object: BufferBindings,
    pub(super) fragment: BufferBindings,
}

impl Default for RenderPassState {
    /// A new Metal render encoder starts with blend color (0, 0, 0, 0) and
    /// stencil reference 0, so a draw that keeps them sets neither.
    fn default() -> Self {
        Self {
            offset_rebind: false,
            pipeline: None,
            depth_stencil: None,
            rasterizer: None,
            viewport: None,
            scissor: None,
            blend_factor: Some([0.0f32.to_bits(); 4]),
            stencil_ref: Some(0),
            primary_stage: None,
            vertex: [None; 32],
            mesh: [None; 32],
            object: [None; 32],
            fragment: [None; 32],
        }
    }
}

impl RenderPassState {
    pub(super) fn begin_draw(&mut self, stage: RenderStage) {
        if self.primary_stage.is_some_and(|previous| previous != stage) {
            self.vertex.fill(None);
            self.mesh.fill(None);
            self.object.fill(None);
        }
        self.primary_stage = Some(stage);
    }

    #[cfg(test)]
    pub(super) fn changed(&mut self, key: RenderStateKey) -> bool {
        self.rebind(key) != Rebind::Keep
    }

    pub(super) fn rebind(&mut self, key: RenderStateKey) -> Rebind {
        let state = |changed: bool| if changed { Rebind::Full } else { Rebind::Keep };
        let on = self.offset_rebind;
        let buffer = |slot: Option<&mut Option<BufferBinding>>, value| slot.map_or(Rebind::Full, |slot| offset_rebind::rebind(slot, value, on));
        match key {
            RenderStateKey::Pipeline(value) => {
                let changed = changed(&mut self.pipeline, value);
                if changed && on {
                    // The offset form follows a full bind under the same pipeline only.
                    self.forget_buffers();
                }
                state(changed)
            }
            RenderStateKey::DepthStencil(value) => state(changed(&mut self.depth_stencil, value)),
            RenderStateKey::Rasterizer(value) => state(changed(&mut self.rasterizer, value)),
            RenderStateKey::Viewport(value) => state(changed(&mut self.viewport, value)),
            RenderStateKey::Scissor(value) => state(changed(&mut self.scissor, value)),
            RenderStateKey::BlendFactor(value) => state(changed(&mut self.blend_factor, value)),
            RenderStateKey::StencilRef(value) => state(changed(&mut self.stencil_ref, value)),
            RenderStateKey::PrimaryBuffer(stage, index, value) => {
                let bindings = match stage {
                    RenderStage::Vertex => &mut self.vertex,
                    RenderStage::Mesh => &mut self.mesh,
                    RenderStage::Object => &mut self.object,
                };
                buffer(bindings.get_mut(index as usize), value)
            }
            RenderStateKey::FragmentBuffer(index, value) => buffer(self.fragment.get_mut(index as usize), value),
        }
    }

    /// Every tracked buffer slot unknown, so the next bind of each is full.
    pub(super) fn forget_buffers(&mut self) {
        for table in [&mut self.vertex, &mut self.mesh, &mut self.object, &mut self.fragment] {
            table.fill(None);
        }
    }

    pub(super) fn push<'a>(&mut self, steps: &mut Vec<Render<'a>>, step: Render<'a>) {
        let key = match &step {
            Render::Pipeline { pipeline } => RenderStateKey::Pipeline(pipeline.handle()),
            Render::DepthStencil { state } => RenderStateKey::DepthStencil(state.handle()),
            Render::Rasterizer { fill_mode, cull_mode, depth_clip_mode, winding, depth_bias, slope_scale, depth_bias_clamp } => {
                RenderStateKey::Rasterizer([
                    fill_mode.0.into(), cull_mode.0.into(), depth_clip_mode.0.into(), winding.0.into(),
                    depth_bias.to_bits(), slope_scale.to_bits(), depth_bias_clamp.to_bits(),
                ])
            }
            Render::Viewport(vp) => RenderStateKey::Viewport([
                vp.originX, vp.originY, vp.width, vp.height, vp.znear, vp.zfar,
            ].map(f64::to_bits)),
            Render::Scissor(sc) => RenderStateKey::Scissor([sc.x, sc.y, sc.width, sc.height]),
            Render::BlendFactor(value) => RenderStateKey::BlendFactor(value.map(f32::to_bits)),
            Render::StencilRef(value) => RenderStateKey::StencilRef(*value),
            Render::VertexBuffer { buffer, offset, index } => {
                RenderStateKey::PrimaryBuffer(RenderStage::Vertex, *index, (buffer.handle(), *offset))
            }
            Render::MeshBuffer { buffer, offset, index } => {
                RenderStateKey::PrimaryBuffer(RenderStage::Mesh, *index, (buffer.handle(), *offset))
            }
            Render::ObjectBuffer { buffer, offset, index } => {
                RenderStateKey::PrimaryBuffer(RenderStage::Object, *index, (buffer.handle(), *offset))
            }
            Render::FragmentBuffer { buffer, offset, index } => {
                RenderStateKey::FragmentBuffer(*index, (buffer.handle(), *offset))
            }
            Render::FragmentBytes { index, .. } => {
                if let Some(slot) = self.fragment.get_mut(*index as usize) {
                    *slot = None;
                }
                steps.push(step);
                return;
            }
            _ => {
                steps.push(step);
                return;
            }
        };
        match self.rebind(key) {
            Rebind::Keep => {}
            Rebind::Full => steps.push(step),
            Rebind::Offset => steps.push(offset_rebind::offset_step(step)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ComputeBinding {
    Buffer(BufferBinding),
    Empty,
}

#[derive(Default)]
pub(super) struct ComputePassState {
    /// `VICTORY_METAL_OFFSET_REBIND`: a moved buffer takes `setBufferOffset`.
    pub(super) offset_rebind: bool,
    pub(super) pipeline: Option<(sys::obj_handle_t, [u64; 3])>,
    pub(super) bindings: [Option<ComputeBinding>; 5],
}

impl ComputePassState {
    pub(super) fn pipeline_changed(&mut self, handle: sys::obj_handle_t, threads: [u64; 3]) -> bool {
        let changed = changed(&mut self.pipeline, (handle, threads));
        if changed && self.offset_rebind {
            // The offset form follows a full bind under the same pipeline only.
            self.bindings.fill(None);
        }
        changed
    }

    pub(super) fn binding_changed(&mut self, index: u8, binding: ComputeBinding) -> bool {
        self.binding_rebind(index, binding) != Rebind::Keep
    }

    pub(super) fn binding_rebind(&mut self, index: u8, binding: ComputeBinding) -> Rebind {
        let Some(slot) = self.bindings.get_mut(index as usize) else { return Rebind::Full };
        match (slot.replace(binding), binding) {
            (Some(previous), _) if previous == binding => Rebind::Keep,
            (Some(ComputeBinding::Buffer(previous)), ComputeBinding::Buffer(value)) => offset_rebind::moved(previous, value, self.offset_rebind),
            _ => Rebind::Full,
        }
    }

    /// `buffer` at `offset` in slot `index`: nothing, its offset or all of it.
    pub(super) fn push_buffer<'a>(&mut self, steps: &mut Vec<Compute<'a>>, buffer: &'a Buffer, offset: u64, index: u8) {
        match self.binding_rebind(index, ComputeBinding::Buffer((buffer.handle(), offset))) {
            Rebind::Keep => {}
            Rebind::Offset => steps.push(Compute::BufferOffset { offset, index }),
            Rebind::Full => steps.push(Compute::Buffer { buffer, offset, index }),
        }
    }

    // Helpers use the same buffer slots as title shaders. Track their actual
    // writes instead of forgetting the entire encoder state after each helper.
    pub(super) fn compact_helper_steps(&mut self, steps: &mut Vec<Compute<'_>>, start: usize, concurrent: bool) {
        let mut next = start;
        for index in start..steps.len() {
            let step = steps[index];
            let keep = match step {
                Compute::Barrier => concurrent && (next == 0 || !matches!(steps[next - 1], Compute::Barrier)),
                Compute::Pipeline { pipeline, threads_per_group } => self.pipeline_changed(pipeline.handle(), threads_per_group),
                Compute::Buffer { buffer, offset, index: slot } => match self.binding_rebind(slot, ComputeBinding::Buffer((buffer.handle(), offset))) {
                    Rebind::Keep => false,
                    Rebind::Full => true,
                    Rebind::Offset => {
                        steps[index] = Compute::BufferOffset { offset, index: slot };
                        true
                    }
                },
                Compute::Bytes { index, .. } => {
                    self.invalidate_binding(index);
                    true
                }
                _ => true,
            };
            if keep {
                steps.swap(next, index);
                next += 1;
            }
        }
        steps.truncate(next);
    }

    /// Nothing bound is known: the next pipeline and bindings are set.
    pub(super) fn forget(&mut self) {
        self.pipeline = None;
        self.bindings.fill(None);
    }

    pub(super) fn invalidate_binding(&mut self, index: u8) {
        if let Some(slot) = self.bindings.get_mut(index as usize) {
            *slot = None;
        }
    }
}
