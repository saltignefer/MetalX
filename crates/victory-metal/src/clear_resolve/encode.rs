use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::view_cache::{self, ScratchKey, ViewKey};
use super::{
    ClearScissor, ClearValue, ColorKind, RenderKey, ResolvePath, ResolvePlan, WarmPlan, clear_key,
    color_kind, depth_planes, resolve_depth_key, resolve_function,
};
use crate::render::{
    ColorDesc, DepthAttachment, DepthStencilDesc, DepthStencilState, Render, RenderPassColor,
    RenderPassDesc, RenderPipeline, RenderPipelineDesc, StencilAttachment, StencilOpDesc,
};
use crate::sys::{self, WMTPixelFormat, WMTTextureType};
use crate::texture::{Texture, TextureDescriptor};
use crate::{CommandBuffer, Compute, ComputePipeline, Device, Error, Object, Pool, Result};

const LOAD: sys::WMTLoadAction = sys::WMTLoadAction::WMTLoadActionLoad;
const STORE: sys::WMTStoreAction = sys::WMTStoreAction::WMTStoreActionStore;

/// Pipelines for the native render queue: common ones built by [`warm`],
/// others on demand. Caches are locked only to look up and insert, never
/// while the Metal compiler runs, so callers can build what a submission
/// needs ([`prepare_clear`], [`prepare_resolve`]) before taking their own
/// locks.
///
/// [`warm`]: ClearResolve::warm
/// [`prepare_clear`]: ClearResolve::prepare_clear
/// [`prepare_resolve`]: ClearResolve::prepare_resolve
pub struct ClearResolve {
    device: Device,
    library: Object,
    render: Mutex<HashMap<RenderKey, RenderPipeline>>,
    depth_stencil: Mutex<HashMap<(bool, bool), DepthStencilState>>,
    compute: Mutex<HashMap<&'static str, ComputePipeline>>,
    compiled: AtomicUsize,
}

fn cached<K: std::hash::Hash + Eq, V: Clone>(
    map: &Mutex<HashMap<K, V>>,
    compiled: &AtomicUsize,
    key: K,
    make: impl FnOnce() -> Result<V>,
) -> Result<V> {
    if let Some(value) = map.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Ok(value.clone());
    }
    // Built unlocked: another thread may build the same one meanwhile, and
    // the first to finish is kept.
    let value = make()?;
    compiled.fetch_add(1, Ordering::Relaxed);
    Ok(map
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(key)
        .or_insert(value)
        .clone())
}

impl ClearResolve {
    pub fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            device: device.clone(),
            library: device.library_msl(include_str!("clear_resolve.metal"))?,
            render: Mutex::new(HashMap::new()),
            depth_stencil: Mutex::new(HashMap::new()),
            compute: Mutex::new(HashMap::new()),
            compiled: AtomicUsize::new(0),
        })
    }

    /// Pipelines and states built so far (each a Metal compile).
    pub fn compiled(&self) -> usize {
        self.compiled.load(Ordering::Relaxed)
    }

    /// Builds the pipelines common clears and resolves use. Returns the
    /// errors of those that could not be built (each is retried on use).
    pub fn warm(&self) -> Vec<Error> {
        let plan = WarmPlan::common();
        let mut errors = Vec::new();
        for (depth, stencil) in plan.depth_stencil {
            errors.extend(self.depth_stencil(depth, stencil).err());
        }
        for key in plan.render {
            errors.extend(self.render_pipeline(key).err());
        }
        for function in plan.compute {
            errors.extend(self.compute_pipeline(function).err());
        }
        errors
    }

    /// Builds what [`Self::clear_rects`] needs to clear a `format` target.
    pub fn prepare_clear(&self, format: u32, samples: u8, value: ClearValue) -> Result<()> {
        let Some(key) = clear_key(format, samples, value).map_err(Error)? else {
            return Ok(());
        };
        if let Some((depth, stencil)) = key.depth_stencil {
            self.depth_stencil(depth, stencil)?;
        }
        self.render_pipeline(key.render).map(drop)
    }

    /// Builds what [`Self::resolve`] needs for `plan`.
    pub fn prepare_resolve(&self, plan: &ResolvePlan) -> Result<()> {
        match plan.path {
            ResolvePath::Depth => {
                self.depth_stencil(true, false)?;
                self.render_pipeline(resolve_depth_key(plan.format)).map(drop)
            }
            ResolvePath::ComputeThenBlit(kind) => self.compute_pipeline(resolve_function(kind)).map(drop),
            ResolvePath::Hardware | ResolvePath::HardwareThenBlit => Ok(()),
        }
    }

    fn render_pipeline(&self, key: RenderKey) -> Result<RenderPipeline> {
        cached(&self.render, &self.compiled, key, || {
            let mut desc = RenderPipelineDesc {
                topology_class: sys::WMTPrimitiveTopologyClass::WMTPrimitiveTopologyClassTriangle.0,
                depth_format: key.depth_format,
                stencil_format: key.stencil_format,
                sample_count: key.samples,
                ..Default::default()
            };
            if key.color_format != 0 {
                desc.colors[0] = ColorDesc {
                    pixel_format: key.color_format,
                    write_mask: 0xf,
                    ..Default::default()
                };
            }
            let _pool = Pool::new();
            self.device.render_pipeline_desc(
                (&self.library, "clear_vs"),
                key.fragment.map(|function| (&self.library, function)),
                &desc,
            )
        })
    }

    fn compute_pipeline(&self, function: &'static str) -> Result<ComputePipeline> {
        cached(&self.compute, &self.compiled, function, || {
            let _pool = Pool::new();
            self.device.compute_pipeline_from_library(&self.library, function)
        })
    }

    fn depth_stencil(&self, depth: bool, stencil: bool) -> Result<DepthStencilState> {
        cached(&self.depth_stencil, &self.compiled, (depth, stencil), || {
            let always = sys::WMTCompareFunction::WMTCompareFunctionAlways.0;
            let face = if stencil {
                StencilOpDesc {
                    enabled: true,
                    compare_func: always,
                    depth_stencil_pass_op: sys::WMTStencilOperation::WMTStencilOperationReplace.0,
                    read_mask: u8::MAX,
                    write_mask: u8::MAX,
                    ..Default::default()
                }
            } else {
                StencilOpDesc::default()
            };
            self.device.new_depth_stencil_state(&DepthStencilDesc {
                depth_compare: always,
                depth_write: depth,
                front: face,
                back: face,
            })
        })
    }

    pub fn clear_rects(
        &self,
        cb: &CommandBuffer,
        target: &Texture,
        (level, slice): (u16, u16),
        samples: u8,
        scissors: &[ClearScissor],
        value: ClearValue,
    ) -> Result<()> {
        if scissors.is_empty() {
            return Ok(());
        }
        let format = target.pixel_format().0;
        let Some(key) = clear_key(format, samples, value).map_err(Error)? else {
            return Ok(());
        };
        let [width, height] = [target.width(), target.height()]
            .map(|axis| axis.checked_shr(level.into()).unwrap_or(0).max(1) as u32);
        let mut pass = RenderPassDesc {
            width,
            height,
            sample_count: samples,
            ..Default::default()
        };
        let mut steps = Vec::with_capacity(5 + scissors.len() * 2);
        let state;
        let color_bytes;
        let depth_bytes;
        match value {
            ClearValue::Color(rgba) => {
                color_bytes = match color_kind(format) {
                    ColorKind::Float => rgba.map(f32::to_le_bytes),
                    ColorKind::Uint => rgba.map(|v| (v as u32).to_le_bytes()),
                    ColorKind::Sint => rgba.map(|v| (v as i32).to_le_bytes()),
                };
                steps.push(Render::FragmentBytes {
                    bytes: color_bytes.as_flattened(),
                    index: 0,
                });
                pass.colors.push(Some(RenderPassColor {
                    texture: target.handle(),
                    level,
                    slice,
                    load_action: LOAD,
                    store_action: STORE,
                    clear: [0.0; 4],
                }));
            }
            ClearValue::DepthStencil { depth, stencil } => {
                let planes = depth_planes(format);
                let depth = depth.filter(|_| planes[0]);
                let stencil = stencil.filter(|_| planes[1]);
                set_depth_attachments(&mut pass, target, level, slice, LOAD, planes);
                if let Some(depth) = depth {
                    depth_bytes = depth.clamp(0.0, 1.0).to_le_bytes();
                    steps.push(Render::FragmentBytes {
                        bytes: &depth_bytes,
                        index: 0,
                    });
                }
                let (writes_depth, writes_stencil) = key.depth_stencil.unwrap_or_default();
                state = self.depth_stencil(writes_depth, writes_stencil)?;
                steps.push(Render::DepthStencil { state: &state });
                if let Some(reference) = stencil {
                    steps.push(Render::StencilRef(reference));
                }
            }
        }
        let pipeline = self.render_pipeline(key.render)?;
        steps.push(Render::Pipeline {
            pipeline: &pipeline,
        });
        steps.push(Render::Viewport(viewport(width, height)));
        for &scissor in scissors {
            steps.push(Render::Scissor(scissor_rect(scissor)));
            steps.push(fullscreen_triangle());
        }
        cb.render_pass_desc(&pass, &steps)
    }

    /// Encodes a plan for the same textures used to construct it.
    pub fn resolve(
        &self,
        cb: &CommandBuffer,
        src: &Texture,
        dst: &Texture,
        plan: ResolvePlan,
    ) -> Result<()> {
        self.resolve_scoped(cb, 0, (src, 0), (dst, 0), plan)
    }

    /// [`Self::resolve`], each texture with the generation its owner gave
    /// it: with `VICTORY_METAL_RESOLVE_VIEW_CACHE=1` the views of a texture
    /// with a nonzero generation are kept until the owner calls
    /// [`forget_resolve_views`](super::forget_resolve_views) (or the cache
    /// evicts them), and scratch textures are reused by later resolves on
    /// `cb`'s queue only.
    pub fn resolve_identified(
        &self,
        cb: &CommandBuffer,
        src: (&Texture, u64),
        dst: (&Texture, u64),
        plan: ResolvePlan,
    ) -> Result<()> {
        self.resolve_scoped(cb, cb.queue_id(), src, dst, plan)
    }

    /// The resolve; `queue` scopes kept scratch (0 = keep none).
    fn resolve_scoped(
        &self,
        cb: &CommandBuffer,
        queue: u64,
        (src, src_generation): (&Texture, u64),
        (dst, dst_generation): (&Texture, u64),
        plan: ResolvePlan,
    ) -> Result<()> {
        let _pool = Pool::new();
        if plan.path == ResolvePath::Depth {
            return self.resolve_depth(cb, (src, src_generation), dst, plan);
        }
        let format = WMTPixelFormat(plan.format);
        let source_view = (src.pixel_format() != format || src.array_length() > 1)
            .then(|| {
                resolve_view(
                    src,
                    src_generation,
                    format,
                    WMTTextureType::WMTTextureType2DMultisample,
                    0,
                    plan.src_slice,
                )
            })
            .transpose()?;
        let src = source_view.as_ref().unwrap_or(src);
        let destination_view = (dst.pixel_format() != format)
            .then(|| {
                resolve_view(
                    dst,
                    dst_generation,
                    format,
                    WMTTextureType::WMTTextureType2D,
                    plan.dst_level,
                    plan.dst_slice,
                )
            })
            .transpose()?;
        let (dst, level, slice) = destination_view
            .as_ref()
            .map_or((dst, plan.dst_level, plan.dst_slice), |view| (view, 0, 0));
        if plan.path == ResolvePath::Hardware {
            return hardware_resolve(cb, src, dst, level, slice, plan.src_size);
        }

        // Hardware resolves the whole attachment. Resolve to scratch before
        // cropping, or before writing to a destination without render usage.
        let hardware = plan.path == ResolvePath::HardwareThenBlit;
        let [width, height] = if hardware { plan.src_size } else { plan.extent };
        let usage = if hardware {
            sys::WMTTextureUsage::WMTTextureUsageRenderTarget
        } else {
            sys::WMTTextureUsage::WMTTextureUsageShaderWrite
        };
        let make = || {
            self.device.new_texture(&TextureDescriptor {
                pixel_format: format,
                width,
                height,
                usage,
                options: sys::WMTResourceOptions::WMTResourceStorageModePrivate,
                ..Default::default()
            })
        };
        let scratch = if view_cache::enabled() {
            let key = ScratchKey { queue, format: plan.format, width, height, usage: u64::from(usage.0) };
            // Payload bytes: the bridge has no per-texture allocatedSize.
            let texel = u64::from(super::resolve_color_bytes(plan.format).unwrap_or(16));
            view_cache::scratch(key, u64::from(width) * u64::from(height) * texel, make)?
        } else {
            make()?
        };
        match plan.path {
            ResolvePath::HardwareThenBlit => {
                hardware_resolve(cb, src, &scratch, 0, 0, plan.src_size)?
            }
            ResolvePath::ComputeThenBlit(kind) => {
                self.resolve_compute(cb, src, &scratch, plan.extent, kind)?
            }
            _ => unreachable!(),
        }
        let [width, height] = plan.extent.map(u64::from);
        let mut blit = cb.blit_encoder()?;
        blit.copy_from_texture_to_texture(
            &scratch,
            0,
            0,
            [0; 3],
            [width, height, 1],
            dst,
            slice.into(),
            level.into(),
            [0; 3],
        );
        blit.finish();
        Ok(())
    }

    fn resolve_compute(
        &self,
        cb: &CommandBuffer,
        src: &Texture,
        dst: &Texture,
        extent: [u32; 2],
        kind: ColorKind,
    ) -> Result<()> {
        let pipeline = self.compute_pipeline(resolve_function(kind))?;
        let [x, y] = extent.map(|size| u64::from(size).div_ceil(8));
        cb.compute(&[
            Compute::Pipeline {
                pipeline: &pipeline,
                threads_per_group: [8, 8, 1],
            },
            Compute::Texture {
                texture: src.as_object(),
                index: 0,
            },
            Compute::Texture {
                texture: dst.as_object(),
                index: 1,
            },
            Compute::Dispatch { groups: [x, y, 1] },
        ])
    }

    fn resolve_depth(
        &self,
        cb: &CommandBuffer,
        (src, src_generation): (&Texture, u64),
        dst: &Texture,
        plan: ResolvePlan,
    ) -> Result<()> {
        let format = WMTPixelFormat(plan.format);
        let src_view = (src.array_length() > 1)
            .then(|| {
                resolve_view(
                    src,
                    src_generation,
                    format,
                    WMTTextureType::WMTTextureType2DMultisample,
                    0,
                    plan.src_slice,
                )
            })
            .transpose()?;
        let src = src_view.as_ref().unwrap_or(src);
        let planes = depth_planes(plan.format);
        let [width, height] = plan.dst_size;
        let mut pass = RenderPassDesc {
            width,
            height,
            sample_count: 1,
            ..Default::default()
        };
        let load = if plan.extent == plan.dst_size {
            sys::WMTLoadAction::WMTLoadActionDontCare
        } else {
            LOAD
        };
        set_depth_attachments(&mut pass, dst, plan.dst_level, plan.dst_slice, load, planes);
        let pipeline = self.render_pipeline(resolve_depth_key(plan.format))?;
        let state = self.depth_stencil(true, false)?;
        let [w, h] = plan.extent;
        cb.render_pass_desc(
            &pass,
            &[
                Render::Pipeline {
                    pipeline: &pipeline,
                },
                Render::DepthStencil { state: &state },
                Render::Viewport(viewport(width, height)),
                Render::Scissor(scissor_rect(ClearScissor {
                    x: 0,
                    y: 0,
                    width: w,
                    height: h,
                })),
                Render::FragmentTexture {
                    texture: src,
                    index: 0,
                },
                fullscreen_triangle(),
            ],
        )
    }
}

fn set_depth_attachments(
    pass: &mut RenderPassDesc,
    target: &Texture,
    level: u16,
    slice: u16,
    depth_load: sys::WMTLoadAction,
    [depth, stencil]: [bool; 2],
) {
    let texture = target.handle();
    pass.depth = depth.then_some(DepthAttachment {
        texture,
        level,
        slice,
        load_action: depth_load,
        store_action: STORE,
        clear_depth: 1.0,
    });
    pass.stencil = stencil.then_some(StencilAttachment {
        texture,
        level,
        slice,
        load_action: LOAD,
        store_action: STORE,
        clear_stencil: 0,
    });
}

/// [`texture_view`], kept under `VICTORY_METAL_RESOLVE_VIEW_CACHE=1` for a
/// texture with a nonzero generation ([`view_cache`]).
fn resolve_view(
    texture: &Texture,
    generation: u64,
    format: WMTPixelFormat,
    kind: WMTTextureType,
    level: u16,
    slice: u16,
) -> Result<Texture> {
    if generation == 0 || !view_cache::enabled() {
        return texture_view(texture, format, kind, level, slice);
    }
    let key = ViewKey {
        parent: texture.handle(),
        generation,
        format: format.0,
        texture_type: kind.0,
        levels: (level, 1),
        slices: (slice, 1),
    };
    view_cache::view(key, || texture_view(texture, format, kind, level, slice))
}

fn texture_view(
    texture: &Texture,
    format: WMTPixelFormat,
    kind: WMTTextureType,
    level: u16,
    slice: u16,
) -> Result<Texture> {
    use sys::WMTTextureSwizzle as S;
    let swizzle = sys::WMTTextureSwizzleChannels {
        r: S::WMTTextureSwizzleRed,
        g: S::WMTTextureSwizzleGreen,
        b: S::WMTTextureSwizzleBlue,
        a: S::WMTTextureSwizzleAlpha,
    };
    let mut id = 0;
    // SAFETY: The plan bounds the view to one mip and slice of the live texture.
    let handle = unsafe {
        sys::MTLTexture_newTextureView(
            texture.handle(),
            format,
            kind,
            level,
            1,
            slice,
            1,
            swizzle,
            &mut id,
        )
    };
    Object::adopt_with_gpu_resource_id(handle, id)
        .map(|view| Texture::view_of(texture, view, format, kind, (level, 1), (slice, 1)))
        .ok_or_else(|| {
            Error(format!(
                "resolve texture view failed for format {}, mip {level}, slice {slice}",
                format.0
            ))
        })
}

fn hardware_resolve(
    cb: &CommandBuffer,
    src: &Texture,
    dst: &Texture,
    level: u16,
    slice: u16,
    [width, height]: [u32; 2],
) -> Result<()> {
    // SAFETY: The descriptor uses zero for unused attachments and fields.
    let mut pass: sys::WMTRenderPassInfo = unsafe { std::mem::zeroed() };
    pass.default_raster_sample_count = 1;
    pass.render_target_width = width;
    pass.render_target_height = height;
    let color = &mut pass.colors[0];
    color.texture = src.handle();
    color.load_action = LOAD;
    color.store_action = sys::WMTStoreAction::WMTStoreActionStoreAndMultisampleResolve;
    color.resolve_texture = dst.handle();
    color.resolve_level = level;
    color.resolve_slice = slice;
    // SAFETY: The buffer and both textures are live throughout encoding.
    let encoder = unsafe { sys::MTLCommandBuffer_renderCommandEncoder(cb.handle(), &mut pass) };
    if encoder == 0 {
        return Err(Error("renderCommandEncoder (resolve)".into()));
    }
    // SAFETY: the encoder was just opened by this call.
    unsafe {
        let update = cb.begin_fenced_encoder(encoder, crate::events::EncoderKind::Render);
        cb.end_fenced_encoder(encoder, crate::events::EncoderKind::Render, update);
    }
    Ok(())
}

fn viewport(width: u32, height: u32) -> sys::WMTViewport {
    sys::WMTViewport {
        originX: 0.0,
        originY: 0.0,
        width: width.into(),
        height: height.into(),
        znear: 0.0,
        zfar: 1.0,
    }
}

fn scissor_rect(rect: ClearScissor) -> sys::WMTScissorRect {
    sys::WMTScissorRect {
        x: rect.x.into(),
        y: rect.y.into(),
        width: rect.width.into(),
        height: rect.height.into(),
    }
}

fn fullscreen_triangle() -> Render<'static> {
    Render::Draw {
        primitive_type: sys::WMTPrimitiveType::WMTPrimitiveTypeTriangle,
        vertex_start: 0,
        vertex_count: 3,
        instance_count: 1,
        base_instance: 0,
    }
}
