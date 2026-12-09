//! Render pipeline state, mesh pipeline state, depth-stencil state,
//! render-pass descriptor and draw-command encoding through the winemetal
//! unixlib.
//!
//! Bind points follow the Metal Shader Converter runtime
//! (`metal_irconverter_runtime.h`, see [`crate::msc`]):
//! - descriptor heap at 0
//! - sampler heap at 1
//! - top-level argument buffer at 2
//! - draw arguments (`IRRuntimeDrawParams`) at 4
//! - draw uniforms (`uint16_t` index type) at 5
//! - vertex buffers at 6 + input_slot

use core::ffi::c_void;

use crate::archive::{RenderArchiveAttempt, RenderArchiveStatus, RenderBinaryArchive, render_archive_supported};
use crate::intra_fence::RenderWait;
use crate::sys;
use crate::texture::Texture;
use crate::vertex_abi::{ARCHIVE_ADDED, ARCHIVE_COLLECT, ARCHIVE_HIT, ARCHIVE_LOOKUP, RawColorAttachment, RawRenderPsoParams, RawVertexAttr, RawVertexLayout};
use crate::{Buffer, CommandBuffer, Device, Error, Object, Pool, Result, error_text};
use sys::obj_handle_t;

/// A Metal render pipeline state (+1 reference released on drop; `Clone` retains).
#[derive(Clone, Debug)]
pub struct RenderPipeline(Object);

impl RenderPipeline {
    pub fn handle(&self) -> obj_handle_t {
        self.0.handle()
    }
}

/// A Metal depth-stencil state (+1 reference released on drop; `Clone` retains).
#[derive(Clone, Debug)]
pub struct DepthStencilState(Object);

impl DepthStencilState {
    pub fn handle(&self) -> obj_handle_t {
        self.0.handle()
    }
}

/// One stencil face description (Metal enum values).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StencilOpDesc {
    pub enabled: bool,
    pub stencil_fail_op: u8,
    pub depth_fail_op: u8,
    pub depth_stencil_pass_op: u8,
    pub compare_func: u8,
    pub read_mask: u8,
    pub write_mask: u8,
}

/// Depth-stencil state description (Metal enum values).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DepthStencilDesc {
    pub depth_compare: u8,
    pub depth_write: bool,
    pub front: StencilOpDesc,
    pub back: StencilOpDesc,
}

/// One color attachment of a render pass (legacy simple form).
#[derive(Clone, Copy, Debug)]
pub struct ColorAttachment<'a> {
    pub texture: &'a Texture,
    pub load_action: sys::WMTLoadAction,
    pub store_action: sys::WMTStoreAction,
    /// Clear color, RGBA in 0..1.
    pub clear: [f64; 4],
}

/// One color attachment with full mip/slice control and raw texture handle
/// (accepts both `Texture::handle()` and `Drawable::texture()?.handle()`).
#[derive(Clone, Copy, Debug)]
pub struct RenderPassColor {
    pub texture: obj_handle_t,
    pub level: u16,
    pub slice: u16,
    pub load_action: sys::WMTLoadAction,
    pub store_action: sys::WMTStoreAction,
    pub clear: [f64; 4],
}

/// Where color attachment `slot` of a render pass resolves when it stores.
#[derive(Clone, Copy, Debug)]
pub struct ColorResolve {
    pub slot: usize,
    pub texture: obj_handle_t,
    pub level: u16,
    pub slice: u16,
}

/// Depth attachment of a render pass.
#[derive(Clone, Copy, Debug)]
pub struct DepthAttachment {
    pub texture: obj_handle_t,
    pub level: u16,
    pub slice: u16,
    pub load_action: sys::WMTLoadAction,
    pub store_action: sys::WMTStoreAction,
    pub clear_depth: f32,
}

/// Stencil attachment of a render pass.
#[derive(Clone, Copy, Debug)]
pub struct StencilAttachment {
    pub texture: obj_handle_t,
    pub level: u16,
    pub slice: u16,
    pub load_action: sys::WMTLoadAction,
    pub store_action: sys::WMTStoreAction,
    pub clear_stencil: u8,
}

/// Full render-pass descriptor (up to 8 color targets + optional depth/stencil).
#[derive(Clone, Debug, Default)]
pub struct RenderPassDesc {
    pub colors: Vec<Option<RenderPassColor>>,
    pub depth: Option<DepthAttachment>,
    pub stencil: Option<StencilAttachment>,
    pub width: u32,
    pub height: u32,
    pub sample_count: u8,
}

/// One step recorded into a render encoder.
pub enum Render<'a> {
    /// Select the pipeline state.
    Pipeline { pipeline: &'a RenderPipeline },
    /// Select the depth-stencil state.
    DepthStencil { state: &'a DepthStencilState },
    /// Set rasterizer state (fill mode, cull, depth clip, winding, depth bias).
    Rasterizer {
        fill_mode: sys::WMTTriangleFillMode,
        cull_mode: sys::WMTCullMode,
        depth_clip_mode: sys::WMTDepthClipMode,
        winding: sys::WMTWinding,
        depth_bias: f32,
        slope_scale: f32,
        depth_bias_clamp: f32,
    },
    /// Set a single viewport.
    Viewport(sys::WMTViewport),
    /// Set a single scissor rect.
    Scissor(sys::WMTScissorRect),
    /// Set constant blend color (RGBA).
    BlendFactor([f32; 4]),
    /// Set stencil reference value.
    StencilRef(u8),
    /// `setVertexBuffer:offset:atIndex:`.
    VertexBuffer { buffer: &'a Buffer, offset: u64, index: u8 },
    /// `setFragmentBuffer:offset:atIndex:`.
    FragmentBuffer { buffer: &'a Buffer, offset: u64, index: u8 },
    /// `setMeshBuffer:offset:atIndex:`.
    MeshBuffer { buffer: &'a Buffer, offset: u64, index: u8 },
    /// `setObjectBuffer:offset:atIndex:`.
    ObjectBuffer { buffer: &'a Buffer, offset: u64, index: u8 },
    /// `setVertexBufferOffset:atIndex:`: the buffer already at `index` in
    /// this encoder, at a new offset.
    VertexBufferOffset { offset: u64, index: u8 },
    /// `setFragmentBufferOffset:atIndex:`, as [`Render::VertexBufferOffset`].
    FragmentBufferOffset { offset: u64, index: u8 },
    /// `setMeshBufferOffset:atIndex:`, as [`Render::VertexBufferOffset`].
    MeshBufferOffset { offset: u64, index: u8 },
    /// `setObjectBufferOffset:atIndex:`, as [`Render::VertexBufferOffset`].
    ObjectBufferOffset { offset: u64, index: u8 },
    /// Declare a buffer read through a GPU address in an object or mesh shader.
    UseBuffer { buffer: &'a Buffer, stages: sys::WMTRenderStages },
    /// `setFragmentBytes:length:atIndex:`.
    FragmentBytes { bytes: &'a [u8], index: u8 },
    /// `setFragmentTexture:atIndex:`.
    FragmentTexture { texture: &'a Texture, index: u8 },
    /// `setFragmentTexture:atIndex:` from a raw texture handle.
    FragmentTextureHandle { handle: obj_handle_t, index: u8 },
    /// `drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:`.
    Draw {
        primitive_type: sys::WMTPrimitiveType,
        vertex_start: u64,
        vertex_count: u64,
        instance_count: u32,
        base_instance: u32,
    },
    /// `drawIndexedPrimitives:...`.
    DrawIndexed {
        primitive_type: sys::WMTPrimitiveType,
        index_type: sys::WMTIndexType,
        index_count: u64,
        index_buffer: &'a Buffer,
        index_buffer_offset: u64,
        instance_count: u32,
        base_vertex: i32,
        base_instance: u32,
    },
    /// `drawPrimitives:indirectBuffer:indirectBufferOffset:`.
    DrawIndirect {
        primitive_type: sys::WMTPrimitiveType,
        args_buffer: &'a Buffer,
        args_offset: u64,
    },
    /// `drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:`.
    DrawIndexedIndirect {
        primitive_type: sys::WMTPrimitiveType,
        index_type: sys::WMTIndexType,
        index_buffer: &'a Buffer,
        index_buffer_offset: u64,
        args_buffer: &'a Buffer,
        args_offset: u64,
    },
    /// `drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`.
    DrawMesh {
        grid: [u64; 3],
        object_tg: [u64; 3],
        mesh_tg: [u64; 3],
    },
    /// `drawMeshThreadgroupsWithIndirectBuffer:...`.
    DrawMeshIndirect {
        args_buffer: &'a Buffer,
        args_offset: u64,
        object_tg: [u64; 3],
        mesh_tg: [u64; 3],
    },
    /// Render memory barrier (buffers + textures across all render stages).
    Barrier,
}

/// The C command records all start with the same header. Keep the records
/// inline so a whole pass needs one allocation, then link it in place.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union RenderCommand {
    header: sys::wmtcmd_base,
    pipeline: sys::wmtcmd_render_setpso,
    depth_stencil: sys::wmtcmd_render_setdepthstencilstate,
    rasterizer: sys::wmtcmd_render_setrasterizerstate,
    viewport: sys::wmtcmd_render_setviewport,
    scissor: sys::wmtcmd_render_setscissorrect,
    blend_color: sys::wmtcmd_render_setblendcolor,
    stencil_ref: sys::wmtcmd_render_setstencilref,
    buffer: sys::wmtcmd_render_setbuffer,
    buffer_offset: sys::wmtcmd_render_setbufferoffset,
    bytes: sys::wmtcmd_render_setbytes,
    texture: sys::wmtcmd_render_settexture,
    draw: sys::wmtcmd_render_draw,
    draw_indexed: sys::wmtcmd_render_draw_indexed,
    draw_indirect: sys::wmtcmd_render_draw_indirect,
    draw_indexed_indirect: sys::wmtcmd_render_draw_indexed_indirect,
    draw_mesh: sys::wmtcmd_render_draw_meshthreadgroups,
    draw_mesh_indirect: sys::wmtcmd_render_draw_meshthreadgroups_indirect,
    barrier: sys::wmtcmd_render_memory_barrier,
    fence: sys::wmtcmd_render_fence_op,
    resource: sys::wmtcmd_render_useresource,
}

// SAFETY: every variant starts with the C header (`wmtcmd_base`).
unsafe impl crate::pass::ChainRecord for RenderCommand {
    fn set_next(&mut self, next: *const Self) {
        // The header is at offset zero of every variant.
        self.header.next = sys::WMTMemoryPointer { ptr: next.cast_mut().cast() };
    }
}

fn null_next() -> sys::WMTMemoryPointer {
    sys::WMTMemoryPointer { ptr: core::ptr::null_mut() }
}

fn buffer_offset(type_: sys::WMTRenderCommandType, offset: u64, index: u8) -> RenderCommand {
    RenderCommand { buffer_offset: sys::wmtcmd_render_setbufferoffset { type_, reserved: [0; 3], next: null_next(), offset, index } }
}

/// One vertex attribute for `MTLVertexDescriptor`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct VertexAttr {
    pub attribute_index: u32,
    pub format: u32,
    pub offset: u32,
    pub buffer_index: u32,
}

/// One vertex buffer layout for `MTLVertexDescriptor`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct VertexLayout {
    pub buffer_index: u32,
    pub stride: u32,
    pub step_function: u32,
    pub step_rate: u32,
}

/// One color attachment of a [`RenderPipelineDesc`] (Metal enum values).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColorDesc {
    /// MTLPixelFormat; 0 = no attachment.
    pub pixel_format: u32,
    pub blending: bool,
    /// MTLBlendFactor / MTLBlendOperation values.
    pub src_rgb: u8,
    pub dst_rgb: u8,
    pub op_rgb: u8,
    pub src_alpha: u8,
    pub dst_alpha: u8,
    pub op_alpha: u8,
    /// MTLColorWriteMask bits.
    pub write_mask: u8,
}

/// A whole render pipeline description (Metal enum values throughout).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderPipelineDesc {
    pub colors: [ColorDesc; 8],
    /// MTLPixelFormat of the depth / stencil attachments; 0 = none.
    pub depth_format: u32,
    pub stencil_format: u32,
    pub sample_count: u8,
    pub alpha_to_coverage: bool,
    /// MTLPrimitiveTopologyClass; 0 = unspecified.
    pub topology_class: u32,
    /// Buffer mutability hints. Only the plain descriptor path carries them;
    /// `VM_NewRenderPipelineWithVertex` (vertex attributes) has no field.
    pub hints: crate::msc::RenderPipelineHints,
}

/// A mesh render pipeline description (Metal enum values throughout).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshPipelineDesc {
    pub colors: [ColorDesc; 8],
    pub depth_format: u32,
    pub stencil_format: u32,
    pub sample_count: u8,
    pub alpha_to_coverage: bool,
    pub payload_memory_length: u16,
    pub hints: crate::msc::RenderPipelineHints,
    /// `VICTORY_METAL_MESH_TG_CAP`: crosses beside the descriptor
    /// (`VM_NewMeshPipelineTgCap2`), never inside `WMTMeshRenderPipelineInfo`.
    /// Only `mesh_pipeline_desc_with_archive` reads it; the default asks nothing.
    pub tg_cap: crate::msc::MeshThreadgroupCaps,
}

fn eligible_archive<'a>(
    archive: Option<(&'a mut RenderBinaryArchive, u8)>,
    colors: &[ColorDesc; 8],
    fragment: bool,
) -> Option<&'a mut RenderBinaryArchive> {
    let (archive, outputs) = archive?;
    let live_colors = colors.iter().enumerate().fold(0, |mask, (slot, color)| {
        mask | (u8::from(color.pixel_format != 0 && color.write_mask != 0) << slot)
    });
    (fragment && render_archive_supported(Some(outputs & live_colors), false)).then_some(archive)
}

fn mesh_pipeline_info(desc: &MeshPipelineDesc) -> sys::WMTMeshRenderPipelineInfo {
    // SAFETY: all-zero is the default for the info struct.
    let mut info: sys::WMTMeshRenderPipelineInfo = unsafe { std::mem::zeroed() };
    for (out, c) in info.colors.iter_mut().zip(&desc.colors) {
        out.pixel_format = sys::WMTPixelFormat(c.pixel_format);
        out.blending_enabled = c.blending;
        out.src_rgb_blend_factor = sys::WMTBlendFactor(c.src_rgb);
        out.dst_rgb_blend_factor = sys::WMTBlendFactor(c.dst_rgb);
        out.rgb_blend_operation = sys::WMTBlendOperation(c.op_rgb);
        out.src_alpha_blend_factor = sys::WMTBlendFactor(c.src_alpha);
        out.dst_alpha_blend_factor = sys::WMTBlendFactor(c.dst_alpha);
        out.alpha_blend_operation = sys::WMTBlendOperation(c.op_alpha);
        out.write_mask = c.write_mask.into();
    }
    info.alpha_to_coverage_enabled = desc.alpha_to_coverage;
    info.rasterization_enabled = true;
    info.raster_sample_count = desc.sample_count.max(1);
    info.depth_pixel_format = sys::WMTPixelFormat(desc.depth_format);
    info.stencil_pixel_format = sys::WMTPixelFormat(desc.stencil_format);
    info.payload_memory_length = desc.payload_memory_length;
    info.mesh_tgsize_is_multiple_of_sgwidth = desc.hints.mesh_tgsize_is_multiple_of_sgwidth;
    info.object_tgsize_is_multiple_of_sgwidth = desc.hints.object_tgsize_is_multiple_of_sgwidth;
    info.immutable_object_buffers = desc.hints.immutable_buffers;
    info.immutable_mesh_buffers = desc.hints.immutable_buffers;
    info.immutable_fragment_buffers = desc.hints.immutable_buffers;
    info
}

fn mesh_archive_info(info: &mut sys::WMTMeshRenderPipelineInfo, attempt: RenderArchiveAttempt<'_>) {
    match attempt {
        RenderArchiveAttempt::Disabled => {}
        RenderArchiveAttempt::Lookup(handles) => {
            info.binary_archives_for_lookup = sys::WMTConstMemoryPointer { ptr: handles.as_ptr().cast() };
            info.num_binary_archives_for_lookup = handles.len() as u8;
            info.fail_on_binary_archive_miss = true;
        }
        RenderArchiveAttempt::Collect(handle) => info.binary_archive_for_serialization = handle,
    }
}

#[cfg(test)]
#[test]
fn mesh_archive_attempt_preserves_the_pipeline_descriptor() {
    let desc = MeshPipelineDesc {
        depth_format: sys::WMTPixelFormat::WMTPixelFormatDepth32Float.0,
        payload_memory_length: 2048,
        sample_count: 4,
        ..Default::default()
    };
    let info = mesh_pipeline_info(&desc);
    let handles = [12, 34];
    for attempt in [RenderArchiveAttempt::Lookup(&handles), RenderArchiveAttempt::Collect(56), RenderArchiveAttempt::Disabled] {
        let mut request = info;
        mesh_archive_info(&mut request, attempt);
        assert_eq!(request.depth_pixel_format.0, desc.depth_format);
        assert_eq!(request.payload_memory_length, desc.payload_memory_length);
        assert_eq!(request.raster_sample_count, desc.sample_count);
        assert!(!request.mesh_tgsize_is_multiple_of_sgwidth && !request.object_tgsize_is_multiple_of_sgwidth);
        assert_eq!((request.immutable_object_buffers, request.immutable_mesh_buffers, request.immutable_fragment_buffers), (0, 0, 0));
        match attempt {
            RenderArchiveAttempt::Lookup(_) => {
                assert_eq!(request.binary_archives_for_lookup.ptr, handles.as_ptr().cast());
                assert_eq!(request.num_binary_archives_for_lookup, 2);
                assert!(request.fail_on_binary_archive_miss);
                assert_eq!(request.binary_archive_for_serialization, 0);
            }
            RenderArchiveAttempt::Collect(_) => {
                assert!(request.binary_archives_for_lookup.ptr.is_null());
                assert_eq!(request.num_binary_archives_for_lookup, 0);
                assert!(!request.fail_on_binary_archive_miss);
                assert_eq!(request.binary_archive_for_serialization, 56);
            }
            RenderArchiveAttempt::Disabled => {
                assert!(request.binary_archives_for_lookup.ptr.is_null());
                assert_eq!(request.num_binary_archives_for_lookup, 0);
                assert!(!request.fail_on_binary_archive_miss);
                assert_eq!(request.binary_archive_for_serialization, 0);
            }
        }
    }
}

#[cfg(test)]
#[test]
fn mesh_pipeline_hints_reach_the_descriptor() {
    let hints = crate::msc::RenderPipelineHints::for_title(Some([64, 1, 1]), Some([16, 1, 1]), true);
    let info = mesh_pipeline_info(&MeshPipelineDesc { hints, ..Default::default() });
    assert!(info.mesh_tgsize_is_multiple_of_sgwidth);
    assert!(!info.object_tgsize_is_multiple_of_sgwidth);
    let bit = 1 << crate::msc::ARGUMENT_BUFFER_BIND_POINT;
    assert_eq!((info.immutable_object_buffers, info.immutable_mesh_buffers, info.immutable_fragment_buffers), (bit, bit, bit));
}

fn pipeline_function(lib: &Object, name: &str) -> Result<Object> {
    let c = std::ffi::CString::new(name).map_err(|_| Error("function name has a NUL".into()))?;
    // SAFETY: a live library; `newFunction` returns owned (+1).
    Object::adopt(unsafe { sys::MTLLibrary_newFunction(lib.handle(), c.as_ptr()) })
        .ok_or_else(|| Error(format!("no function {name:?} in the library")))
}

fn render_pso(handle: obj_handle_t, error: obj_handle_t, label: &str) -> Result<RenderPipeline> {
    let pso = Object::adopt(handle).ok_or_else(|| error_text(error, label))?;
    drop(Object::adopt(error));
    Ok(RenderPipeline(pso))
}

#[allow(non_snake_case)]
unsafe fn VM_NewRenderPipelineWithVertex(params: *mut RawRenderPsoParams) -> u64 {
    let f = sys::symbol(b"VM_NewRenderPipelineWithVertex\0");
    if f.is_null() {
        return 0;
    }
    // SAFETY: msc.h signature.
    unsafe { core::mem::transmute::<*const c_void, unsafe extern "C" fn(*mut RawRenderPsoParams) -> u64>(f)(params) }
}

impl Device {
    /// Creates a depth-stencil state.
    pub fn new_depth_stencil_state(&self, desc: &DepthStencilDesc) -> Result<DepthStencilState> {
        let _pool = Pool::new();
        let face = |s: &StencilOpDesc| sys::WMTStencilInfo {
            enabled: s.enabled,
            depth_stencil_pass_op: sys::WMTStencilOperation(s.depth_stencil_pass_op),
            stencil_fail_op: sys::WMTStencilOperation(s.stencil_fail_op),
            depth_fail_op: sys::WMTStencilOperation(s.depth_fail_op),
            stencil_compare_function: sys::WMTCompareFunction(s.compare_func),
            write_mask: s.write_mask,
            read_mask: s.read_mask,
        };
        let info = sys::WMTDepthStencilInfo {
            depth_compare_function: sys::WMTCompareFunction(desc.depth_compare),
            depth_write_enabled: desc.depth_write,
            front_stencil: face(&desc.front),
            back_stencil: face(&desc.back),
        };
        // SAFETY: info is valid for the call; returns owned (+1).
        let state = Object::adopt(unsafe { sys::MTLDevice_newDepthStencilState(self.handle(), &info) })
            .ok_or_else(|| Error("newDepthStencilState failed".into()))?;
        Ok(DepthStencilState(state))
    }

    /// Compiles MSL source into a library (for internal helper shaders like present blit).
    pub fn library_msl(&self, source: &str) -> Result<Object> {
        let _pool = Pool::new();
        let mut err = 0;
        // SAFETY: source is valid for its length.
        Object::adopt(unsafe {
            sys::MTLDevice_newLibraryWithSource(self.handle(), source.as_ptr().cast(), source.len() as u64, &mut err)
        })
        .ok_or_else(|| error_text(err, "newLibraryWithSource"))
    }

    /// A render pipeline from a vertex function of `vertex_library` and a
    /// fragment function of `fragment_library`.
    pub fn render_pipeline(
        &self,
        vertex_library: &Object,
        vertex_function: &str,
        fragment_library: &Object,
        fragment_function: &str,
        color_format: sys::WMTPixelFormat,
        sample_count: u8,
    ) -> Result<RenderPipeline> {
        let mut desc = RenderPipelineDesc::default();
        desc.colors[0] = ColorDesc {
            pixel_format: color_format.0,
            blending: false,
            src_rgb: 1,
            dst_rgb: 0,
            op_rgb: 0,
            src_alpha: 1,
            dst_alpha: 0,
            op_alpha: 0,
            write_mask: 0xf,
        };
        desc.sample_count = sample_count.max(1);
        desc.topology_class = sys::WMTPrimitiveTopologyClass::WMTPrimitiveTopologyClassTriangle.0;
        self.render_pipeline_desc((vertex_library, vertex_function), Some((fragment_library, fragment_function)), &desc)
    }

    /// A render pipeline from `desc`, a vertex function and, when given, a
    /// fragment function (depth-only pipelines have none).
    pub fn render_pipeline_desc(
        &self,
        vertex: (&Object, &str),
        fragment: Option<(&Object, &str)>,
        desc: &RenderPipelineDesc,
    ) -> Result<RenderPipeline> {
        self.render_pipeline_desc_with_vertex(vertex, fragment, desc, &[], &[])
    }

    /// A render pipeline with optional `MTLVertexDescriptor` attributes and layouts.
    pub fn render_pipeline_desc_with_vertex(
        &self,
        vertex: (&Object, &str),
        fragment: Option<(&Object, &str)>,
        desc: &RenderPipelineDesc,
        attrs: &[VertexAttr],
        layouts: &[VertexLayout],
    ) -> Result<RenderPipeline> {
        self.render_pipeline_desc_with_archive(vertex, fragment, desc, attrs, layouts, None)
            .map(|(pso, _)| pso)
    }

    /// A graphics pipeline with an optional binary archive and vertex layout.
    pub fn render_pipeline_desc_with_archive(
        &self,
        vertex: (&Object, &str),
        fragment: Option<(&Object, &str)>,
        desc: &RenderPipelineDesc,
        attrs: &[VertexAttr],
        layouts: &[VertexLayout],
        archive: Option<(&mut RenderBinaryArchive, u8)>,
    ) -> Result<(RenderPipeline, RenderArchiveStatus)> {
        let _pool = Pool::new();
        let vertex = pipeline_function(vertex.0, vertex.1)?;
        let fragment = match fragment {
            Some((lib, name)) => Some(pipeline_function(lib, name)?),
            None => None,
        };
        let archive = eligible_archive(archive, &desc.colors, fragment.is_some());
        if !attrs.is_empty() && !sys::symbol(b"VM_NewRenderPipelineWithVertex\0").is_null() {
            let mut raw = RawRenderPsoParams {
                device: self.handle(),
                vertex_function: vertex.handle(),
                fragment_function: fragment.as_ref().map_or(0, |f| f.handle()),
                colors: [RawColorAttachment::default(); 8],
                depth_pixel_format: desc.depth_format,
                stencil_pixel_format: desc.stencil_format,
                topology_class: desc.topology_class,
                sample_count: desc.sample_count.max(1),
                alpha_to_coverage: u8::from(desc.alpha_to_coverage),
                rasterization_enabled: 1,
                num_attrs: attrs.len().min(32) as u8,
                num_layouts: layouts.len().min(32) as u8,
                ..RawRenderPsoParams::default()
            };
            for (out, c) in raw.colors.iter_mut().zip(&desc.colors) {
                *out = RawColorAttachment {
                    pixel_format: c.pixel_format,
                    blending_enabled: u8::from(c.blending),
                    src_rgb: c.src_rgb,
                    dst_rgb: c.dst_rgb,
                    op_rgb: c.op_rgb,
                    src_alpha: c.src_alpha,
                    dst_alpha: c.dst_alpha,
                    op_alpha: c.op_alpha,
                    write_mask: c.write_mask,
                };
            }
            for (out, a) in raw.attrs.iter_mut().zip(attrs) {
                *out = RawVertexAttr {
                    attribute_index: a.attribute_index,
                    format: a.format,
                    offset: a.offset,
                    buffer_index: a.buffer_index,
                };
            }
            for (out, l) in raw.layouts.iter_mut().zip(layouts) {
                *out = RawVertexLayout {
                    buffer_index: l.buffer_index,
                    stride: l.stride,
                    step_function: l.step_function,
                    step_rate: l.step_rate.max(1),
                };
            }
            return RenderArchiveAttempt::compile(self, archive, |attempt| {
                match attempt {
                    RenderArchiveAttempt::Disabled => raw.set_archive(0, 0, &[]),
                    RenderArchiveAttempt::Lookup(handles) => raw.set_archive(ARCHIVE_LOOKUP, 0, handles),
                    RenderArchiveAttempt::Collect(handle) => raw.set_archive(ARCHIVE_COLLECT, handle, &[]),
                }
                // SAFETY: raw is aligned and all referenced functions, archives
                // and the handle slice live until the synchronous call returns.
                let handle = unsafe { VM_NewRenderPipelineWithVertex(&mut raw) };
                let pso = render_pso(handle, raw.ret_error, "newRenderPipelineState(vertex)")?;
                Ok((pso, matches!(raw.archive_mode, ARCHIVE_HIT | ARCHIVE_ADDED)))
            });
        }

        // SAFETY: all-zero is the default for the info struct.
        let mut info: sys::WMTRenderPipelineInfo = unsafe { std::mem::zeroed() };
        for (out, c) in info.colors.iter_mut().zip(&desc.colors) {
            out.pixel_format = sys::WMTPixelFormat(c.pixel_format);
            out.blending_enabled = c.blending;
            out.src_rgb_blend_factor = sys::WMTBlendFactor(c.src_rgb);
            out.dst_rgb_blend_factor = sys::WMTBlendFactor(c.dst_rgb);
            out.rgb_blend_operation = sys::WMTBlendOperation(c.op_rgb);
            out.src_alpha_blend_factor = sys::WMTBlendFactor(c.src_alpha);
            out.dst_alpha_blend_factor = sys::WMTBlendFactor(c.dst_alpha);
            out.alpha_blend_operation = sys::WMTBlendOperation(c.op_alpha);
            out.write_mask = c.write_mask.into();
        }
        info.alpha_to_coverage_enabled = desc.alpha_to_coverage;
        info.rasterization_enabled = true;
        info.raster_sample_count = desc.sample_count.max(1);
        info.depth_pixel_format = sys::WMTPixelFormat(desc.depth_format);
        info.stencil_pixel_format = sys::WMTPixelFormat(desc.stencil_format);
        info.vertex_function = vertex.handle();
        info.fragment_function = fragment.as_ref().map_or(0, |f| f.handle());
        info.input_primitive_topology = sys::WMTPrimitiveTopologyClass(desc.topology_class);
        info.max_tessellation_factor = 64;
        info.immutable_vertex_buffers = desc.hints.immutable_buffers;
        info.immutable_fragment_buffers = desc.hints.immutable_buffers;
        RenderArchiveAttempt::compile(self, archive, |attempt| {
            let mut info = info;
            match attempt {
                RenderArchiveAttempt::Disabled => {}
                RenderArchiveAttempt::Lookup(handles) => {
                    info.binary_archives_for_lookup = sys::WMTConstMemoryPointer { ptr: handles.as_ptr().cast() };
                    info.num_binary_archives_for_lookup = handles.len() as u8;
                    info.fail_on_binary_archive_miss = true;
                }
                RenderArchiveAttempt::Collect(handle) => info.binary_archive_for_serialization = handle,
            }
            let mut err = 0;
            // SAFETY: info and any handles it points to are live for the call.
            let handle = unsafe { sys::MTLDevice_newRenderPipelineState(self.handle(), &info, &mut err) };
            let pso = render_pso(handle, err, "newRenderPipelineState")?;
            Ok((pso, err == 0 && !matches!(attempt, RenderArchiveAttempt::Disabled)))
        })
    }

    /// A mesh render pipeline from a mesh function and optional object & fragment functions.
    pub fn mesh_pipeline_desc(
        &self,
        object: Option<(&Object, &str)>,
        mesh: (&Object, &str),
        fragment: Option<(&Object, &str)>,
        desc: &MeshPipelineDesc,
    ) -> Result<RenderPipeline> {
        self.mesh_pipeline_desc_with_archive(object, mesh, fragment, desc, None)
            .map(|(pso, _)| pso)
    }

    /// A mesh pipeline with an optional binary archive (macOS 15 and newer).
    pub fn mesh_pipeline_desc_with_archive(
        &self,
        object: Option<(&Object, &str)>,
        mesh: (&Object, &str),
        fragment: Option<(&Object, &str)>,
        desc: &MeshPipelineDesc,
        archive: Option<(&mut RenderBinaryArchive, u8)>,
    ) -> Result<(RenderPipeline, RenderArchiveStatus)> {
        let _pool = Pool::new();
        let object = match object {
            Some((lib, name)) => Some(pipeline_function(lib, name)?),
            None => None,
        };
        let mesh = pipeline_function(mesh.0, mesh.1)?;
        let fragment = match fragment {
            Some((lib, name)) => Some(pipeline_function(lib, name)?),
            None => None,
        };
        let mut info = mesh_pipeline_info(desc);
        info.object_function = object.as_ref().map_or(0, |f| f.handle());
        info.mesh_function = mesh.handle();
        info.fragment_function = fragment.as_ref().map_or(0, |f| f.handle());
        let archive = eligible_archive(archive, &desc.colors, fragment.is_some());
        // Asked with the caps until the bridge or Metal says the pipeline must go without
        // (`capped_attempt`: a capped build error is retried once without them).
        let capped = std::cell::Cell::new(desc.tg_cap.any());
        RenderArchiveAttempt::compile(self, archive, |attempt| {
            let mut info = info;
            mesh_archive_info(&mut info, attempt);
            let made = |handle: obj_handle_t, err: obj_handle_t| -> Result<(RenderPipeline, bool)> {
                let pso = render_pso(handle, err, "newMeshRenderPipelineState")?;
                Ok((pso, err == 0 && !matches!(attempt, RenderArchiveAttempt::Disabled)))
            };
            crate::archive::capped_attempt(
                &capped,
                matches!(attempt, RenderArchiveAttempt::Lookup(_)),
                || crate::new_capped_mesh_pipeline(self, &info, desc.tg_cap).map(|(handle, err)| made(handle, err)),
                |why| {
                    // With the lever on, the pipeline made without the caps must still hold
                    // the threads every draw dispatches; off, selector 35 as before.
                    let checked = if desc.tg_cap.any() {
                        crate::new_checked_mesh_pipeline(self, &info, desc.tg_cap)
                    } else {
                        None
                    };
                    let pipeline = match checked {
                        Some(made_checked) => made_checked.and_then(|(handle, err)| made(handle, err)),
                        None => {
                            let mut err = 0;
                            // SAFETY: info and any handles it points to are live for the call.
                            let handle =
                                unsafe { sys::MTLDevice_newMeshRenderPipelineState(self.handle(), &info, &mut err) };
                            made(handle, err)
                        }
                    };
                    if why == crate::archive::Uncapped::Rejected && pipeline.is_ok() {
                        crate::msc::MESH_TG_CAP_COUNTS.fallback();
                        tracing::warn!(
                            caps = ?desc.tg_cap,
                            "Metal rejected a capped mesh pipeline descriptor; made without the caps"
                        );
                    }
                    pipeline
                },
            )
        })
    }

    /// Link MSC's specialized object/mesh functions and the object-stage vertex fetch helper.
    #[allow(clippy::too_many_arguments)]
    pub fn geometry_pipeline(
        &self,
        vertex: (&Object, &str),
        geometry: (&Object, &str),
        stage_in: &Object,
        fragment: Option<(&Object, &str)>,
        desc: &MeshPipelineDesc,
        config: crate::msc::GeometryConfig,
        archive: Option<&mut RenderBinaryArchive>,
    ) -> Result<(RenderPipeline, RenderArchiveStatus)> {
        let _pool = Pool::new();
        let fragment = fragment.map(|(lib, name)| pipeline_function(lib, name)).transpose()?;
        let name = |s| std::ffi::CString::new(s).map_err(|_| Error("function name has a NUL".into()));
        let vertex_name = name(vertex.1)?;
        let geometry_name = name(geometry.1)?;
        let functions = sys::WMTGeometryFunctions {
            vertex_library: vertex.0.handle(),
            geometry_library: geometry.0.handle(),
            stage_in_library: stage_in.handle(),
            vertex_name: sys::WMTConstMemoryPointer { ptr: vertex_name.as_ptr().cast() },
            geometry_name: sys::WMTConstMemoryPointer { ptr: geometry_name.as_ptr().cast() },
            vertex_output_size: config.vertex_output_size,
        };
        let mut info = mesh_pipeline_info(desc);
        info.fragment_function = fragment.as_ref().map_or(0, |f| f.handle());
        let build = |attempt: RenderArchiveAttempt<'_>| {
            let mut info = info;
            mesh_archive_info(&mut info, attempt);
            let mut error = 0;
            // SAFETY: descriptors, libraries, C strings and archive handles live through the call.
            let handle = unsafe { sys::VM_NewGeometryPipeline(self.handle(), &info, &functions, &mut error) }?;
            let pso = render_pso(handle, error, "VM_NewGeometryPipeline")?;
            Ok((pso, error == 0 && !matches!(attempt, RenderArchiveAttempt::Disabled)))
        };
        RenderArchiveAttempt::compile(self, archive, |attempt| {
            let result = build(attempt);
            if matches!(attempt, RenderArchiveAttempt::Collect(_)) && result.is_err() {
                return build(RenderArchiveAttempt::Disabled);
            }
            result
        })
    }
}

impl CommandBuffer {
    /// Opens a render pass for `attachments`, encodes `steps`, and ends the
    /// pass. The command buffer is not committed here.
    pub fn render_pass(
        &self,
        attachments: &[ColorAttachment<'_>],
        width: u32,
        height: u32,
        steps: &[Render<'_>],
    ) -> Result<()> {
        let desc = RenderPassDesc {
            colors: attachments
                .iter()
                .map(|a| {
                    Some(RenderPassColor {
                        texture: a.texture.handle(),
                        level: 0,
                        slice: 0,
                        load_action: a.load_action,
                        store_action: a.store_action,
                        clear: a.clear,
                    })
                })
                .collect(),
            depth: None,
            stencil: None,
            width,
            height,
            sample_count: 1,
        };
        self.render_pass_desc(&desc, steps)
    }

    /// Opens a render pass from a full [`RenderPassDesc`] (colors + depth + stencil),
    /// encodes `steps`, and ends the pass.
    pub fn render_pass_desc(&self, desc: &RenderPassDesc, steps: &[Render<'_>]) -> Result<()> {
        self.render_pass_desc_labeled(desc, steps, None)
    }

    pub fn render_pass_desc_labeled(&self, desc: &RenderPassDesc, steps: &[Render<'_>], label: Option<&str>) -> Result<()> {
        self.render_pass_resolving_labeled(desc, &[], steps, label)
    }

    /// [`Self::render_pass_desc_labeled`], with color attachments that
    /// resolve into `resolves` at the end of the pass: their store actions
    /// must be a multisample resolve.
    pub fn render_pass_resolving_labeled(
        &self,
        desc: &RenderPassDesc,
        resolves: &[ColorResolve],
        steps: &[Render<'_>],
        label: Option<&str>,
    ) -> Result<()> {
        self.render_pass_waiting(desc, resolves, steps, label, RenderWait::AllStages)
    }

    /// [`Self::render_pass_resolving_labeled`] whose fence waits block `wait`.
    pub(crate) fn render_pass_waiting(
        &self,
        desc: &RenderPassDesc,
        resolves: &[ColorResolve],
        steps: &[Render<'_>],
        label: Option<&str>,
        wait: RenderWait,
    ) -> Result<()> {
        let mut pass = pass_info(desc, resolves);
        let (waits, update) = self.next_fence_set();
        // Link once all commands are in the vector and their addresses are stable.
        let mut chain = Vec::new();
        build_render_chain(&mut chain, steps, waits.into_iter().take_while(|w| *w != 0), update, wait, None);
        let head: *const sys::wmtcmd_base = crate::pass::link_chain(&mut chain).cast();
        let info = std::ptr::from_mut(&mut pass) as u64;
        self.encode_pass(crate::pass::PassKind::Render, info, head, label, |encoder| {
            if !head.is_null() {
                // SAFETY: the chain is well formed and lives until the call returns.
                unsafe { sys::MTLRenderCommandEncoder_encodeCommands(encoder, head) };
            }
        })
    }
}

impl<'a> crate::PassBatch<'_, 'a> {
    /// A render pass ([`CommandBuffer::render_pass_desc_labeled`]).
    pub fn render(&mut self, desc: &RenderPassDesc, steps: &[Render<'a>], label: Option<&str>) {
        self.render_resolving(desc, &[], steps, label);
    }

    /// A render pass whose color attachments resolve into `resolves`
    /// ([`CommandBuffer::render_pass_resolving_labeled`]).
    pub fn render_resolving(&mut self, desc: &RenderPassDesc, resolves: &[ColorResolve], steps: &[Render<'a>], label: Option<&str>) {
        self.render_waiting(desc, resolves, steps, label, RenderWait::AllStages);
    }

    /// [`Self::render_resolving`] whose fence waits block `wait`.
    pub fn render_waiting(&mut self, desc: &RenderPassDesc, resolves: &[ColorResolve], steps: &[Render<'a>], label: Option<&str>, wait: RenderWait) {
        if !self.queue.batching() {
            if self.queue.target().render_pass_waiting(desc, resolves, steps, label, wait).is_err() {
                self.queue.note_failure();
            }
            return;
        }
        let info = self.queue.arena().push_value(pass_info(desc, resolves)) as u64;
        let (waits, update) = self.queue.queue_encoder();
        build_render_chain(&mut self.render, steps, waits.into_iter().take_while(|w| *w != 0), update, wait, Some(self.queue.arena()));
        self.queue.push_pass(crate::pass::OpKind::Render, 0, info, &self.render, label);
    }
}

#[cfg(test)]
#[test]
fn attachmentless_pass_sends_its_raster_grid_to_metal() {
    for samples in [1, 4] {
        let desc = RenderPassDesc { width: 832, height: 448, sample_count: samples, ..Default::default() };
        let info = pass_info(&desc, &[]);
        assert!(info.colors.iter().all(|slot| slot.texture == 0 && slot.resolve_texture == 0));
        assert_eq!((info.depth.texture, info.stencil.texture), (0, 0));
        assert_eq!((info.render_target_width, info.render_target_height, info.default_raster_sample_count), (832, 448, samples));
    }
}

/// The `WMTRenderPassInfo` of `desc`, its colors resolving into `resolves`.
fn pass_info(desc: &RenderPassDesc, resolves: &[ColorResolve]) -> sys::WMTRenderPassInfo {
    // SAFETY: all-zero pass descriptor; fields set below.
    let mut pass: sys::WMTRenderPassInfo = unsafe { std::mem::zeroed() };
    pass.default_raster_sample_count = desc.sample_count.max(1);
    pass.render_target_width = desc.width;
    pass.render_target_height = desc.height;
    for (i, a) in desc.colors.iter().take(8).enumerate() {
        if let Some(a) = a {
            pass.colors[i].texture = a.texture;
            pass.colors[i].level = a.level;
            pass.colors[i].slice = a.slice;
            pass.colors[i].load_action = a.load_action;
            pass.colors[i].store_action = a.store_action;
            pass.colors[i].clear_color = sys::WMTClearColor {
                r: a.clear[0],
                g: a.clear[1],
                b: a.clear[2],
                a: a.clear[3],
            };
        }
    }
    for resolve in resolves.iter().filter(|resolve| resolve.slot < 8) {
        let color = &mut pass.colors[resolve.slot];
        color.resolve_texture = resolve.texture;
        color.resolve_level = resolve.level;
        color.resolve_slice = resolve.slice;
    }
    if let Some(d) = desc.depth {
        pass.depth.texture = d.texture;
        pass.depth.level = d.level;
        pass.depth.slice = d.slice;
        pass.depth.load_action = d.load_action;
        pass.depth.store_action = d.store_action;
        pass.depth.clear_depth = d.clear_depth;
    }
    if let Some(s) = desc.stencil {
        pass.stencil.texture = s.texture;
        pass.stencil.level = s.level;
        pass.stencil.slice = s.slice;
        pass.stencil.load_action = s.load_action;
        pass.stencil.store_action = s.store_action;
        pass.stencil.clear_stencil = s.clear_stencil;
    }
    pass
}

/// The render chain of a pass: the fence wait first, the steps, the fence
/// update last (the native stand-in relies on that order). The waits block
/// `wait`. With `arena` the `FragmentBytes` payloads are copied there; else
/// the chain points at them.
fn build_render_chain(
    chain: &mut Vec<RenderCommand>,
    steps: &[Render<'_>],
    waits: impl Iterator<Item = obj_handle_t>,
    update: Option<obj_handle_t>,
    wait: RenderWait,
    mut arena: Option<&mut crate::pass::ByteArena>,
) {
    chain.clear();
    chain.reserve(steps.len() + 1 + usize::from(update.is_some()));
    for fence in waits {
        chain.push(RenderCommand { fence: crate::events::render_fence(fence, false, wait) });
    }
    for step in steps {
        chain.push(match *step {
            Render::Pipeline { pipeline } => RenderCommand { pipeline: sys::wmtcmd_render_setpso {
                type_: sys::WMTRenderCommandType::WMTRenderCommandSetPSO,
                reserved: [0; 3],
                next: null_next(),
                pso: pipeline.handle(),
            } },
            Render::DepthStencil { state } => RenderCommand { depth_stencil: sys::wmtcmd_render_setdepthstencilstate {
                type_: sys::WMTRenderCommandType::WMTRenderCommandSetDepthStencilState,
                reserved: [0; 3],
                next: null_next(),
                depth_stencil_state: state.handle(),
            } },
            Render::Rasterizer { fill_mode, cull_mode, depth_clip_mode, winding, depth_bias, slope_scale, depth_bias_clamp } => {
                RenderCommand { rasterizer: sys::wmtcmd_render_setrasterizerstate {
                    type_: sys::WMTRenderCommandType::WMTRenderCommandSetRasterizerState,
                    reserved: [0; 3],
                    next: null_next(),
                    fill_mode,
                    cull_mode,
                    depth_clip_mode,
                    winding,
                    depth_bias,
                    scole_scale: slope_scale,
                    depth_bias_clamp,
                } }
            }
            Render::Viewport(viewport) => RenderCommand { viewport: sys::wmtcmd_render_setviewport {
                type_: sys::WMTRenderCommandType::WMTRenderCommandSetViewport,
                reserved: [0; 3],
                next: null_next(),
                viewport,
            } },
            Render::Scissor(scissor_rect) => RenderCommand { scissor: sys::wmtcmd_render_setscissorrect {
                type_: sys::WMTRenderCommandType::WMTRenderCommandSetScissorRect,
                reserved: [0; 3],
                next: null_next(),
                scissor_rect,
            } },
            Render::BlendFactor(c) => RenderCommand { blend_color: sys::wmtcmd_render_setblendcolor {
                type_: sys::WMTRenderCommandType::WMTRenderCommandSetBlendFactor,
                reserved: [0; 3],
                next: null_next(),
                red: c[0],
                green: c[1],
                blue: c[2],
                alpha: c[3],
                stencil_ref: 0,
            } },
            Render::StencilRef(stencil_ref) => RenderCommand { stencil_ref: sys::wmtcmd_render_setstencilref {
                type_: sys::WMTRenderCommandType::WMTRenderCommandSetStencilRef,
                reserved: [0; 3],
                next: null_next(),
                stencil_ref,
            } },
            Render::VertexBuffer { buffer, offset, index } => RenderCommand { buffer: sys::wmtcmd_render_setbuffer {
                type_: sys::WMTRenderCommandType::WMTRenderCommandSetVertexBuffer,
                reserved: [0; 3],
                next: null_next(),
                buffer: buffer.handle(),
                offset,
                index,
            } },
            Render::FragmentBuffer { buffer, offset, index } => RenderCommand { buffer: sys::wmtcmd_render_setbuffer {
                type_: sys::WMTRenderCommandType::WMTRenderCommandSetFragmentBuffer,
                reserved: [0; 3],
                next: null_next(),
                buffer: buffer.handle(),
                offset,
                index,
            } },
            Render::MeshBuffer { buffer, offset, index } => RenderCommand { buffer: sys::wmtcmd_render_setbuffer {
                type_: sys::WMTRenderCommandType::WMTRenderCommandSetMeshBuffer,
                reserved: [0; 3],
                next: null_next(),
                buffer: buffer.handle(),
                offset,
                index,
            } },
            Render::ObjectBuffer { buffer, offset, index } => RenderCommand { buffer: sys::wmtcmd_render_setbuffer {
                type_: sys::WMTRenderCommandType::WMTRenderCommandSetObjectBuffer,
                reserved: [0; 3],
                next: null_next(),
                buffer: buffer.handle(),
                offset,
                index,
            } },
            Render::VertexBufferOffset { offset, index } => buffer_offset(sys::WMTRenderCommandType::WMTRenderCommandSetVertexBufferOffset, offset, index),
            Render::FragmentBufferOffset { offset, index } => buffer_offset(sys::WMTRenderCommandType::WMTRenderCommandSetFragmentBufferOffset, offset, index),
            Render::MeshBufferOffset { offset, index } => buffer_offset(sys::WMTRenderCommandType::WMTRenderCommandSetMeshBufferOffset, offset, index),
            Render::ObjectBufferOffset { offset, index } => buffer_offset(sys::WMTRenderCommandType::WMTRenderCommandSetObjectBufferOffset, offset, index),
            Render::FragmentBytes { bytes, index } => RenderCommand { bytes: sys::wmtcmd_render_setbytes {
                type_: sys::WMTRenderCommandType::WMTRenderCommandSetFragmentBytes,
                reserved: [0; 3],
                next: null_next(),
                bytes: sys::WMTMemoryPointer {
                    ptr: arena.as_deref_mut().map_or(bytes.as_ptr(), |arena| arena.push_bytes(bytes)) as *mut c_void,
                },
                length: bytes.len() as u64,
                index,
            } },
            Render::FragmentTexture { texture, index } => RenderCommand { texture: sys::wmtcmd_render_settexture {
                type_: sys::WMTRenderCommandType::WMTRenderCommandSetFragmentTexture,
                reserved: [0; 3],
                next: null_next(),
                texture: texture.handle(),
                index,
            } },
            Render::FragmentTextureHandle { handle, index } => RenderCommand { texture: sys::wmtcmd_render_settexture {
                type_: sys::WMTRenderCommandType::WMTRenderCommandSetFragmentTexture,
                reserved: [0; 3],
                next: null_next(),
                texture: handle,
                index,
            } },
            Render::Draw { primitive_type, vertex_start, vertex_count, instance_count, base_instance } => {
                RenderCommand { draw: sys::wmtcmd_render_draw {
                    type_: sys::WMTRenderCommandType::WMTRenderCommandDraw,
                    reserved: [0; 3],
                    next: null_next(),
                    primitive_type,
                    vertex_start,
                    vertex_count,
                    instance_count,
                    base_instance,
                } }
            }
            Render::DrawIndexed {
                primitive_type,
                index_type,
                index_count,
                index_buffer,
                index_buffer_offset,
                instance_count,
                base_vertex,
                base_instance,
            } => RenderCommand { draw_indexed: sys::wmtcmd_render_draw_indexed {
                type_: sys::WMTRenderCommandType::WMTRenderCommandDrawIndexed,
                reserved: [0; 3],
                next: null_next(),
                primitive_type,
                index_type,
                index_count,
                index_buffer: index_buffer.handle(),
                index_buffer_offset,
                instance_count,
                base_vertex,
                base_instance,
            } },
            Render::DrawIndirect { primitive_type, args_buffer, args_offset } => {
                RenderCommand { draw_indirect: sys::wmtcmd_render_draw_indirect {
                    type_: sys::WMTRenderCommandType::WMTRenderCommandDrawIndirect,
                    reserved: [0; 3],
                    next: null_next(),
                    primitive_type,
                    indirect_args_buffer: args_buffer.handle(),
                    indirect_args_offset: args_offset,
                } }
            }
            Render::DrawIndexedIndirect {
                primitive_type,
                index_type,
                index_buffer,
                index_buffer_offset,
                args_buffer,
                args_offset,
            } => RenderCommand { draw_indexed_indirect: sys::wmtcmd_render_draw_indexed_indirect {
                type_: sys::WMTRenderCommandType::WMTRenderCommandDrawIndexedIndirect,
                reserved: [0; 3],
                next: null_next(),
                primitive_type,
                index_type,
                index_buffer: index_buffer.handle(),
                index_buffer_offset,
                indirect_args_buffer: args_buffer.handle(),
                indirect_args_offset: args_offset,
            } },
            Render::DrawMesh { grid, object_tg, mesh_tg } => {
                RenderCommand { draw_mesh: sys::wmtcmd_render_draw_meshthreadgroups {
                    type_: sys::WMTRenderCommandType::WMTRenderCommandDrawMeshThreadgroups,
                    reserved: [0; 3],
                    next: null_next(),
                    threadgroup_per_grid: sys::WMTSize { width: grid[0], height: grid[1], depth: grid[2] },
                    object_threadgroup_size: sys::WMTSize { width: object_tg[0], height: object_tg[1], depth: object_tg[2] },
                    mesh_threadgroup_size: sys::WMTSize { width: mesh_tg[0], height: mesh_tg[1], depth: mesh_tg[2] },
                } }
            }
            Render::DrawMeshIndirect { args_buffer, args_offset, object_tg, mesh_tg } => {
                RenderCommand { draw_mesh_indirect: sys::wmtcmd_render_draw_meshthreadgroups_indirect {
                    type_: sys::WMTRenderCommandType::WMTRenderCommandDrawMeshThreadgroupsIndirect,
                    reserved: [0; 3],
                    next: null_next(),
                    indirect_args_buffer: args_buffer.handle(),
                    indirect_args_offset: args_offset,
                    object_threadgroup_size: sys::WMTSize { width: object_tg[0], height: object_tg[1], depth: object_tg[2] },
                    mesh_threadgroup_size: sys::WMTSize { width: mesh_tg[0], height: mesh_tg[1], depth: mesh_tg[2] },
                } }
            }
            Render::UseBuffer { buffer, stages } => RenderCommand { resource: sys::wmtcmd_render_useresource {
                type_: sys::WMTRenderCommandType::WMTRenderCommandUseResource,
                reserved: [0; 3],
                next: sys::WMTMemoryPointer { ptr: std::ptr::null_mut() },
                resource: buffer.handle(),
                usage: sys::WMTResourceUsage::WMTResourceUsageRead,
                stages,
            } },
            Render::Barrier => RenderCommand { barrier: sys::wmtcmd_render_memory_barrier {
                type_: sys::WMTRenderCommandType::WMTRenderCommandMemoryBarrier,
                reserved: [0; 3],
                next: null_next(),
                scope: sys::WMTBarrierScope(1 | 2),
                stages_before: sys::WMTRenderStages(1 | 2 | 8 | 16),
                stages_after: sys::WMTRenderStages(1 | 2 | 8 | 16),
            } },
        });
    }
    if let Some(update) = update {
        chain.push(RenderCommand { fence: crate::events::render_fence(update, true, RenderWait::AllStages) });
    }
}
