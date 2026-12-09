use super::*;
use std::collections::HashMap;
use std::sync::LazyLock;
use victory_metal::indirect::IndirectIndex;
use victory_metal::msc::geometry_cache::{mesh_key, object_key};
use victory_shader::emit::HostShader;

use crate::backend::{metal::msc_cache_dir, rectangle_gs};
use crate::rectangle_cache::{MESH, OBJECT};

pub(super) fn warn_fallback(shaders: &[Arc<Shader>], error: &str) {
    type Failure = (String, Option<String>, String);
    static FAILURES: LazyLock<Mutex<HashMap<Failure, u64>>> = LazyLock::new(Mutex::default);
    let hash = |stage| {
        shaders
            .iter()
            .find(|shader| shader.stage == stage)
            .map(|s| s.hash.as_str())
    };
    let primary = hash("mesh").or_else(|| hash("vertex")).unwrap_or("none");
    let pixel = hash("pixel");
    let count = {
        let mut failures = FAILURES.lock().unwrap_or_else(|e| e.into_inner());
        let count = failures
            .entry((primary.into(), pixel.map(str::to_owned), error.into()))
            .or_default();
        *count = count.saturating_add(1);
        *count
    };
    if count.is_power_of_two() {
        tracing::warn!(
            primary_hash = primary, pixel_hash = pixel.unwrap_or("none"), %error, count,
            "Metal rectangle pipeline failed, retrying with triangles"
        );
    }
}

impl MetalDrawCall {
    pub(super) fn geometry_draw(&self, config: msc::GeometryConfig) -> Option<msc::GeometryDraw> {
        match self {
            Self::Draw {
                vertex_start,
                vertex_count,
                instance_count,
                base_instance,
                ..
            } => config.draw(
                *vertex_count as u32,
                *instance_count,
                *vertex_start as u32,
                *base_instance,
                None,
            ),
            Self::DrawIndexed {
                index_type,
                index_count,
                index_buffer,
                index_buffer_offset,
                instance_count,
                base_vertex,
                base_instance,
                ..
            } => {
                // The index view already starts at the first requested index.
                let address = index_buffer.gpu_address + index_buffer_offset;
                config.draw(
                    *index_count as u32,
                    *instance_count,
                    0,
                    *base_instance,
                    Some((index_type.0, address, *base_vertex)),
                )
            }
            _ => None,
        }
    }

    pub(super) fn indirect_args(&self) -> Option<&MetalIndirectArgs> {
        match self {
            Self::DrawIndirect { args, .. } | Self::DrawIndexedIndirect { args, .. } | Self::DrawExpandedIndirect { args, .. } => Some(args),
            _ => None,
        }
    }

    fn index_buffer(&self) -> Option<&Buffer> {
        match self {
            Self::DrawIndexed { index_buffer, .. }
            | Self::DrawIndexedIndirect { index_buffer, .. } => Some(index_buffer),
            _ => None,
        }
    }

    pub(super) fn translated_source(
        &self,
        geometry: Option<msc::GeometryConfig>,
    ) -> Option<IndirectSource<'_>> {
        if let Self::DrawMeshIndirect { args } = self {
            return Some(args.source(IndirectKind::DrawMesh));
        }
        if let Self::DrawExpandedIndirect { expanded, args } = self {
            let capacity = u32::try_from(expanded.indices.len()).ok()?;
            return Some(args.source(IndirectKind::Expanded { capacity, strip: expanded.strip, indexed: expanded.indexed }));
        }
        let args = self.indirect_args()?;
        if geometry.is_none() && args.count.is_none() && args.max_count == 1 {
            return None;
        }
        let index = match self {
            Self::DrawIndexedIndirect {
                index_type,
                index_buffer,
                index_buffer_offset,
                index_capacity,
                ..
            } => Some(IndirectIndex {
                index_type: index_type.0,
                gpu_address: index_buffer.gpu_address + index_buffer_offset,
                capacity: *index_capacity,
            }),
            _ => None,
        };
        let kind = match (geometry, index) {
            (Some(config), None) => IndirectKind::Rectangles(config),
            (Some(config), Some(index)) => IndirectKind::IndexedRectangles(config, index),
            (None, Some(index)) => IndirectKind::DrawIndexed(index),
            (None, None) => IndirectKind::Draw,
        };
        Some(args.source(kind))
    }

    pub(super) fn indirect_draw<'a>(
        &'a self,
        args_buffer: &'a Buffer,
        args_offset: u64,
    ) -> Render<'a> {
        match self {
            Self::DrawIndirect { primitive_type, .. } => Render::DrawIndirect {
                primitive_type: *primitive_type,
                args_buffer,
                args_offset,
            },
            Self::DrawIndexedIndirect {
                primitive_type,
                index_type,
                index_buffer,
                index_buffer_offset,
                ..
            } => Render::DrawIndexedIndirect {
                primitive_type: *primitive_type,
                index_type: *index_type,
                index_buffer,
                index_buffer_offset: *index_buffer_offset,
                args_buffer,
                args_offset,
            },
            _ => unreachable!("indirect vertex draw"),
        }
    }
}

pub(super) struct RectangleBindings {
    pub(super) vertex_table: u64,
    pub(super) zero_tlab: u64,
    pub(super) direct: Option<(msc::GeometryDraw, u64, u64)>,
}

impl RectangleBindings {
    pub(super) fn from_staged(
        vertex_table: u64,
        zero_tlab: u64,
        direct: Option<(msc::GeometryDraw, u64, u64)>,
    ) -> Self {
        Self { vertex_table, zero_tlab, direct }
    }
    pub(super) fn stage(
        draw: &MetalDrawCmd,
        push_bytes: &mut impl FnMut(&[u8]) -> Option<u64>,
    ) -> Option<Self> {
        let config = draw.pso.geometry?;
        let vertex_table = push_bytes(draw.geometry_vertices.as_deref()?)?;
        let zero_tlab = push_bytes(&[0; 16])?;
        let direct = draw
            .call
            .geometry_draw(config)
            .and_then(|draw| Some((draw, push_bytes(&draw.args)?, push_bytes(&draw.info)?)));
        Some(Self {
            vertex_table,
            zero_tlab,
            direct,
        })
    }

    /// Pushes the draw's bindings and mesh draws onto `steps`. Whether it
    /// emitted a draw: nothing is pushed for a draw with no whole triangle
    /// (a 2-vertex rectangle) or no indirect record ([`emits_draw`]).
    pub(super) fn encode<'a>(
        &self,
        draw: &'a MetalDrawCmd,
        data: &'a Buffer,
        top: Option<u64>,
        batch: Option<&'a IndirectBatch<'a>>,
        steps: &mut Vec<Render<'a>>,
    ) -> bool {
        let Some(config) = draw.pso.geometry else {
            return false;
        };
        let Some(stride) = config.object_vertex_stride() else {
            return false;
        };
        if !emits_draw(self.direct.is_some(), batch.map(|batch| batch.records().count())) {
            return false;
        }
        let object_tg = [u64::from(stride), 1, 1];
        let mesh_tg = [u64::from(config.max_input_primitives), 1, 1];
        let object = sys::WMTRenderStages::WMTRenderStageObject;
        let mesh = sys::WMTRenderStages::WMTRenderStageMesh;
        if let Some(buffer) = &draw.heap {
            steps.push(Render::ObjectBuffer {
                buffer,
                offset: 0,
                index: msc::DESCRIPTOR_HEAP_BIND_POINT,
            });
        }
        if let Some(buffer) = &draw.sampler_heap {
            steps.push(Render::ObjectBuffer {
                buffer,
                offset: 0,
                index: msc::SAMPLER_HEAP_BIND_POINT,
            });
        }
        for (_, buffer, _) in &draw.vertex_buffers {
            steps.push(Render::UseBuffer {
                buffer,
                stages: object,
            });
        }
        if let Some(buffer) = draw.call.index_buffer() {
            steps.push(Render::UseBuffer {
                buffer,
                stages: sys::WMTRenderStages(object.0 | mesh.0),
            });
        }
        steps.extend([
            Render::ObjectBuffer {
                buffer: data,
                offset: top.unwrap_or(self.zero_tlab),
                index: msc::ARGUMENT_BUFFER_BIND_POINT,
            },
            Render::MeshBuffer {
                buffer: data,
                offset: self.zero_tlab,
                index: msc::ARGUMENT_BUFFER_BIND_POINT,
            },
            Render::ObjectBuffer {
                buffer: data,
                offset: self.vertex_table,
                index: msc::VERTEX_BUFFER_BIND_POINT,
            },
        ]);
        let mut bind_draw = |buffer: &'a Buffer, args: u64, info: u64, call| {
            steps.extend([
                Render::ObjectBuffer {
                    buffer,
                    offset: args,
                    index: msc::DRAW_ARGS_BIND_POINT,
                },
                Render::ObjectBuffer {
                    buffer,
                    offset: info,
                    index: msc::UNIFORMS_BIND_POINT,
                },
                Render::MeshBuffer {
                    buffer,
                    offset: args,
                    index: msc::DRAW_ARGS_BIND_POINT,
                },
                Render::MeshBuffer {
                    buffer,
                    offset: info,
                    index: msc::UNIFORMS_BIND_POINT,
                },
                call,
            ]);
        };
        if let Some((draw, args, info)) = &self.direct {
            bind_draw(
                data,
                *args,
                *info,
                Render::DrawMesh {
                    grid: draw.groups,
                    object_tg: draw.object_threads,
                    mesh_tg: draw.mesh_threads,
                },
            );
        } else if let Some(batch) = batch {
            for r in batch.records() {
                bind_draw(
                    r.buffer,
                    r.args_offset,
                    r.info_offset,
                    Render::DrawMeshIndirect {
                        args_buffer: r.buffer,
                        args_offset: r.grid_offset,
                        object_tg,
                        mesh_tg,
                    },
                );
            }
        }
        true
    }
}

/// Whether a rectangle draw emits a mesh draw: its direct draw (a whole
/// triangle, [`MetalDrawCall::geometry_draw`]), else one per record of its
/// indirect batch (`records`).
fn emits_draw(direct: bool, records: Option<usize>) -> bool {
    direct || records.is_some_and(|records| records != 0)
}

#[derive(Clone, Copy)]
pub(super) enum GeometryStage<'a> {
    Rectangle(Option<&'a HostShader>),
    TriangleAttributes(&'a [u8]),
}

impl PipelineCompiler {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn geometry_pipeline(
        &self,
        key: [u8; 32],
        host: &HostShader,
        geometry: GeometryStage<'_>,
        input: &PipelineStateInput,
        map: &metal_render_map::RenderPipelineMap,
        pixel: Option<(&victory_metal::Object, &str)>,
        color_outputs: Option<u8>,
        mut desc: MeshPipelineDesc,
    ) -> Result<(RenderPipeline, msc::Converted, msc::GeometryConfig, u32), BuildError> {
        let reason = |rectangle, triangle| match geometry {
            GeometryStage::Rectangle(_) => rectangle,
            GeometryStage::TriangleAttributes(_) => triangle,
        };
        let mut slots = 0;
        let mut inputs = Vec::new();
        for (el, attr) in input.elements.iter().zip(&map.vertex.attributes) {
            let format = crate::resource::pc_format(el.format as u32);
            if el.input_slot as usize >= msc::VERTEX_TABLE_SLOTS
                || !matches!(el.slot_class, 0 | 1)
                || crate::resource::element(format).is_none()
            {
                return Err(BuildError::new(
                    "pipeline", reason("rectangle_vertex_input", "triangle_attribute_vertex_input"),
                    format_args!("unsupported geometry vertex input {}", el.semantic_name),
                ));
            }
            slots |= 1 << el.input_slot;
            inputs.push(msc::VertexInput {
                semantic: &el.semantic_name,
                semantic_index: el.semantic_index,
                format,
                slot: el.input_slot,
                offset: attr.offset,
                instance_step_rate: (el.slot_class == 1).then_some(el.instance_step_rate),
            });
        }
        let params = crate::backend::metal::root_params(host);
        let samplers = crate::backend::metal::static_samplers(host);
        let dir = msc_cache_dir();
        let object_path = dir.map(|dir| {
            let key = object_key(&host.dxil, &params, &samplers, &inputs);
            dir.join(format!("rect-object-{}.vmsg", key.to_hex()))
        });
        let object = OBJECT.get_or_build(
            object_path.as_deref(),
            msc::ConvertedGeometryVertex::from_bytes,
            msc::ConvertedGeometryVertex::to_bytes,
            || msc::convert_geometry_vertex(&host.dxil, &params, &samplers, &inputs),
        )
        .map_err(|error| BuildError::new("msc", reason("rectangle_object", "triangle_attribute_object"), error))?;
        let rectangle_dxil;
        let gs = match geometry {
            GeometryStage::Rectangle(fragment) => {
                rectangle_dxil = rectangle_gs::emit(&host.dxil, fragment.map(|ps| ps.dxil.as_slice()))
                    .map_err(|error| BuildError::new("translation", "rectangle_geometry_dxil", format_args!("rect_list_gs: {error}")))?;
                rectangle_dxil.as_ref()
            }
            GeometryStage::TriangleAttributes(dxil) => dxil,
        };
        let vertex_output_size = object.vertex_output_size;
        let mesh_path = dir.map(|dir| {
            let key = mesh_key(gs, vertex_output_size);
            dir.join(format!("rect-mesh-{}.vmsg", key.to_hex()))
        });
        let gs = MESH.get_or_build(
            mesh_path.as_deref(),
            |bytes| msc::ConvertedGeometry::from_bytes(bytes, vertex_output_size),
            msc::ConvertedGeometry::to_bytes,
            || msc::convert_geometry(gs, &[], &[], vertex_output_size),
        )
        .map_err(|error| BuildError::new("msc", reason("rectangle_geometry", "triangle_attribute_geometry"), error))?;
        let stage_in = self
            .library(&object.shader.stage_in)
            .map_err(|error| BuildError::new("library", reason("rectangle_stage_in", "triangle_attribute_stage_in"), error))?;
        let mesh = self
            .library(&gs.shader.metallib)
            .map_err(|error| BuildError::new("library", reason("rectangle_geometry", "triangle_attribute_geometry"), error))?;
        let mut vertex = object.shader.shader;
        let shader = object_key(&host.dxil, &params, &samplers, &inputs).to_hex();
        crate::backend::metal::bind_static_samplers(&mut vertex, params.len(), &samplers, &shader[..32]);
        let library = self
            .library(&vertex.metallib)
            .map_err(|error| BuildError::new("library", reason("rectangle_object", "triangle_attribute_object"), error))?;
        desc.payload_memory_length = gs.config.max_payload_size as u16;
        let triangle = matches!(geometry, GeometryStage::TriangleAttributes(_));
        let live_colors = desc.colors.iter().enumerate().fold(0, |mask, (slot, color)| {
            mask | (u8::from(color.pixel_format != 0 && color.write_mask != 0) << slot)
        });
        let depth_only = desc.colors.iter().all(|color| color.pixel_format == 0)
            && (desc.depth_format != 0 || desc.stencil_format != 0);
        let archive_outputs = color_outputs.filter(|_| {
            triangle && pixel.is_some()
                && victory_metal::archive::linked_geometry_archive_supported(color_outputs, live_colors, depth_only)
        });
        let pso = self.render_pso_with_archive(key, true, archive_outputs, |archive| {
            let result = self.device.geometry_pipeline(
                (&library, &vertex.entry),
                (&mesh, &gs.shader.entry),
                &stage_in,
                pixel,
                &desc,
                gs.config,
                archive.map(|(binary, _)| binary),
            );
            if triangle && let Ok((_, status)) = &result {
                tracing::info!(key = %blake3::Hash::from_bytes(key), archive_status = ?status, depth_only,
                    ?color_outputs, color_formats = ?desc.colors.map(|color| color.pixel_format),
                    depth_format = desc.depth_format,
                    "Metal triangle attribute geometry pipeline archive");
            }
            result
        }).map_err(|error| BuildError::new("pipeline", reason("rectangle_pso", "triangle_attribute_pso"), error))?;
        Ok((pso, vertex, gs.config, slots))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rectangle_without_a_whole_triangle_emits_no_draw() {
        let config = msc::GeometryConfig { vertex_output_size: 256, max_input_primitives: 32, max_payload_size: 16384 };
        let draw = |vertex_count| MetalDrawCall::Draw {
            primitive_type: sys::WMTPrimitiveType::WMTPrimitiveTypeTriangle,
            vertex_start: 0,
            vertex_count,
            instance_count: 1,
            base_instance: 0,
        };
        // A degenerate 2-vertex rectangle has no direct draw and no batch:
        // it never enters `encoded_draws` (no head=/ps= stamp).
        assert!(draw(2).geometry_draw(config).is_none());
        assert!(!emits_draw(false, None));
        assert!(draw(3).geometry_draw(config).is_some());
        assert!(emits_draw(true, None));
        // An indirect batch emits one draw per record.
        assert!(!emits_draw(false, Some(0)));
        assert!(emits_draw(false, Some(2)));
    }
}
