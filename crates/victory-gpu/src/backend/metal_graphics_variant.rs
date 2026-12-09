
use super::metal_render_map::{PipelineStateInput, RenderPipelineMap};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) struct GraphicsVariant {
    pub strides: [u32; 32],
    pub colors: [u32; 8],
    pub depth: u32,
    pub stencil: u32,
    pub rects: bool,
}

/// Cached Metal attachment pixel formats bound on a command list so bind-time
/// lookahead never locks the global texture map on `set_pipeline` / `metal_set_targets`.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BoundTargetFormats {
    pub colors: [u32; 8],
    pub depth: u32,
    pub stencil: u32,
}

/// Minimum per-slot vertex strides implied by a graphics pipeline's input layout
/// (all zeroes for mesh pipelines and vertex-input-free pipelines).
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn minimum_vertex_strides(
    is_mesh: bool,
    input: &PipelineStateInput,
    map: &RenderPipelineMap,
) -> [u32; 32] {
    let mut minimum_strides = [0; 32];
    if !is_mesh {
        for (element, attr) in input.elements.iter().zip(&map.vertex.attributes) {
            if element.input_slot < 24 && attr.format.is_some() {
                let slot = element.input_slot as usize;
                if let Some(Some(layout)) = map.vertex.layouts.get(slot) {
                    minimum_strides[slot] = layout.stride.max(4);
                }
            }
        }
    }
    minimum_strides
}

/// Bind-time lookahead is restricted to mesh and vertex-input-free graphics
/// pipelines (`minimum_strides == 0`), where post-bind vertex buffer / stride
/// calls cannot invalidate the descriptor.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn lookahead_eligible(minimum_strides: &[u32; 32]) -> bool {
    minimum_strides.iter().all(|&stride| stride == 0)
}

/// Pure bind-time lookahead dispatch helper shared by runtime lookahead and
/// host tests: skips pipelines with `minimum_strides > 0`, reads attachment
/// formats solely from the command-list-cached [`BoundTargetFormats`], and
/// invokes `enqueue` with the resulting zero-stride [`GraphicsVariant`].
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn dispatch_lookahead(
    minimum_strides: &[u32; 32],
    formats: Option<BoundTargetFormats>,
    rects: bool,
    enqueue: impl FnOnce(GraphicsVariant),
) -> bool {
    if !lookahead_eligible(minimum_strides) {
        return false;
    }
    let Some(formats) = formats else {
        return false;
    };
    enqueue(GraphicsVariant {
        strides: [0; 32],
        colors: formats.colors,
        depth: formats.depth,
        stencil: formats.stencil,
        rects,
    });
    true
}

pub(crate) fn supports_triangle_attribute_draw(topology: u32) -> bool {
    topology == 4 // D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST
}

pub(super) fn compile_with_rect_fallback<T>(
    variant: GraphicsVariant,
    build: impl FnMut(GraphicsVariant) -> Result<T, String>,
    warn: impl FnOnce(&str),
) -> Result<T, String> {
    try_rect_fallback(
        variant,
        build,
        |error| warn(error),
        |error, fallback| format!("rectangle pipeline: {error}; triangle fallback: {fallback}"),
    )
}

pub(super) fn try_rect_fallback<T, E>(
    variant: GraphicsVariant,
    mut build: impl FnMut(GraphicsVariant) -> Result<T, E>,
    warn: impl FnOnce(&E),
    combine: impl FnOnce(E, E) -> E,
) -> Result<T, E> {
    match build(variant) {
        Err(error) if variant.rects => {
            warn(&error);
            build(GraphicsVariant { rects: false, ..variant })
                .map_err(|fallback| combine(error, fallback))
        }
        result => result,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRIANGLES: GraphicsVariant = GraphicsVariant {
        strides: [32; 32],
        colors: [80; 8],
        depth: 252,
        stencil: 253,
        rects: false,
    };
    const RECTANGLES: GraphicsVariant = GraphicsVariant {
        rects: true,
        ..TRIANGLES
    };

    #[test]
    fn triangle_attributes_accept_only_the_original_triangle_list() {
        for topology in 0..=64 {
            assert_eq!(supports_triangle_attribute_draw(topology), topology == 4);
        }
    }

    #[test]
    fn failed_rectangle_compile_warns_and_retries_with_triangle_variant() {
        let mut warning = None;
        let pipeline = compile_with_rect_fallback(
            RECTANGLES,
            |variant| {
                if variant == RECTANGLES {
                    Err("MSC geometry error".into())
                } else {
                    assert_eq!(variant, TRIANGLES);
                    Ok(None::<()>) // The triangle pipeline has no geometry config.
                }
            },
            |error| warning = Some(error.to_owned()),
        );
        assert_eq!(pipeline, Ok(None));
        assert_eq!(warning.as_deref(), Some("MSC geometry error"));
    }

    #[test]
    fn successful_rectangle_and_failed_triangle_compiles_do_not_retry() {
        let pipeline = compile_with_rect_fallback(
            RECTANGLES,
            |variant| {
                assert_eq!(variant, RECTANGLES);
                Ok("geometry pipeline")
            },
            |_| panic!("successful rectangle compile warned"),
        );
        assert_eq!(pipeline, Ok("geometry pipeline"));

        let failure = compile_with_rect_fallback::<()>(
            TRIANGLES,
            |variant| {
                assert_eq!(variant, TRIANGLES);
                Err("vertex compile error".into())
            },
            |_| panic!("triangle compile attempted rectangle fallback"),
        );
        assert_eq!(failure, Err("vertex compile error".into()));
    }

    #[test]
    fn failed_fallback_reports_both_compile_errors() {
        let failure = compile_with_rect_fallback::<()>(
            RECTANGLES,
            |variant| {
                Err(if variant.rects {
                    "geometry error"
                } else {
                    "vertex error"
                }
                .into())
            },
            |_| {},
        );
        assert_eq!(
            failure,
            Err("rectangle pipeline: geometry error; triangle fallback: vertex error".into())
        );
    }

    #[test]
    fn rectangle_and_triangle_pipelines_have_distinct_cache_entries() {
        let triangles = GraphicsVariant {
            strides: [0; 32],
            colors: [0; 8],
            depth: 0,
            stencil: 0,
            rects: false,
        };
        let rectangle = GraphicsVariant {
            rects: true,
            ..triangles
        };
        let mut cache = std::collections::HashMap::new();
        cache.insert(triangles, 1);
        cache.insert(rectangle, 2);
        assert_eq!(cache[&triangles], 1);
        assert_eq!(cache[&rectangle], 2);
    }

    #[test]
    fn lookahead_skips_non_zero_minimum_strides_and_enqueues_zero_stride_from_cached_formats() {
        use super::super::metal_pso_worker::{Compiler, PipelineCache, Prepared};
        use super::super::metal_render_map::{
            BlendDesc, DepthStencilDesc, InputElement, RasterizerDesc, RtBlend, StencilFaceDesc,
            map_pipeline_state,
        };
        use std::sync::mpsc;
        use std::time::Duration;

        let make_input = |elements: Vec<InputElement>| PipelineStateInput {
            blend: BlendDesc {
                alpha_to_coverage: false,
                independent_blend_enable: false,
                render_targets: [RtBlend {
                    blend_enable: false,
                    logic_op_enable: false,
                    src_blend: 2,
                    dest_blend: 1,
                    blend_op: 1,
                    src_blend_alpha: 2,
                    dest_blend_alpha: 1,
                    blend_op_alpha: 1,
                    logic_op: 4,
                    render_target_write_mask: 0xf,
                }; 8],
            },
            rasterizer: RasterizerDesc {
                fill_mode: 3,
                cull_mode: 1,
                front_counter_clockwise: false,
                depth_bias: 0,
                depth_bias_clamp: 0.0,
                slope_scaled_depth_bias: 0.0,
                depth_clip_enable: true,
                multisample_enable: false,
                antialiased_line_enable: false,
                forced_sample_count: 0,
                conservative_raster_enable: false,
            },
            depth_stencil: DepthStencilDesc {
                depth_enable: false,
                depth_write_mask: false,
                depth_func: 4,
                stencil_enable: false,
                stencil_read_mask: 0xff,
                stencil_write_mask: 0xff,
                front: StencilFaceDesc { fail_op: 1, depth_fail_op: 1, pass_op: 1, func: 8 },
                back: StencilFaceDesc { fail_op: 1, depth_fail_op: 1, pass_op: 1, func: 8 },
            },
            rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
            num_render_targets: 1,
            dsv_format: 0,
            sample_count: 1,
            primitive_topology_type: 3,
            strip_cut: 0,
            elements,
        };

        let vb_input = make_input(vec![InputElement {
            semantic_name: "POSITION".to_owned(),
            semantic_index: 0,
            format: 6, // R32G32B32_FLOAT
            input_slot: 0,
            aligned_byte_offset: 0,
            slot_class: 0,
            instance_step_rate: 0,
        }]);
        let vb_map = map_pipeline_state(&vb_input);
        let vb_strides = minimum_vertex_strides(false, &vb_input, &vb_map);
        assert!(vb_strides[0] > 0);
        assert!(!lookahead_eligible(&vb_strides));

        // Vertex pipeline with vertex inputs (`minimum_strides > 0`): must skip lookahead.
        let cached_formats = BoundTargetFormats {
            colors: [80, 0, 0, 0, 0, 0, 0, 0],
            depth: 252,
            stencil: 0,
        };
        let mut enqueued = Vec::new();
        assert!(!dispatch_lookahead(
            &vb_strides,
            Some(cached_formats),
            false,
            |v| enqueued.push(v),
        ));
        assert!(enqueued.is_empty());

        // Vertex-input-free pipeline (`minimum_strides == 0`) AND mesh pipeline (even with elements):
        // must enqueue using command-list cached `BoundTargetFormats` without any global texture lock.
        let free_input = make_input(Vec::new());
        let free_map = map_pipeline_state(&free_input);
        let free_strides = minimum_vertex_strides(false, &free_input, &free_map);
        assert_eq!(free_strides, [0; 32]);
        assert!(lookahead_eligible(&free_strides));

        let mesh_strides = minimum_vertex_strides(true, &vb_input, &vb_map);
        assert_eq!(mesh_strides, [0; 32]);
        assert!(lookahead_eligible(&mesh_strides));

        let compiler = Compiler::for_tests(2);
        let cache = PipelineCache::<GraphicsVariant, usize>::default();
        let (tx, rx) = mpsc::channel();
        for (idx, strides) in [free_strides, mesh_strides].into_iter().enumerate() {
            let formats = BoundTargetFormats {
                colors: [80 + idx as u32, 0, 0, 0, 0, 0, 0, 0],
                depth: 252,
                stencil: 0,
            };
            let tx = tx.clone();
            let accepted = dispatch_lookahead(&strides, Some(formats), false, |variant| {
                assert_eq!(variant.strides, [0; 32]);
                assert_eq!(variant.colors, formats.colors);
                cache.prefetch_lookahead(variant, &compiler, move || {
                    Ok(Prepared::Compile(
                        None,
                        Box::new(move || {
                            tx.send(variant).unwrap();
                            Ok(idx)
                        }),
                    ))
                });
            });
            assert!(accepted);
        }
        for _ in 0..2 {
            let built = rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(built.strides, [0; 32]);
        }
        // Missing cached formats skips cleanly without panic or lookup.
        assert!(!dispatch_lookahead(&free_strides, None, false, |_| {
            panic!("must not enqueue without cached target formats")
        }));

        compiler.close();
        compiler.join_workers();
    }
}
