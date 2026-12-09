//! Graphics pipeline creation, prewarm and the pipeline compiler.

use super::*;

#[derive(Default)]
pub(in crate::backend) struct GraphicsPipelines {
    pub(super) entries: std::sync::Mutex<std::collections::HashMap<usize, Arc<GraphicsPipeline>>>,
}

pub(super) struct GraphicsPipeline {
    pub(super) map: metal_render_map::RenderPipelineMap,
    pub(super) minimum_strides: [u32; 32],
    pub(super) live_priority: super::super::metal_pso_worker::Priority,
    pub(super) variants: PipelineCache<GraphicsVariant, MetalGraphics>,
    /// The masked twins of `variants`, for draws under the title's sample mask
    /// ([`PixelVariant::quad_mask`]), made on first use.
    pub(super) masked: PipelineCache<GraphicsVariant, MetalGraphics>,
    pub(super) recipe_key: OnceLock<Option<(ShaderPair, [u8; 32])>>,
    pub(super) manifest_hashes: OnceLock<Option<([u8; 32], super::super::metal_pso_manifest::PrimaryStage, Option<[u8; 32]>)>>,
}

impl GraphicsPipeline {
    pub(super) fn new(shaders: &[Arc<Shader>], input: &PipelineStateInput) -> Self {
        let map = metal_render_map::map_pipeline_state(input);
        note_pipeline_defaults(&map.notes, shaders);
        let vertex_pipeline = !shaders.iter().any(|shader| shader.stage == "mesh");
        let minimum_strides =
            super::super::metal_graphics_variant::minimum_vertex_strides(!vertex_pipeline, input, &map);
        Self {
            map,
            minimum_strides,
            live_priority: if !vertex_pipeline {
                super::super::metal_pso_worker::Priority::Mesh
            } else if is_screen_pass(input) {
                super::super::metal_pso_worker::Priority::ScreenPass
            } else {
                super::super::metal_pso_worker::Priority::Graphics
            },
            variants: Default::default(),
            masked: Default::default(),
            recipe_key: OnceLock::new(),
            manifest_hashes: OnceLock::new(),
        }
    }

    /// The variant a draw needs: its live vertex strides (at least the
    /// declared ones) and its bound attachment formats.
    pub(super) fn live_variant(&self, live_strides: &[u32; 32], colors: &[u32; 8], depth: u32, stencil: u32, rects: bool) -> GraphicsVariant {
        GraphicsVariant {
            strides: std::array::from_fn(|slot| {
                let minimum = self.minimum_strides[slot];
                if minimum == 0 { 0 } else { live_strides[slot].max(minimum) }
            }),
            colors: *colors,
            depth,
            stencil,
            rects,
        }
    }

    pub(super) fn declared_variant(&self, desc: &RenderPipelineDesc, rects: bool) -> GraphicsVariant {
        GraphicsVariant {
            strides: self.minimum_strides,
            colors: desc.colors.map(|c| c.pixel_format),
            depth: desc.depth_format,
            stencil: desc.stencil_format,
            rects,
        }
    }
}

/// Pipeline state Metal cannot express, left at a default or ignored
/// (`RenderPipelineMap::notes`: conservative raster, logic ops, blend
/// factors and stencil ops with no Metal equivalent, ...). Each note is
/// logged at its 1st, 2nd, 4th, ... title pipeline, with that pipeline's
/// shaders.
pub(super) fn note_pipeline_defaults(notes: &[&'static str], shaders: &[Arc<Shader>]) {
    static PIPELINES: Mutex<std::collections::BTreeMap<&'static str, u64>> = Mutex::new(std::collections::BTreeMap::new());
    if notes.is_empty() {
        return;
    }
    let hash = |stage| shaders.iter().find(|s| s.stage == stage).map_or("-", |s| s.hash.as_str());
    let mut pipelines = PIPELINES.lock().unwrap_or_else(|e| e.into_inner());
    for &note in notes {
        let count = pipelines.entry(note).or_default();
        *count += 1;
        if count.is_power_of_two() {
            let primary = if hash("mesh") == "-" { hash("vertex") } else { hash("mesh") };
            tracing::info!(note, pipelines = *count, primary, pixel = hash("pixel"), "Metal pipeline state left at a default");
        }
    }
}

pub(super) fn is_screen_pass(input: &PipelineStateInput) -> bool {
    input.elements.is_empty()
        && (input.dsv_format == 0
            || !input.depth_stencil.depth_enable && !input.depth_stencil.stencil_enable)
        && input.num_render_targets > 0
        && input.metal_topology_type() == super::super::metal_map::d3d12_topology_type::TRIANGLE
}

pub(super) fn graphics_shader_pair(shaders: &[Arc<Shader>]) -> Option<ShaderPair> {
    let primary = shaders
        .iter()
        .find(|s| s.stage == "mesh")
        .or_else(|| shaders.iter().find(|s| s.stage == "vertex"))?;
    let pixel = shaders
        .iter()
        .find(|s| s.stage == "pixel")
        .map(|shader| u64::from_str_radix(&shader.hash, 16))
        .transpose()
        .ok()?;
    Some((u64::from_str_radix(&primary.hash, 16).ok()?, pixel))
}

pub(super) fn graphics_manifest_hashes(
    shaders: &[Arc<Shader>],
) -> Option<([u8; 32], super::super::metal_pso_manifest::PrimaryStage, Option<[u8; 32]>)> {
    use super::super::metal_pso_manifest::PrimaryStage;
    let (primary, stage) = shaders
        .iter()
        .find(|s| s.stage == "mesh")
        .map(|ms| (ms, PrimaryStage::Mesh))
        .or_else(|| {
            shaders
                .iter()
                .find(|s| s.stage == "vertex")
                .map(|vs| (vs, PrimaryStage::Vertex))
        })?;
    let primary_hash = *blake3::hash(primary.container()).as_bytes();
    let pixel_hash = shaders
        .iter()
        .find(|s| s.stage == "pixel")
        .map(|ps| *blake3::hash(ps.container()).as_bytes());
    Some((primary_hash, stage, pixel_hash))
}

pub(super) fn graphics_recipe_state(shaders: &[Arc<Shader>], input: &PipelineStateInput) -> [u8; 32] {
    // Use the same static fields as the PSO key so a shared shader pair can
    // replay different variants for different guest pipeline descriptions.
    let (shaders, input) = crate::pipeline::normalized_graphics_state(shaders, input);
    *blake3::hash(format!("{shaders:?} {input:?}").as_bytes()).as_bytes()
}

pub(super) fn graphics_recipe_keys(shaders: &[Arc<Shader>], input: &PipelineStateInput) -> [[u8; 32]; 2] {
    [graphics_recipe_state(shaders, input), *blake3::hash(format!("{shaders:?} {input:?}").as_bytes()).as_bytes()]
}

pub(super) fn unsigned_color(format: sys::WMTPixelFormat) -> bool {
    use sys::WMTPixelFormat as F;
    matches!(format,
        F::WMTPixelFormatR8Uint | F::WMTPixelFormatR16Uint | F::WMTPixelFormatR32Uint
        | F::WMTPixelFormatRG8Uint | F::WMTPixelFormatRG16Uint | F::WMTPixelFormatRG32Uint
        | F::WMTPixelFormatRGBA8Uint | F::WMTPixelFormatRGBA16Uint | F::WMTPixelFormatRGBA32Uint
        | F::WMTPixelFormatRGB10A2Uint
    )
}

/// Metal validates against the attachment formats bound for this draw.
/// The guest PSO's normalized blend state can still name a different format.
pub(super) fn apply_bound_formats(desc: &mut RenderPipelineDesc, variant: &GraphicsVariant) {
    use sys::WMTPixelFormat as F;

    desc.depth_format = variant.depth;
    desc.stencil_format = variant.stencil;
    for (color, &pixel) in desc.colors.iter_mut().zip(&variant.colors) {
        if pixel != 0 && color.pixel_format == 0 {
            color.write_mask = 0xf;
        }
        color.pixel_format = pixel;
        if unsigned_color(F(pixel)) || matches!(
            F(pixel),
            F::WMTPixelFormatR8Sint | F::WMTPixelFormatR16Sint | F::WMTPixelFormatR32Sint
                | F::WMTPixelFormatRG8Sint | F::WMTPixelFormatRG16Sint | F::WMTPixelFormatRG32Sint
                | F::WMTPixelFormatRGBA8Sint | F::WMTPixelFormatRGBA16Sint | F::WMTPixelFormatRGBA32Sint
        ) {
            color.blending = false;
        }
    }
}

pub(super) fn pixel_variant(colors: &[u32; 8], rects: bool, quad_mask: bool) -> PixelVariant {
    let integer_targets = colors.iter().enumerate().fold(0, |mask, (slot, &format)| {
        mask | (u8::from(unsigned_color(sys::WMTPixelFormat(format))) << slot)
    });
    PixelVariant { integer_targets, rectangle: rects, quad_mask }
}

/// Select the MSC fragment variant and normalize blend factors Metal would
/// validate for absent outputs or channels that cannot use a second source.
pub(super) fn fragment_stage(desc: &mut RenderPipelineDesc, targets: Option<u8>) -> Stage {
    use sys::{WMTBlendFactor as F, WMTBlendOperation as Op, WMTColorWriteMask as Mask};

    let second_source = |factor: u8| {
        (F::WMTBlendFactorSource1Color.0..=F::WMTBlendFactorOneMinusSource1Alpha.0).contains(&factor)
    };
    let factors_used = |op: u8| op != Op::WMTBlendOperationMin.0 && op != Op::WMTBlendOperationMax.0;
    let alpha = Mask::WMTColorWriteMaskAlpha.0;
    let fallback = |factor: &mut u8| {
        *factor = match F(*factor) {
            F::WMTBlendFactorSource1Color | F::WMTBlendFactorSource1Alpha => F::WMTBlendFactorZero.0,
            F::WMTBlendFactorOneMinusSource1Color | F::WMTBlendFactorOneMinusSource1Alpha => F::WMTBlendFactorOne.0,
            _ => return,
        };
    };

    let first = &desc.colors[0];
    let rgb = first.write_mask & !alpha != 0 && factors_used(first.op_rgb);
    let a = first.write_mask & alpha != 0 && factors_used(first.op_alpha);
    // D3D dual-source blending pairs SV_Target0 and SV_Target1 on one RTV.
    let dual = first.pixel_format != 0 && first.blending && targets == Some(0b11)
        && (rgb && [first.src_rgb, first.dst_rgb].into_iter().any(second_source)
            || a && [first.src_alpha, first.dst_alpha].into_iter().any(second_source));

    for (slot, color) in desc.colors.iter_mut().enumerate() {
        if targets.is_some_and(|mask| mask & (1 << slot) == 0) || (dual && slot == 1) {
            color.write_mask = 0;
        }
        if color.pixel_format == 0 || color.write_mask == 0 {
            color.blending = false;
        }
        if !color.blending {
            continue;
        }
        // An undefined second source is treated as zero. The complementary
        // factors therefore become one, while the remaining blend state stays active.
        if !dual || slot != 0 || !rgb {
            fallback(&mut color.src_rgb);
            fallback(&mut color.dst_rgb);
        }
        if !dual || slot != 0 || !a {
            fallback(&mut color.src_alpha);
            fallback(&mut color.dst_alpha);
        }
    }
    if dual { Stage::FragmentDualSource } else { Stage::Fragment }
}

impl MetalBackend {
    pub(in crate::backend) fn prewarm_graphics(
        &'static self,
        key: usize,
        shaders: &[Arc<Shader>],
        graphics: &crate::pipeline::host::GraphicsState,
    ) {
        // A title pipeline object can be freed and its address reused. Only a
        // removed entry can sit in a command list's bind cache (this is the
        // one place entries leave), so only a removal invalidates them all.
        {
            let mut entries = self.graphics.entries.lock().unwrap_or_else(|e| e.into_inner());
            if entries.remove(&key).is_some() {
                GRAPHICS_GEN.fetch_add(1, Ordering::Release);
            }
        }
        let workers = &self.pso_compiler.shaders;
        if !workers.enabled() {
            return;
        }
        let mut input = None;
        if super::super::metal_pso_manifest::enabled()
            && self.pso_compiler.async_enabled()
            && let Some((primary_hash, _, pixel_hash)) = graphics_manifest_hashes(shaders)
        {
            let state_input = input.get_or_insert_with(|| graphics.metal_input());
            let entries = self
                .pso_manifest
                .entries_for_state(primary_hash, pixel_hash, state_input);
            if !entries.is_empty() {
                let pipeline = Arc::new(GraphicsPipeline::new(shaders, state_input));
                let allow_depthless = omit_unused_ds();
                for entry in entries {
                    if !entry.warms(allow_depthless, super::super::metal_graphics_recipes::trimmed_warm()) {
                        continue;
                    }
                    let variant = entry.variant;
                    if entry.masked {
                        pipeline.masked.prewarm(variant, &self.pso_compiler, false, || {
                            Ok(self.compiler.prepare_graphics(shaders, state_input, &pipeline, variant, true))
                        });
                    } else {
                        pipeline.variants.prewarm(variant, &self.pso_compiler, false, || {
                            Ok(self.compiler.prepare_graphics(shaders, state_input, &pipeline, variant, false))
                        });
                    }
                }
                if let Some(pair) = graphics_shader_pair(shaders)
                    && let Some(variants) = self.used_graphics.exact_variants(
                        pair,
                        || graphics_recipe_keys(shaders, state_input),
                        true,
                        allow_depthless,
                    )
                {
                    for variant in variants {
                        pipeline.variants.prewarm(variant, &self.pso_compiler, false, || {
                            Ok(self.compiler.prepare_graphics(shaders, state_input, &pipeline, variant, false))
                        });
                    }
                }
                self.graphics
                    .entries
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(key, pipeline);
                return;
            }
        }
        if self.pso_compiler.async_enabled()
            && let Some(pair) = graphics_shader_pair(shaders)
            && let Some(variants) = self.used_graphics.exact_variants(
                pair,
                || {
                    let input = input.get_or_insert_with(|| graphics.metal_input());
                    graphics_recipe_keys(shaders, input)
                },
                true,
                omit_unused_ds(),
            )
            && let Some(input) = &input
        {
            let pipeline = Arc::new(GraphicsPipeline::new(shaders, input));
            for variant in variants {
                pipeline.variants.prewarm(variant, &self.pso_compiler, false, || {
                    Ok(self.compiler.prepare_graphics(shaders, input, &pipeline, variant, false))
                });
            }
            self.graphics
                .entries
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(key, pipeline);
            return;
        }
        let startup = self.used_shaders.is_empty();
        if !startup
            && !shaders
                .iter()
                .any(|s| self.used_shaders.is_manifest_shader(s.stage, &s.hash))
        {
            return;
        }
        let lane = if startup {
            Lane::StartupGraphics
        } else {
            Lane::Graphics
        };
        let is_mesh = shaders.iter().any(|s| s.stage == "mesh");
        let vertex_pixel = !is_mesh
            && shaders.iter().any(|s| s.stage == "vertex")
            && shaders.iter().any(|s| s.stage == "pixel");
        let mut pipeline = None;
        let mut pixel = PixelVariant::default();
        let mut dual_source = false;

        if !startup {
            let input = input.unwrap_or_else(|| graphics.metal_input());
            let graphics = Arc::new(GraphicsPipeline::new(shaders, &input));
            let mut desc = render_desc(&graphics.map);
            let rects = !is_mesh && input.primitive_topology_type == crate::pipeline::host::RECTANGLES;
            let variant = graphics.declared_variant(&desc, rects);
            apply_bound_formats(&mut desc, &variant);
            pixel = pixel_variant(&variant.colors, variant.rects, false);
            dual_source = fragment_stage(&mut desc, Some(0b11)) == Stage::FragmentDualSource;
            let known_formats = variant.colors.iter().any(|&f| f != 0)
                || variant.depth != 0
                || variant.stencil != 0;
            if is_mesh && known_formats && self.pso_compiler.async_enabled() {
                // A mesh that needs output compaction can only compile paired
                // with its fragment shader. Queue the pipeline directly.
                graphics.variants.prewarm(variant, &self.pso_compiler, false, || {
                    Ok(self.compiler.prepare_graphics(shaders, &input, &graphics, variant, false))
                });
                self.graphics.entries.lock().unwrap_or_else(|e| e.into_inner()).insert(key, graphics);
                return;
            }
            if vertex_pixel && known_formats && self.pso_compiler.async_enabled() {
                pipeline = Some((graphics, input, variant));
            }
        }

        let mut needs = Vec::new();
        for shader in shaders {
            let stage = match shader.stage {
                "vertex" => Stage::Vertex,
                "mesh" => Stage::Mesh,
                "amplification" => Stage::Amplification,
                "pixel" if dual_source => Stage::FragmentDualSource,
                "pixel" => Stage::Fragment,
                _ => continue,
            };
            let pixel = if shader.stage == "pixel" {
                pixel
            } else {
                PixelVariant::default()
            };
            let mut hash = blake3::Hasher::new();
            hash.update(b"graphics shader");
            hash.update(shader.hash.as_bytes());
            hash.update(&[
                stage as u8,
                pixel.integer_targets,
                u8::from(pixel.rectangle),
            ]);
            let shader = Arc::clone(shader);
            let ticket =
                workers.enqueue(Some(*hash.finalize().as_bytes()), lane, Vec::new(), move || {
                    if stage == Stage::Fragment || stage == Stage::FragmentDualSource {
                        let Ok(t) = shader.translated_pixel(pixel) else {
                            return false;
                        };
                        if t.triangle_attributes {
                            // Its MSC fragment must be linked with the actual vertex producer.
                            return true;
                        }
                        let stage = if stage == Stage::FragmentDualSource
                            && t.host.color_targets() != Some(0b11)
                        {
                            Stage::Fragment
                        } else {
                            stage
                        };
                        convert_cached(&t.host, stage).is_ok()
                    } else {
                        shader
                            .translated()
                            .is_some_and(|t| convert_cached(&t.host, stage).is_ok())
                    }
                });
            match ticket {
                Some(ticket) => needs.push(ticket),
                None => pipeline = None,
            }
        }

        if let Some((pipeline, input, variant)) = pipeline {
            let prepared_pipeline = pipeline.clone();
            let shaders = shaders.to_vec();
            if workers
                .enqueue(
                    None,
                    Lane::Graphics,
                    needs,
                    move || {
                        if super::super::metal_shutdown::requested() {
                            return false;
                        }
                        prepared_pipeline.variants.prewarm(
                            variant,
                            &self.pso_compiler,
                            false,
                            || {
                                Ok(self.compiler.prepare_graphics(
                                    &shaders,
                                    &input,
                                    &prepared_pipeline,
                                    variant,
                                    false,
                                ))
                            },
                        );
                        true
                    },
                )
                .is_some()
            {
                self.graphics
                    .entries
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(key, pipeline);
            }
        }
    }

    /// Zero-wait, deduplicated bind-time prefetch (`VICTORY_METAL_PSO_LOOKAHEAD=1`).
    /// Restricted to mesh and vertex-input-free pipelines (`minimum_strides == 0`)
    /// using command-list-cached attachment formats, without locking global
    /// `textures` or blocking.
    pub(crate) fn prefetch_graphics_variant(
        &self,
        key: usize,
        shaders: &[Arc<Shader>],
        input: &PipelineStateInput,
        formats: super::super::metal_graphics_variant::BoundTargetFormats,
        rects: bool,
        masked: bool,
    ) {
        if !self.pso_compiler.async_enabled() {
            return;
        }
        let pipeline = self
            .graphics
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(key)
            .or_insert_with(|| Arc::new(GraphicsPipeline::new(shaders, input)))
            .clone();
        super::super::metal_graphics_variant::dispatch_lookahead(
            &pipeline.minimum_strides,
            Some(formats),
            rects,
            |variant| {
                if masked {
                    pipeline.masked.prefetch_lookahead(variant, &self.pso_compiler, || {
                        Ok(self.compiler.prepare_graphics(shaders, input, &pipeline, variant, true))
                    });
                } else {
                    pipeline.variants.prefetch_lookahead(variant, &self.pso_compiler, || {
                        Ok(self.compiler.prepare_graphics(shaders, input, &pipeline, variant, false))
                    });
                }
            },
        );
    }

    /// Resolve the exact vertex layout and attachment formats needed by a draw.
    pub(crate) fn graphics_pipeline(
        &self,
        key: usize,
        shaders: &[Arc<Shader>],
        input: &PipelineStateInput,
        live_strides: &[u32; 32],
        bound_colors: &[u32; 8],
        bound_depth: u32,
        bound_stencil: u32,
        rects: bool,
        masked: bool,
    ) -> Outcome<MetalGraphics> {
        use super::super::metal_plan_pso_depth_fast as pso_fast;
        thread_local! {
            static GRAPHICS_L1: std::cell::RefCell<pso_fast::PsoL1Cache<pso_fast::GraphicsPsoL1Key, Arc<MetalGraphics>>> =
                const { std::cell::RefCell::new(pso_fast::PsoL1Cache::new()) };
        }
        let _stage = frame_profile::scope(FrameStage::PsoLookup);
        let fast_mode = pso_fast::mode();
        let l1_key = if fast_mode != pso_fast::Mode::Off {
            let k = pso_fast::GraphicsPsoL1Key {
                pipeline_ptr: key as u64,
                strides: *live_strides,
                colors: *bound_colors,
                depth: bound_depth,
                stencil: bound_stencil,
                rects,
                masked,
                blend_hash: 0,
                ds_hash: 0,
            };
            let h = k.fast_hash();
            Some((graphics_epoch(), h, k))
        } else {
            None
        };
        if fast_mode == pso_fast::Mode::On
            && let Some((epoch, hash, ref l1k)) = l1_key
            && let Some(cached) = GRAPHICS_L1.with(|c| c.borrow().get(epoch, hash, l1k).cloned())
        {
            pso_fast::note_pso_l1_hit();
            return Ok(cached);
        }
        let pipeline = self.graphics.entries.lock().unwrap_or_else(|e| e.into_inner())
            .entry(key).or_insert_with(|| Arc::new(GraphicsPipeline::new(shaders, input))).clone();
        let variant = pipeline.live_variant(live_strides, bound_colors, bound_depth, bound_stencil, rects);
        let record_manifest = |variant: GraphicsVariant, masked: bool, depthless: bool| {
            if !super::super::metal_pso_manifest::enabled() {
                return;
            }
            if let Some((primary_hash, primary_stage, pixel_hash)) =
                *pipeline.manifest_hashes.get_or_init(|| graphics_manifest_hashes(shaders))
            {
                let archiveable =
                    !variant.rects && pixel_hash.is_some() && variant.colors.iter().any(|&f| f != 0);
                let first_frame = CURRENT_FRAME
                    .load(Ordering::Relaxed)
                    .min(u32::MAX as u64) as u32;
                self.pso_manifest.record(
                    super::super::metal_pso_manifest::GraphicsManifestEntry {
                        primary_hash,
                        primary_stage,
                        pixel_hash,
                        input: input.clone(),
                        variant,
                        masked,
                        depthless,
                        trimmed: false,
                        archiveable,
                        first_frame,
                        draw_count: 1,
                    },
                );
            }
        };
        let outcome = if masked {
            pipeline.masked.request_observed(
                variant,
                &self.pso_compiler,
                pipeline.live_priority,
                || record_manifest(variant, true, false),
                || Ok(self.compiler.prepare_graphics(shaders, input, &pipeline, variant, true)),
            )
        } else {
            pipeline.variants.request_observed(
                variant,
                &self.pso_compiler,
                pipeline.live_priority,
                || {
                    if let Some((pair, state)) = *pipeline.recipe_key.get_or_init(|| {
                        let pair = graphics_shader_pair(shaders)?;
                        Some((pair, graphics_recipe_state(shaders, input)))
                    }) {
                        self.used_graphics.record(pair, state, variant);
                    }
                    record_manifest(variant, false, false);
                },
                || Ok(self.compiler.prepare_graphics(shaders, input, &pipeline, variant, false)),
            )
        };
        if let Some((epoch, hash, l1k)) = l1_key {
            match fast_mode {
                pso_fast::Mode::Off => {}
                pso_fast::Mode::On => {
                    pso_fast::note_pso_l1_miss();
                    if let Ok(ref pso) = outcome && graphics_epoch() == epoch {
                        GRAPHICS_L1.with(|c| c.borrow_mut().insert(epoch, hash, l1k, Arc::clone(pso)));
                    }
                }
                pso_fast::Mode::Shadow => {
                    GRAPHICS_L1.with(|c| {
                        let mut cache = c.borrow_mut();
                        if let Some(cached) = cache.get(epoch, hash, &l1k) {
                            pso_fast::note_pso_l1_hit();
                            if outcome.as_ref().is_ok_and(|pso| !Arc::ptr_eq(cached, pso)) {
                                pso_fast::note_mismatch("graphics_pso_l1");
                            }
                        } else {
                            pso_fast::note_pso_l1_miss();
                            if let Ok(ref pso) = outcome && graphics_epoch() == epoch {
                                cache.insert(epoch, hash, l1k, Arc::clone(pso));
                            }
                        }
                    });
                }
            }
        }
        outcome
    }

    /// Starts building, without waiting, `graphics` (a draw's pipeline of
    /// the guest pipeline `key` for these live strides, colors and `rects`)
    /// without depth and stencil formats; once built it is `graphics`'s
    /// depthless twin ([`omit_unused_ds`]) if it encodes as `graphics` does
    /// ([`depthless_twin_fits`]). Only then is it recorded, apart from the
    /// title's own variants, so the next run builds it ahead.
    pub(crate) fn request_depthless(
        &self,
        graphics: &MetalGraphics,
        key: usize,
        shaders: &[Arc<Shader>],
        input: &PipelineStateInput,
        live_strides: &[u32; 32],
        bound_colors: &[u32; 8],
        rects: bool,
    ) {
        use super::super::metal_depthless_gate::{self as gate, TwinOutcome};
        let fast = gate::enabled();
        // A twin built and rejected, or refused, stays so: nothing to ask.
        if graphics.depthless_gate.skip(fast) {
            return;
        }
        let _stage = frame_profile::scope(FrameStage::PsoLookup);
        let Some(pipeline) = self.graphics.entries.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned() else { return };
        let variant = pipeline.live_variant(live_strides, bound_colors, 0, 0, rects);
        let outcome = pipeline.variants.request_nowait(
            variant,
            &self.pso_compiler,
            || Ok(self.compiler.prepare_graphics(shaders, input, &pipeline, variant, false)),
        );
        let twin = match outcome {
            Ok(twin) => twin,
            Err(error) => {
                let refused = error == super::super::metal_pso_worker::Unavailable::Refused;
                graphics.depthless_gate.note(fast, if refused { TwinOutcome::Refused } else { TwinOutcome::Retry });
                return;
            }
        };
        // A twin of other shaders, stages, or geometry (a rectangle variant
        // that fell back to triangles, or the other way) never stands in.
        let fits = depthless_twin_fits(
            graphics.draw_abi(),
            twin.draw_abi(),
            graphics.same_bindings(&twin),
            (twin.depth_format, twin.stencil_format),
        );
        if !fits {
            graphics.depthless_gate.note(fast, TwinOutcome::Rejected);
            return;
        }
        if let Some((pair, state)) = *pipeline.recipe_key.get_or_init(|| {
            let pair = graphics_shader_pair(shaders)?;
            Some((pair, graphics_recipe_state(shaders, input)))
        }) {
            self.used_graphics.record_depthless(pair, state, variant);
        }
        if super::super::metal_pso_manifest::enabled()
            && let Some((primary_hash, primary_stage, pixel_hash)) =
                *pipeline.manifest_hashes.get_or_init(|| graphics_manifest_hashes(shaders))
        {
            let archiveable =
                !variant.rects && pixel_hash.is_some() && variant.colors.iter().any(|&f| f != 0);
            let first_frame = CURRENT_FRAME
                .load(Ordering::Relaxed)
                .min(u32::MAX as u64) as u32;
            self.pso_manifest.record(
                super::super::metal_pso_manifest::GraphicsManifestEntry {
                    primary_hash,
                    primary_stage,
                    pixel_hash,
                    input: input.clone(),
                    variant,
                    masked: false,
                    depthless: true,
                    trimmed: false,
                    archiveable,
                    first_frame,
                    draw_count: 1,
                },
            );
        }
        graphics.depthless_gate.note(fast, TwinOutcome::Accepted);
        let _ = graphics.depthless.set(twin);
    }

    /// Starts building, without waiting, the trimmed twins a pass asked of
    /// `graphics` (a draw's pipeline of the guest pipeline `key` for these
    /// live strides and `rects`; `VICTORY_METAL_TBDR_TRIM_COLOR`): built for
    /// a [`TrimKey`]'s formats, each is set once it encodes as `graphics`
    /// does ([`trimmed_twin_fits`]), and only then recorded, apart from the
    /// title's own variants, so the warm run builds it ahead.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn request_trimmed(
        &self,
        graphics: &MetalGraphics,
        masked: bool,
        key: usize,
        shaders: &[Arc<Shader>],
        input: &PipelineStateInput,
        live_strides: &[u32; 32],
        rects: bool,
    ) {
        let (wanted, count) = graphics.trim_twins.to_build(masked);
        if count == 0 {
            return;
        }
        let _stage = frame_profile::scope(FrameStage::PsoLookup);
        let Some(pipeline) = self.graphics.entries.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned() else { return };
        for want in wanted.into_iter().flatten() {
            let variant = pipeline.live_variant(live_strides, &want.colors, want.depth, want.stencil, rects);
            let twin = match pipeline.variants.request_nowait(
                variant,
                &self.pso_compiler,
                || Ok(self.compiler.prepare_graphics(shaders, input, &pipeline, variant, false)),
            ) {
                Ok(twin) => twin,
                Err(super::super::metal_pso_worker::Unavailable::Refused) => {
                    graphics.trim_twins.settle(want, Some(None));
                    continue;
                }
                Err(_) => continue,
            };
            let (abi, same) = (twin.draw_abi(), graphics.same_bindings(&twin));
            if !graphics.trim_twins.offer(want, graphics.draw_abi(), abi, same, &twin.trim_draw(), twin.clone()) {
                continue;
            }
            // Without depth formats it is a depthless twin too: prewarmed only with OMIT_UNUSED_DS.
            let depthless = want.depth == 0 && want.stencil == 0 && (graphics.depth_format != 0 || graphics.stencil_format != 0);
            if let Some((pair, state)) = *pipeline.recipe_key.get_or_init(|| {
                let pair = graphics_shader_pair(shaders)?;
                Some((pair, graphics_recipe_state(shaders, input)))
            }) {
                self.used_graphics.record_trimmed(pair, state, variant);
            }
            if super::super::metal_pso_manifest::enabled()
                && let Some((primary_hash, primary_stage, pixel_hash)) =
                    *pipeline.manifest_hashes.get_or_init(|| graphics_manifest_hashes(shaders))
            {
                let archiveable =
                    !variant.rects && pixel_hash.is_some() && variant.colors.iter().any(|&f| f != 0);
                let first_frame = CURRENT_FRAME
                    .load(Ordering::Relaxed)
                    .min(u32::MAX as u64) as u32;
                self.pso_manifest.record(
                    super::super::metal_pso_manifest::GraphicsManifestEntry {
                        primary_hash,
                        primary_stage,
                        pixel_hash,
                        input: input.clone(),
                        variant,
                        masked: false,
                        depthless,
                        trimmed: true,
                        archiveable,
                        first_frame,
                        draw_count: 1,
                    },
                );
            }
        }
    }
}

pub(super) fn graphics_pso_key(shaders: &[Arc<Shader>], input: &PipelineStateInput, variant: GraphicsVariant) -> [u8; 32] {
    crate::pipeline::graphics_pso_key(shaders, input, variant)
}

/// The key of a pipeline, or of its masked twin ([`PixelVariant::quad_mask`]), whose key is
/// its own while every other pipeline keeps the key it had.
pub(super) fn graphics_pso_key_for(shaders: &[Arc<Shader>], input: &PipelineStateInput, variant: GraphicsVariant, masked: bool) -> [u8; 32] {
    if masked {
        crate::pipeline::graphics_pso_key(shaders, input, (variant, "pixel quad mask"))
    } else {
        graphics_pso_key(shaders, input, variant)
    }
}

pub(in crate::backend) struct GraphicsWarmJob {
    pub(in crate::backend) key: [u8; 32],
    /// The primary program, then the pixel program if there is one.
    pub(super) shaders: Vec<Arc<Shader>>,
    pub(super) input: PipelineStateInput,
    pub(super) map: metal_render_map::RenderPipelineMap,
    pub(super) variant: GraphicsVariant,
    pub(super) masked: bool,
}

impl GraphicsWarmJob {
    pub(in crate::backend) fn from_manifest_entry(
        shaders: Vec<Arc<Shader>>,
        entry: &super::super::metal_pso_manifest::GraphicsManifestEntry,
    ) -> Self {
        let pipeline = GraphicsPipeline::new(&shaders, &entry.input);
        Self {
            key: graphics_pso_key_for(&shaders, &entry.input, entry.variant, entry.masked),
            shaders,
            input: entry.input.clone(),
            map: pipeline.map,
            variant: entry.variant,
            masked: entry.masked,
        }
    }

    pub(in crate::backend) fn jobs(shaders: Vec<Arc<Shader>>, input: PipelineStateInput, recipes: &super::super::metal_graphics_recipes::UsedGraphics,
        color_outputs: Option<u8>) -> Vec<Self> {
        let pipeline = GraphicsPipeline::new(&shaders, &input);
        let mesh = shaders[0].stage == "mesh";
        let rects = !mesh && input.primitive_topology_type == crate::pipeline::host::RECTANGLES;
        let states = recipes.archive_variants(
            graphics_shader_pair(&shaders),
            input,
            |input| graphics_recipe_keys(&shaders, input),
            true,
            omit_unused_ds(),
            || pipeline.declared_variant(&render_desc(&pipeline.map), rects),
        );
        let triangle_attributes = shaders.get(1).and_then(|ps| ps.translated()).is_some_and(|t| t.triangle_attributes);
        // A mesh record without a pixel program (`MetalWarmer::graphics`) warms every
        // variant: its archive filters need a fragment, `render_pso` archives none.
        use crate::pipeline::mesh_compact;
        let fragmentless = shaders.len() == 1 && mesh_compact::warms_fragmentless(mesh_compact::mode(), mesh);
        let mut jobs = Vec::new();
        for (input, variants) in states {
            for variant in variants {
                let has_color = variant.colors.iter().any(|&f| f != 0);
                let depth_only_mesh = mesh && (variant.depth != 0 || variant.stencil != 0)
                    && (!has_color || color_outputs == Some(0));
                if fragmentless || variant.rects || depth_only_mesh
                    || triangle_attributes && !mesh && input.triangle_attribute_compatible()
                    || has_color && victory_metal::archive::render_archive_supported(color_outputs, false)
                {
                    jobs.push(Self {
                        key: graphics_pso_key(&shaders, &input, variant),
                        shaders: shaders.clone(),
                        input: input.clone(),
                        map: pipeline.map.clone(),
                        variant,
                        masked: false,
                    });
                }
            }
        }
        jobs
    }

    pub(in crate::backend) fn shader_hashes(&self) -> (&str, &str) {
        (&self.shaders[0].hash, self.shaders.get(1).map_or("", |ps| ps.hash.as_str()))
    }

    pub(in crate::backend) fn compile(&self, compiler: &PipelineCompiler) -> Result<(), ([u8; 32], BuildError)> {
        try_rect_fallback(
            self.variant,
            |chosen| {
                let key = if chosen.rects == self.variant.rects {
                    self.key
                } else {
                    graphics_pso_key_for(&self.shaders, &self.input, chosen, self.masked)
                };
                compiler.failures.compile_with(
                    key,
                    || compiler.make_graphics(key, &self.shaders, &self.input, &self.map, chosen, self.masked),
                    || BuildError::new("pipeline", "failure_cache", CACHED_PSO_FAILURE),
                ).map_err(|error| (key, error))
            },
            |(_, error)| rectangles::warn_fallback(&self.shaders, &error.detail),
            |(_, first), (key, mut fallback)| {
                fallback.detail = format!("rectangle pipeline: {}; triangle fallback: {}", first.detail, fallback.detail);
                (key, fallback)
            },
        ).map(drop)
    }

    /// Pure CPU-side DXIL + MSC + Direct MSL `.vmsl` emission for
    /// `VICTORY_SHADER_DIRECT_MSL_EMIT_ONLY=1`. Performs ZERO Metal device,
    /// library, binary archive, or PSO creation calls while emitting every
    /// `.vmsl` source that Pass 3 ([`Self::compile`]) could request — including
    /// triangle/integer-target fallback variants for `variant.rects` and the
    /// standalone PS fallback alongside compacted mesh+pixel pairs. Returns
    /// `Ok(true)` if any direct fragment `.vmsl` source was produced.
    pub(in crate::backend) fn emit_only(&self) -> Result<bool, ([u8; 32], BuildError)> {
        let proactive_compact =
            proactive_mesh_compact_wanted(&self.shaders, self.variant, self.masked) == Some(true);
        let attempts =
            super::super::metal_pso_manifest::emit_only_attempts(self.variant, proactive_compact);
        let mut any_ok = false;
        let mut direct_emitted = false;
        let mut first_rect_detail: Option<String> = None;
        let mut last_error: Option<(GraphicsVariant, BuildError)> = None;
        for attempt in attempts {
            match self.emit_only_as(attempt.variant, attempt.compact) {
                Ok(emitted) => {
                    any_ok = true;
                    direct_emitted |= emitted;
                }
                Err(error) => {
                    if attempt.variant.rects && first_rect_detail.is_none() {
                        first_rect_detail = Some(error.detail.clone());
                    }
                    last_error = Some((attempt.variant, error));
                }
            }
        }
        if any_ok {
            return Ok(direct_emitted);
        }
        let (failed_variant, mut error) = last_error.expect("emit_only_attempts is never empty");
        if self.variant.rects && !failed_variant.rects {
            if let Some(first) = first_rect_detail {
                error.detail =
                    format!("rectangle pipeline: {first}; triangle fallback: {}", error.detail);
            }
            let key =
                graphics_pso_key_for(&self.shaders, &self.input, failed_variant, self.masked);
            return Err((key, error));
        }
        Err((self.key, error))
    }

    fn emit_only_as(&self, variant: GraphicsVariant, compact: bool) -> Result<bool, BuildError> {
        let cpu = prepare_graphics_cpu(
            &self.shaders,
            &self.input,
            &self.map,
            variant,
            self.masked,
            compact,
        )?;
        if !variant.rects && cpu.triangle_geometry.is_none() {
            let (stage, reason) = if cpu.is_mesh {
                (Stage::Mesh, "mesh")
            } else {
                (Stage::Vertex, "vertex")
            };
            let _ = convert_cached(&cpu.primary_tr.host, stage)
                .map_err(|error| BuildError::new("msc", reason, error))?;
        }
        Ok(cpu.direct_fragment.is_some())
    }
}

/// CPU-only graphics pipeline preparation shared by [`PipelineCompiler::make_graphics_as`]
/// and [`GraphicsWarmJob::emit_only_as`] so DXIL translation, compaction, triangle-attribute
/// linkage, MSC fragment conversion, and Direct MSL `.vmsl` emission cannot drift.
struct PreparedGraphicsCpu {
    is_mesh: bool,
    primary_shader: Arc<Shader>,
    pix_sh: Option<Arc<Shader>>,
    rdesc: RenderPipelineDesc,
    pixel_variant: PixelVariant,
    primary_tr: Arc<crate::pipeline::Translated>,
    pixel_tr: Option<Arc<crate::pipeline::Translated>>,
    triangle_geometry: Option<Vec<u8>>,
    color_outputs: Option<u8>,
    ps_conv: Option<(Arc<msc::Converted>, bool)>,
    direct_fragment: Option<super::super::metal_direct_msl::DirectFragment>,
}

/// Decides whether proactive mesh compaction (`VICTORY_METAL_MESH_COMPACT_ALWAYS`)
/// applies to `(shaders, variant, masked)`: `None` when not applicable, `Some(true)`
/// when compaction should be attempted, `Some(false)` when kept standalone.
fn proactive_mesh_compact_wanted(
    shaders: &[Arc<Shader>],
    variant: GraphicsVariant,
    masked: bool,
) -> Option<bool> {
    use crate::pipeline::mesh_compact::{self, Mode};
    let mode = mesh_compact::mode();
    if mode == Mode::Off || masked || variant.rects {
        return None;
    }
    let mesh = shaders.iter().find(|s| s.stage == "mesh")?;
    // The probe translates the pixel program: our CPU work, not the compiler's. `depth`
    // never compacts a pipeline with a pixel program, so it does not translate one.
    set_phase(Phase::Translate);
    let pixel = shaders.iter().find(|s| s.stage == "pixel");
    let pixel = match pixel {
        Some(_) if mode == Mode::Depth => Err(()),
        pixel => pixel
            .map(|ps| ps.translated_pixel(pixel_variant(&variant.colors, false, false)))
            .transpose()
            .map_err(drop),
    };
    Some(matches!(
        pixel,
        Ok(pixel)
            if mesh_compact::wanted(
                mode,
                mesh.container(),
                pixel.as_ref().map(|ps| ps.host.dxil.as_slice()),
            )
    ))
}

fn prepare_graphics_cpu(
    shaders: &[Arc<Shader>],
    input: &PipelineStateInput,
    map: &metal_render_map::RenderPipelineMap,
    variant: GraphicsVariant,
    masked: bool,
    compact: bool,
) -> Result<PreparedGraphicsCpu, BuildError> {
    set_phase(Phase::Translate);
    let mesh_sh = shaders.iter().find(|s| s.stage == "mesh").cloned();
    let vert_sh = shaders.iter().find(|s| s.stage == "vertex").cloned();
    let pix_sh = shaders.iter().find(|s| s.stage == "pixel").cloned();
    let (is_mesh, primary_shader) = match (mesh_sh, vert_sh) {
        (Some(ms), _) => (true, ms),
        (None, Some(vs)) => (false, vs),
        (None, None) => {
            return Err(BuildError::new(
                "pipeline",
                "primary_missing",
                "no vertex or mesh shader",
            ));
        }
    };
    // The masked twin is a vertex and pixel pipeline of triangles (`draw`'s choice): the
    // compacted, rectangle and linked forms of the pixel program have no masked form.
    if masked && (is_mesh || pix_sh.is_none() || variant.rects) {
        return Err(BuildError::new(
            "pipeline",
            "quad_mask",
            "a masked twin of a mesh, rectangle or depth-only pipeline",
        ));
    }

    let mut rdesc: RenderPipelineDesc = render_desc(map);
    apply_bound_formats(&mut rdesc, &variant);
    let pixel_variant = pixel_variant(&variant.colors, variant.rects, masked);
    let mut pixel_tr = pix_sh
        .as_ref()
        .map(|ps| ps.translated_pixel(pixel_variant))
        .transpose()
        .map_err(|error| BuildError::new("translation", "fragment_dxil", error))?;
    // A mesh pair compacted together (even with no trims): its fragment is not the
    // standalone pixel translation; the direct MSL printer reprints the pair instead, and
    // only with `VICTORY_SHADER_DIRECT_MSL_PS_COMPACT=1`.
    let mut mesh_compacted = false;
    let standalone = if compact && is_mesh {
        None
    } else {
        primary_shader.translated_arc()
    };
    let primary_tr = match standalone {
        Some(translation) => translation,
        None if is_mesh => {
            let mesh = if let Some(pixel) = &pix_sh {
                let (mesh, fragment) = crate::shader_cache::mesh_pair(
                    primary_shader.container(),
                    pixel.container(),
                    pixel_variant.integer_targets,
                )
                .map_err(|error| {
                    BuildError::new(
                        "translation",
                        "mesh_pair_compaction",
                        format_args!("mesh compaction: {error}"),
                    )
                })?;
                pixel_tr = Some(pixel.compacted_translation(fragment).map_err(|error| {
                    BuildError::new("translation", "compacted_fragment_dxil", error)
                })?);
                mesh_compacted = true;
                mesh
            } else {
                crate::shader_cache::mesh_without_pixel(primary_shader.container()).map_err(
                    |error| {
                        BuildError::new(
                            "translation",
                            "mesh_compaction",
                            format_args!("mesh compaction: {error}"),
                        )
                    },
                )?
            };
            primary_shader
                .compacted_translation(mesh)
                .map_err(|error| BuildError::new("translation", "compacted_mesh_dxil", error))?
        }
        None => {
            return Err(BuildError::new(
                "translation",
                "vertex_dxil",
                "primary shader did not translate",
            ));
        }
    };
    let triangle_geometry = if let (Some(standalone), Some(pixel)) = (
        pixel_tr.as_ref().filter(|ps| ps.triangle_attributes),
        pix_sh.as_ref(),
    ) {
        let eligible = !is_mesh
            && !variant.rects
            && !masked
            && input.triangle_attribute_compatible()
            && shaders.iter().all(|s| matches!(s.stage, "vertex" | "pixel"));
        if !eligible {
            return Err(BuildError::new(
                "pipeline",
                "triangle_attribute_topology",
                "per-vertex fragment attributes require a vertex/fragment triangle PSO with strip cuts disabled",
            ));
        }
        let linked = crate::shader_cache::triangle_attribute_shaders(
            &primary_tr.host,
            pixel.container(),
            pixel_variant.integer_targets,
        )
        .map_err(|error| BuildError::new("translation", "triangle_attribute_linkage", error))?;
        if !standalone.host.same_bindings(&linked.fragment)
            || standalone.host.color_targets() != linked.fragment.color_targets()
        {
            return Err(BuildError::new(
                "translation",
                "triangle_attribute_linkage",
                "linked fragment changed its bindings or color targets",
            ));
        }
        pixel_tr = Some(pixel.compacted_translation(linked.fragment).map_err(|error| {
            BuildError::new("translation", "triangle_attribute_fragment", error)
        })?);
        Some(linked.geometry_dxil)
    } else {
        None
    };

    set_phase(Phase::Msc);
    let color_outputs = pixel_tr.as_ref().and_then(|ps| ps.host.color_targets());
    let ps_conv = match pixel_tr.as_deref() {
        Some(ps_tr) => {
            let stage = fragment_stage(&mut rdesc, color_outputs);
            let reason = if stage == Stage::FragmentDualSource {
                "fragment_dual_source"
            } else {
                "fragment"
            };
            let ps_conv = convert_cached(&ps_tr.host, stage)
                .map_err(|error| BuildError::new("msc", reason, error))?;
            Some((ps_conv, stage == Stage::FragmentDualSource))
        }
        None => {
            fragment_stage(&mut rdesc, Some(0));
            None
        }
    };

    // VICTORY_SHADER_DIRECT_MSL_PS=1: emit or load the direct MSL fragment `.vmsl`
    // entry here so both `emit_only` and `make_graphics_as` run the exact same gate.
    let direct_fragment = match (&ps_conv, pix_sh.as_deref(), pixel_tr.as_deref()) {
        (Some((ps_conv, dual_source)), Some(ps), Some(ps_tr))
            if super::super::metal_direct_msl::fragment_enabled()
                && super::super::metal_direct_msl::fragment_candidate(
                    !*dual_source
                        && !masked
                        && !variant.rects
                        && triangle_geometry.is_none()
                        && (!mesh_compacted || super::super::metal_direct_msl::fragment_forms().compact),
                ) =>
        {
            let pair = mesh_compacted.then(|| primary_shader.container());
            super::super::metal_direct_msl::fragment_source(
                ps,
                pixel_variant,
                &ps_tr.host,
                ps_conv,
                &primary_tr.host,
                pair,
            )
        }
        _ => None,
    };

    Ok(PreparedGraphicsCpu {
        is_mesh,
        primary_shader,
        pix_sh,
        rdesc,
        pixel_variant,
        primary_tr,
        pixel_tr,
        triangle_geometry,
        color_outputs,
        ps_conv,
        direct_fragment,
    })
}

impl PipelineCompiler {
    pub(super) fn prepare_graphics(
        self: &Arc<Self>,
        shaders: &[Arc<Shader>],
        input: &PipelineStateInput,
        pipeline: &Arc<GraphicsPipeline>,
        variant: GraphicsVariant,
        masked: bool,
    ) -> Prepared<MetalGraphics> {
        let compiler = self.clone();
        let key = graphics_pso_key_for(shaders, input, variant, masked);
        let shaders = shaders.to_vec();
        let input = input.clone();
        let pipeline = pipeline.clone();
        let mesh = shaders.iter().any(|s| s.stage == "mesh");
        let fragment = shaders.iter().any(|s| s.stage == "pixel");
        Prepared::Compile(
            render_archive_slot(key, fragment.then_some(1), mesh, variant.rects),
            Box::new(move || {
                // Phase 1 (translation, MSC) holds no archive shard; only the
                // archive phase in `render_pso` marks it ([`super::super::metal_pso_worker::archive_phase`]).
                describe_job(|| {
                    shaders.iter().map(|shader| format!("{}={}", shader.stage, shader.hash)).collect::<Vec<_>>().join(" ")
                });
                compile_with_rect_fallback(
                    variant,
                    |chosen| {
                        let key = if chosen.rects == variant.rects {
                            key
                        } else {
                            graphics_pso_key_for(&shaders, &input, chosen, masked)
                        };
                        compiler.failures.compile(key, || {
                            compiler.make_graphics(key, &shaders, &input, &pipeline.map, chosen, masked)
                                .map_err(|error| error.detail)
                        })
                    },
                    |error| rectangles::warn_fallback(&shaders, error),
                )
            }),
        )
    }

    pub(super) fn get_depth_stencil(&self, desc: &DepthStencilDesc) -> Result<DepthStencilState, String> {
        if let Some(s) = self.depth_stencils.lock().unwrap_or_else(|e| e.into_inner()).get(desc) {
            return Ok(s.clone());
        }
        let s = self.device.new_depth_stencil_state(desc).map_err(|e| e.to_string())?;
        self.depth_stencils.lock().unwrap_or_else(|e| e.into_inner()).insert(*desc, s.clone());
        Ok(s)
    }

    pub(super) fn make_graphics(
        &self,
        key: [u8; 32],
        shaders: &[Arc<Shader>],
        input: &PipelineStateInput,
        map: &metal_render_map::RenderPipelineMap,
        variant: GraphicsVariant,
        masked: bool,
    ) -> Result<MetalGraphics, BuildError> {
        // VICTORY_METAL_MESH_COMPACT_ALWAYS (`pipeline::mesh_compact`): any failure of the
        // compacted pipeline builds it again exactly as with the lever off.
        use crate::pipeline::mesh_compact::COUNTS;
        match proactive_mesh_compact_wanted(shaders, variant, masked) {
            Some(true) => match self.make_graphics_as(key, shaders, input, map, variant, false, true) {
                Ok(graphics) => {
                    COUNTS.compacted();
                    return Ok(graphics);
                }
                Err(error) => {
                    COUNTS.fell_back();
                    let mesh_hash = shaders
                        .iter()
                        .find(|s| s.stage == "mesh")
                        .map_or("", |s| s.hash.as_str());
                    tracing::debug!(mesh = %mesh_hash, error = %error.detail, "Metal compacted mesh pipeline failed; standalone");
                }
            },
            Some(false) => COUNTS.kept(),
            None => {}
        }
        self.make_graphics_as(key, shaders, input, map, variant, masked, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn make_graphics_as(
        &self,
        key: [u8; 32],
        shaders: &[Arc<Shader>],
        input: &PipelineStateInput,
        map: &metal_render_map::RenderPipelineMap,
        variant: GraphicsVariant,
        masked: bool,
        compact: bool,
    ) -> Result<MetalGraphics, BuildError> {
        // The PSO key this attempt builds; a rectangle fallback appends its
        // own (`rects=false`) after the rectangle pipeline's.
        describe_job(|| format!("pso={} rects={}", blake3::Hash::from_bytes(key), variant.rects));
        let _pool = victory_metal::Pool::new();
        let PreparedGraphicsCpu {
            is_mesh,
            primary_shader,
            pix_sh,
            mut rdesc,
            pixel_variant,
            mut primary_tr,
            mut pixel_tr,
            triangle_geometry,
            color_outputs,
            ps_conv,
            direct_fragment,
        } = prepare_graphics_cpu(shaders, input, map, variant, masked, compact)?;

        // VICTORY_METAL_MESH_PSO_HINTS; the graphics key carries the lever.
        let hints_on = crate::pipeline::pso_hints::enabled();
        let title_hints = |mesh| msc::RenderPipelineHints::for_title(mesh, None, hints_on);
        // VICTORY_METAL_MESH_TG_CAP; the graphics key of a mesh pipeline carries the lever.
        let mesh_tg_cap = crate::pipeline::mesh_tg_cap::enabled();
        rdesc.hints = title_hints(None);
        let triangle_list_only = triangle_geometry.is_some();

        let (pixel_library, mut pixel_top, dual_source) = match ps_conv {
            Some((ps_conv, dual_source)) => {
                let reason = if dual_source { "fragment_dual_source" } else { "fragment" };
                let ps_lib = self.library(&ps_conv.metallib)
                    .map_err(|error| BuildError::new("library", reason, error))?;
                let top = ps_conv.top_level.clone();
                (Some((ps_lib, ps_conv)), Some(top), dual_source)
            }
            None => (None, None, false),
        };

        let attachmentless = variant.colors == [0; 8] && variant.depth == 0 && variant.stencil == 0;
        let mut ds_desc = if attachmentless {
            DepthStencilDesc { depth_compare: sys::WMTCompareFunction::WMTCompareFunctionAlways.0, ..Default::default() }
        } else {
            depth_stencil_desc(&map.depth_stencil)
        };
        // VICTORY_NO_DEPTH_WRITE: only the depth-stencil state changes, not
        // the render pipeline, its key or its archive entry.
        let no_depth_write = ds_desc.depth_write
            && variant.depth != 0
            && super::super::metal_picture::no_depth_write(pix_sh.as_deref().map(|ps| ps.hash.as_str()));
        if no_depth_write {
            ds_desc.depth_write = false;
            super::super::metal_picture::count(super::super::metal_picture::Count::NoDepthWritePipelines, 1);
            tracing::info!(
                pixel = pix_sh.as_deref().map_or("none", |ps| ps.hash.as_str()),
                primary = primary_shader.hash.as_str(),
                depth = variant.depth,
                colors = ?variant.colors,
                rects = variant.rects,
                "Metal pipeline gets no depth write (VICTORY_NO_DEPTH_WRITE)"
            );
        }
        let depth_stencil = self.get_depth_stencil(&ds_desc)
            .map_err(|error| BuildError::new("pipeline", "depth_stencil_state", error))?;
        let raster = raster_state(&map.raster);

        let pixel = pixel_library.as_ref().map(|(lib, shader)| (lib.as_ref(), shader.entry.as_str()));
        // VICTORY_SHADER_DIRECT_MSL_PS=1: the pixel program as a direct MSL fragment where it
        // prints and links with the producer's outputs (`metal_direct_msl`), its library from
        // a `.dmsl.metallib` when one was compiled offline; the MSC pair above stays the
        // fallback for every step that fails. Skipped variants are counted.
        let direct_library = direct_fragment
            .zip(pix_sh.as_deref())
            .and_then(|(fragment, ps)| {
                let (library, from_air) =
                    self.direct_fragment_library(&fragment.direct, &ps.hash, &fragment.entry)?;
                Some((library, fragment.entry, from_air))
            });
        let direct_pixel = direct_library.as_ref().map(|(lib, _, _)| (lib.as_ref(), victory_shader::msl::ENTRY));
        let direct_entry = direct_library.as_ref().map_or("", |(_, entry, _)| entry.as_str());
        // A fragment from its `.dmsl.metallib` never shares an archive key with one Metal
        // compiled from source (`metal_direct_msl::air_apart`).
        let direct_from_air = direct_library.as_ref().is_some_and(|(_, _, from_air)| *from_air);
        let direct_hash = pix_sh.as_deref().map_or("", |ps| ps.hash.as_str());
        let mesh_desc = |payload_memory_length, hints| MeshPipelineDesc {
            colors: rdesc.colors,
            depth_format: rdesc.depth_format,
            stencil_format: rdesc.stencil_format,
            sample_count: rdesc.sample_count,
            alpha_to_coverage: rdesc.alpha_to_coverage,
            payload_memory_length,
            hints,
            tg_cap: Default::default(),
        };
        let geometry_stage = if variant.rects {
            if is_mesh {
                return Err(BuildError::new("pipeline", "rectangle_primary", "rectangle list requires a vertex shader"));
            }
            Some(GeometryStage::Rectangle(pixel_tr.as_ref().map(|ps| &ps.host)))
        } else {
            triangle_geometry.as_deref().map(GeometryStage::TriangleAttributes)
        };
        let pso_start;
        let (pso, primary_conv, geometry, vertex_slots) = if let Some(stage) = geometry_stage {
            pso_start = Instant::now();
            // Geometry emulation picks its threadgroups per draw: no size hint.
            let (pso, vertex, config, slots) = self.geometry_pipeline(
                key, &primary_tr.host, stage, input, map, pixel, color_outputs, mesh_desc(0, title_hints(None)),
            )?;
            (pso, Arc::new(vertex), Some(config), slots)
        } else if is_mesh {
            let mut primary_conv = convert_cached(&primary_tr.host, Stage::Mesh)
                .map_err(|error| BuildError::new("msc", "mesh", error))?;
            let primary_lib = self.library(&primary_conv.metallib)
                .map_err(|error| BuildError::new("library", "mesh", error))?;
            let build = |primary: &msc::Converted,
                         lib: &victory_metal::Object,
                         pixel: Option<(&victory_metal::Object, &str)>| {
                // Every draw dispatches the reflected threadgroup (`mesh_tg` below)
                // and there is no object stage.
                let mdesc = MeshPipelineDesc {
                    tg_cap: primary.mesh_caps(mesh_tg_cap),
                    ..mesh_desc(
                        primary.payload_memory_length.min(u16::MAX as u32) as u16,
                        title_hints(Some(primary.threadgroup)),
                    )
                };
                self.render_pso(key, true, color_outputs, |archive| {
                    self.device.mesh_pipeline_desc_with_archive(
                        None, (lib, &primary.entry), pixel, &mdesc, archive,
                    )
                })
            };
            pso_start = std::time::Instant::now();
            let direct = direct_pixel.and_then(|fragment| {
                let mdesc = MeshPipelineDesc {
                    tg_cap: primary_conv.mesh_caps(mesh_tg_cap),
                    ..mesh_desc(
                        primary_conv.payload_memory_length.min(u16::MAX as u32) as u16,
                        title_hints(Some(primary_conv.threadgroup)),
                    )
                };
                let archived = std::cell::Cell::new(false);
                let made = self.direct_render_pso(super::super::metal_direct_msl::fragment_pso_key(key, direct_from_air), true, direct_from_air, color_outputs, |archive| {
                    let made = self.device.mesh_pipeline_desc_with_archive(
                        None, (&primary_lib, &primary_conv.entry), Some(fragment), &mdesc, archive,
                    );
                    archived.set(matches!(made, Ok((_, victory_metal::archive::RenderArchiveStatus::Hit))));
                    made
                });
                super::super::metal_direct_msl::fragment_pso(made, archived.get(), direct_from_air, direct_hash, direct_entry)
            });
            let result = match direct {
                Some(pso) => Ok(pso),
                None => build(&primary_conv, &primary_lib, pixel),
            };
            let pso = match (result, pix_sh.as_ref()) {
                // A proactive compacted pair (`compact`) is this pair already: the caller
                // falls back to the standalone pipeline instead.
                (Err(error), Some(pixel))
                    if !compact && error.0.contains("Total mesh size") && error.0.contains("exceeds") =>
                {
                    set_phase(Phase::Translate);
                    let (mesh, fragment) =
                        crate::shader_cache::mesh_pair(
                            primary_shader.container(),
                            pixel.container(),
                            pixel_variant.integer_targets,
                        )
                        .map_err(|compaction| BuildError::new("translation", "mesh_pair_compaction", format_args!("{error}; mesh compaction: {compaction}")))?;
                    let mesh_tr = primary_shader.compacted_translation(mesh)
                        .map_err(|error| BuildError::new("translation", "compacted_mesh_dxil", error))?;
                    let fragment_tr = pixel.compacted_translation(fragment)
                        .map_err(|error| BuildError::new("translation", "compacted_fragment_dxil", error))?;
                    set_phase(Phase::Msc);
                    let mesh = convert_cached(&mesh_tr.host, Stage::Mesh)
                        .map_err(|error| BuildError::new("msc", "compacted_mesh", error))?;
                    let stage = if dual_source { Stage::FragmentDualSource } else { Stage::Fragment };
                    let fragment = convert_cached(&fragment_tr.host, stage)
                        .map_err(|error| BuildError::new("msc", "compacted_fragment", error))?;
                    let mesh_lib = self.library(&mesh.metallib)
                        .map_err(|error| BuildError::new("library", "compacted_mesh", error))?;
                    let fragment_lib = self.library(&fragment.metallib)
                        .map_err(|error| BuildError::new("library", "compacted_fragment", error))?;
                    let pso = build(&mesh, &mesh_lib, Some((&fragment_lib, fragment.entry.as_str())))
                        .map_err(|error| BuildError::new("pipeline", "compacted_mesh_pso", error))?;
                    primary_tr = mesh_tr;
                    pixel_tr = Some(fragment_tr);
                    primary_conv = mesh;
                    pixel_top = Some(fragment.top_level.clone());
                    pso
                }
                (other, _) => other.map_err(|error| BuildError::new("pipeline", "mesh_pso", error))?,
            };
            (pso, primary_conv, None, 0)
        } else {
            let primary_conv = convert_cached(&primary_tr.host, Stage::Vertex)
                .map_err(|error| BuildError::new("msc", "vertex", error))?;
            let primary_lib = self.library(&primary_conv.metallib)
                .map_err(|error| BuildError::new("library", "vertex", error))?;
            let (attrs, layouts, slots) = build_vertex_layout(input, map, &primary_conv.vertex_inputs, &variant.strides);
            // `VM_NewRenderPipelineWithVertex` takes no mutability hints.
            if !attrs.is_empty() {
                rdesc.hints = Default::default();
            }
            pso_start = std::time::Instant::now();
            let direct = direct_pixel.and_then(|fragment| {
                let archived = std::cell::Cell::new(false);
                let made = self.direct_render_pso(super::super::metal_direct_msl::fragment_pso_key(key, direct_from_air), false, direct_from_air, color_outputs, |archive| {
                    let made = self.device.render_pipeline_desc_with_archive(
                        (&primary_lib, &primary_conv.entry),
                        Some(fragment),
                        &rdesc,
                        &attrs,
                        &layouts,
                        archive,
                    );
                    archived.set(matches!(made, Ok((_, victory_metal::archive::RenderArchiveStatus::Hit))));
                    made
                });
                super::super::metal_direct_msl::fragment_pso(made, archived.get(), direct_from_air, direct_hash, direct_entry)
            });
            let pso = match direct {
                Some(pso) => pso,
                None => self
                    .render_pso(key, false, color_outputs, |archive| {
                        self.device.render_pipeline_desc_with_archive(
                            (&primary_lib, &primary_conv.entry),
                            pixel,
                            &rdesc,
                            &attrs,
                            &layouts,
                            archive,
                        )
                    })
                    .map_err(|error| BuildError::new("pipeline", "render_pso", error))?,
            };
            (pso, primary_conv, None, slots)
        };

        if triangle_list_only {
            tracing::info!(?shaders, key = %blake3::Hash::from_bytes(key), "Metal triangle attribute geometry pipeline created");
        }
        if dual_source {
            tracing::info!(?shaders, key = %blake3::Hash::from_bytes(key), "Metal dual-source pipeline created");
        }
        GRAPHICS_PSO_US.fetch_add(pso_start.elapsed().as_micros() as u64, Ordering::Relaxed);
        GRAPHICS_PSOS.fetch_add(1, Ordering::Relaxed);
        let hinted = match (geometry.is_some(), is_mesh) {
            (false, true) => title_hints(Some(primary_conv.threadgroup)),
            (true, _) => title_hints(None),
            (false, false) => rdesc.hints,
        };
        crate::pipeline::pso_hints::COUNTS.record(
            hinted.mesh_tgsize_is_multiple_of_sgwidth,
            hinted.object_tgsize_is_multiple_of_sgwidth,
            hinted.immutable_buffers != 0,
        );
        if is_mesh && geometry.is_none() {
            crate::pipeline::mesh_tg_cap::SKIPPED.record(
                crate::pipeline::mesh_tg_cap::asked(),
                mesh_tg_cap,
                primary_conv.mesh_caps(mesh_tg_cap).any(),
            );
        }
        let mesh_tg = if is_mesh {
            let [x, y, z] = primary_conv.threadgroup;
            if x > 0 { [u64::from(x), u64::from(y.max(1)), u64::from(z.max(1))] } else { [128, 1, 1] }
        } else {
            [1, 1, 1]
        };
        #[cfg(feature = "diagnostics")]
        if is_mesh {
            tracing::info!(
                ?shaders, ?mesh_tg, object_tg = ?[1, 1, 1],
                payload_memory_length = primary_conv.payload_memory_length,
                "Metal mesh pipeline created"
            );
        }

        let rect_elements: Vec<(u32, u32, u32)> = input
            .elements
            .iter()
            .zip(&map.vertex.attributes)
            .filter(|(el, _)| el.slot_class == metal_render_map::d3d12_input_class::PER_VERTEX_DATA)
            .map(|(el, amap)| (el.input_slot, amap.offset, crate::resource::pc_format(el.format as u32)))
            .collect();

        let stencil_writes = |face: &StencilOpDesc| {
            // Metal stencil operation 0 is Keep.
            face.enabled && face.write_mask != 0
                && [face.stencil_fail_op, face.depth_fail_op, face.depth_stencil_pass_op]
                    .iter().any(|&op| op != 0)
        };
        let color_writes = if pixel_tr.is_some() {
            rdesc.colors.iter().enumerate().fold(0, |mask, (slot, color)| {
                mask | (u8::from(color.write_mask != 0) << slot)
            })
        } else {
            0
        };
        let trace_color_writes = if pass_trace().is_some() || scene_writers::dir().is_some() { color_writes } else { 0 };
        let writes_memory = |t: &crate::pipeline::Translated| t.stores || t.image_stores;
        // Without attachments, a shader's UAVs are the output. Bindless
        // addresses and atomics need ordering even with incomplete reflection.
        let writes_shader_memory = attachmentless || writes_memory(&primary_tr) || pixel_tr.as_deref().is_some_and(writes_memory);
        let read_only = |t: &crate::pipeline::Translated| stage_read_only(t.stores, t.image_stores, &t.host.root_uavs);
        let read_only_stages = read_only(&primary_tr) && pixel_tr.as_deref().is_none_or(read_only);
        let (primary_uav_table_offsets, primary_uav_root_offsets) =
            uav_root_offsets(&primary_tr.host, &primary_conv.top_level);
        let (pixel_uav_table_offsets, pixel_uav_root_offsets) =
            match (pixel_tr.as_deref(), pixel_top.as_ref()) {
                (Some(tr), Some(top)) => uav_root_offsets(&tr.host, top),
                _ => (Vec::new(), Vec::new()),
            };
        Ok(MetalGraphics {
            pso,
            depth_stencil,
            no_depth_write,
            depth_write: ds_desc.depth_write,
            depth_compare: ds_desc.depth_compare,
            stencil_write: stencil_writes(&ds_desc.front) || stencil_writes(&ds_desc.back),
            stencil_test: [&ds_desc.front, &ds_desc.back].into_iter()
                .any(|face| face.enabled && face.compare_func != sys::WMTCompareFunction::WMTCompareFunctionAlways.0),
            depthless: OnceLock::new(),
            depthless_gate: Default::default(),
            trim_twins: Default::default(),
            color_formats: rdesc.colors.map(|color| color.pixel_format),
            trim_writes: super::super::metal_tbdr_trim_color::trim_writes(color_writes, rdesc.alpha_to_coverage),
            raster,
            primary_shader,
            primary_translation: primary_tr,
            primary_top: primary_conv.top_level.clone(),
            pixel_shader: pix_sh,
            pixel_translation: pixel_tr,
            trace_color_writes,
            color_writes,
            pixel_top,
            needs_draw_params: primary_conv.needs_draw_params,
            mesh: is_mesh,
            geometry,
            triangle_list_only,
            mesh_tg,
            vertex_slots,
            inputs: input.elements.clone(),
            rect_elements,
            depth_format: rdesc.depth_format,
            stencil_format: rdesc.stencil_format,
            sample_count: rdesc.sample_count,
            name: format!("{shaders:?}"),
            writes_shader_memory,
            read_only_stages,
            primary_uav_table_offsets,
            pixel_uav_table_offsets,
            primary_uav_root_offsets,
            pixel_uav_root_offsets,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_input() -> PipelineStateInput {
        use metal_render_map::{
            BlendDesc, DepthStencilDesc as MapDepthStencilDesc, RasterizerDesc, RtBlend,
            StencilFaceDesc,
        };
        PipelineStateInput {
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
            depth_stencil: MapDepthStencilDesc {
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
            elements: Vec::new(),
        }
    }

    #[test]
    fn shared_cpu_prep_validates_primary_and_masked_invariants() {
        let input = test_input();
        let map = metal_render_map::map_pipeline_state(&input);
        let base = GraphicsVariant {
            strides: [0; 32],
            colors: [80, 0, 0, 0, 0, 0, 0, 0],
            depth: 252,
            stencil: 0,
            rects: false,
        };

        // Missing primary shader is rejected identically for both emit_only and make_graphics_as.
        let err = prepare_graphics_cpu(&[], &input, &map, base, false, false)
            .err()
            .expect("empty shader list must fail");
        assert!(err.detail.contains("no vertex or mesh shader"));

        // Masked twin of a mesh, rect, or depth-only pipeline is rejected before translation.
        let mesh = vec![Shader::for_warmup("mesh", b"mesh".to_vec())];
        let err = prepare_graphics_cpu(&mesh, &input, &map, base, true, false)
            .err()
            .expect("masked mesh must fail");
        assert!(err.detail.contains("masked twin"));

        let vs_only = vec![Shader::for_warmup("vertex", b"vs".to_vec())];
        let err = prepare_graphics_cpu(&vs_only, &input, &map, base, true, false)
            .err()
            .expect("masked depth-only must fail");
        assert!(err.detail.contains("masked twin"));

        let vs_ps = vec![
            Shader::for_warmup("vertex", b"vs".to_vec()),
            Shader::for_warmup("pixel", b"ps".to_vec()),
        ];
        let rect = GraphicsVariant { rects: true, ..base };
        let err = prepare_graphics_cpu(&vs_ps, &input, &map, rect, true, false)
            .err()
            .expect("masked rect must fail");
        assert!(err.detail.contains("masked twin"));
    }
}
