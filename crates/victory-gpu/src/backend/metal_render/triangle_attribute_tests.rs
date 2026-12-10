// Synthetic GFX10 shader containers. The runtime parses and translates these
// exactly as it would the bytes supplied by a D3D12.X title.
use victory_shader::FourCC;

fn put32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn signature(elements: &[(&str, u32, u32, u32)]) -> Vec<u8> {
    let mut bytes = vec![0; 8 + 32 * elements.len()];
    put32(&mut bytes, 0, elements.len() as u32);
    put32(&mut bytes, 4, 8);
    for (i, &(name, kind, row, mask)) in elements.iter().enumerate() {
        let at = 8 + i * 32;
        let name_offset = bytes.len() as u32;
        put32(&mut bytes, at + 4, name_offset);
        put32(&mut bytes, at + 12, kind);
        put32(&mut bytes, at + 16, 3); // float32
        put32(&mut bytes, at + 20, row);
        put32(&mut bytes, at + 24, mask);
        bytes.extend(name.bytes().chain([0]));
    }
    bytes
}

fn container(pixel: bool, words: &[u32], inputs: &[u8], outputs: &[u8]) -> Vec<u8> {
    // FSSM stage record and semantics follow native.rs's synthetic fixtures.
    let record = 0x68;
    let stage = record + 0x54;
    let code = stage + 0x14c + 8 * 404;
    let mut payload = vec![0; code];
    put64(&mut payload, 0, 6);
    for offset in [8, 16, 24, 32, 40, 48, 72, 96] {
        put64(&mut payload, offset, 0xdead_beef_dead_beef);
    }
    put64(&mut payload, if pixel { 48 } else { 40 }, record as u64);
    put64(&mut payload, record, code as u64);
    put64(&mut payload, record + 8, (words.len() * 4) as u64);
    put32(&mut payload, record + 0x14, 1 << 5);
    put32(&mut payload, record + 0x50, 16 | 31 << 20);
    if pixel {
        payload[stage + 0x24..stage + 0x2c].copy_from_slice(&[6, 0, 1, 0, 0, 0, 0, 0]);
        put32(&mut payload, stage + 0x124, 1);
        put32(&mut payload, stage + 0x134, 2); // perspective center I/J
        for mrt in 0..8 {
            put32(&mut payload, stage + 0x14c + mrt * 404, u32::MAX);
        }
    } else {
        payload[stage + 0x24..stage + 0x2e].copy_from_slice(&[6, 0, 15, 4, 0, 6, 1, 1, 8, 0]);
        put32(&mut payload, stage + 0xc4, 2);
        payload[stage + 0xc8..stage + 0xce].copy_from_slice(&[6, 0, 0, 0, 0, 0]);
        put32(&mut payload, stage + 0x188, 1);
    }
    payload.extend(words.iter().flat_map(|word| word.to_le_bytes()));
    let mut fssm = b"FSSM".to_vec();
    fssm.extend(0x101u32.to_le_bytes());
    fssm.extend((payload.len() as u64).to_le_bytes());
    fssm.extend(payload);
    let mut compressed = vec![0; zlib_rs::compress_bound(fssm.len())];
    let (stream, result) =
        zlib_rs::compress_slice(&mut compressed, &fssm, zlib_rs::DeflateConfig::new(6));
    assert_eq!(result, zlib_rs::ReturnCode::Ok);
    let mut xbch = b"XBCH".to_vec();
    xbch.extend(3u32.to_le_bytes());
    xbch.extend((stream.len() as u64).to_le_bytes());
    xbch.extend((fssm.len() as u64).to_le_bytes());
    xbch.extend_from_slice(stream);
    let mut dxil = vec![0; 0x18];
    dxil.extend(b"XDAT");
    dxil.extend(1u32.to_le_bytes());
    dxil.extend(0x24u32.to_le_bytes());
    dxil.extend(0xdu32.to_le_bytes());
    dxil.extend(0x30u32.to_le_bytes());
    dxil.extend((xbch.len() as u32).to_le_bytes());
    dxil.extend(xbch);
    let parts: [(FourCC, &[u8]); 3] = [
        (FourCC::DXIL, &dxil),
        (FourCC::ISG1, inputs),
        (FourCC::OSG1, outputs),
    ];
    let mut bytes = vec![0; 32 + 4 * parts.len()];
    bytes[..4].copy_from_slice(b"DXBC");
    put32(&mut bytes, 20, 1);
    put32(&mut bytes, 28, parts.len() as u32);
    for (index, (kind, data)) in parts.iter().enumerate() {
        let offset = bytes.len() as u32;
        put32(&mut bytes, 32 + 4 * index, offset);
        bytes.extend(kind.0);
        bytes.extend((data.len() as u32).to_le_bytes());
        bytes.extend_from_slice(data);
    }
    let total = bytes.len() as u32;
    put32(&mut bytes, 24, total);
    bytes
}

fn vertex() -> Vec<u8> {
    container(
        false,
        &[
            0xf800_00cf,
            0x0706_0504, // exp pos0 v4, v5, v6, v7
            0xf800_0a01,
            8, // exp param0 v8 done
            0xbf81_0000,
        ],
        &signature(&[("POSITION", 0, 0, 15), ("TEXCOORD", 0, 1, 1)]),
        &signature(&[("TEXCOORD", 0, 0, 1), ("SV_Position", 1, 1, 15)]),
    )
}

fn fragment(linked: bool) -> Vec<u8> {
    let mut words = vec![0x7e04_0280, 0x7e06_02f2]; // v2 = 0.0, v3 = 1.0
    for (dst, i, j) in if linked {
        [(4, 2, 2), (5, 3, 2), (6, 2, 3)]
    } else {
        [(4, 0, 1), (5, 0, 1), (6, 0, 1)]
    } {
        words.push(0xc800_0000 | (dst << 18) | i); // v_interp_p1_f32
        words.push(0xc801_0000 | (dst << 18) | j); // v_interp_p2_f32
    }
    words.extend([0xf800_180f, 0x0306_0504, 0xbf81_0000]); // exp mrt0 v4,v5,v6,v3
    container(
        true,
        &words,
        &signature(&[("TEXCOORD", 0, 0, 1)]),
        &signature(&[("SV_Target", 64, 0, 15)]),
    )
}

#[test]
fn synthetic_triangle_translates() {
    use victory_shader::emit::*;
    let vs = translate(&vertex()).expect("vertex");
    let ordinary = translate(&fragment(false)).expect("ordinary fragment");
    assert!(!pixel_needs_triangle_attributes(&ordinary));
    let pixel = fragment(true);
    assert!(pixel_needs_triangle_attributes(
        &translate(&pixel).expect("per-vertex fragment")
    ));
    translate_triangle_attribute_shaders(&vs, &pixel, 0).expect("triangle geometry linkage");
}

/// Offline warm-up's triangle attribute fragment reads the program it parsed
/// for the stage: one native parse for the stage, the translation and the
/// linkage, and the library the parsing emitter makes.
#[test]
fn warm_up_links_triangle_attributes_from_one_native_parse() {
    use victory_shader::native::native_parses;
    let pixel = fragment(true);
    let before = native_parses();
    let program = crate::pipeline::frontend::Program::parse(&pixel).expect("parses");
    let (frontend, translation) = crate::pipeline::translate_parsed(
        &pixel, program, std::time::Duration::ZERO, crate::shader_cache::PixelVariant::default(),
    );
    let translation = translation.expect("per-vertex fragment");
    assert!(translation.triangle_attributes);
    let host = crate::pipeline::warm_host(&pixel, &frontend, translation).expect("linked fragment");
    assert_eq!(native_parses() - before, 1);
    let fragment = victory_shader::emit::translate_triangle_attribute_fragment(&pixel, 0).unwrap();
    assert_eq!(host.dxil, fragment.dxil);
}

#[cfg(windows)]
mod gpu {
    use super::super::*;
    use super::{fragment, vertex};
    use metal_render_map::{
        BlendDesc, DrawRaster, InputElement, RasterizerDesc, RtBlend, StencilFaceDesc,
    };
    use victory_metal::blit::ReadbackBuffer;
    use victory_metal::render::ColorAttachment;
    use victory_metal::texture::TextureDescriptor;

    const SIZE: u32 = 16;
    const INDEX_OFFSET: u64 = 256;
    const VALUES: [f32; 3] = [0.125, 0.5, 0.875];

    fn input() -> PipelineStateInput {
        let blend = RtBlend {
            blend_enable: false,
            logic_op_enable: false,
            src_blend: 2,
            dest_blend: 1,
            blend_op: 1,
            src_blend_alpha: 2,
            dest_blend_alpha: 1,
            blend_op_alpha: 1,
            logic_op: 4,
            render_target_write_mask: 15,
        };
        let stencil = StencilFaceDesc {
            fail_op: 1,
            depth_fail_op: 1,
            pass_op: 1,
            func: 8,
        };
        PipelineStateInput {
            blend: BlendDesc {
                alpha_to_coverage: false,
                independent_blend_enable: false,
                render_targets: [blend; 8],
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
            depth_stencil: metal_render_map::DepthStencilDesc {
                depth_enable: false,
                depth_write_mask: false,
                depth_func: 8,
                stencil_enable: false,
                stencil_read_mask: 255,
                stencil_write_mask: 255,
                front: stencil,
                back: stencil,
            },
            rtv_formats: [2, 0, 0, 0, 0, 0, 0, 0], // RGBA32_FLOAT
            num_render_targets: 1,
            dsv_format: 0,
            sample_count: 1,
            primitive_topology_type: 3,
            strip_cut: 0,
            elements: [("POSITION", 2, 0), ("TEXCOORD", 41, 16)]
                .into_iter()
                .map(|(name, format, offset)| InputElement {
                    semantic_name: name.into(),
                    semantic_index: 0,
                    format,
                    input_slot: 0,
                    aligned_byte_offset: offset,
                    slot_class: 0,
                    instance_step_rate: 0,
                })
                .collect(),
        }
    }

    #[test]
    #[ignore = "requires the native Metal Wine bridge and exclusive GPU worker"]
    fn triangle_attribute_draw_readback() {
        configure_shader_target();
        let backend =
            crate::backend::metal::backend().expect("VICTORY_METAL=render and staged Wine bridge");
        let _pool = victory_metal::Pool::new();
        let device = &backend.device;
        let queue = device.new_queue(4).unwrap();
        let residency = ResidencySet::new(device).unwrap();
        queue.add_residency_set(&residency);

        let target = device
            .new_texture(&TextureDescriptor {
                pixel_format: sys::WMTPixelFormat::WMTPixelFormatRGBA32Float,
                width: SIZE,
                height: SIZE,
                usage: sys::WMTTextureUsage::WMTTextureUsageRenderTarget,
                ..Default::default()
            })
            .unwrap();
        let readback = ReadbackBuffer::new(device, (SIZE * SIZE * 16) as usize).unwrap();
        residency.add(&[
            target.residency_allocation().unwrap(),
            readback.buffer().residency_allocation(),
        ]);
        let ring = DataRing::new(device, &residency, 4096).unwrap();

        // The first two vertices are sentinels. Drawing from zero would
        // paint no triangle. The indexed case also skips a sentinel index.
        let vertices = [
            [0.0f32, 0.0, 0.0, 1.0, 99.0],
            [0.0, 0.0, 0.0, 1.0, 99.0],
            [-1.0, -1.0, 0.5, 1.0, VALUES[0]],
            [1.0, -1.0, 0.5, 1.0, VALUES[1]],
            [-1.0, 1.0, 0.5, 1.0, VALUES[2]],
        ];
        let indices = [99u16, 1, 0, 2];
        // SAFETY: the ring is mapped, has sufficient space, and no GPU
        // work references it until the subsequent command buffer commits.
        unsafe {
            std::ptr::copy_nonoverlapping(
                vertices.as_ptr().cast::<u8>(),
                ring.ptr,
                size_of_val(&vertices),
            );
            std::ptr::copy_nonoverlapping(
                indices.as_ptr().cast::<u8>(),
                ring.ptr.add(INDEX_OFFSET as usize),
                size_of_val(&indices),
            );
        }
        let mut table = [msc::VertexBufferEntry::default(); msc::VERTEX_TABLE_SLOTS];
        table[0] = msc::VertexBufferEntry {
            address: ring.buffer.gpu_address,
            length: size_of_val(&vertices) as u32,
            stride: 20,
        };
        let input = input();
        let vs = Shader::for_warmup("vertex", vertex());
        for (name, linked, indexed, expected) in [
            (
                "ordinary interpolation",
                false,
                false,
                [0.39453125, 0.39453125, 0.39453125, 1.0],
            ),
            (
                "triangle attributes (first vertex 2)",
                true,
                false,
                [VALUES[0], VALUES[1], VALUES[2], 1.0],
            ),
            (
                "triangle attributes (reversed indexed, first index 1, base vertex 2)",
                true,
                true,
                [VALUES[1], VALUES[0], VALUES[2], 1.0],
            ),
        ] {
            let ps = Shader::for_warmup("pixel", fragment(linked));
            assert_eq!(
                ps.translated()
                    .expect("pixel translation")
                    .triangle_attributes,
                linked
            );
            let shaders = [vs.clone(), ps];
            let pipeline = GraphicsPipeline::new(&shaders, &input);
            let variant = pipeline.declared_variant(&render_desc(&pipeline.map), false);
            let key = graphics_pso_key(&shaders, &input, variant);
            let pso = Arc::new(
                backend
                    .compiler
                    .make_graphics(key, &shaders, &input, &pipeline.map, variant, false)
                    .unwrap_or_else(|error| panic!("{name}: {}", error.detail)),
            );
            assert_eq!(pso.triangle_list_only, linked);
            assert_eq!(pso.geometry.is_some(), linked);

            let primitive_type = sys::WMTPrimitiveType::WMTPrimitiveTypeTriangle;
            let call = if indexed {
                MetalDrawCall::DrawIndexed {
                    primitive_type,
                    index_type: sys::WMTIndexType::WMTIndexTypeUInt16,
                    index_count: 3,
                    index_buffer: ring.buffer.clone(),
                    index_buffer_offset: INDEX_OFFSET + 2,
                    base_vertex: 2,
                    base_instance: 0,
                    instance_count: 1,
                }
            } else {
                MetalDrawCall::Draw {
                    primitive_type,
                    vertex_start: 2,
                    vertex_count: 3,
                    instance_count: 1,
                    base_instance: 0,
                }
            };

            let draw = MetalDrawCmd {
                pso,
                call,
                heap: None,
                sampler_heap: None,
                heap_slots: Some(vec![]),
                deferred_slots: vec![],
                primary_top: vec![],
                primary_tables: vec![],
                pixel_top: vec![],
                pixel_tables: vec![],
                targets: vec![],
                depth: None,
                dsv_read_only: Default::default(),
                raster: RecordedRaster {
                    grid: DrawRaster::Attachments,
                    viewport: None,
                    scissor: None,
                },
                blend_factor: None,
                stencil_ref: None,
                vertex_buffers: vec![(6, ring.buffer.clone(), 0)],
                staged_vbs: vec![],
                geometry_vertices: linked.then(|| Box::new(msc::vertex_table_bytes(&table))),
                depth_images: DepthImageSlots::empty(),
                depth_write_scope: None,
                cbv_write_queries: None,
                trace_uavs: vec![],
                census_textures: None,
                primary_guest_roots: vec![],
                pixel_guest_roots: vec![],
                primary_windows: Default::default(),
                pixel_windows: Default::default(),
            };
            let mut cursor = 512usize;
            let mut push_bytes = |bytes: &[u8]| {
                let offset = cursor;
                cursor += bytes.len().max(16).next_multiple_of(16);
                assert!(cursor <= ring.capacity);
                // SAFETY: aligned, disjoint region of the mapped ring; the
                // previous render pass has completed before staging again.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), ring.ptr.add(offset), bytes.len())
                };
                Some(offset as u64)
            };
            let zero = push_bytes(&[0; 16]).unwrap();
            let raster = draw.pso.raster;
            let mut steps = vec![
                Render::Pipeline {
                    pipeline: &draw.pso.pso,
                },
                Render::DepthStencil {
                    state: &draw.pso.depth_stencil,
                },
                Render::Rasterizer {
                    fill_mode: raster.fill_mode,
                    cull_mode: raster.cull_mode,
                    winding: raster.winding,
                    depth_clip_mode: raster.depth_clip_mode,
                    depth_bias: raster.depth_bias,
                    slope_scale: raster.slope_scale,
                    depth_bias_clamp: raster.depth_bias_clamp,
                },
                Render::Viewport(sys::WMTViewport {
                    originX: 0.0,
                    originY: 0.0,
                    width: f64::from(SIZE),
                    height: f64::from(SIZE),
                    znear: 0.0,
                    zfar: 1.0,
                }),
                Render::Scissor(sys::WMTScissorRect {
                    x: 0,
                    y: 0,
                    width: SIZE.into(),
                    height: SIZE.into(),
                }),
                Render::FragmentBuffer {
                    buffer: &ring.buffer,
                    offset: zero,
                    index: msc::ARGUMENT_BUFFER_BIND_POINT,
                },
            ];
            if linked {
                let bindings = RectangleBindings::stage(&draw, &mut push_bytes)
                    .expect("geometry draw staging");
                bindings.encode(&draw, &ring.buffer, None, None, &mut steps);
                assert!(
                    steps
                        .iter()
                        .any(|step| matches!(step, Render::DrawMesh { .. }))
                );
            } else {
                let params = [3u32, 1, 2, 0, 0].map(u32::to_le_bytes);
                let args = push_bytes(params.as_flattened()).unwrap();
                steps.extend([
                    Render::VertexBuffer {
                        buffer: &ring.buffer,
                        offset: zero,
                        index: msc::ARGUMENT_BUFFER_BIND_POINT,
                    },
                    Render::VertexBuffer {
                        buffer: &ring.buffer,
                        offset: args,
                        index: msc::DRAW_ARGS_BIND_POINT,
                    },
                    Render::VertexBuffer {
                        buffer: &ring.buffer,
                        offset: zero,
                        index: msc::UNIFORMS_BIND_POINT,
                    },
                    Render::VertexBuffer {
                        buffer: &ring.buffer,
                        offset: 0,
                        index: 6,
                    },
                    Render::Draw {
                        primitive_type,
                        vertex_start: 2,
                        vertex_count: 3,
                        instance_count: 1,
                        base_instance: 0,
                    },
                ]);
            }
            let cb = queue.command_buffer().unwrap();
            cb.render_pass(
                &[ColorAttachment {
                    texture: &target,
                    load_action: sys::WMTLoadAction::WMTLoadActionClear,
                    store_action: sys::WMTStoreAction::WMTStoreActionStore,
                    clear: [-1.0; 4],
                }],
                SIZE,
                SIZE,
                &steps,
            )
            .unwrap();
            let mut blit = cb.blit_encoder().unwrap();
            blit.copy_from_texture_to_buffer(
                &target,
                0,
                0,
                [0; 3],
                [SIZE.into(), SIZE.into(), 1],
                readback.buffer(),
                0,
                SIZE * 16,
                SIZE * SIZE * 16,
            );
            blit.finish();
            cb.commit();
            cb.wait().expect("GPU completed");
            // SAFETY: the command buffer finished writing to shared storage.
            let bytes = unsafe { readback.bytes() };
            let pixel = |x: u32, y: u32| -> [f32; 4] {
                let offset = ((y * SIZE + x) * 16) as usize;
                std::array::from_fn(|i| {
                    f32::from_le_bytes(
                        bytes[offset + 4 * i..offset + 4 * i + 4]
                            .try_into()
                            .unwrap(),
                    )
                })
            };
            // Pixel centre (2.5, 11.5) has weights (9/16, 2.5/16, 4.5/16)
            // for the original vertex order and w=1.
            let actual = pixel(2, 11);
            println!("{name}: {actual:?}, expected {expected:?}");
            for (channel, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "{name}, channel {channel}: {actual} != {expected}"
                );
            }
            assert_eq!(pixel(15, 0), [-1.0; 4], "{name}: outside triangle");
        }
        ring.release(&residency);
    }
}
