use super::*;

#[test]
fn scissor_clips_each_rectangle_to_the_selected_mip() {
    let rects = [
        ClearRect {
            left: -3,
            top: 1,
            right: 4,
            bottom: 6,
        },
        ClearRect {
            left: 6,
            top: -1,
            right: 10,
            bottom: 2,
        },
        ClearRect {
            left: 2,
            top: 0,
            right: 3,
            bottom: 1,
        },
    ];
    assert_eq!(
        clear_scissors(&rects, [8, 4]),
        [
            ClearScissor {
                x: 0,
                y: 1,
                width: 4,
                height: 3
            },
            ClearScissor {
                x: 6,
                y: 0,
                width: 2,
                height: 2
            },
            ClearScissor {
                x: 2,
                y: 0,
                width: 1,
                height: 1
            },
        ]
    );
}

#[test]
fn scissor_discards_inverted_empty_and_outside_rectangles() {
    let rects = [
        ClearRect {
            left: 4,
            top: 0,
            right: 2,
            bottom: 1,
        },
        ClearRect {
            left: 2,
            top: 1,
            right: 4,
            bottom: 1,
        },
        ClearRect {
            left: 8,
            top: 0,
            right: 9,
            bottom: 1,
        },
        ClearRect {
            left: -9,
            top: -4,
            right: -2,
            bottom: -1,
        },
    ];
    assert!(clear_scissors(&rects, [8, 4]).is_empty());
}

const RGBA8: u32 = 70;
const RGBA8_SRGB: u32 = 71;
const RGBA8_UINT: u32 = 73;
const R32_FLOAT: u32 = 55;
const RGBA16_FLOAT: u32 = 115;
const DEPTH_STENCIL: u32 = 260;

fn source(format: u32) -> ResolveTexture {
    ResolveTexture {
        size: [8, 4],
        mips: 1,
        slices: 1,
        samples: 4,
        format,
        renderable: true,
    }
}

fn destination(format: u32) -> ResolveTexture {
    ResolveTexture {
        samples: 1,
        ..source(format)
    }
}

#[test]
fn resolve_decodes_mip_and_slice_and_clips_the_overlap() {
    let src = ResolveTexture {
        slices: 2,
        ..source(RGBA8)
    };
    let dst = ResolveTexture {
        size: [12, 12],
        mips: 3,
        slices: 2,
        ..destination(RGBA8)
    };
    let plan = ResolvePlan::new(src, 1, dst, 4, RGBA8).unwrap();
    assert_eq!(plan.src_slice(), 1);
    assert_eq!(plan.dst_subresource(), (1, 1));
    assert_eq!(plan.extent, [6, 4]);
    assert_eq!(plan.path, ResolvePath::HardwareThenBlit);
    assert_eq!(plan.encoders(), 2);
}

#[test]
fn resolve_rejects_invalid_samples_and_subresources() {
    let src = source(RGBA8);
    let dst = ResolveTexture {
        mips: 3,
        slices: 2,
        ..destination(RGBA8)
    };
    assert!(ResolvePlan::new(src, 0, dst, 5, RGBA8).is_some());
    assert!(ResolvePlan::new(src, 0, dst, 6, RGBA8).is_none());
    assert!(ResolvePlan::new(src, 1, dst, 0, RGBA8).is_none());
    assert!(ResolvePlan::new(ResolveTexture { samples: 1, ..src }, 0, dst, 0, RGBA8).is_none());
    assert!(ResolvePlan::new(src, 0, ResolveTexture { samples: 4, ..dst }, 0, RGBA8).is_none());
    assert!(ResolvePlan::new(ResolveTexture { mips: 2, ..src }, 1, dst, 0, RGBA8).is_none());
    assert!(ResolvePlan::new(src, 0, ResolveTexture { mips: 0, ..dst }, 0, RGBA8).is_none());
    assert!(
        ResolvePlan::new(
            ResolveTexture {
                renderable: false,
                ..src
            },
            0,
            dst,
            0,
            RGBA8
        )
        .is_none()
    );
}

#[test]
fn resolve_validates_format_overrides_and_selects_the_encoder_path() {
    let src = source(RGBA8);
    let dst = destination(RGBA8);
    let plan = ResolvePlan::new(src, 0, dst, 0, RGBA8_SRGB).unwrap();
    assert_eq!(plan.path, ResolvePath::Hardware);
    assert_eq!(plan.encoders(), 1);
    let dst = ResolveTexture {
        renderable: false,
        ..dst
    };
    assert_eq!(
        ResolvePlan::new(src, 0, dst, 0, RGBA8).unwrap().path,
        ResolvePath::HardwareThenBlit
    );
    assert!(ResolvePlan::new(src, 0, dst, 0, RGBA16_FLOAT).is_none());
    let compute =
        |format| ResolvePlan::new(source(format), 0, destination(format), 0, format).unwrap();
    assert_eq!(
        compute(R32_FLOAT).path,
        ResolvePath::ComputeThenBlit(ColorKind::Float)
    );
    assert_eq!(
        compute(RGBA8_UINT).path,
        ResolvePath::ComputeThenBlit(ColorKind::Uint)
    );
    assert_eq!(compute(RGBA8_UINT).encoders(), 2);
}

#[test]
fn depth_resolve_preserves_stencil_and_depth_outside_the_overlap() {
    let src = source(DEPTH_STENCIL);
    let dst = destination(DEPTH_STENCIL);
    let whole = ResolvePlan::new(src, 0, dst, 0, DEPTH_STENCIL).unwrap();
    assert_eq!(whole.depth_reads(), Some([false, true]));
    assert_eq!(whole.encoders(), 1);
    let larger = ResolveTexture {
        size: [16, 4],
        ..dst
    };
    assert_eq!(
        ResolvePlan::new(src, 0, larger, 0, DEPTH_STENCIL)
            .unwrap()
            .depth_reads(),
        Some([true, true])
    );
    assert!(ResolvePlan::new(src, 0, destination(RGBA8), 0, DEPTH_STENCIL).is_none());
    assert!(
        ResolvePlan::new(
            src,
            0,
            ResolveTexture {
                renderable: false,
                ..dst
            },
            0,
            DEPTH_STENCIL
        )
        .is_none()
    );
}

#[test]
fn the_warm_up_covers_common_clears_and_resolves() {
    let plan = WarmPlan::common();
    let warmed = |format, samples, value| {
        let key = clear_key(format, samples, value).unwrap().unwrap();
        plan.render.contains(&key.render)
            && key.depth_stencil.is_none_or(|ds| plan.depth_stencil.contains(&ds))
    };
    // RGBA8, BGRA8, RGBA16Float, RG11B10Float and Depth32Float, single and 4x MSAA.
    for format in [70, 80, 115, 92] {
        for samples in [1, 4] {
            assert!(warmed(format, samples, ClearValue::Color([0.25; 4])), "{format} x{samples}");
        }
    }
    for (format, stencil) in [(252, None), (260, Some(7)), (260, None)] {
        for samples in [1, 4] {
            let value = ClearValue::DepthStencil { depth: Some(0.5), stencil };
            assert!(warmed(format, samples, value), "{format} x{samples}");
        }
    }
    assert!(warmed(260, 1, ClearValue::DepthStencil { depth: None, stencil: Some(1) }));
    for format in [252, 260] {
        assert!(plan.render.contains(&resolve_depth_key(format)));
    }
    assert!(plan.depth_stencil.contains(&(true, false)));
    assert_eq!(plan.compute, ["resolve_avg_float", "resolve_sample0_uint", "resolve_sample0_sint"]);
    // Integer targets and 2x MSAA still build on demand.
    assert!(!warmed(73, 1, ClearValue::Color([1.0; 4])));
    assert!(!warmed(70, 2, ClearValue::Color([1.0; 4])));
    // Each key once.
    let mut keys = plan.render.clone();
    keys.dedup();
    assert_eq!(keys.len(), plan.render.len());
}

#[test]
fn clear_keys_attach_every_plane_of_the_target() {
    let stencil_only = clear_key(260, 1, ClearValue::DepthStencil { depth: None, stencil: Some(3) })
        .unwrap()
        .unwrap();
    assert_eq!((stencil_only.render.depth_format, stencil_only.render.stencil_format), (260, 260));
    assert_eq!(stencil_only.render.fragment, None);
    assert_eq!(stencil_only.depth_stencil, Some((false, true)));
    // A stencil clear of a depth-only target clears nothing.
    let none = ClearValue::DepthStencil { depth: None, stencil: Some(3) };
    assert_eq!(clear_key(252, 1, none).unwrap(), None);
    assert!(clear_key(252, 1, ClearValue::Color([0.0; 4])).is_err());
    let uint = clear_key(73, 4, ClearValue::Color([0.0; 4])).unwrap().unwrap();
    assert_eq!((uint.render.fragment, uint.render.samples), (Some("clear_fs_uint"), 4));
    assert_eq!(resolve_depth_key(252).stencil_format, 0);
}

#[test]
fn only_a_rectangle_over_the_whole_mip_covers_it() {
    let rect = |left, top, right, bottom| ClearRect { left, top, right, bottom };
    let whole = clear_scissors(&[rect(-4, -4, 100, 100)], [8, 4]);
    assert!(whole[0].covers([8, 4]), "clipped to the mip, it is the whole mip");
    let short = clear_scissors(&[rect(0, 0, 8, 3)], [8, 4]);
    assert!(!short[0].covers([8, 4]));
    let offset = clear_scissors(&[rect(1, 0, 8, 4)], [8, 4]);
    assert!(!offset[0].covers([8, 4]));
}
