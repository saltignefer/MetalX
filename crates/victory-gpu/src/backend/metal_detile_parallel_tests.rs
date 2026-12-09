use super::*;
use victory_formats::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle, Texture, TextureDesc};

fn make_tiled_data(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.max(1);
    let mut out = vec![0u8; len];
    for chunk in out.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let bytes = x.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
    out
}

fn plan_subresources(
    layout: &Layout,
    slices: u32,
    first_mip: u32,
    skip_even_mips: bool,
) -> (Vec<SubresourceDesc>, usize) {
    let mut subs = Vec::new();
    let mut total = 0usize;
    let bpe = layout.desc.element_bytes as usize;
    for slice in 0..slices {
        for mip in first_mip..layout.desc.mips {
            let m = &layout.mips[mip as usize];
            let row = m.width as usize * bpe;
            let image = row * m.height as usize;
            let depth = m.depth;
            if !skip_even_mips || mip % 2 == 1 {
                subs.push(SubresourceDesc {
                    mip,
                    slice,
                    offset: total,
                    row_pitch: row,
                    image_pitch: image,
                    depth,
                });
            }
            total += (image * depth as usize).next_multiple_of(256);
        }
    }
    (subs, total)
}

fn assert_bit_exact(pool: &DetilePool, layout: &Layout, slices: u32, skip_even_mips: bool, seed: u64) {
    let tiled = make_tiled_data(layout.size as usize, seed);
    let (subs, total) = plan_subresources(layout, slices, 0, skip_even_mips);
    let sentinel = 0xA5u8;
    let mut linear_scalar = vec![sentinel; total];
    let mut linear_par = vec![sentinel; total];

    let ok_scalar = detile_upload_scalar(layout, &tiled, &mut linear_scalar, &subs);
    let ok_par = pool.detile_upload(layout, &tiled, &mut linear_par, &subs);

    assert_eq!(ok_par, ok_scalar, "ok mismatch for {:?}", layout.desc);
    assert!(ok_par, "expected valid detile for {:?}", layout.desc);
    assert_eq!(
        linear_par, linear_scalar,
        "byte mismatch for {:?} (slices={slices}, skip_even={skip_even_mips})",
        layout.desc
    );

    // Also exercise shadow verification directly.
    let mut linear_shadow = vec![sentinel; total];
    assert!(detile_upload_shadow(pool, layout, &tiled, &mut linear_shadow, &subs));
    assert_eq!(linear_shadow, linear_scalar);
}

#[test]
fn lever_and_thread_parsing() {
    assert_eq!(parse_mode(None), Mode::Off);
    assert_eq!(parse_mode(Some("")), Mode::Off);
    assert_eq!(parse_mode(Some("0")), Mode::Off);
    assert_eq!(parse_mode(Some("off")), Mode::Off);
    assert_eq!(parse_mode(Some("1")), Mode::On);
    assert_eq!(parse_mode(Some(" on ")), Mode::On);
    assert_eq!(parse_mode(Some("ON")), Mode::On);
    assert_eq!(parse_mode(Some("shadow")), Mode::Shadow);
    assert_eq!(parse_mode(Some(" SHADOW ")), Mode::Shadow);

    assert!(!Mode::Off.enabled());
    assert!(Mode::On.enabled());
    assert!(Mode::Shadow.enabled());

    assert_eq!(parse_threads(None, 1), 1);
    assert_eq!(parse_threads(None, 4), 2);
    assert_eq!(parse_threads(None, 12), 6);
    assert_eq!(parse_threads(None, 32), 6);
    assert_eq!(parse_threads(Some("0"), 16), 1);
    assert_eq!(parse_threads(Some("4"), 16), 4);
    assert_eq!(parse_threads(Some(" 8 "), 16), 8);
    assert_eq!(parse_threads(Some("99"), 16), MAX_POOL_THREADS);
    assert_eq!(parse_threads(Some("bad"), 16), 6);
}

#[test]
fn partition_range_is_complete_disjoint_and_balanced() {
    assert_eq!(partition_range(0, 4).count(), 0);
    for total in [1u32, 2, 3, 7, 8, 9, 15, 16, 31, 63, 64, 127, 255, 512] {
        for want in [1u32, 2, 3, 4, 6, 8, 13, 32, 64] {
            let bands: Vec<Range<u32>> = partition_range(total, want).collect();
            assert_eq!(bands.len(), want.clamp(1, total) as usize);
            assert_eq!(bands.first().unwrap().start, 0);
            assert_eq!(bands.last().unwrap().end, total);
            let mut min_len = u32::MAX;
            let mut max_len = 0u32;
            for (i, b) in bands.iter().enumerate() {
                assert!(b.start < b.end, "empty band {b:?}");
                if i > 0 {
                    assert_eq!(bands[i - 1].end, b.start, "gap/overlap between bands");
                }
                let len = b.end - b.start;
                min_len = min_len.min(len);
                max_len = max_len.max(len);
            }
            assert!(max_len - min_len <= 1, "unbalanced: min={min_len}, max={max_len}");
        }
    }
}

#[test]
fn exhaustive_formats_and_swizzle_modes_match_scalar() {
    let pool = DetilePool::new(4);
    // DXGI formats: R8, RG8, RGBA8, RGBA16F, RGBA32F, BC1, BC2, BC3, BC4, BC5, BC6H, BC7, R32G8X24
    let formats = [61u32, 49, 28, 10, 2, 71, 74, 77, 80, 83, 95, 98, 19];
    let swizzles = [
        Swizzle::LINEAR,
        Swizzle::SW_256B_S,
        Swizzle::SW_256B_D,
        Swizzle::SW_4KB_S,
        Swizzle::SW_4KB_D,
        Swizzle::SW_64KB_S,
        Swizzle::SW_64KB_D,
        Swizzle::SW_64KB_S_T,
        Swizzle::SW_64KB_D_T,
        Swizzle::SW_4KB_S_X,
        Swizzle::SW_4KB_D_X,
        Swizzle::SW_64KB_Z_X,
        Swizzle::SW_64KB_S_X,
        Swizzle::SW_64KB_D_X,
        Swizzle::SW_64KB_R_X,
    ];

    let mut seed = 0x1234_5678_9abc_def0u64;
    for &fmt in &formats {
        for &swizzle in &swizzles {
            let tex = Texture::new(&TextureDesc {
                dimension: Dimension::Tex2d,
                width: 256,
                height: 256,
                depth_or_array: 1,
                mips: 0,
                format: fmt,
                samples: 1,
                swizzle,
            })
            .expect("valid 2D texture");
            let layout = &tex.planes[0].layout;
            if !layout.addressable() {
                continue;
            }
            seed = seed.wrapping_add(1);
            assert_bit_exact(&pool, layout, 1, false, seed);
        }
    }
}

#[test]
fn odd_and_large_dimensions_with_series_x_and_s_pipes_match_scalar() {
    let pool = DetilePool::new(6);
    let dims = [
        (1u32, 1u32, 1u32),
        (3, 5, 1),
        (17, 31, 0),
        (127, 255, 0),
        (300, 199, 0),
        (1024, 1024, 1),
        (2048, 1024, 1),
    ];
    let elem_cases = [(1u32, 1u32), (2, 1), (4, 1), (8, 4), (16, 4)];
    let mut seed = 0xfeed_face_cafe_beefu64;

    for pipes in [PipeConfig::SeriesX, PipeConfig::SeriesS] {
        for &(w, h, mips_req) in &dims {
            for &(element_bytes, block) in &elem_cases {
                let mips = if mips_req == 0 {
                    32 - w.max(h).leading_zeros()
                } else {
                    mips_req
                };
                for swizzle in [Swizzle::SW_64KB_S_X, Swizzle::SW_64KB_D_X, Swizzle::SW_64KB_S] {
                    let layout = Layout::new_with_pipe_config(
                        &Desc {
                            dimension: Dimension::Tex2d,
                            width: w,
                            height: h,
                            depth: 1,
                            mips,
                            element_bytes,
                            block,
                            samples: 1,
                            swizzle,
                        },
                        pipes,
                    )
                    .expect("valid layout");
                    seed = seed.wrapping_add(1);
                    assert_bit_exact(&pool, &layout, 1, false, seed);
                }
            }
        }
    }
}

#[test]
fn arrays_cubemaps_3d_volumes_and_partial_subresources_match_scalar() {
    let pool = DetilePool::new(6);

    // Cubemap (6 x 512x512 BC7) with full mip chain, both full and partial subresource subset.
    let cube = Texture::new(&TextureDesc {
        dimension: Dimension::Tex2d,
        width: 512,
        height: 512,
        depth_or_array: 6,
        mips: 0,
        format: 98, // BC7
        samples: 1,
        swizzle: Swizzle::SW_64KB_S_X,
    })
    .unwrap();
    assert_bit_exact(&pool, &cube.planes[0].layout, 6, false, 101);
    assert_bit_exact(&pool, &cube.planes[0].layout, 6, true, 102);

    // 3D volume textures (thin & thick modes, RGBA8 and BC7).
    for (swizzle, fmt, w, h, d) in [
        (Swizzle::LINEAR, 28u32, 64u32, 64u32, 32u32),
        (Swizzle::SW_64KB_S, 28, 64, 64, 32),
        (Swizzle::SW_64KB_S_X, 28, 128, 128, 32),
        (Swizzle::SW_64KB_D_X, 28, 64, 64, 32),
        (Swizzle::SW_64KB_R_X, 28, 64, 64, 32),
        (Swizzle::SW_64KB_S_X, 98, 128, 128, 16),
    ] {
        let vol = Texture::new(&TextureDesc {
            dimension: Dimension::Tex3d,
            width: w,
            height: h,
            depth_or_array: d,
            mips: 0,
            format: fmt,
            samples: 1,
            swizzle,
        })
        .unwrap();
        assert_bit_exact(&pool, &vol.planes[0].layout, 1, false, 200 + swizzle.0 as u64);
        assert_bit_exact(&pool, &vol.planes[0].layout, 1, true, 300 + swizzle.0 as u64);
    }
}

#[test]
fn error_propagation_matches_scalar_in_single_and_batch_modes() {
    let pool = DetilePool::new(4);
    let tex = Texture::new(&TextureDesc {
        dimension: Dimension::Tex2d,
        width: 512,
        height: 512,
        depth_or_array: 1,
        mips: 1,
        format: 28, // RGBA8 (1 MiB -> splits into multiple bands)
        samples: 1,
        swizzle: Swizzle::SW_64KB_S_X,
    })
    .unwrap();
    let layout = &tex.planes[0].layout;
    let tiled_full = make_tiled_data(layout.size as usize, 42);
    let (subs_ok, total) = plan_subresources(layout, 1, 0, false);

    // 1. Truncated tiled buffer -> false in both scalar and parallel.
    let tiled_short = &tiled_full[..layout.size as usize / 2];
    let mut lin_s = vec![0u8; total];
    let mut lin_p = vec![0u8; total];
    assert!(!detile_upload_scalar(layout, tiled_short, &mut lin_s, &subs_ok));
    assert!(!pool.detile_upload(layout, tiled_short, &mut lin_p, &subs_ok));

    // 2. Invalid mip index -> false in both.
    let subs_bad_mip = [SubresourceDesc { mip: 99, ..subs_ok[0] }];
    assert!(!detile_upload_scalar(layout, &tiled_full, &mut lin_s, &subs_bad_mip));
    assert!(!pool.detile_upload(layout, &tiled_full, &mut lin_p, &subs_bad_mip));

    // 3. Invalid slice index -> false in both.
    let subs_bad_slice = [SubresourceDesc { slice: 7, ..subs_ok[0] }];
    assert!(!detile_upload_scalar(layout, &tiled_full, &mut lin_s, &subs_bad_slice));
    assert!(!pool.detile_upload(layout, &tiled_full, &mut lin_p, &subs_bad_slice));

    // 4. Undersized linear buffer -> false in both.
    let mut lin_small_s = vec![0u8; total / 2];
    let mut lin_small_p = vec![0u8; total / 2];
    assert!(!detile_upload_scalar(layout, &tiled_full, &mut lin_small_s, &subs_ok));
    assert!(!pool.detile_upload(layout, &tiled_full, &mut lin_small_p, &subs_ok));

    // 5. Mixed batch: valid upload + failing upload + valid upload.
    let mut lin_a = vec![0u8; total];
    let mut lin_b = vec![0u8; total];
    let mut lin_c = vec![0u8; total];
    let mut jobs = [
        UploadJob { layout, tiled: &tiled_full, linear: &mut lin_a, subresources: &subs_ok },
        UploadJob { layout, tiled: tiled_short, linear: &mut lin_b, subresources: &subs_ok },
        UploadJob { layout, tiled: &tiled_full, linear: &mut lin_c, subresources: &subs_ok },
    ];
    let results = pool.detile_batch(&mut jobs);
    assert_eq!(results, vec![true, false, true]);

    let mut ref_a = vec![0u8; total];
    assert!(detile_upload_scalar(layout, &tiled_full, &mut ref_a, &subs_ok));
    assert_eq!(lin_a, ref_a);
    assert_eq!(lin_c, ref_a);
}

#[test]
fn persistent_pool_survives_many_waves_and_unsorted_subresources() {
    let pool = DetilePool::new(4);
    let tex = Texture::new(&TextureDesc {
        dimension: Dimension::Tex2d,
        width: 512,
        height: 512,
        depth_or_array: 2,
        mips: 0,
        format: 98, // BC7
        samples: 1,
        swizzle: Swizzle::SW_64KB_S_X,
    })
    .unwrap();
    let layout = &tex.planes[0].layout;
    let tiled = make_tiled_data(layout.size as usize, 777);
    let (mut subs, total) = plan_subresources(layout, 2, 0, false);
    subs.reverse(); // Deliberately unsorted offsets.

    let mut reference = vec![0u8; total];
    assert!(detile_upload_scalar(layout, &tiled, &mut reference, &subs));

    for wave in 0..32u8 {
        let mut linear = vec![wave; total];
        assert!(pool.detile_upload(layout, &tiled, &mut linear, &subs));
        for sub in &subs {
            let end = sub.end().unwrap();
            assert_eq!(&linear[sub.offset..end], &reference[sub.offset..end], "wave {wave}");
        }
    }
}

#[test]
fn overlap_refusal_and_batch_guard_completion() {
    let pool = DetilePool::new(4);
    let tex = Texture::new(&TextureDesc {
        dimension: Dimension::Tex2d,
        width: 512,
        height: 512,
        depth_or_array: 1,
        mips: 1,
        format: 28, // RGBA8 (1 MiB -> exceeds MIN_POOL_BYTES)
        samples: 1,
        swizzle: Swizzle::SW_64KB_S_X,
    })
    .unwrap();
    let layout = &tex.planes[0].layout;
    let tiled = make_tiled_data(layout.size as usize, 999);
    let (subs_ok, total) = plan_subresources(layout, 1, 0, false);

    // Overlapping subresource ranges must be refused cleanly without aliasing or panic.
    let overlapping = [
        subs_ok[0],
        SubresourceDesc {
            offset: 256,
            ..subs_ok[0]
        },
    ];
    let mut linear = vec![0u8; total + 256];
    assert!(!pool.detile_upload(layout, &tiled, &mut linear, &overlapping));

    // Undersized image_pitch relative to height * row_pitch must not panic when splitting bands.
    let bad_pitch = [SubresourceDesc {
        image_pitch: subs_ok[0].image_pitch / 2,
        ..subs_ok[0]
    }];
    let mut linear_bad = vec![0u8; total];
    assert!(!pool.detile_upload(layout, &tiled, &mut linear_bad, &bad_pitch));

    // BatchGuard must wait until every background worker has finished before returning.
    let mut reference = vec![0u8; total];
    assert!(detile_upload_scalar(layout, &tiled, &mut reference, &subs_ok));
    for wave in 0..16u8 {
        let mut out = vec![wave; total];
        assert!(pool.detile_upload(layout, &tiled, &mut out, &subs_ok));
        let active = pool.state.mutex.lock().unwrap().active_workers;
        assert_eq!(active, 0, "wave {wave}: workers still active after execute returned");
        assert_eq!(out, reference, "wave {wave}: incomplete detile output");
    }
}
