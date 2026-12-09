//! W12-299 CPU detile benchmark: real `victory_formats::texture::Layout::detile`
//! and `victory_gpu::backend::metal_detile_parallel::DetilePool` across GTA VI
//! SX-RT streaming workloads.
//!
//! Run on Linux host:
//!   cargo run --release --locked -p victory-gpu --example cpu_detile_parallel_bench
//! Run on macOS / Rosetta 2 (Windows MSVC EXE):
//!   cpu_detile_parallel_bench.exe

use std::time::Instant;
use victory_formats::texture::{Dimension, Layout, Swizzle, Texture, TextureDesc};
use victory_gpu::metal_detile_parallel::{
    DetilePool, SubresourceDesc, UploadJob, detile_upload_scalar,
};

struct BenchTexture {
    layout: Layout,
    tiled: Vec<u8>,
    linear: Vec<u8>,
    subs: Vec<SubresourceDesc>,
    output_bytes: usize,
}

impl BenchTexture {
    fn new(dim: Dimension, w: u32, h: u32, depth_or_array: u32, mips: u32, format: u32, swizzle: Swizzle, seed: u64) -> Self {
        let tex = Texture::new(&TextureDesc {
            dimension: dim,
            width: w,
            height: h,
            depth_or_array,
            mips,
            format,
            samples: 1,
            swizzle,
        })
        .expect("valid texture desc");
        let layout = tex.planes.into_iter().next().unwrap().layout;
        let slices = if dim == Dimension::Tex3d { 1 } else { depth_or_array };
        let bpe = layout.desc.element_bytes as usize;
        let mut subs = Vec::new();
        let mut total = 0usize;
        let mut output_bytes = 0usize;
        for slice in 0..slices {
            for mip in 0..layout.desc.mips {
                let m = &layout.mips[mip as usize];
                let row = m.width as usize * bpe;
                let image = row * m.height as usize;
                let depth = m.depth;
                subs.push(SubresourceDesc {
                    mip,
                    slice,
                    offset: total,
                    row_pitch: row,
                    image_pitch: image,
                    depth,
                });
                let bytes = image * depth as usize;
                output_bytes += bytes;
                total += bytes.next_multiple_of(256);
            }
        }
        let mut x = seed.max(1);
        let mut tiled = vec![0u8; layout.size as usize];
        for chunk in tiled.chunks_mut(8) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let b = x.to_le_bytes();
            chunk.copy_from_slice(&b[..chunk.len()]);
        }
        Self {
            layout,
            tiled,
            linear: vec![0u8; total],
            subs,
            output_bytes,
        }
    }
}

fn run_case(name: &str, mut textures: Vec<BenchTexture>, iters: usize, pools: &[(usize, DetilePool)]) {
    let total_bytes: usize = textures.iter().map(|t| t.output_bytes).sum();
    let total_mb = total_bytes as f64 / (1024.0 * 1024.0);

    // Warmup + scalar reference.
    for t in &mut textures {
        assert!(detile_upload_scalar(&t.layout, &t.tiled, &mut t.linear, &t.subs));
    }
    let reference: Vec<Vec<u8>> = textures.iter().map(|t| t.linear.clone()).collect();

    let mut scalar_times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        for t in &mut textures {
            assert!(detile_upload_scalar(&t.layout, &t.tiled, &mut t.linear, &t.subs));
        }
        scalar_times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    scalar_times.sort_by(f64::total_cmp);
    let scalar_ms = scalar_times[scalar_times.len() / 2];
    let scalar_gbs = (total_bytes as f64 / 1e9) / (scalar_ms / 1e3);

    print!("{name:<34} | {total_mb:6.2} MiB | scalar: {scalar_ms:6.3} ms ({scalar_gbs:5.2} GB/s)");

    for (threads, pool) in pools {
        // Warmup + bit-exact check against scalar reference.
        for t in &mut textures {
            t.linear.fill(0);
        }
        {
            let mut jobs: Vec<UploadJob<'_>> = textures
                .iter_mut()
                .map(|t| UploadJob {
                    layout: &t.layout,
                    tiled: &t.tiled,
                    linear: &mut t.linear,
                    subresources: &t.subs,
                })
                .collect();
            let results = pool.detile_batch(&mut jobs);
            assert!(results.into_iter().all(|ok| ok));
        }
        for (i, t) in textures.iter().enumerate() {
            assert_eq!(t.linear, reference[i], "bit-exact mismatch on {name} texture {i} ({threads}T)");
        }

        let mut par_times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let start = Instant::now();
            let mut jobs: Vec<UploadJob<'_>> = textures
                .iter_mut()
                .map(|t| UploadJob {
                    layout: &t.layout,
                    tiled: &t.tiled,
                    linear: &mut t.linear,
                    subresources: &t.subs,
                })
                .collect();
            let results = pool.detile_batch(&mut jobs);
            assert!(results.into_iter().all(|ok| ok));
            par_times.push(start.elapsed().as_secs_f64() * 1e3);
        }
        par_times.sort_by(f64::total_cmp);
        let par_ms = par_times[par_times.len() / 2];
        let par_gbs = (total_bytes as f64 / 1e9) / (par_ms / 1e3);
        let speedup = scalar_ms / par_ms;
        print!(" | {threads}T: {par_ms:6.3} ms ({par_gbs:5.2} GB/s, {speedup:4.2}x)");
    }
    println!();
}

fn main() {
    let avail = std::thread::available_parallelism().map_or(1, usize::from);
    println!("W12-299 cpu_detile_parallel_bench (available_parallelism={avail}, median of 25 iters)");
    let pools: Vec<(usize, DetilePool)> = [1usize, 4, 6, 8]
        .into_iter()
        .map(|n| (n, DetilePool::new(n)))
        .collect();

    // 1. Single 2048x2048 BC7 mip (4 MiB)
    run_case(
        "1x 2048x2048 BC7 (64KB_S_X)",
        vec![BenchTexture::new(Dimension::Tex2d, 2048, 2048, 1, 1, 98, Swizzle::SW_64KB_S_X, 1)],
        25,
        &pools,
    );

    // 2. Single 2048x2048 RGBA8 mip (16 MiB)
    run_case(
        "1x 2048x2048 RGBA8 (64KB_S_X)",
        vec![BenchTexture::new(Dimension::Tex2d, 2048, 2048, 1, 1, 28, Swizzle::SW_64KB_S_X, 2)],
        25,
        &pools,
    );

    // 3. Full mip chain 1024x1024 BC7 (11 mips)
    run_case(
        "1024x1024 BC7 11-mip (64KB_S_X)",
        vec![BenchTexture::new(Dimension::Tex2d, 1024, 1024, 1, 0, 98, Swizzle::SW_64KB_S_X, 3)],
        25,
        &pools,
    );

    // 4. Full mip chain 1024x1024 RGBA16F (11 mips)
    run_case(
        "1024x1024 RGBA16F 11-mip (64KB_D_X)",
        vec![BenchTexture::new(Dimension::Tex2d, 1024, 1024, 1, 0, 10, Swizzle::SW_64KB_D_X, 4)],
        25,
        &pools,
    );

    // 5. Cubemap 6 x 512x512 BC7 (full mip chains)
    run_case(
        "Cubemap 6x512x512 BC7 (64KB_S_X)",
        vec![BenchTexture::new(Dimension::Tex2d, 512, 512, 6, 0, 98, Swizzle::SW_64KB_S_X, 5)],
        25,
        &pools,
    );

    // 6. 3D Volume 128x128x64 RGBA8 (4 MiB)
    run_case(
        "3D 128x128x64 RGBA8 (64KB_S_X)",
        vec![BenchTexture::new(Dimension::Tex3d, 128, 128, 64, 1, 28, Swizzle::SW_64KB_S_X, 6)],
        25,
        &pools,
    );

    // 7. Mixed per-frame streaming burst (16 realistic textures)
    let mut burst = Vec::with_capacity(16);
    for i in 0..4u64 {
        burst.push(BenchTexture::new(Dimension::Tex2d, 1024, 1024, 1, 0, 98, Swizzle::SW_64KB_S_X, 10 + i));
    }
    for i in 0..4u64 {
        burst.push(BenchTexture::new(Dimension::Tex2d, 1024, 1024, 1, 0, 71, Swizzle::SW_64KB_S_X, 20 + i));
    }
    for i in 0..4u64 {
        burst.push(BenchTexture::new(Dimension::Tex2d, 512, 512, 1, 0, 28, Swizzle::SW_64KB_S_X, 30 + i));
    }
    for i in 0..2u64 {
        burst.push(BenchTexture::new(Dimension::Tex2d, 512, 512, 1, 0, 77, Swizzle::SW_64KB_D_X, 40 + i));
    }
    burst.push(BenchTexture::new(Dimension::Tex2d, 256, 256, 6, 0, 98, Swizzle::SW_64KB_S_X, 50));
    burst.push(BenchTexture::new(Dimension::Tex3d, 64, 64, 32, 1, 28, Swizzle::SW_64KB_S_X, 51));
    run_case("Mixed 16-tex streaming burst", burst, 25, &pools);
}
