use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::backend::metal_e5_parallel_compute::{ForkJoinPool, Mode};
use crate::backend::metal_stage_dedup::{StageDedup, TopKind};

#[derive(Clone)]
struct SynthDraw {
    is_mesh: bool,
    is_rect: bool,
    is_fallback: bool,
    stored: bool,
    pipeline: u64,
    depth_stencil: u64,
    rasterizer: [u32; 7],
    viewport: Option<[f32; 6]>,
    scissor: Option<[i32; 4]>,
    blend_factor: Option<[f32; 4]>,
    stencil_ref: Option<u8>,
    primary_top: Vec<u8>,
    primary_tables: Vec<(u32, u64)>,
    pixel_top: Vec<u8>,
    pixel_tables: Vec<(u32, u64)>,
    staged_vbs: Vec<(u8, Vec<u8>)>,
    rect_vt: Option<Vec<u8>>,
    rect_direct: Option<([u8; 32], [u8; 16], [u32; 3])>,
    draw_params: Option<[u32; 5]>,
    index_type: Option<u16>,
    mesh_grid: [u32; 3],
    mesh_tg: [u32; 3],
}

fn next_rng(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *seed
}

fn make_random_draws(seed_init: u64, count: usize) -> Vec<SynthDraw> {
    let mut rng = seed_init;
    let mut out: Vec<SynthDraw> = Vec::with_capacity(count);
    for i in 0..count {
        let r = next_rng(&mut rng);
        let is_fallback = (r % 20) == 0; // 5% fallback draws
        let is_rect = !is_fallback && (r % 11) == 1;
        let is_mesh = !is_fallback && !is_rect && (r % 5) != 0;
        let repeat_prev = i > 0 && (r & 0x3) == 0;
        let primary_top = if repeat_prev {
            out[i - 1].primary_top.clone()
        } else {
            let len = 32 + (((r >> 8) as usize % 4) * 16);
            (0..len).map(|b| ((r.wrapping_add(b as u64)) & 0xff) as u8).collect()
        };
        let primary_tables = if repeat_prev {
            out[i - 1].primary_tables.clone()
        } else {
            vec![(8, 0x1_0000 + (i as u64) * 32), (16, 0x2_0000 + (i as u64) * 32)]
        };
        let pixel_top = if repeat_prev {
            out[i - 1].pixel_top.clone()
        } else if (r & 0x7) == 0 {
            Vec::new()
        } else {
            (0..48).map(|b| ((r.wrapping_mul(3).wrapping_add(b as u64)) & 0xff) as u8).collect()
        };
        let pixel_tables = if pixel_top.is_empty() {
            Vec::new()
        } else if repeat_prev {
            out[i - 1].pixel_tables.clone()
        } else {
            vec![(0, 0x3_0000 + (i as u64) * 16)]
        };
        let staged_vbs = if !is_mesh && !is_rect && (r & 0xf) == 0 {
            vec![(6, vec![(i & 0xff) as u8; 24])]
        } else {
            Vec::new()
        };
        let (rect_vt, rect_direct) = if is_rect {
            (
                Some(vec![((i * 7) & 0xff) as u8; 48]),
                Some(([((i + 1) & 0xff) as u8; 32], [((i + 2) & 0xff) as u8; 16], [4, 1, 1])),
            )
        } else {
            (None, None)
        };
        let (draw_params, index_type) = if !is_mesh && !is_rect {
            if (r & 0x10) != 0 {
                (Some([36, 1, 0, 0, 0]), Some(1))
            } else {
                (Some([6, 1, 0, 0, 0]), Some(0))
            }
        } else {
            (None, None)
        };
        out.push(SynthDraw {
            is_mesh,
            is_rect,
            is_fallback,
            stored: (r % 37) == 0,
            pipeline: 0x100 + (r % 8),
            depth_stencil: 0x200 + ((r >> 4) % 4),
            rasterizer: [0, (r % 3) as u32, 0, 1, 0, 0, 0],
            viewport: Some([0.0, 0.0, 1920.0, 1080.0, 0.0, 1.0]),
            scissor: Some([0, 0, 1920, 1080]),
            blend_factor: ((r & 0x20) != 0).then_some([1.0, 0.5, 0.25, 1.0]),
            stencil_ref: ((r & 0x40) != 0).then_some((r & 0xff) as u8),
            primary_top,
            primary_tables,
            pixel_top,
            pixel_tables,
            staged_vbs,
            rect_vt,
            rect_direct,
            draw_params,
            index_type,
            mesh_grid: [1 + (r % 64) as u32, 1, 1],
            mesh_tg: [32, 1, 1],
        });
    }
    out
}

/// Serial reference implementation mirroring `metal_render.rs` staging + packet emission.
fn encode_draws_serial(
    draws: &[SynthDraw],
    stage_dedup: bool,
    ring_cap: usize,
    table_cap: usize,
) -> (Vec<u8>, Vec<u64>, Vec<EncodedDrawPacket>, usize, usize) {
    let mut ring = vec![0u8; ring_cap];
    let mut tables = vec![0u64; table_cap];
    let mut next_byte = 0usize;
    let mut next_table = 0usize;
    let table_gpu_base = 0x8000_0000u64;

    let push_bytes = |ring: &mut [u8], next_byte: &mut usize, bytes: &[u8]| -> Option<u64> {
        let off = reserve_ring_bytes(next_byte, ring.len(), bytes.len())?;
        ring[off as usize..off as usize + bytes.len()].copy_from_slice(bytes);
        Some(off)
    };

    let mut staged_offsets = Vec::with_capacity(draws.len());
    let mut dedup = StageDedup::<u64, ()>::new(stage_dedup);

    for d in draws {
        if d.is_fallback {
            // Reset dedup chains just like a fallback boundary.
            let _ = dedup.top(TopKind::Primary, false, &[], &[], &(), || None);
            let _ = dedup.top(TopKind::Pixel, false, &[], &[], &(), || None);
            staged_offsets.push((None, None, Vec::new(), None, None, None));
            continue;
        }
        let eligible = !d.is_rect;
        let primary_off = dedup.top(TopKind::Primary, eligible, &d.primary_top, &d.primary_tables, &(), || {
            if d.primary_top.is_empty() {
                return None;
            }
            let off = push_bytes(&mut ring, &mut next_byte, &d.primary_top)?;
            for &(at, entry) in &d.primary_tables {
                if next_table < table_cap {
                    tables[next_table] = entry;
                    let gpu = table_gpu_base + (next_table as u64) * 24;
                    let dst = off as usize + at as usize;
                    if dst + 8 <= off as usize + d.primary_top.len() {
                        ring[dst..dst + 8].copy_from_slice(&gpu.to_le_bytes());
                    }
                    next_table += 1;
                }
            }
            Some(off)
        });
        let pixel_off = dedup.top(TopKind::Pixel, eligible, &d.pixel_top, &d.pixel_tables, &(), || {
            if d.pixel_top.is_empty() {
                return None;
            }
            let off = push_bytes(&mut ring, &mut next_byte, &d.pixel_top)?;
            for &(at, entry) in &d.pixel_tables {
                if next_table < table_cap {
                    tables[next_table] = entry;
                    let gpu = table_gpu_base + (next_table as u64) * 24;
                    let dst = off as usize + at as usize;
                    if dst + 8 <= off as usize + d.pixel_top.len() {
                        ring[dst..dst + 8].copy_from_slice(&gpu.to_le_bytes());
                    }
                    next_table += 1;
                }
            }
            Some(off)
        });
        let mut vb_offs = Vec::new();
        for (bi, bytes) in &d.staged_vbs {
            if let Some(off) = push_bytes(&mut ring, &mut next_byte, bytes) {
                vb_offs.push((*bi, off));
            }
        }
        let rect_offs = if d.is_rect
            && let Some(vt) = &d.rect_vt
            && let Some(vt_off) = push_bytes(&mut ring, &mut next_byte, vt)
            && let Some(zero_off) = push_bytes(&mut ring, &mut next_byte, &[0u8; 16])
        {
            let direct = d.rect_direct.as_ref().and_then(|(a, info, _)| {
                let a_off = push_bytes(&mut ring, &mut next_byte, a)?;
                let i_off = push_bytes(&mut ring, &mut next_byte, info)?;
                Some((a_off, i_off))
            });
            Some((vt_off, zero_off, direct))
        } else {
            None
        };
        let dp_off = d.draw_params.and_then(|dp| {
            let mut bytes = [0u8; 20];
            for (k, w) in dp.iter().enumerate() {
                bytes[k * 4..(k + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
            push_bytes(&mut ring, &mut next_byte, &bytes)
        });
        let it_off = d
            .index_type
            .and_then(|val| dedup.index_type(val, |b| push_bytes(&mut ring, &mut next_byte, b)));
        staged_offsets.push((primary_off, pixel_off, vb_offs, rect_offs, dp_off, it_off));
    }
    drop(dedup);

    // Emit packets in strict 0..N order, staging fallback draws sequentially in-order.
    let mut packets = Vec::with_capacity(draws.len() * 8);
    let mut state = PortablePassState::default();
    let mut prev_stored = false;
    let mut emitted = 0usize;
    for (idx, d) in draws.iter().enumerate() {
        if prev_stored || (emitted > 0 && d.stored) {
            packets.push(EncodedDrawPacket::Barrier);
        }
        prev_stored = d.stored;
        let (vp, sc) = compute_raster_bounds(1920, 1080, d.viewport, d.scissor);
        let blend = d.blend_factor.unwrap_or([0.0; 4]);
        let stage = if d.is_rect {
            DrawStage::Object
        } else if d.is_mesh {
            DrawStage::Mesh
        } else {
            DrawStage::Vertex
        };
        let st = PreDrawState {
            stage,
            stored: d.stored,
            pipeline_handle: d.pipeline,
            depth_stencil_handle: d.depth_stencil,
            rasterizer_key: d.rasterizer,
            viewport: vp,
            viewport_key: vp.map(f64::to_bits),
            scissor: sc,
            blend_factor: blend,
            blend_key: blend.map(f32::to_bits),
            stencil_ref: d.stencil_ref.unwrap_or(0),
        };
        state.emit_state(&st, &mut packets);

        let (p_off, px_off, vb_offs, rect_offs, dp_off, it_off) = if d.is_fallback {
            // Sequential fallback draw stages its top buffer right here in exact draw order.
            let p_off = if !d.primary_top.is_empty() {
                push_bytes(&mut ring, &mut next_byte, &d.primary_top)
            } else {
                None
            };
            (p_off, None, Vec::new(), None, None, None)
        } else {
            staged_offsets[idx].clone()
        };

        if let Some(off) = p_off {
            state.bind_buffer(stage as u8, 2, 0x9000, off, &mut packets);
        }
        if let Some(off) = px_off {
            state.bind_buffer(3, 2, 0x9000, off, &mut packets);
        }
        for (bi, off) in vb_offs {
            state.bind_buffer(0, bi, 0x9000, off, &mut packets);
        }
        if let Some(off) = dp_off {
            state.bind_buffer(0, 4, 0x9000, off, &mut packets);
        }
        if let Some(off) = it_off {
            state.bind_buffer(0, 5, 0x9000, off, &mut packets);
        }

        if let Some((vt, zt, Some((ao, io)))) = rect_offs {
            let groups = d.rect_direct.map_or([1, 1, 1], |(_, _, g)| g);
            packets.push(EncodedDrawPacket::DrawRect {
                vertex_table: vt,
                zero_tlab: zt,
                args_off: ao,
                info_off: io,
                groups,
            });
        } else if d.is_mesh || d.is_fallback {
            packets.push(EncodedDrawPacket::DrawMesh {
                grid: d.mesh_grid,
                mesh_tg: d.mesh_tg,
            });
        } else if let Some(dp) = d.draw_params {
            packets.push(EncodedDrawPacket::Draw {
                vertex_start: dp[2],
                vertex_count: dp[0],
                instance_count: dp[1],
                base_instance: dp[3],
            });
        }
        emitted += 1;
    }

    ring.truncate(next_byte);
    tables.truncate(next_table);
    (ring, tables, packets, next_byte, next_table)
}

/// Parallel implementation using the real `metal_e5_parallel_draw` pipeline.
fn encode_draws_parallel(
    pool: &ForkJoinPool,
    draws: &[SynthDraw],
    stage_dedup: bool,
    ring_cap: usize,
    table_cap: usize,
) -> (Vec<u8>, Vec<u64>, Vec<EncodedDrawPacket>, usize, usize, bool, u64, u64) {
    let mut slots = vec![PreDrawSlot::default(); draws.len()];
    let forked = pool.parallel_fill_slice_min(slots.as_mut_slice(), MIN_DRAWS_FOR_PARALLEL, |_wid, start, sub| {
        for (local, slot) in sub.iter_mut().enumerate() {
            let idx = start + local;
            let d = &draws[idx];
            if d.is_fallback {
                slot.status = PreDrawStatus::Fallback;
                continue;
            }
            let eligible = !d.is_rect;
            slot.dedup_eligible = eligible;
            if stage_dedup && eligible && idx > 0 {
                let prev = &draws[idx - 1];
                if !prev.is_fallback && !prev.is_rect {
                    slot.primary_dedup_hit = !d.primary_top.is_empty()
                        && !prev.primary_top.is_empty()
                        && prev.primary_top == d.primary_top
                        && prev.primary_tables == d.primary_tables;
                    slot.pixel_dedup_hit = !d.pixel_top.is_empty()
                        && !prev.pixel_top.is_empty()
                        && prev.pixel_top == d.pixel_top
                        && prev.pixel_tables == d.pixel_tables;
                }
            }
            slot.primary_len = d.primary_top.len();
            slot.primary_table_count = d.primary_tables.len();
            slot.pixel_len = d.pixel_top.len();
            slot.pixel_table_count = d.pixel_tables.len();
            slot.clear_vb_lens();
            for (bi, b) in &d.staged_vbs {
                slot.push_vb_len(*bi, b.len());
            }
            slot.rect_lens = if d.is_rect {
                d.rect_vt.as_ref().map(|vt| {
                    let (a, info) = d.rect_direct.as_ref().map_or((0, 0), |(a, i, _)| (a.len(), i.len()));
                    (vt.len(), a, info)
                })
            } else {
                None
            };
            slot.draw_params = d.draw_params;
            slot.index_type_val = d.index_type;

            let (vp, sc) = compute_raster_bounds(1920, 1080, d.viewport, d.scissor);
            let blend = d.blend_factor.unwrap_or([0.0; 4]);
            let stage = if d.is_rect {
                DrawStage::Object
            } else if d.is_mesh {
                DrawStage::Mesh
            } else {
                DrawStage::Vertex
            };
            slot.state = PreDrawState {
                stage,
                stored: d.stored,
                pipeline_handle: d.pipeline,
                depth_stencil_handle: d.depth_stencil,
                rasterizer_key: d.rasterizer,
                viewport: vp,
                viewport_key: vp.map(f64::to_bits),
                scissor: sc,
                blend_factor: blend,
                blend_key: blend.map(f32::to_bits),
                stencil_ref: d.stencil_ref.unwrap_or(0),
            };
            slot.status = PreDrawStatus::Ready;
        }
    });

    let summary = assign_ring_offsets(slots.as_mut_slice(), stage_dedup, true, 0, ring_cap, 0, table_cap);
    let mut ring = vec![0u8; ring_cap];
    let mut tables = vec![0u64; table_cap];
    let table_gpu_base = 0x8000_0000u64;

    let ring_ptr = DisjointRingPtr::new(ring.as_mut_ptr());
    let table_ptr = DisjointRingPtr::new(tables.as_mut_ptr());
    pool.parallel_fill_slice_min(slots.as_mut_slice(), MIN_DRAWS_FOR_PARALLEL, |_wid, start, sub| {
        for (local, slot) in sub.iter().enumerate() {
            if slot.status != PreDrawStatus::Ready {
                continue;
            }
            let d = &draws[start + local];
            // SAFETY: disjoint ranges assigned by `assign_ring_offsets`.
            unsafe {
                let stage_top = |off: u64, src: &[u8], tbls: &[(u32, u64)], t_base: usize| {
                    let dst = std::slice::from_raw_parts_mut(ring_ptr.ptr().add(off as usize), src.len());
                    dst.copy_from_slice(src);
                    let mut t = t_base;
                    for &(at, entry) in tbls {
                        if t < table_cap {
                            table_ptr.ptr().add(t).write(entry);
                            let gpu = table_gpu_base + (t as u64) * 24;
                            let at = at as usize;
                            if at + 8 <= dst.len() {
                                dst[at..at + 8].copy_from_slice(&gpu.to_le_bytes());
                            }
                            t += 1;
                        }
                    }
                };
                if slot.primary_stage_here
                    && let Some(off) = slot.primary_off
                {
                    stage_top(off, &d.primary_top, &d.primary_tables, slot.primary_table_base);
                }
                if slot.pixel_stage_here
                    && let Some(off) = slot.pixel_off
                {
                    stage_top(off, &d.pixel_top, &d.pixel_tables, slot.pixel_table_base);
                }
                for ((bi, bytes), (off_bi, off)) in d.staged_vbs.iter().zip(slot.vb_offs_positional_iter()) {
                    debug_assert_eq!(*bi, off_bi);
                    if let Some(off) = off
                        && !bytes.is_empty()
                    {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ring_ptr.ptr().add(off as usize), bytes.len());
                    }
                }
                if let Some((vt_off, zero_off, direct)) = slot.rect_offs
                    && let Some(vt) = &d.rect_vt
                {
                    std::ptr::copy_nonoverlapping(vt.as_ptr(), ring_ptr.ptr().add(vt_off as usize), vt.len());
                    std::ptr::write_bytes(ring_ptr.ptr().add(zero_off as usize), 0, 16);
                    if let (Some((a_off, i_off)), Some((a, info, _))) = (direct, &d.rect_direct) {
                        std::ptr::copy_nonoverlapping(a.as_ptr(), ring_ptr.ptr().add(a_off as usize), a.len());
                        std::ptr::copy_nonoverlapping(info.as_ptr(), ring_ptr.ptr().add(i_off as usize), info.len());
                    }
                }
                if let (Some(dp), Some(dp_off)) = (slot.draw_params, slot.draw_params_off) {
                    let mut bytes = [0u8; 20];
                    for (k, w) in dp.iter().enumerate() {
                        bytes[k * 4..(k + 1) * 4].copy_from_slice(&w.to_le_bytes());
                    }
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), ring_ptr.ptr().add(dp_off as usize), 20);
                }
                if let Some((val, it_off)) = slot.index_type_write {
                    let bytes = val.to_le_bytes();
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), ring_ptr.ptr().add(it_off as usize), 2);
                }
            }
        }
    });

    // Serial join emission `0..N` executing Fallback draws sequentially in exact order.
    let mut next_byte = summary.next_byte;
    let next_table = summary.next_table;
    let mut packets = Vec::with_capacity(draws.len() * 8);
    let mut state = PortablePassState::default();
    let mut prev_stored = false;
    let mut emitted = 0usize;
    for (d, slot) in draws.iter().zip(slots.iter()) {
        if slot.status == PreDrawStatus::Fallback {
            if prev_stored || (emitted > 0 && d.stored) {
                packets.push(EncodedDrawPacket::Barrier);
            }
            prev_stored = d.stored;
            let (vp, sc) = compute_raster_bounds(1920, 1080, d.viewport, d.scissor);
            let blend = d.blend_factor.unwrap_or([0.0; 4]);
            let stage = if d.is_rect {
                DrawStage::Object
            } else if d.is_mesh {
                DrawStage::Mesh
            } else {
                DrawStage::Vertex
            };
            let st = PreDrawState {
                stage,
                stored: d.stored,
                pipeline_handle: d.pipeline,
                depth_stencil_handle: d.depth_stencil,
                rasterizer_key: d.rasterizer,
                viewport: vp,
                viewport_key: vp.map(f64::to_bits),
                scissor: sc,
                blend_factor: blend,
                blend_key: blend.map(f32::to_bits),
                stencil_ref: d.stencil_ref.unwrap_or(0),
            };
            state.emit_state(&st, &mut packets);
            if !d.primary_top.is_empty()
                && let Some(off) = reserve_ring_bytes(&mut next_byte, ring_cap, d.primary_top.len())
            {
                ring[off as usize..off as usize + d.primary_top.len()].copy_from_slice(&d.primary_top);
                state.bind_buffer(stage as u8, 2, 0x9000, off, &mut packets);
            }
            packets.push(EncodedDrawPacket::DrawMesh {
                grid: d.mesh_grid,
                mesh_tg: d.mesh_tg,
            });
            emitted += 1;
            continue;
        }
        if prev_stored || (emitted > 0 && slot.state.stored) {
            packets.push(EncodedDrawPacket::Barrier);
        }
        prev_stored = slot.state.stored;
        state.emit_state(&slot.state, &mut packets);
        if let Some(off) = slot.primary_off {
            state.bind_buffer(slot.state.stage as u8, 2, 0x9000, off, &mut packets);
        }
        if let Some(off) = slot.pixel_off {
            state.bind_buffer(3, 2, 0x9000, off, &mut packets);
        }
        for (bi, off) in slot.vb_offs_iter() {
            state.bind_buffer(0, bi, 0x9000, off, &mut packets);
        }
        if let Some(off) = slot.draw_params_off {
            state.bind_buffer(0, 4, 0x9000, off, &mut packets);
        }
        if let Some(off) = slot.index_type_off {
            state.bind_buffer(0, 5, 0x9000, off, &mut packets);
        }
        if let Some((vt, zt, Some((ao, io)))) = slot.rect_offs {
            let groups = d.rect_direct.map_or([1, 1, 1], |(_, _, g)| g);
            packets.push(EncodedDrawPacket::DrawRect {
                vertex_table: vt,
                zero_tlab: zt,
                args_off: ao,
                info_off: io,
                groups,
            });
        } else if d.is_mesh {
            packets.push(EncodedDrawPacket::DrawMesh {
                grid: d.mesh_grid,
                mesh_tg: d.mesh_tg,
            });
        } else if let Some(dp) = slot.draw_params {
            packets.push(EncodedDrawPacket::Draw {
                vertex_start: dp[2],
                vertex_count: dp[0],
                instance_count: dp[1],
                base_instance: dp[3],
            });
        }
        emitted += 1;
    }

    ring.truncate(next_byte);
    tables.truncate(next_table);
    (
        ring,
        tables,
        packets,
        next_byte,
        next_table,
        forked,
        summary.ready_draws,
        summary.fallback_draws,
    )
}

#[test]
fn parse_draw_modes_and_caps() {
    assert_eq!(parse(None), Mode::Off);
    assert_eq!(parse(Some("")), Mode::Off);
    assert_eq!(parse(Some("0")), Mode::Off);
    assert_eq!(parse(Some("off")), Mode::Off);
    assert_eq!(parse(Some("false")), Mode::Off);
    assert_eq!(parse(Some("invalid")), Mode::Off);

    assert_eq!(parse(Some("shadow")), Mode::Shadow);
    assert_eq!(parse(Some("  SHADOW ")), Mode::Shadow);
    assert_eq!(workers_for_mode(Mode::Shadow), DRAW_DEFAULT_WORKERS);

    assert_eq!(parse(Some("1")), Mode::On(DRAW_DEFAULT_WORKERS));
    assert_eq!(parse(Some("on")), Mode::On(DRAW_DEFAULT_WORKERS));
    assert_eq!(parse(Some("true")), Mode::On(DRAW_DEFAULT_WORKERS));
    assert_eq!(parse(Some("2")), Mode::On(2));
    assert_eq!(parse(Some("4")), Mode::On(4));
    assert_eq!(parse(Some("6")), Mode::On(6));
    assert_eq!(parse(Some("8")), Mode::On(8));
    assert_eq!(parse(Some("16")), Mode::On(DRAW_MAX_WORKERS));
}

#[test]
fn parallel_draw_stress_120_randomized_frames_byte_exact_and_shadow_zero_mismatches() {
    THREAD_MISMATCHES.with(|c| c.set(0));
    for workers in [2usize, 4, 6] {
        let pool = ForkJoinPool::new_capped(workers, DRAW_MAX_WORKERS, "test-e5-draw", || false);
        for frame in 0..40u64 {
            let draw_count = 64 + ((frame as usize * 37) % 256);
            let stage_dedup = (frame & 1) == 0;
            let draws = make_random_draws(0x1234_5678 ^ (frame * 997 + workers as u64), draw_count);
            let ring_cap = 2 << 20;
            let table_cap = 16_384;

            let (s_ring, s_tables, s_packets, s_nb, s_nt) =
                encode_draws_serial(&draws, stage_dedup, ring_cap, table_cap);
            let (p_ring, p_tables, p_packets, p_nb, p_nt, forked, ready, fallback) =
                encode_draws_parallel(&pool, &draws, stage_dedup, ring_cap, table_cap);

            assert!(forked, "frame={frame} workers={workers} draw_count={draw_count}");
            assert_eq!(ready + fallback, draw_count as u64);
            assert!(fallback > 0, "stress frames must exercise fallback draws");

            let same = s_nb == p_nb
                && s_nt == p_nt
                && s_ring == p_ring
                && s_tables == p_tables
                && s_packets == p_packets;
            mismatch(same, "stress draw frame");
            assert_eq!(s_nb, p_nb, "next_byte mismatch frame={frame} workers={workers}");
            assert_eq!(s_nt, p_nt, "next_table mismatch frame={frame} workers={workers}");
            assert_eq!(s_ring, p_ring, "ring bytes mismatch frame={frame} workers={workers}");
            assert_eq!(s_tables, p_tables, "table entries mismatch frame={frame} workers={workers}");
            assert_eq!(s_packets, p_packets, "draw packets mismatch frame={frame} workers={workers}");
        }
    }
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 0);
}

#[test]
fn draw_pool_small_pass_stays_inline_and_large_pass_uses_all_workers() {
    let pool = ForkJoinPool::new_capped(4, DRAW_MAX_WORKERS, "test-draw-inline", || false);
    let mut small = vec![0usize; MIN_DRAWS_FOR_PARALLEL - 1];
    let forked_small = pool.parallel_fill_slice_min(&mut small, MIN_DRAWS_FOR_PARALLEL, |wid, _, sub| {
        assert_eq!(wid, 0);
        sub.fill(1);
    });
    assert!(!forked_small);

    let hits = Arc::new(AtomicUsize::new(0));
    let mut large = vec![0usize; 128];
    let hits_c = Arc::clone(&hits);
    let forked_large = pool.parallel_fill_slice_min(&mut large, MIN_DRAWS_FOR_PARALLEL, move |wid, start, sub| {
        hits_c.fetch_or(1 << wid, Ordering::Relaxed);
        for (i, v) in sub.iter_mut().enumerate() {
            *v = start + i;
        }
    });
    assert!(forked_large);
    assert_eq!(hits.load(Ordering::Relaxed), 0b1111);
    assert_eq!(large, (0..128).collect::<Vec<_>>());
}

#[test]
fn partial_vb_overflow_tight_ring_no_oob_no_overlap_and_serial_parity_on_and_shadow() {
    // Reproduces the exact tight-ring partial VB overflow case:
    // remaining = 256 B, staged_vbs = [(0, 4096 B), (1, 64 B)] (plus spill VBs &
    // empty generated index list). VB 0 overflows (None), VB 1 fits (Some(off)).
    // Before the fix, positional zip paired VB 0's 4096 bytes with VB 1's 64-byte
    // slot and overwrote 3840+ bytes past the frame ring.
    const START_BYTE: usize = 64;
    const REMAINING: usize = 256;
    const BYTE_LIMIT: usize = START_BYTE + REMAINING;
    const GUARD_BYTES: usize = 8192;
    const CANARY: u8 = 0xCD;

    let vb0_bytes: Vec<u8> = (0..4096).map(|k| ((k * 3 + 1) & 0xff) as u8).collect();
    let vb1_bytes: Vec<u8> = (0..64).map(|k| ((k * 7 + 0x55) & 0xff) as u8).collect();
    let vb2_bytes: Vec<u8> = (0..32).map(|k| ((k * 11 + 0x22) & 0xff) as u8).collect();

    // Build 16 draws (>= MIN_DRAWS_FOR_PARALLEL) so Fork-Join actively forks.
    // Draw 0 has [(0, 4096), (1, 64)], Draw 1 exercises > INLINE_VBS spill with
    // mixed overflow/fit, and Draw 2 has an empty generated index list (`Some(0)`).
    struct TightDraw {
        staged_vbs: Vec<(u8, Vec<u8>)>,
        generated_index: Option<Vec<u32>>,
    }
    let mut draws: Vec<TightDraw> = Vec::with_capacity(MIN_DRAWS_FOR_PARALLEL);
    draws.push(TightDraw {
        staged_vbs: vec![(0, vb0_bytes.clone()), (1, vb1_bytes.clone())],
        generated_index: None,
    });
    draws.push(TightDraw {
        staged_vbs: vec![
            (0, vec![0x11; 1024]),
            (1, vec![0x22; 16]),
            (2, vec![0x33; 1024]),
            (3, vec![0x44; 16]),
            (4, vec![0x55; 1024]),
            (5, vb2_bytes.clone()),
        ],
        generated_index: None,
    });
    draws.push(TightDraw {
        staged_vbs: Vec::new(),
        generated_index: Some(Vec::new()),
    });
    for i in 3..MIN_DRAWS_FOR_PARALLEL {
        draws.push(TightDraw {
            staged_vbs: vec![(0, vec![0x99; 512]), (1, vec![(i as u8) ^ 0x42; 16])],
            generated_index: None,
        });
    }

    // --- Serial reference ---
    let mut serial_ring = vec![CANARY; BYTE_LIMIT + GUARD_BYTES];
    let mut serial_cur = START_BYTE;
    let mut serial_vb_offs: Vec<Vec<(u8, u64)>> = Vec::with_capacity(draws.len());
    let mut serial_gen_offs: Vec<Option<u32>> = Vec::with_capacity(draws.len());
    for d in &draws {
        let mut offs = Vec::new();
        for (bi, bytes) in &d.staged_vbs {
            if let Some(off) = reserve_ring_bytes(&mut serial_cur, BYTE_LIMIT, bytes.len()) {
                serial_ring[off as usize..off as usize + bytes.len()].copy_from_slice(bytes);
                offs.push((*bi, off));
            }
        }
        serial_vb_offs.push(offs);
        let gen_off = d.generated_index.as_ref().and_then(|indices| {
            let len = size_of_val(&indices[..]);
            let off = reserve_ring_bytes(&mut serial_cur, BYTE_LIMIT, len)?;
            if len > 0 {
                let src = unsafe { std::slice::from_raw_parts(indices.as_ptr().cast::<u8>(), len) };
                serial_ring[off as usize..off as usize + len].copy_from_slice(src);
            }
            u32::try_from(off).ok()
        });
        serial_gen_offs.push(gen_off);
    }

    // Confirm our tight-ring setup actually triggered partial VB overflow on Draw 0
    // (VB 0 dropped, VB 1 staged at START_BYTE) and empty generated index reservation on Draw 2.
    assert_eq!(serial_vb_offs[0], vec![(1, START_BYTE as u64)]);
    assert_eq!(serial_gen_offs[2], Some((START_BYTE + 64 + 16 + 16 + 32) as u32));
    assert!(serial_ring[BYTE_LIMIT..].iter().all(|&b| b == CANARY));

    // --- Parallel Phase 1 + Prefix-Sum ---
    let pool = ForkJoinPool::new_capped(4, DRAW_MAX_WORKERS, "test-tight-vb", || false);
    let mut slots = vec![PreDrawSlot::default(); draws.len()];
    let forked = pool.parallel_fill_slice_min(slots.as_mut_slice(), MIN_DRAWS_FOR_PARALLEL, |_wid, start, sub| {
        for (local, slot) in sub.iter_mut().enumerate() {
            let d = &draws[start + local];
            slot.clear_vb_lens();
            for (bi, bytes) in &d.staged_vbs {
                slot.push_vb_len(*bi, bytes.len());
            }
            slot.generated_index_len = d.generated_index.as_ref().map(|idx| size_of_val(&idx[..]));
            slot.status = PreDrawStatus::Ready;
        }
    });
    assert!(forked);

    let summary = assign_ring_offsets(
        slots.as_mut_slice(),
        true,
        true,
        START_BYTE,
        BYTE_LIMIT,
        0,
        0,
    );
    assert_eq!(summary.next_byte, serial_cur);

    // Check positional VB offsets & zero overlapping / OOB ranges across all draws.
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for (idx, (d, slot)) in draws.iter().zip(slots.iter()).enumerate() {
        let pos: Vec<(u8, Option<u64>)> = slot.vb_offs_positional_iter().collect();
        assert_eq!(pos.len(), d.staged_vbs.len(), "positional length mismatch at draw {idx}");
        let fitted: Vec<(u8, u64)> = slot.vb_offs_iter().collect();
        assert_eq!(fitted, serial_vb_offs[idx], "fitted vb_offs mismatch at draw {idx}");
        assert_eq!(slot.generated_index_off, serial_gen_offs[idx], "generated_index_off mismatch at draw {idx}");

        for ((bi, bytes), (off_bi, off)) in d.staged_vbs.iter().zip(pos.iter().copied()) {
            assert_eq!(*bi, off_bi);
            if let Some(off) = off {
                let s = off as usize;
                let e = s + bytes.len().max(16);
                assert!(s >= START_BYTE && e <= BYTE_LIMIT, "OOB VB slice [{s}..{e})");
                ranges.push((s, e));
            }
        }
        if let (Some(gen_off), Some(len)) = (slot.generated_index_off, slot.generated_index_len) {
            let s = gen_off as usize;
            let e = s + len.max(16);
            assert!(s >= START_BYTE && e <= BYTE_LIMIT, "OOB gen_index slice [{s}..{e})");
            ranges.push((s, e));
        }
    }
    ranges.sort_unstable();
    for pair in ranges.windows(2) {
        assert!(pair[0].1 <= pair[1].0, "overlapping slices {:?} and {:?}", pair[0], pair[1]);
    }

    // --- Mode::On parallel write directly into guarded ring ---
    let mut on_ring = vec![CANARY; BYTE_LIMIT + GUARD_BYTES];
    let on_ptr = DisjointRingPtr::new(on_ring.as_mut_ptr());
    pool.parallel_fill_slice_min(slots.as_mut_slice(), MIN_DRAWS_FOR_PARALLEL, |_wid, start, sub| {
        for (local, slot) in sub.iter().enumerate() {
            let d = &draws[start + local];
            for ((bi, bytes), (off_bi, off)) in d.staged_vbs.iter().zip(slot.vb_offs_positional_iter()) {
                assert_eq!(*bi, off_bi);
                if let Some(off) = off
                    && !bytes.is_empty()
                {
                    // SAFETY: disjoint range within [START_BYTE..BYTE_LIMIT).
                    unsafe {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), on_ptr.ptr().add(off as usize), bytes.len());
                    }
                }
            }
        }
    });
    assert!(on_ring[..START_BYTE].iter().all(|&b| b == CANARY), "underflow before START_BYTE");
    assert!(on_ring[BYTE_LIMIT..].iter().all(|&b| b == CANARY), "OOB write past BYTE_LIMIT in On mode");
    assert_eq!(on_ring, serial_ring, "On mode ring bytes differ from serial");

    // --- Mode::Shadow parallel write into scratch shadow buffer + slice verification ---
    THREAD_MISMATCHES.with(|c| c.set(0));
    let used_bytes = summary.next_byte - START_BYTE;
    let mut shadow_buf = vec![CANARY; used_bytes + GUARD_BYTES];
    let shadow_ptr = DisjointRingPtr::new(shadow_buf.as_mut_ptr());
    pool.parallel_fill_slice_min(slots.as_mut_slice(), MIN_DRAWS_FOR_PARALLEL, |_wid, start, sub| {
        for (local, slot) in sub.iter().enumerate() {
            let d = &draws[start + local];
            for ((bi, bytes), (off_bi, off)) in d.staged_vbs.iter().zip(slot.vb_offs_positional_iter()) {
                assert_eq!(*bi, off_bi);
                if let Some(off) = off
                    && !bytes.is_empty()
                {
                    let dst_off = (off as usize) - START_BYTE;
                    // SAFETY: disjoint range within [0..used_bytes).
                    unsafe {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), shadow_ptr.ptr().add(dst_off), bytes.len());
                    }
                }
            }
        }
    });
    assert!(shadow_buf[used_bytes..].iter().all(|&b| b == CANARY), "OOB write past shadow buffer");
    let mut same = summary.next_byte == serial_cur;
    for (d, slot) in draws.iter().zip(slots.iter()) {
        for ((bi, bytes), (off_bi, off)) in d.staged_vbs.iter().zip(slot.vb_offs_positional_iter()) {
            assert_eq!(*bi, off_bi);
            if let Some(off) = off {
                let s_off = (off as usize) - START_BYTE;
                if shadow_buf[s_off..s_off + bytes.len()] != serial_ring[off as usize..off as usize + bytes.len()] {
                    same = false;
                    break;
                }
            }
        }
        if !same {
            break;
        }
    }
    mismatch(same, "tight-ring partial VB overflow shadow");
    assert!(same, "Shadow verification failed on tight-ring partial VB overflow");
    assert_eq!(THREAD_MISMATCHES.with(|c| c.get()), 0);
}
