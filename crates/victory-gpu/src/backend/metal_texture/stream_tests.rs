//! Windows integration tests. Use the same placed descriptors and submit-time rebind as bindless draws.
use super::{MetalBackend, MetalHeaps};
use crate::object::This;
use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE,
    UnmapViewOfFile,
};

struct Mapping(MEMORY_MAPPED_VIEW_ADDRESS);
impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: each mapping owns one view of the pagefile section.
        unsafe { UnmapViewOfFile(self.0) };
    }
}

struct GuestHeap(This);
impl Drop for GuestHeap {
    fn drop(&mut self) {
        crate::object::slot::<extern "system" fn(This) -> u32>(self.0, 0x10)(self.0);
    }
}

fn guest_heap(count: u32) -> GuestHeap {
    // D3D12 descriptor heap desc followed by a null placement address and size.
    let extended = [u64::from(count) << 32, 1, 0, 0];
    let mut heap = std::ptr::null();
    assert_eq!(
        crate::descriptor::create_heap(
            std::ptr::null(),
            extended.as_ptr().cast(),
            &crate::resource::PAGEABLE_IIDS[0],
            &mut heap
        ),
        crate::object::S_OK
    );
    GuestHeap(heap)
}

fn bc7_srv(heap: This, slot: u32, at: u64) -> ([u32; 14], u64) {
    let mut resource = [0; 14];
    resource[0] = 3;
    resource[4] = 128;
    resource[6] = 128;
    resource[7] = 5 << 16 | 1;
    resource[8] = 98;
    resource[9] = 1;
    resource[11] = 0x100 | victory_formats::texture::Swizzle::SW_4KB_S.0;
    let mut desc = [0; 16];
    desc[..6].copy_from_slice(&[98, 4, 0x1688, 0, 0, u32::MAX]);
    desc[10] = at as u32;
    desc[11] = (at >> 32) as u32;
    let handle = crate::descriptor::heap(heap).handle(slot).unwrap();
    crate::descriptor::create_placed_srv(std::ptr::null(), &resource, &desc, handle);
    (resource, handle)
}

#[test]
fn same_bindless_bc7_slots_read_updated_blocks_at_both_aliases() {
    const PAGE: usize = 65536;
    // SAFETY: both views hold the section alive after the original handle is closed.
    let aliases = unsafe {
        let section = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            PAGE as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        let views = [(); 2].map(|_| Mapping(MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE)));
        CloseHandle(section);
        assert!(views.iter().all(|v| !v.0.Value.is_null()));
        views
    };
    let heap = guest_heap(2);
    let backend = MetalBackend::new().expect("Metal backend");
    backend.title_refresh.lock().unwrap().stop();
    let textures: Vec<_> = aliases
        .iter()
        .enumerate()
        .map(|(slot, v)| {
            let (resource, handle) = bc7_srv(heap.0, slot as u32, v.0.Value as u64);
            backend
                .refresh_slot(heap.0 as usize, 2, slot as u32, handle)
                .unwrap();
            let key = crate::resource::texture_at(v.0.Value as u64, &resource).unwrap() as usize;
            backend.textures.lock().unwrap()[&key].clone().unwrap()
        })
        .collect();
    backend.rebind_texture_views(Default::default());
    let layout = crate::resource::texture_layout(&textures[0].desc)
        .unwrap()
        .planes
        .remove(0)
        .layout;
    let block = layout.offset(0, 0, 0, 0).unwrap() as usize;
    let readback = crate::resource::Memory::zeroed(PAGE as u64, PAGE as u64).unwrap();
    // SAFETY: aligned readback memory outlives the buffer and each synchronous read.
    let buffer = unsafe {
        backend
            .device
            .wrap(readback.address() as *mut _, PAGE as u64)
    }
    .unwrap();
    for byte in [0x53, 0] {
        // SAFETY: first BC7 block in mip 0, visible through both live mappings.
        unsafe {
            aliases[0]
                .0
                .Value
                .cast::<u8>()
                .add(block)
                .write_bytes(byte, 16);
        }
        for v in &aliases {
            backend.streamed_bytes_written(v.0.Value as u64 + block as u64, 16);
        }
        backend.refresh_texture_aliases();
        // Neither the descriptors nor the guest mappings changed.
        for (slot, t) in textures.iter().enumerate() {
            let entry = {
                let heaps = backend.heaps.lock().unwrap();
                // SAFETY: caller holds the heap lock, the slot was initialized above.
                unsafe { heaps.heaps[&(heap.0 as usize)].entries.add(slot).read() }
            };
            assert_eq!(entry.texture_view_id, t.texture.gpu_resource_id());
            let cb = backend.queue.command_buffer().unwrap();
            let mut blit = cb.blit_encoder().unwrap();
            blit.copy_from_texture_to_buffer(
                &t.texture,
                0,
                0,
                [0; 3],
                [4, 4, 1],
                &buffer,
                0,
                256,
                256,
            );
            blit.try_finish().unwrap();
            cb.commit();
            cb.wait().unwrap();
            assert_eq!(
                unsafe { std::slice::from_raw_parts(readback.address() as *const u8, 16) },
                &[byte; 16]
            );
        }
    }
}

#[test]
fn refused_deferred_detile_keeps_the_heap_slot_null_until_retry() {
    let bytes = crate::resource::Memory::zeroed(65536, 65536).unwrap();
    let heap = guest_heap(1);
    let backend = MetalBackend::new().expect("Metal backend");
    backend.title_refresh.lock().unwrap().stop();
    let (resource, handle) = bc7_srv(heap.0, 0, bytes.address());
    let key = crate::descriptor::record_key(handle).unwrap();
    let ptr = heap.0 as usize;
    let mut state = backend.heaps.lock().unwrap();
    let MetalHeaps { heaps, encoded } = &mut *state;
    let h = backend.heap_entry(heaps, ptr, 1).unwrap();
    let mut batch = backend.texture_upload_batch();
    backend.write_record(h, encoded, 0, Some(key), &mut batch, false);
    let safe = unsafe { h.entries.read() };
    let texture_key = crate::resource::texture_at(bytes.address(), &resource).unwrap() as usize;
    let t = backend.textures.lock().unwrap()[&texture_key]
        .clone()
        .unwrap();
    assert_ne!(safe.texture_view_id, t.texture.gpu_resource_id());
    batch.truncate_deferred_snapshot();
    batch.finish();
    assert_eq!(unsafe { h.entries.read() }, safe);
    assert!(!encoded.records.contains_key(&key));
    assert!(backend.changed_color_targets.pending());
    drop(state);
    backend.refresh_texture_aliases();
    backend.rebind_texture_views(Default::default());
    let state = backend.heaps.lock().unwrap();
    assert_eq!(
        unsafe { state.heaps[&ptr].entries.read() }.texture_view_id,
        t.texture.gpu_resource_id()
    );
}

#[test]
fn already_bound_linear_planes_get_current_cpu_contents_before_sampling() {
    use crate::backend::metal_retire::HeapUse;
    use crate::resource::{Memory, ResourceDesc, texture_layout};

    let backend = MetalBackend::new().expect("Metal backend");
    backend.title_refresh.lock().unwrap().stop();
    let heap = guest_heap(2);
    let planes = [(3840, 2160), (1920, 1080)].map(|(width, height)| {
        let mut resource = [0; 14];
        resource[0] = 3;
        resource[4] = width;
        resource[6] = height;
        resource[7] = 1 << 16 | 1;
        resource[8] = 61;
        resource[9] = 1;
        resource[11] = 0x100;
        let layout = texture_layout(&ResourceDesc::from_words(&resource)).unwrap().planes.remove(0).layout;
        let memory = Memory::zeroed(layout.size, 65536).unwrap();
        (resource, layout, memory)
    });
    assert!(planes.iter().map(|(_, l, _)| l.size).sum::<u64>() > 8 << 20);

    let textures = planes.iter().enumerate().map(|(slot, (resource, _, memory))| {
        let handle = crate::descriptor::heap(heap.0).handle(slot as u32).unwrap();
        let mut desc = [0; 16];
        desc[..6].copy_from_slice(&[61, 4, 0x1688, 0, 0, 1]);
        desc[10] = memory.address() as u32;
        desc[11] = (memory.address() >> 32) as u32;
        crate::descriptor::create_placed_srv(std::ptr::null(), resource, &desc, handle);
        let (bound, _) = backend.refresh_slot(heap.0 as usize, 2, slot as u32, handle).unwrap();
        let key = crate::resource::texture_at(memory.address(), resource).unwrap() as usize;
        (bound.handle(), backend.textures.lock().unwrap()[&key].clone().unwrap())
    }).collect::<Vec<_>>();
    let used = || {
        let mut used = HeapUse::default();
        for (slot, (heap, _)) in textures.iter().enumerate() {
            used.add(*heap, Some(&[slot as u32]));
        }
        used
    };
    backend.rebind_texture_views(Default::default());
    let readback = Memory::zeroed(65536, 65536).unwrap();
    // SAFETY: the aligned backing outlives the Metal buffer and its copies.
    let output = unsafe { backend.device.wrap(readback.address() as *mut _, 65536) }.unwrap();
    let read_planes = || {
        let cb = backend.queue.command_buffer().unwrap();
        let mut blit = cb.blit_encoder().unwrap();
        for (i, (_, t)) in textures.iter().enumerate() {
            blit.copy_from_texture_to_buffer(&t.texture, 0, 0, [0; 3], [1; 3], &output, i as u64 * 256, 256, 256);
        }
        blit.try_finish().unwrap();
        cb.commit();
        cb.wait().unwrap();
        // SAFETY: both byte offsets are in live readback memory after the copies complete.
        unsafe { [*(readback.address() as *const u8), *((readback.address() + 256) as *const u8)] }
    };
    assert_eq!(read_planes(), [0, 0]);

    for ((_, layout, memory), value) in planes.iter().zip([33, 127]) {
        // SAFETY: the allocation contains the entire plane.
        unsafe { (memory.address() as *mut u8).add(layout.offset(0, 0, 0, 0).unwrap() as usize).write(value); }
    }
    backend.refresh_sampled_cpu_textures(1, used, || {});
    assert_eq!(read_planes(), [33, 127]);
    backend.refresh_sampled_cpu_textures(1, || panic!("same-frame refresh must use the published contents"), || {});
}

#[test]
fn submitted_box_copy_preserves_the_atlas_patch_across_an_in_place_refresh() {
    use crate::backend::metal_render::MetalOp;
    use crate::resource::Memory;

    const PAGE: u64 = 65536;
    let backend = MetalBackend::new().expect("Metal backend");
    backend.title_refresh.lock().unwrap().stop();
    let guest = Memory::zeroed(PAGE, PAGE).unwrap();
    let transfer = Memory::zeroed(PAGE, PAGE).unwrap();
    let mut resource = [0; 14];
    resource[0] = 3;
    resource[4] = 16;
    resource[6] = 8;
    resource[7] = 1 << 16 | 1;
    resource[8] = 28;
    resource[9] = 1;
    resource[11] = 1;
    let key = crate::resource::texture_at(guest.address(), &resource).unwrap();
    let texture = backend.texture_for(key).unwrap();
    // SAFETY: CPU-owned aligned memory, retained through both GPU waits.
    let buffer = unsafe { backend.device.wrap(transfer.address() as *mut _, PAGE) }.unwrap();
    unsafe {
        (transfer.address() as *mut u8).write_bytes(9, PAGE as usize);
    }
    let op = MetalOp::CopyBufferToTexture {
        src: buffer.clone(),
        src_offset: 0,
        bytes_per_row: 256,
        bytes_per_image: 2048,
        size: [4, 4, 1],
        dst: texture.clone(),
        dst_slice: 0,
        dst_mip: 0,
        dst_origin: [3, 2, 0],
    };
    backend.flush_submission_residency(&[&op]);
    let MetalOp::CopyBufferToTexture {
        src,
        src_offset,
        bytes_per_row,
        bytes_per_image,
        size,
        dst,
        dst_slice,
        dst_mip,
        dst_origin,
    } = op
    else {
        unreachable!()
    };
    let cb = backend.queue.command_buffer().unwrap();
    let mut blit = cb.blit_encoder().unwrap();
    blit.copy_from_buffer_to_texture(
        &src,
        src_offset,
        bytes_per_row,
        bytes_per_image,
        size,
        &dst.texture,
        dst_slice,
        dst_mip,
        dst_origin,
    );
    blit.try_finish().unwrap();
    cb.commit();
    cb.wait().unwrap();
    unsafe {
        (guest.address() as *mut u8).write_bytes(4, texture.tiled_size as usize);
    }
    backend.streamed_bytes_written(guest.address(), texture.tiled_size);
    assert!(std::sync::Arc::ptr_eq(
        &texture,
        &backend.texture_for(key).unwrap()
    ));
    let cb = backend.queue.command_buffer().unwrap();
    let mut blit = cb.blit_encoder().unwrap();
    blit.copy_from_texture_to_buffer(
        &texture.texture,
        0,
        0,
        [0; 3],
        [16, 8, 1],
        &buffer,
        0,
        256,
        2048,
    );
    blit.try_finish().unwrap();
    cb.commit();
    cb.wait().unwrap();
    let readback = unsafe { std::slice::from_raw_parts(transfer.address() as *const u8, 2048) };
    for y in 0..8 {
        for x in 0..16 {
            let at = y * 256 + x * 4;
            let value = if (3..7).contains(&x) && (2..6).contains(&y) {
                9
            } else {
                4
            };
            assert_eq!(&readback[at..at + 4], &[value; 4]);
        }
    }
}

#[test]
fn late_cross_format_upgrade_preserves_all_mips_and_slices_and_rebinds_heap_slots() {
    use std::sync::atomic::Ordering;
    use crate::backend::metal_texture_format_view as format_view;
    use crate::resource::Memory;
    use victory_metal::sys::WMTPixelFormat;

    const PAGE: u64 = 65536;
    let backend = MetalBackend::new().expect("Metal backend");
    backend.title_refresh.lock().unwrap().stop();
    let heap = guest_heap(1);
    let guest = Memory::zeroed(PAGE, PAGE).unwrap();

    // Typed sampled colour RT (RGBA8_UNORM, 2 array slices, 2 mip levels).
    let mut resource = [0u32; 14];
    resource[0] = 3; // TEXTURE2D
    resource[4] = 8; // width
    resource[6] = 8; // height
    resource[7] = (2 << 16) | 2; // mip_levels=2, depth_or_array_size=2
    resource[8] = 28; // R8G8B8A8_UNORM
    resource[9] = 1; // sample_count
    resource[12] = 1; // D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
    let key = crate::resource::texture_at(guest.address(), &resource).unwrap();
    let old_t = backend.make_texture_for_test_without_pfv(key).unwrap();
    assert!(!old_t.has_format_views());

    // Bind an identity SRV of the RT in heap slot 0 so HeapViews.texture_cells tracks old_t's ID.
    let handle = crate::descriptor::heap(heap.0).handle(0).unwrap();
    let mut srv = [0u32; 16];
    srv[..10].copy_from_slice(&[28, 5, 0x1688, 0, 0, 2, 0, 2, 0, 0]);
    srv[10] = guest.address() as u32;
    srv[11] = (guest.address() >> 32) as u32;
    crate::descriptor::create_placed_srv(std::ptr::null(), &resource, &srv, handle);
    backend.refresh_slot(heap.0 as usize, 1, 0, handle).unwrap();
    let before_entry = {
        let state = backend.heaps.lock().unwrap();
        // SAFETY: slot 0 was initialized above and the heaps lock is held.
        unsafe { state.heaps[&(heap.0 as usize)].entries.read() }
    };
    let old_id = old_t.texture.gpu_resource_id();
    assert_eq!(before_entry.texture_view_id, old_id);

    // Fill every (slice, mip) of old_t with a distinct 4-byte pattern via GPU blit.
    let staging_mem = Memory::zeroed(PAGE, PAGE).unwrap();
    // SAFETY: aligned staging memory outlives the Metal buffer and GPU waits.
    let staging = unsafe { backend.device.wrap(staging_mem.address() as *mut _, PAGE) }.unwrap();
    let patterns: [[u8; 4]; 4] = [
        [0x11, 0x22, 0x33, 0x44],
        [0x55, 0x66, 0x77, 0x88],
        [0x99, 0xAA, 0xBB, 0xCC],
        [0xDD, 0xEE, 0xFF, 0x10],
    ];
    let cb = backend.queue.command_buffer().unwrap();
    let mut blit = cb.blit_encoder().unwrap();
    for slice in 0..2u32 {
        for mip in 0..2u32 {
            let idx = (slice * 2 + mip) as usize;
            let offset = (idx as u64) * 4096;
            let dim = (8u64 >> mip).max(1);
            let row_bytes = 256usize;
            for y in 0..dim as usize {
                for x in 0..dim as usize {
                    // SAFETY: within staging_mem (offset + y * 256 + x * 4 < 65536).
                    unsafe {
                        (staging_mem.address() as *mut u8)
                            .add(offset as usize + y * row_bytes + x * 4)
                            .copy_from_nonoverlapping(patterns[idx].as_ptr(), 4);
                    }
                }
            }
            blit.copy_from_buffer_to_texture(
                &staging,
                offset,
                row_bytes as u32,
                (row_bytes * dim as usize) as u32,
                [dim, dim, 1],
                &old_t.texture,
                slice,
                mip,
                [0; 3],
            );
        }
    }
    blit.try_finish().unwrap();
    cb.commit();
    cb.wait().unwrap();

    // Upgrade old_t with PixelFormatView for a cross-format RGBA8_UINT view.
    let before_recreated = format_view::census_snapshot().lossless_late_recreated;
    let new_t = backend
        .test_upgrade_texture_format_views(&old_t, "test cross-format SRV", WMTPixelFormat::WMTPixelFormatRGBA8Uint)
        .expect("late PFV upgrade should succeed");
    assert!(new_t.has_format_views());
    assert!(!std::sync::Arc::ptr_eq(&old_t, &new_t));
    assert_ne!(new_t.texture.handle(), old_t.texture.handle());
    assert!(old_t.evicted.load(Ordering::Acquire));
    assert!(backend.remap_retired.lock().unwrap().len() >= 1);
    assert!(format_view::is_learned(format_view::Made {
        dxgi: crate::resource::pc_format(old_t.desc.format),
        flags: old_t.desc.flags,
        pixel: old_t.pixel.0,
    }));
    assert_eq!(
        format_view::census_snapshot().lossless_late_recreated,
        before_recreated + 1
    );
    let cached = backend.textures.lock().unwrap()[&(key as usize)].clone().unwrap();
    assert!(std::sync::Arc::ptr_eq(&cached, &new_t));

    // Read back all 4 (slice, mip) subresources from new_t and assert exact byte preservation.
    let readback_mem = Memory::zeroed(PAGE, PAGE).unwrap();
    // SAFETY: aligned readback memory outlives the buffer and GPU wait.
    let readback = unsafe { backend.device.wrap(readback_mem.address() as *mut _, PAGE) }.unwrap();
    let cb = backend.queue.command_buffer().unwrap();
    let mut blit = cb.blit_encoder().unwrap();
    for slice in 0..2u32 {
        for mip in 0..2u32 {
            let idx = (slice * 2 + mip) as usize;
            let offset = (idx as u64) * 4096;
            let dim = (8u64 >> mip).max(1);
            blit.copy_from_texture_to_buffer(
                &new_t.texture,
                slice,
                mip,
                [0; 3],
                [dim, dim, 1],
                &readback,
                offset,
                256,
                (256 * dim) as u32,
            );
        }
    }
    blit.try_finish().unwrap();
    cb.commit();
    cb.wait().unwrap();
    // SAFETY: GPU copy finished; every subresource offset lies inside readback_mem.
    let readback_bytes = unsafe { std::slice::from_raw_parts(readback_mem.address() as *const u8, PAGE as usize) };
    for slice in 0..2u32 {
        for mip in 0..2u32 {
            let idx = (slice * 2 + mip) as usize;
            let offset = idx * 4096;
            let dim = (8usize >> mip).max(1);
            for y in 0..dim {
                for x in 0..dim {
                    let at = offset + y * 256 + x * 4;
                    assert_eq!(
                        &readback_bytes[at..at + 4],
                        &patterns[idx],
                        "slice={slice} mip={mip} pixel=({x},{y})"
                    );
                }
            }
        }
    }

    // Flushing submission residency runs prepare_texture_writes -> rebind_texture_views,
    // which rewrites live heap slot 0 via HeapViews.texture_cells / encoded.
    backend.flush_submission_residency(&[]);
    let after_entry = {
        let state = backend.heaps.lock().unwrap();
        // SAFETY: slot 0 is initialized and the heaps lock is held.
        unsafe { state.heaps[&(heap.0 as usize)].entries.read() }
    };
    assert_eq!(after_entry.texture_view_id, new_t.texture.gpu_resource_id());
    assert_ne!(after_entry.texture_view_id, old_id);

    // Building the requested cross-format RGBA8_UINT view on the upgraded texture succeeds.
    let mut uploads = backend.texture_upload_batch();
    let cross_words = [30u32, 5, 0x1688, 0, 0, 2, 0, 2, 0, 0];
    let cross_entry = backend.texture_entry(key, Some(&cross_words), false, &mut uploads);
    uploads.finish();
    let cross_entry = cross_entry.expect("cross-format RGBA8_UINT view on upgraded texture");
    assert_ne!(cross_entry.texture_view_id, 0);
    assert_ne!(cross_entry.texture_view_id, new_t.texture.gpu_resource_id());
}

#[test]
fn rt_view_census_tracks_lifetime_bitflags_without_double_counting() {
    use crate::backend::metal_texture_format_view as format_view;
    use crate::resource::Memory;
    use victory_metal::sys::WMTPixelFormat;

    let backend = MetalBackend::new().expect("Metal backend");
    backend.title_refresh.lock().unwrap().stop();
    let guest = Memory::zeroed(65536, 65536).unwrap();
    let mut resource = [0u32; 14];
    resource[0] = 3;
    resource[4] = 16;
    resource[6] = 16;
    resource[7] = (1 << 16) | 1;
    resource[8] = 28; // R8G8B8A8_UNORM
    resource[9] = 1;
    resource[12] = 1; // ALLOW_RENDER_TARGET
    let key = crate::resource::texture_at(guest.address(), &resource).unwrap();
    let before = format_view::census_snapshot();
    let rt = backend.make_texture_for_test_without_pfv(key).unwrap();
    assert!(rt.is_sampled_color_rt());

    // Record repeated views across all 4 categories.
    rt.note_rt_view(WMTPixelFormat::WMTPixelFormatRGBA8Unorm, [2, 3, 4, 5]);
    rt.note_rt_view(WMTPixelFormat::WMTPixelFormatRGBA8Unorm, [2, 3, 4, 5]);
    rt.note_rt_view(WMTPixelFormat::WMTPixelFormatRGBA8Unorm, [3, 2, 0, 1]);
    rt.note_rt_view(WMTPixelFormat::WMTPixelFormatRGBA8Unorm_sRGB, [2, 3, 4, 5]);
    rt.note_rt_view(WMTPixelFormat::WMTPixelFormatRGBA8Uint, [2, 3, 4, 5]);
    rt.note_rt_view(WMTPixelFormat::WMTPixelFormatRGBA8Sint, [2, 3, 4, 5]);

    assert_eq!(
        rt.rt_view_flags(),
        format_view::RT_VIEW_SAME_IDENTITY
            | format_view::RT_VIEW_SWIZZLE_ONLY
            | format_view::RT_VIEW_SRGB_TWIN
            | format_view::RT_VIEW_CROSS_FORMAT
    );
    let after = format_view::census_snapshot();
    assert!(after.rt_sampled_created > before.rt_sampled_created);
    assert!(after.rt_sampled_no_pfv > before.rt_sampled_no_pfv);
    assert!(after.rt_views_same_identity > before.rt_views_same_identity);
    assert!(after.rt_views_swizzle_only > before.rt_views_swizzle_only);
    assert!(after.rt_views_srgb_twin > before.rt_views_srgb_twin);
    assert!(after.rt_views_cross_format > before.rt_views_cross_format);
}
