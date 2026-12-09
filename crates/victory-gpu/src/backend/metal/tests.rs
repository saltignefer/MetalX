//! Inline Windows integration tests of the backend (slot refresh, placed and bindless textures,
//! remapped texture eviction).
use super::*;

#[cfg(test)]
#[test]
fn record_invalidation_preserves_independent_views_and_physical_cells() {
    let mut cache = HeapViews::default();
    let view = |id, sampled_address| EncodedView { entry: DescriptorEntry::texture(id, 0.0, 0), sampled_address };
    cache.insert([1, 1], view(91, Some(100)));
    cache.insert([2, 1], view(91, Some(200)));
    cache.insert([3, 1], view(92, Some(100)));
    cache.insert([3, 1], view(93, Some(300)));
    cache.insert([4, 1], EncodedView { entry: DescriptorEntry::sampler(91, 0.0), sampled_address: None });
    cache.texture_cells.replace((17, 42), None, Some(91));
    cache.invalidate(&HashSet::from([91]), &HashSet::from([100]));
    assert_eq!(cache.records.len(), 2);
    assert!(cache.records.contains_key(&[3, 1]));
    assert!(cache.records.contains_key(&[4, 1]));
    assert!(cache.by_id.cells(92).next().is_none());
    assert!(cache.by_address.cells(200).next().is_none());
    assert_eq!(cache.texture_cells.cells(91).collect::<Vec<_>>(), [(17, 42)]);
}

#[cfg(test)]
#[test]
fn batched_slot_refresh_matches_single_and_reuses_stamps() {
    let backend = MetalBackend::new().expect("Metal backend");
    let batch_ptr = crate::descriptor::metal_test_sampler_heap();
    let single_ptr = crate::descriptor::metal_test_sampler_heap();
    let batch_heap = crate::descriptor::heap(batch_ptr);
    let single_heap = crate::descriptor::heap(single_ptr);
    let requests: Vec<_> = (0..3).map(|i| (batch_heap, i, batch_heap.handle(i).unwrap())).collect();
    let batch = backend.refresh_slots(&requests);
    for (index, result) in batch.into_iter().enumerate() {
        let single = backend.refresh_slot(single_ptr as usize, 3, index as u32, single_heap.handle(index as u32).unwrap());
        assert_eq!(result.map(|(_, missing)| missing), single.map(|(_, missing)| missing));
    }
    {
        let state = backend.heaps.lock().unwrap();
        let b = &state.heaps[&(batch_ptr as usize)];
        let s = &state.heaps[&(single_ptr as usize)];
        for index in 0..3 {
            // SAFETY: both heaps have three initialized slots and the writer lock is held.
            assert_eq!(unsafe { b.entries.add(index).read() }, unsafe { s.entries.add(index).read() });
        }
        let _uploads = backend.texture_uploads.lock().unwrap();
        for &request in &requests[..2] {
            assert!(backend.fresh_slot(request).is_some());
        }
    }
    backend.changed_color_targets.insert(0x10000);
    backend.refresh_texture_aliases();
    assert!(backend.fresh_slot(requests[0]).is_none());
    // SAFETY: the test owns both title heap references.
    crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(batch_ptr, 0x10)(batch_ptr);
    crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(single_ptr, 0x10)(single_ptr);
}

#[cfg(test)]
#[test]
fn placed_texture_uav_uses_the_resource_texture_and_uav_mip() {
    use crate::descriptor::View;

    let backend = MetalBackend::new().expect("Metal backend");
    let address = 0x1234_0000;
    let mut resource = [0; 14];
    resource[0] = 3; // Texture2D
    resource[4] = 64;
    resource[6] = 64;
    resource[7] = 2 << 16 | 1; // two mips, one slice
    resource[8] = 28; // R8G8B8A8_UNORM
    resource[9] = 1;
    resource[11] = 1; // linear
    resource[12] = 4; // allow unordered access
    let mut desc = [0; 16];
    desc[..3].copy_from_slice(&[28, 4, 1]); // Texture2D UAV of mip 1
    desc[10] = address as u32;
    let texture = crate::resource::texture_at(address, &resource).expect("placed resource");
    let mut uploads = backend.texture_upload_batch();
    let direct = backend.texture_entry(texture, Some(&desc[..10]), true, &mut uploads).expect("direct UAV");
    let placed = backend.encode_slot(View::Placed(true, resource, desc), &mut uploads).expect("placed UAV");
    assert_eq!(placed, direct);
    assert_ne!(placed.texture_view_id, 0);
}

#[cfg(test)]
#[test]
fn placed_srv_reads_the_storage_written_by_a_render_target() {
    use crate::descriptor::View;

    let backend = MetalBackend::new().expect("Metal backend");
    let address = 0x1865_0000;
    let mut resource = [0; 14];
    resource[0] = 3; // Texture2D
    resource[4] = 64;
    resource[6] = 64;
    resource[7] = 1 << 16 | 1; // one mip, one slice
    resource[8] = 28; // R8G8B8A8_UNORM
    resource[9] = 1;
    resource[11] = 1; // linear
    resource[12] = 1; // allow render target
    let source = crate::resource::texture_at(address, &resource).expect("placed render target");
    backend.texture_for(source).expect("native render target");

    resource[12] = 0; // read-only alias of the same guest allocation
    let alias = crate::resource::texture_at(address, &resource).expect("placed SRV resource");
    assert_eq!(crate::resource::alias_of(alias), Some(source));

    let mut desc = [0; 16];
    desc[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
    desc[10] = address as u32;
    let mut uploads = backend.texture_upload_batch();
    let direct = backend.texture_entry(source, Some(&desc[..10]), false, &mut uploads)
        .expect("render-target SRV");
    let placed = backend.encode_slot(View::Placed(false, resource, desc), &mut uploads)
        .expect("placed SRV");
    assert_ne!(direct.texture_view_id, 0);
    assert_eq!(placed.texture_view_id, direct.texture_view_id);
}

#[cfg(test)]
#[test]
fn placed_hdr_srv_reads_packed_light_from_its_uav() {
    use crate::descriptor::View;

    let backend = MetalBackend::new().expect("Metal backend");
    let address = 0x1866_0000;
    let mut resource = [0; 14];
    resource[0] = 3; // Texture2D
    resource[4] = 64;
    resource[6] = 64;
    resource[7] = 1 << 16 | 1; // one mip, one slice
    resource[8] = 42; // R32_UINT
    resource[9] = 1;
    resource[11] = 1; // linear
    resource[12] = 4; // allow unordered access
    let source = crate::resource::texture_at(address, &resource).expect("placed light UAV");
    backend.texture_for(source).expect("native light UAV");

    resource[8] = 67; // R9G9B9E5_SHAREDEXP
    resource[12] = 0; // read-only alias of the same guest allocation
    let alias = crate::resource::texture_at(address, &resource).expect("placed SRV resource");
    assert_eq!(crate::resource::alias_of(alias), Some(source));

    let mut desc = [0; 16];
    desc[..6].copy_from_slice(&[67, 4, 0x1688, 0, 0, 1]);
    desc[10] = address as u32;
    let mut uploads = backend.texture_upload_batch();
    let output = backend.texture_entry(source, None, true, &mut uploads).expect("packed UAV");
    let direct = backend.texture_entry(source, Some(&desc[..10]), false, &mut uploads)
        .expect("RGB9E5 view of light UAV");
    let placed = backend.encode_slot(View::Placed(false, resource, desc), &mut uploads)
        .expect("placed SRV");
    assert_ne!(direct.texture_view_id, 0);
    assert_eq!(placed.texture_view_id, direct.texture_view_id);

    let uav = backend.probe_texture(View::Unordered(source as usize, 0, None), output.texture_view_id)
        .expect("probe encoded UAV");
    let srv = backend.probe_texture(View::Placed(false, resource, desc), placed.texture_view_id)
        .expect("probe encoded alias SRV");
    assert_ne!(uav.format, srv.format);
    assert_eq!(uav.backing.texture.handle(), srv.backing.texture.handle());
    assert_eq!((uav.levels, uav.slices), ((0, 1), (0, 1)));
    assert_eq!((uav.levels, uav.slices), (srv.levels, srv.slices));
}

#[cfg(test)]
#[test]
fn bindless_texture_uploads_coarse_mips_then_picks_up_late_pages() {
    use crate::descriptor::View;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    struct Reservation(*mut std::ffi::c_void);
    impl std::ops::Drop for Reservation {
        fn drop(&mut self) {
            // SAFETY: owns the complete reservation.
            unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
        }
    }

    let backend = MetalBackend::new().expect("Metal backend");
    backend.title_refresh.lock().unwrap().stop();
    let mut resource = [0; 14];
    resource[0] = 3; // Texture2D
    resource[4] = 1024;
    resource[6] = 1024;
    resource[7] = 11 << 16 | 1; // eleven mips, one slice
    resource[8] = 98; // BC7_UNORM
    resource[9] = 1;
    resource[11] = 0x100 | victory_formats::texture::Swizzle::SW_4KB_S.0;
    // SAFETY: the words are in the guest ResourceDesc ABI.
    let desc = unsafe { resource.as_ptr().cast::<crate::resource::ResourceDesc>().read_unaligned() };
    let layout = crate::resource::texture_layout(&desc).expect("BC7 layout");
    let layout = &layout.planes[0].layout;
    let whole = layout.size as usize;
    let coarse = layout.bytes_from(3) as usize;
    // SAFETY: reserve new address space with no readable pages yet.
    let memory = Reservation(unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE, PAGE_READWRITE) });
    assert!(!memory.0.is_null());
    // SAFETY: commit only the start of our reservation and write the bytes of the mip suffix.
    unsafe {
        assert_eq!(VirtualAlloc(memory.0, coarse, MEM_COMMIT, PAGE_READWRITE), memory.0);
        memory.0.cast::<u8>().write_bytes(0x53, coarse);
    }
    let address = memory.0 as usize as u64;
    let mut view = [0; 16];
    view[..6].copy_from_slice(&[98, 4, 0x1688, 0, 0, u32::MAX]);
    view[10] = address as u32;
    view[11] = (address >> 32) as u32;
    let mut uploads = backend.texture_upload_batch();
    let entry = backend.encode_slot(View::Placed(false, resource, view), &mut uploads).expect("bindless BC7 SRV");
    uploads.finish();
    assert_ne!(entry.texture_view_id, 0);
    let texture = crate::resource::texture_at(address, &resource).expect("placed resource");
    let texture = backend.textures.lock().unwrap()[&(texture as usize)].clone().unwrap();
    let uploaded = || texture.staged_hash();
    assert_eq!(uploaded(), xxhash_rust::xxh3::xxh3_64(&vec![0x53; coarse]));

    // SAFETY: commit the rest of the reservation and fill the new complete chain.
    unsafe {
        assert_eq!(VirtualAlloc(memory.0, whole, MEM_COMMIT, PAGE_READWRITE), memory.0);
        memory.0.cast::<u8>().write_bytes(0x37, whole);
    }
    backend.refresh_title_textures(1);
    let cb = backend.queue.command_buffer().unwrap();
    cb.commit();
    cb.wait().unwrap();
    assert_eq!(uploaded(), xxhash_rust::xxh3::xxh3_64(&vec![0x37; whole]));
}

#[cfg(test)]
#[test]
fn remapped_placed_texture_is_evicted_held_and_made_again_from_the_new_memory() {
    use crate::descriptor::View;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    struct Memory(*mut std::ffi::c_void);
    impl std::ops::Drop for Memory {
        fn drop(&mut self) {
            // SAFETY: owns the complete allocation.
            unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
        }
    }

    let backend = MetalBackend::new().expect("Metal backend");
    backend.title_refresh.lock().unwrap().stop();
    let mut resource = [0; 14];
    resource[0] = 3; // Texture2D
    resource[4] = 64;
    resource[6] = 64;
    resource[7] = 1 << 16 | 1; // one mip, one slice
    resource[8] = 28; // R8G8B8A8_UNORM
    resource[9] = 1;
    resource[11] = 1; // linear
    // SAFETY: the words are in the guest ResourceDesc ABI.
    let desc = unsafe { resource.as_ptr().cast::<crate::resource::ResourceDesc>().read_unaligned() };
    let size = crate::resource::texture_layout(&desc).expect("RGBA8 layout").planes[0].layout.size as usize;
    // SAFETY: a new committed allocation, filled with the first texture.
    let memory = Memory(unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) });
    assert!(!memory.0.is_null());
    unsafe { memory.0.cast::<u8>().write_bytes(0x11, size) };
    let address = memory.0 as usize as u64;
    let mut view = [0; 16];
    view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, u32::MAX]);
    view[10] = address as u32;
    view[11] = (address >> 32) as u32;
    let encode = || {
        let mut uploads = backend.texture_upload_batch();
        backend.encode_slot(View::Placed(false, resource, view), &mut uploads).expect("initial fill");
        uploads.finish();
        let mut published = backend.texture_upload_batch();
        backend.encode_slot(View::Placed(false, resource, view), &mut published).expect("published SRV")
    };
    let first = encode();
    let r = crate::resource::texture_at(address, &resource).expect("placed resource") as usize;
    let old = backend.textures.lock().unwrap()[&r].clone().unwrap();
    assert_eq!(old.staged_hash(), xxhash_rust::xxh3::xxh3_64(&vec![0x11; size]).max(1));

    let remap = |at: u64, len: u64| {
        let seq = backend.texture_remap_seq.fetch_add(1, Ordering::AcqRel) + 1;
        super::metal_retire::queue_texture_remap(&mut backend.texture_remaps.lock().unwrap(), at, len, seq);
    };
    // The title streams another texture into the same place.
    // SAFETY: our allocation.
    unsafe { memory.0.cast::<u8>().write_bytes(0x22, size) };
    remap(address + 0x1000, 0x1000);
    let eviction = backend.evict_remapped_textures();
    assert_eq!(eviction.addresses, HashSet::from([address]));
    assert!(eviction.ids.contains(&first.texture_view_id));
    assert!(old.evicted.load(Ordering::Acquire));
    assert!(backend.textures.lock().unwrap().get(&r).is_none());
    // Held, not released: no submission was committed after the boundary.
    assert_eq!(backend.remap_retired.lock().unwrap().len(), 1);
    assert_eq!(Arc::strong_count(&old), 2);
    assert_eq!(backend.evict_remapped_textures().addresses.len(), 0);
    assert_eq!(backend.remap_retired.lock().unwrap().len(), 1);

    // The next use makes it again from what the memory shows now.
    let second = encode();
    assert_ne!(second.texture_view_id, 0);
    let new = backend.textures.lock().unwrap()[&r].clone().unwrap();
    assert!(!Arc::ptr_eq(&old, &new));
    assert_eq!(new.staged_hash(), xxhash_rust::xxh3::xxh3_64(&vec![0x22; size]).max(1));
    // A remap elsewhere leaves it.
    remap(address + size as u64, 0x1000);
    assert!(backend.evict_remapped_textures().addresses.is_empty());
    assert!(backend.textures.lock().unwrap().get(&r).is_some());
}
