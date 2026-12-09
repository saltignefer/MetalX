//! F44: read GPU-authored UAV subresources back into the console layout.

use victory_formats::texture::Layout;

use crate::resource::{ResourceDesc, texture_layout};

fn writeback_layout(desc: &ResourceDesc) -> Option<Layout> {
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH_STENCIL: u32 = 2;
    const UAV: u32 = 4;

    if desc.dimension != TEXTURE_2D
        || desc.sample_count != 1
        || desc.flags & (RENDER_TARGET | DEPTH_STENCIL | UAV) != UAV
    {
        return None;
    }
    let bytes = match (desc.width, desc.height, desc.format) {
        (256, 256, 41) | (128, 128, 36) => 4,
        (64, 64, 16) | (256, 256, 16) => 8,
        _ => return None,
    };
    let mut planes = texture_layout(desc)?.planes;
    if planes.len() != 1 {
        return None;
    }
    let plane = planes.pop()?;
    (plane.offset == 0
        && !plane.stencil
        && plane.layout.addressable()
        && plane.layout.desc.element_bytes == bytes
        && plane.layout.desc.block == 1)
        .then_some(plane.layout)
}

fn enabled(value: Option<&std::ffi::OsStr>) -> bool {
    value != Some("0".as_ref())
}

struct Copy {
    slice: u32,
    mip: u32,
    offset: usize,
    width: u32,
    height: u32,
    row: u32,
    image: u32,
}

impl Copy {
    fn new(layout: &Layout, slice: u32, mip: u32, offset: usize) -> Option<Self> {
        if slice >= layout.slices {
            return None;
        }
        let m = layout.mips.get(mip as usize)?;
        let row = m
            .width
            .checked_mul(layout.desc.element_bytes)?
            .checked_next_multiple_of(256)?;
        let image = row.checked_mul(m.height)?;
        offset.checked_add(image as usize)?;
        Some(Self {
            slice,
            mip,
            offset,
            width: m.width,
            height: m.height,
            row,
            image,
        })
    }

    fn end(&self) -> usize {
        self.offset + self.image as usize
    }

    /// # Safety
    /// The caller must hold the writable mapping for this subresource and
    /// order accesses to its texels against this copy.
    unsafe fn write(&self, layout: &Layout, staging: &[u8], dst: *mut u8) {
        let image = &staging[self.offset..self.end()];
        let bytes = layout.desc.element_bytes as usize;
        for y in 0..self.height {
            let row = y as usize * self.row as usize;
            for x in 0..self.width {
                let src = row + x as usize * bytes;
                let offset = layout
                    .offset(self.mip, x, y, self.slice)
                    .expect("valid writeback texel");
                // SAFETY: the row pitches and destination offsets were derived from
                // the layout. Raw writes leave adjacent CPU-owned bytes alone.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        image.as_ptr().add(src),
                        dst.add(offset as usize),
                        bytes,
                    );
                }
            }
        }
    }
}

/// Takes the views of `texture` out of a registry of views by ID (a
/// released texture's: each view holds the texture). Returns how many went.
#[cfg(test)]
pub(super) fn forget<K, V, T, M>(
    views: &mut M,
    texture: &std::sync::Arc<T>,
    of: impl Fn(&V) -> &std::sync::Arc<T>,
) -> usize
where
    M: Views<K, V>,
{
    let before = views.count();
    views.keep(&mut |v| !std::sync::Arc::ptr_eq(of(v), texture));
    before - views.count()
}

/// The maps views are registered in: by Metal view ID, and by heap slot.
#[cfg(test)]
pub(super) trait Views<K, V> {
    fn count(&self) -> usize;
    fn keep(&mut self, keep: &mut dyn FnMut(&V) -> bool);
}

#[cfg(test)]
impl<K: std::hash::Hash + Eq, V> Views<K, V> for std::collections::HashMap<K, V> {
    fn count(&self) -> usize {
        self.len()
    }
    fn keep(&mut self, keep: &mut dyn FnMut(&V) -> bool) {
        self.retain(|_, v| keep(v));
    }
}

#[cfg(test)]
impl<K: Ord, V> Views<K, V> for std::collections::BTreeMap<K, V> {
    fn count(&self) -> usize {
        self.len()
    }
    fn keep(&mut self, keep: &mut dyn FnMut(&V) -> bool) {
        self.retain(|_, v| keep(v));
    }
}

#[cfg(windows)]
mod metal {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::{Arc, Mutex, OnceLock};

    use victory_metal::blit::ReadbackBuffer;
    use victory_metal::{CommandBuffer, Device, Error, Result};

    use super::super::metal_frame_profile as profile;
    use super::super::metal_texture::MetalTexture;
    use super::{Copy, Layout, ResourceDesc, enabled, writeback_layout};
    use crate::object::This;

    pub(crate) struct Backing {
        address: usize,
        live: Mutex<bool>,
    }

    impl Backing {
        pub(crate) fn new(address: usize) -> Self {
            Self {
                address,
                live: Mutex::new(true),
            }
        }

        pub(crate) fn invalidate(&self) {
            *self.live.lock().unwrap_or_else(|e| e.into_inner()) = false;
        }
    }

    pub(in crate::backend) struct Target {
        layout: Layout,
        backing: Arc<Backing>,
    }

    impl Target {
        pub(in crate::backend) fn new(resource: This, desc: &ResourceDesc) -> Option<Self> {
            static ENABLED: OnceLock<bool> = OnceLock::new();
            if !*ENABLED
                .get_or_init(|| enabled(std::env::var_os("VICTORY_TEXTURE_BACK").as_deref()))
            {
                return None;
            }
            Some(Self {
                layout: writeback_layout(desc)?,
                backing: crate::resource::texture_writeback_backing(resource),
            })
        }
    }

    #[derive(Clone)]
    pub(in crate::backend) struct View {
        pub(in crate::backend) texture: Arc<MetalTexture>,
        pub(in crate::backend) mip: u32,
        pub(in crate::backend) slices: (u32, u32),
    }

    pub(in crate::backend) type HeapViews = BTreeMap<u32, View>;

    #[derive(Default)]
    pub(in crate::backend) struct Targets(BTreeMap<u64, TextureTargets>);

    struct TextureTargets {
        texture: Arc<MetalTexture>,
        subresources: BTreeSet<(u32, u32)>,
        epoch: u64,
    }

    impl Targets {
        pub(in crate::backend) fn is_empty(&self) -> bool {
            self.0.is_empty()
        }

        /// Each target texture's guest backing: (address, bytes).
        pub(in crate::backend) fn backings(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
            self.0.values().filter_map(|target| {
                let writeback = target.texture.writeback.as_ref()?;
                Some((writeback.backing.address as u64, writeback.layout.size))
            })
        }

        pub(in crate::backend) fn add(&mut self, view: &View) {
            let targets = self
                .0
                .entry(view.texture.texture.handle())
                .or_insert_with(|| {
                    let target = view
                        .texture
                        .writeback
                        .as_ref()
                        .expect("registered writeback texture");
                    TextureTargets {
                        texture: Arc::clone(&view.texture),
                        subresources: BTreeSet::new(),
                        // Only a change of mapping over the texture's memory cancels it.
                        epoch: crate::watch::overlap_epoch(
                            target.backing.address,
                            target.layout.size as usize,
                        ),
                    }
                });
            for slice in view.slices.0..view.slices.0 + view.slices.1 {
                targets.subresources.insert((slice, view.mip));
            }
        }
    }

    pub(in crate::backend) struct Batch {
        staging: ReadbackBuffer,
        textures: Vec<TextureCopies>,
    }

    struct TextureCopies {
        texture: Arc<MetalTexture>,
        copies: Vec<Copy>,
        len: usize,
        epoch: u64,
    }

    impl Batch {
        pub(in crate::backend) fn encode(
            device: &Device,
            cb: &CommandBuffer,
            targets: Targets,
        ) -> Result<Self> {
            let _stage = profile::nested(profile::Stage::Writeback);
            let mut offset = 0;
            let mut textures = Vec::with_capacity(targets.0.len());
            for TextureTargets {
                texture,
                subresources,
                epoch,
            } in targets.0.into_values()
            {
                let target = texture
                    .writeback
                    .as_ref()
                    .expect("registered writeback texture");
                let mut len = 0;
                let mut copies = Vec::with_capacity(subresources.len());
                for (slice, mip) in subresources {
                    let copy = Copy::new(&target.layout, slice, mip, offset)
                        .ok_or_else(|| Error("invalid Metal writeback subresource".into()))?;
                    offset = copy.end();
                    len = len.max(target.layout.bytes_from(mip) as usize);
                    copies.push(copy);
                }
                textures.push(TextureCopies {
                    texture,
                    copies,
                    len,
                    epoch,
                });
            }
            let staging = ReadbackBuffer::new(device, offset)?;
            let mut blit = cb.blit_encoder()?;
            for entry in &textures {
                for copy in &entry.copies {
                    blit.copy_from_texture_to_buffer(
                        &entry.texture.texture,
                        copy.slice,
                        copy.mip,
                        [0; 3],
                        [u64::from(copy.width), u64::from(copy.height), 1],
                        staging.buffer(),
                        copy.offset as u64,
                        copy.row,
                        copy.image,
                    );
                }
            }
            blit.try_finish()?;
            Ok(Self { staging, textures })
        }

        /// # Safety
        /// The command buffer that filled this batch must have completed successfully.
        pub(in crate::backend) unsafe fn publish(self) {
            // CPU retile into title memory, on the completion worker.
            let _stage = profile::background(profile::Stage::Writeback);
            // SAFETY: the caller waited for the buffer and no further commands use this storage.
            let staging = unsafe { self.staging.bytes() };
            for entry in self.textures {
                let target = entry
                    .texture
                    .writeback
                    .as_ref()
                    .expect("registered writeback texture");
                let address = target.backing.address;
                let layout_size = target.layout.size as usize;
                let _mapping = crate::watch::title_memory_reading_range(address, layout_size);
                let live = target
                    .backing
                    .live
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if !*live || crate::watch::overlap_epoch(address, layout_size) != entry.epoch {
                    continue;
                }
                crate::watch::writing(address, entry.len);
                if !writable(address, entry.len) {
                    tracing::debug!(
                        address,
                        len = entry.len,
                        "Metal writeback backing is unavailable"
                    );
                    continue;
                }
                for copy in entry.copies {
                    // SAFETY: the mapping and backing are held. The producing queue
                    // owns these GPU-authored subresources until completion is published.
                    unsafe { copy.write(&target.layout, staging, address as *mut u8) };
                }
            }
        }
    }

    fn writable(address: usize, len: usize) -> bool {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
            PAGE_GUARD, PAGE_READWRITE, PAGE_WRITECOPY,
        };
        let mut at = address;
        let Some(end) = at.checked_add(len) else {
            return false;
        };
        while at < end {
            // SAFETY: the query fills this plain record.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            if unsafe { victory_core::host_pages::virtual_query(at as *const _, &mut info, size_of_val(&info)) } == 0
                || info.State != MEM_COMMIT
                || info.Protect & PAGE_GUARD != 0
                || info.Protect
                    & (PAGE_READWRITE
                        | PAGE_WRITECOPY
                        | PAGE_EXECUTE_READWRITE
                        | PAGE_EXECUTE_WRITECOPY)
                    == 0
            {
                return false;
            }
            at = info.BaseAddress as usize + info.RegionSize;
        }
        true
    }
}

#[cfg(windows)]
pub(crate) use metal::Backing;
#[cfg(windows)]
pub(super) use metal::{Batch, HeapViews, Target, Targets, View};

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

    const CASES: [(u32, u32, u32); 4] = [(256, 41, 4), (256, 16, 8), (64, 16, 8), (128, 36, 4)];
    const SUBRESOURCES: [(u32, u32); 3] = [(0, 0), (0, 3), (1, 1)];
    const GUARD: u8 = 0xa7;

    fn desc(side: u32, format: u32) -> ResourceDesc {
        // SAFETY: ResourceDesc contains only integer fields.
        let mut d: ResourceDesc = unsafe { std::mem::zeroed() };
        d.dimension = 3;
        d.width = u64::from(side);
        d.height = side;
        d.depth_or_array_size = 2;
        d.mip_levels = 4;
        d.format = format;
        d.sample_count = 1;
        d.flags = 4;
        d
    }

    #[test]
    fn whitelist_and_layout() {
        for (side, format, bytes) in CASES {
            let d = desc(side, format);
            assert_eq!(writeback_layout(&d).unwrap().desc.element_bytes, bytes);
            for flags in [0, 1, 2, 5, 6] {
                let mut bad = d;
                bad.flags = flags;
                assert!(writeback_layout(&bad).is_none());
            }
            let mut bad = d;
            bad.width += 1;
            assert!(writeback_layout(&bad).is_none());
            bad = d;
            bad.format = 42;
            assert!(writeback_layout(&bad).is_none());
            bad = d;
            bad.sample_count = 4;
            assert!(writeback_layout(&bad).is_none());
            bad = d;
            bad.dimension = 4;
            assert!(writeback_layout(&bad).is_none());
        }
    }

    #[test]
    fn a_released_texture_leaves_the_view_registries() {
        use std::collections::{BTreeMap, HashMap};
        use std::sync::Arc;
        struct View {
            texture: Arc<u32>,
        }
        let (released, kept) = (Arc::new(1), Arc::new(2));
        let view = |t: &Arc<u32>| View { texture: Arc::clone(t) };
        let mut by_id: HashMap<u64, View> =
            [(10, view(&released)), (11, view(&kept)), (12, view(&released))].into();
        let mut by_slot: BTreeMap<u32, View> = [(0, view(&released)), (7, view(&kept))].into();
        assert_eq!(Arc::strong_count(&released), 4);

        assert_eq!(forget(&mut by_id, &released, |v| &v.texture), 2);
        assert_eq!(forget(&mut by_slot, &released, |v| &v.texture), 1);
        assert_eq!(Arc::strong_count(&released), 1, "no view holds the texture");
        assert_eq!(by_id.keys().copied().collect::<Vec<_>>(), [11]);
        assert_eq!(by_slot.keys().copied().collect::<Vec<_>>(), [7]);
        assert_eq!(forget(&mut by_id, &released, |v| &v.texture), 0);
        assert_eq!(Arc::strong_count(&kept), 3);
    }

    #[test]
    fn switch_and_planner() {
        assert!(enabled(None));
        assert!(enabled(Some("1".as_ref())));
        assert!(!enabled(Some("0".as_ref())));
        let layout = writeback_layout(&desc(64, 16)).unwrap();
        let mip = Copy::new(&layout, 1, 3, 0).unwrap();
        let base = Copy::new(&layout, 0, 0, mip.end()).unwrap();
        assert_eq!((mip.row, mip.image), (256, 2048));
        assert_eq!((base.offset, base.row, base.image), (2048, 512, 32_768));
        assert!(Copy::new(&layout, 2, 0, 0).is_none());
        assert!(Copy::new(&layout, 0, 4, 0).is_none());
        assert!(Copy::new(&layout, 0, 0, usize::MAX).is_none());
    }

    fn fixture(side: u32, format: u32, swizzle: Swizzle) -> Layout {
        Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: side,
            height: side,
            depth_or_array: 2,
            mips: 4,
            format,
            samples: 1,
            swizzle,
        })
        .unwrap()
        .planes
        .pop()
        .unwrap()
        .layout
    }

    #[test]
    fn writeback_matches_reference_tiling() {
        for (side, format, bytes) in CASES {
            for swizzle in [Swizzle::SW_4KB_S, Swizzle::LINEAR, Swizzle::SW_64KB_R_X] {
                let layout = fixture(side, format, swizzle);
                let mut destination = vec![GUARD; layout.size as usize + 512];
                let mut expected = destination.clone();
                let mut staging = Vec::new();
                let mut copies = Vec::new();
                for (tag, (slice, mip)) in SUBRESOURCES.into_iter().enumerate() {
                    let copy = Copy::new(&layout, slice, mip, staging.len()).unwrap();
                    staging.resize(copy.end(), 0xd3);
                    let tight_row = (copy.width * bytes) as usize;
                    let mut linear = Vec::new();
                    for y in 0..copy.height {
                        for x in 0..copy.width {
                            let a = 1 + x * 3 + y * 5 + tag as u32 * 100;
                            let b = 2 + x * 7 + y * 2 + tag as u32 * 209;
                            match format {
                                36 => {
                                    linear.extend_from_slice(&(a as u16).to_le_bytes());
                                    linear.extend_from_slice(&(b as u16).to_le_bytes());
                                }
                                41 => linear.extend_from_slice(&(a as f32).to_le_bytes()),
                                16 => {
                                    linear.extend_from_slice(&(a as f32).to_le_bytes());
                                    linear.extend_from_slice(&(b as f32).to_le_bytes());
                                }
                                _ => unreachable!(),
                            }
                        }
                    }
                    for (src, dst) in linear
                        .chunks_exact(tight_row)
                        .zip(staging[copy.offset..copy.end()].chunks_exact_mut(copy.row as usize))
                    {
                        dst[..tight_row].copy_from_slice(src);
                    }
                    layout
                        .tile(
                            &mut expected[256..][..layout.size as usize],
                            mip,
                            slice,
                            &linear,
                            tight_row,
                            linear.len(),
                        )
                        .unwrap();
                    copies.push(copy);
                }
                for copy in copies {
                    // SAFETY: destination owns the full writable layout and staging is initialized.
                    unsafe { copy.write(&layout, &staging, destination[256..].as_mut_ptr()) };
                }
                assert_eq!(
                    destination, expected,
                    "{side}x{side} format={format} {swizzle:?}"
                );
            }
        }
    }

    #[test]
    fn upload_and_writeback_preserve_cpu_owned_bytes() {
        for swizzle in [Swizzle::SW_4KB_S, Swizzle::LINEAR] {
            let layout = fixture(64, 16, swizzle);
            let upload: Vec<_> = (0..layout.size).map(|i| (i % 251) as u8).collect();
            let mut expected = vec![GUARD; layout.size as usize];
            let mut destination = expected.clone();
            for (slice, mip) in SUBRESOURCES {
                let copy = Copy::new(&layout, slice, mip, 0).unwrap();
                let mut staging = vec![0xd3; copy.end()];
                layout
                    .detile(
                        &upload,
                        mip,
                        slice,
                        &mut staging,
                        copy.row as usize,
                        copy.image as usize,
                    )
                    .unwrap();
                // SAFETY: destination owns the full writable layout and staging is initialized.
                unsafe { copy.write(&layout, &staging, destination.as_mut_ptr()) };
                for y in 0..copy.height {
                    for x in 0..copy.width {
                        let at = layout.offset(mip, x, y, slice).unwrap() as usize;
                        expected[at..at + 8].copy_from_slice(&upload[at..at + 8]);
                    }
                }
            }
            assert_eq!(destination, expected, "{swizzle:?}");
        }
    }
}
