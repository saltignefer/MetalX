//! MTLTexture wrappers: a texture allocated by the device from a descriptor,
//! or a texture view over an existing [`Buffer`]
//! (`newTextureWithDescriptor:offset:bytesPerRow:`).

use crate::sys;
use crate::residency::TextureStorage;
use crate::texture_meta::TextureMeta;
use crate::{Buffer, Device, Error, Object, Pool, ResidencyAllocation, Result};
use sys::obj_handle_t;

/// A Metal texture (+1 reference released after the last clone drops).
/// What it was made with is kept here: the getters below cost no unix call
/// when it is known, and one each otherwise.
#[derive(Clone, Debug)]
pub struct Texture {
    object: Object,
    meta: Option<TextureMeta>,
    storage: TextureStorage,
}

impl Texture {
    /// A view of `parent` (`newTextureViewWithPixelFormat:textureType:levels:slices:`),
    /// `object` being one made of it so.
    pub fn view_of(
        parent: &Texture,
        object: Object,
        format: sys::WMTPixelFormat,
        texture_type: sys::WMTTextureType,
        levels: (u16, u16),
        slices: (u16, u16),
    ) -> Self {
        let meta = parent.meta.map(|meta| meta.view(format.0, texture_type.0, levels, slices));
        Self { object, meta, storage: TextureStorage::Shared }
    }

    /// A heap-backed texture inherits the heap's residency.
    pub(crate) fn from_heap(object: Object, desc: &TextureDescriptor) -> Self {
        Self { object, meta: Some(desc.meta()), storage: TextureStorage::Shared }
    }

    pub(crate) fn as_object(&self) -> &Object {
        &self.object
    }

    /// What the texture was made with, when this wrapper made it.
    pub fn meta(&self) -> Option<TextureMeta> {
        self.meta
    }

    /// Its `gpuResourceID`, for descriptor entries (asked once per texture).
    pub fn gpu_resource_id(&self) -> u64 {
        self.object.gpu_resource_id()
    }

    /// The texture as a plain object (to keep it alive with others).
    pub fn into_object(self) -> Object {
        self.object
    }

    pub fn handle(&self) -> obj_handle_t {
        self.object.handle()
    }

    /// Only a device-allocated texture owns an independent residency allocation.
    pub fn residency_allocation(&self) -> Option<ResidencyAllocation> {
        self.storage.residency_allocation(|| ResidencyAllocation::from_backing(&self.object))
    }

    pub fn width(&self) -> u64 {
        // SAFETY: a live texture.
        self.meta.map_or_else(|| unsafe { sys::MTLTexture_width(self.handle()) }, |m| m.width)
    }

    pub fn height(&self) -> u64 {
        // SAFETY: a live texture.
        self.meta.map_or_else(|| unsafe { sys::MTLTexture_height(self.handle()) }, |m| m.height)
    }

    pub fn depth(&self) -> u64 {
        // SAFETY: a live texture.
        self.meta.map_or_else(|| unsafe { sys::MTLTexture_depth(self.handle()) }, |m| m.depth)
    }

    pub fn pixel_format(&self) -> sys::WMTPixelFormat {
        self.meta.map_or_else(
            // SAFETY: a live texture.
            || unsafe { sys::MTLTexture_pixelFormat(self.handle()) },
            |m| sys::WMTPixelFormat(m.pixel_format),
        )
    }

    pub fn array_length(&self) -> u64 {
        // SAFETY: a live texture.
        self.meta.map_or_else(|| unsafe { sys::MTLTexture_arrayLength(self.handle()) }, |m| m.array_length)
    }

    pub fn mipmap_level_count(&self) -> u64 {
        // SAFETY: a live texture.
        self.meta.map_or_else(|| unsafe { sys::MTLTexture_mipmapLevelCount(self.handle()) }, |m| m.mipmap_level_count)
    }
}

/// Safe mirror of the bindgen `WMTTextureInfo`; the bitfield getters/setters
/// stay inside the conversion below.
#[derive(Clone, Debug)]
pub struct TextureDescriptor {
    pub pixel_format: sys::WMTPixelFormat,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub array_length: u32,
    pub type_: sys::WMTTextureType,
    pub mipmap_level_count: u32,
    pub sample_count: u32,
    pub usage: sys::WMTTextureUsage,
    pub options: sys::WMTResourceOptions,
}

impl Default for TextureDescriptor {
    fn default() -> Self {
        Self {
            pixel_format: sys::WMTPixelFormat::WMTPixelFormatR8Unorm,
            width: 1,
            height: 1,
            depth: 1,
            array_length: 1,
            type_: sys::WMTTextureType::WMTTextureType2D,
            mipmap_level_count: 1,
            sample_count: 1,
            usage: sys::WMTTextureUsage::WMTTextureUsageShaderRead,
            options: sys::WMTResourceOptions::WMTResourceStorageModeShared,
        }
    }
}

impl TextureDescriptor {
    /// What a texture made from this descriptor reports.
    pub fn meta(&self) -> TextureMeta {
        TextureMeta {
            pixel_format: self.pixel_format.0,
            texture_type: self.type_.0,
            width: self.width.into(),
            height: self.height.into(),
            depth: self.depth.into(),
            array_length: self.array_length.into(),
            mipmap_level_count: self.mipmap_level_count.into(),
            sample_count: self.sample_count.into(),
            usage: self.usage.0,
        }
    }

    /// Checks Apple GPU texture size and count limits before allocation.
    pub fn check_limits(&self) -> Result<()> {
        let three_d = self.type_ == sys::WMTTextureType::WMTTextureType3D;
        let side = if three_d { 2048 } else { 16384 };
        if !(1..=side).contains(&self.width)
            || !(1..=side).contains(&self.height)
            || (three_d && !(1..=side).contains(&self.depth))
            || !(1..=2048).contains(&self.array_length)
            || !(1..=15).contains(&self.mipmap_level_count)
            || !matches!(self.sample_count, 1 | 2 | 4 | 8)
        {
            return Err(Error(format!(
                "texture past Metal's limits: {}x{}x{} x{} layers, {} mips, {} samples, type {}",
                self.width,
                self.height,
                self.depth,
                self.array_length,
                self.mipmap_level_count,
                self.sample_count,
                self.type_.0
            )));
        }
        Ok(())
    }

    /// Converts to the C ABI struct; the bitfield and padding start at zero.
    pub(crate) fn into_info(&self) -> sys::WMTTextureInfo {
        // SAFETY: all-zero is the default for the bitfield, padding and
        // reserved fields, as the C smoke test does.
        let mut info: sys::WMTTextureInfo = unsafe { std::mem::zeroed() };
        info.pixel_format = self.pixel_format;
        info.width = self.width;
        info.height = self.height;
        info.depth = self.depth;
        info.array_length = self.array_length;
        info.set_type(self.type_);
        info.set_mipmap_level_count(self.mipmap_level_count);
        info.set_sample_count(self.sample_count);
        info.set_usage(self.usage);
        info.options = self.options;
        info
    }
}

impl Device {
    /// A new texture allocated by the device (`newTextureWithDescriptor:`).
    pub fn new_texture(&self, desc: &TextureDescriptor) -> Result<Texture> {
        desc.check_limits()?;
        let _pool = Pool::unless_native();
        let mut info = desc.into_info();
        // SAFETY: `info` is valid for the call; `newTexture` returns owned (+1).
        let handle = unsafe { sys::MTLDevice_newTexture(self.handle(), &mut info) };
        let texture = Object::adopt_allocation(handle, info.gpu_resource_id)
            .ok_or_else(|| Error(format!("newTexture {}x{}", desc.width, desc.height)))?;
        Ok(Texture { object: texture, meta: Some(desc.meta()), storage: TextureStorage::Root })
    }
}

impl Buffer {
    /// A texture view over this buffer: `offset` bytes into the buffer and
    /// `bytes_per_row` stride per image row
    /// (`newTextureWithDescriptor:offset:bytesPerRow:`).
    ///
    /// # Safety
    /// The descriptor's dimensions and `bytes_per_row` must match the bytes
    /// available from `offset` in this buffer; the buffer lives at least as
    /// long as the returned texture and any command using it.
    pub unsafe fn new_texture(
        &self,
        desc: &TextureDescriptor,
        offset: u64,
        bytes_per_row: u64,
    ) -> Result<Texture> {
        let _pool = Pool::unless_native();
        let mut info = desc.into_info();
        // SAFETY: `info`/offset/stride are valid for the call; `newTexture`
        // returns owned (+1).
        let handle = unsafe { sys::MTLBuffer_newTexture(self.handle(), &mut info, offset, bytes_per_row) };
        let texture = Object::adopt_with_gpu_resource_id(handle, info.gpu_resource_id)
            .ok_or_else(|| Error(format!("newTexture over buffer offset {offset:#x}")))?;
        Ok(Texture { object: texture, meta: Some(desc.meta()), storage: TextureStorage::Shared })
    }
}

#[cfg(test)]
mod limit_tests {
    use super::TextureDescriptor;
    use crate::sys::WMTTextureType as T;

    #[test]
    fn sizes_past_metals_limits_are_refused_before_metal_sees_them() {
        let two_d = TextureDescriptor {
            width: 16384,
            height: 16384,
            array_length: 2048,
            mipmap_level_count: 15,
            sample_count: 8,
            ..Default::default()
        };
        let three_d = TextureDescriptor {
            type_: T::WMTTextureType3D,
            width: 2048,
            height: 2048,
            depth: 2048,
            ..Default::default()
        };
        assert!(two_d.check_limits().is_ok());
        assert!(three_d.check_limits().is_ok());
        for bad in [
            TextureDescriptor { width: 759_916_560, ..two_d },
            TextureDescriptor { height: 16385, ..two_d },
            TextureDescriptor { width: 0, ..two_d },
            TextureDescriptor { height: 0, ..two_d },
            TextureDescriptor { width: 2049, ..three_d },
            TextureDescriptor { height: 2049, ..three_d },
            TextureDescriptor { depth: 2049, ..three_d },
            TextureDescriptor { depth: 0, ..three_d },
            TextureDescriptor { array_length: 2049, ..two_d },
            TextureDescriptor { array_length: 0, ..two_d },
            TextureDescriptor { mipmap_level_count: 16, ..two_d },
            TextureDescriptor { mipmap_level_count: 0, ..two_d },
            TextureDescriptor { sample_count: 3, ..two_d },
        ] {
            assert!(bad.check_limits().is_err(), "{bad:?}");
        }
    }
}
