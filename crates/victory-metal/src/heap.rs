//! Automatic private Metal heaps. Textures share the heap's residency and
//! Metal reclaims their space when their last reference is released.

use crate::sys;
use crate::texture::{Texture, TextureDescriptor};
use crate::{Device, Object, Pool, ResidencyAllocation};

const PRIVATE_UNTRACKED: sys::WMTResourceOptions = sys::WMTResourceOptions(
    sys::WMTResourceOptions::WMTResourceStorageModePrivate.0
        | sys::WMTResourceOptions::WMTResourceHazardTrackingModeUntracked.0,
);

/// An owned automatic heap, with one Metal reference shared by Rust clones.
#[derive(Clone, Debug)]
pub struct Heap {
    object: Object,
    size: u64,
}

impl Device {
    pub fn new_automatic_private_untracked_heap(&self, size: u64) -> Option<Heap> {
        let _pool = Pool::unless_native();
        let info = sys::WMTHeapInfo {
            size,
            options: PRIVATE_UNTRACKED,
            type_: sys::WMTHeapType::WMTHeapTypeAutomatic,
            sparse_page_size: sys::WMTSparsePageSize::WMTSparsePageSize16,
        };
        // SAFETY: the device and descriptor live through the call; newHeap
        // returns an owned reference.
        let object = Object::adopt_allocation(unsafe { sys::MTLDevice_newHeap(self.handle(), &info) }, 0)?;
        Some(Heap { object, size })
    }

    /// Required size and alignment for a texture in a private untracked heap.
    pub fn heap_texture_size_and_align(&self, desc: &TextureDescriptor) -> (u64, u64) {
        let _pool = Pool::unless_native();
        let mut info = desc.into_info();
        info.options = PRIVATE_UNTRACKED;
        // SAFETY: the device and descriptor live through the call.
        let result = unsafe { sys::MTLDevice_heapTextureSizeAndAlign(self.handle(), &mut info) };
        (result.size.into(), result.align.into())
    }
}

impl Heap {
    /// The `MTLHeap`, for bridge calls that make objects in it (`accel.rs`).
    pub(crate) fn handle(&self) -> sys::obj_handle_t {
        self.object.handle()
    }

    pub fn max_available_size_with_alignment(&self, align: u64) -> u64 {
        // SAFETY: the heap is live. Metal requires a power-of-two alignment.
        assert!(align.is_power_of_two());
        unsafe { sys::MTLHeap_maxAvailableSizeWithAlignment(self.object.handle(), align) }
    }

    pub fn used_size(&self) -> u64 {
        // SAFETY: the heap is live.
        unsafe { sys::MTLHeap_usedSize(self.object.handle()) }
    }

    /// The heap's requested capacity in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn new_texture(&self, desc: &TextureDescriptor) -> Option<Texture> {
        let _pool = Pool::unless_native();
        let mut info = desc.into_info();
        info.options = PRIVATE_UNTRACKED;
        // SAFETY: the heap and descriptor live through the call. The sentinel
        // selects automatic placement and newTexture returns an owned reference.
        let handle = unsafe { sys::MTLHeap_newTexture(self.object.handle(), &mut info, u64::MAX) };
        let object = Object::adopt_with_gpu_resource_id(handle, info.gpu_resource_id)?;
        Some(Texture::from_heap(object, desc))
    }

    /// `maxAvailableSizeWithAlignment:align`, then the texture when that is
    /// at least `size` (`size`/`align` from
    /// [`Device::heap_texture_size_and_align`]): one unix call with
    /// victorymetal's `VM_HeapNewTextureFit`, two without. Returns the
    /// available bytes seen before allocating, and the texture when made.
    pub fn new_texture_fit(&self, desc: &TextureDescriptor, size: u64, align: u64) -> (u64, Option<Texture>) {
        assert!(align.is_power_of_two());
        let Some(fit) = crate::heap_fit::export() else {
            let available = self.max_available_size_with_alignment(align);
            return (available, (available >= size).then(|| self.new_texture(desc)).flatten());
        };
        let _pool = Pool::unless_native();
        let mut info = desc.into_info();
        info.options = PRIVATE_UNTRACKED;
        let mut params = crate::heap_fit::HeapNewTextureFitParams {
            heap: self.object.handle(),
            info: &raw mut info as u64,
            size,
            align,
            ..Default::default()
        };
        // SAFETY: the heap and `info` live through the call; the texture
        // comes back owned (+1) with automatic placement.
        let handle = unsafe { fit(&mut params) };
        let texture = Object::adopt_with_gpu_resource_id(handle, info.gpu_resource_id)
            .map(|object| Texture::from_heap(object, desc));
        (params.max_available, texture)
    }

    pub fn allocation(&self) -> ResidencyAllocation {
        ResidencyAllocation::from_backing(&self.object)
    }
}
