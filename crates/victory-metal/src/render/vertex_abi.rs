//! Render vertex pipeline ABI shared with native/victorymetal/src/msc.h.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct RawColorAttachment {
    pub(crate) pixel_format: u32,
    pub(crate) blending_enabled: u8,
    pub(crate) src_rgb: u8,
    pub(crate) dst_rgb: u8,
    pub(crate) op_rgb: u8,
    pub(crate) src_alpha: u8,
    pub(crate) dst_alpha: u8,
    pub(crate) op_alpha: u8,
    pub(crate) write_mask: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct RawVertexAttr {
    pub(crate) attribute_index: u32,
    pub(crate) format: u32,
    pub(crate) offset: u32,
    pub(crate) buffer_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct RawVertexLayout {
    pub(crate) buffer_index: u32,
    pub(crate) stride: u32,
    pub(crate) step_function: u32,
    pub(crate) step_rate: u32,
}

#[repr(C)]
#[derive(Default)]
pub(crate) struct RawRenderPsoParams {
    pub(crate) device: u64,
    pub(crate) vertex_function: u64,
    pub(crate) fragment_function: u64,
    pub(crate) colors: [RawColorAttachment; 8],
    pub(crate) depth_pixel_format: u32,
    pub(crate) stencil_pixel_format: u32,
    pub(crate) topology_class: u32,
    pub(crate) archive_mode: u32,
    pub(crate) sample_count: u8,
    pub(crate) alpha_to_coverage: u8,
    pub(crate) rasterization_enabled: u8,
    pub(crate) num_attrs: u8,
    pub(crate) num_layouts: u8,
    pub(crate) lookup_archive_count: u8,
    pub(crate) pad1: [u8; 2],
    pub(crate) attrs: [RawVertexAttr; 32],
    pub(crate) layouts: [RawVertexLayout; 32],
    pub(crate) ret_pso: u64,
    pub(crate) ret_error: u64,
    pub(crate) archive: u64,
    pub(crate) lookup_archives: *const u64,
}

// vm_render_archive_mode in msc.h.
pub(crate) const ARCHIVE_LOOKUP: u32 = 1;
pub(crate) const ARCHIVE_COLLECT: u32 = 2;
#[cfg(windows)]
pub(crate) const ARCHIVE_HIT: u32 = 3;
#[cfg(windows)]
pub(crate) const ARCHIVE_ADDED: u32 = 4;

impl RawRenderPsoParams {
    pub(crate) fn set_archive(&mut self, mode: u32, archive: u64, lookup_archives: &[u64]) {
        self.archive_mode = mode;
        // Older bridges read only this handle on lookup.
        self.archive = lookup_archives.first().copied().unwrap_or(archive);
        self.lookup_archive_count = u8::try_from(lookup_archives.len()).unwrap();
        self.lookup_archives = if lookup_archives.is_empty() {
            std::ptr::null()
        } else {
            lookup_archives.as_ptr()
        };
    }
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};

    assert!(align_of::<RawRenderPsoParams>() == 8);
    assert!(size_of::<RawRenderPsoParams>() == 1200);
    assert!(offset_of!(RawRenderPsoParams, archive_mode) == 132);
    assert!(offset_of!(RawRenderPsoParams, lookup_archive_count) == 141);
    assert!(offset_of!(RawRenderPsoParams, attrs) == 144);
    assert!(offset_of!(RawRenderPsoParams, layouts) == 656);
    assert!(offset_of!(RawRenderPsoParams, ret_pso) == 1168);
    assert!(offset_of!(RawRenderPsoParams, ret_error) == 1176);
    assert!(offset_of!(RawRenderPsoParams, archive) == 1184);
    assert!(offset_of!(RawRenderPsoParams, lookup_archives) == 1192);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_archive_request_passes_the_full_slice_and_clears_it_on_retry() {
        let mut params = RawRenderPsoParams::default();
        assert_eq!(std::mem::size_of_val(&params), 1200);
        let handles = [10, 20, 30];
        params.set_archive(ARCHIVE_LOOKUP, 0, &handles);
        assert_eq!(params.archive_mode, 1);
        assert_eq!(params.archive, 10);
        assert_eq!(params.lookup_archive_count, 3);
        // SAFETY: params points into the aligned, live handles array.
        let lookup = unsafe {
            std::slice::from_raw_parts(params.lookup_archives, params.lookup_archive_count.into())
        };
        assert_eq!(lookup, [10, 20, 30]);

        params.set_archive(ARCHIVE_COLLECT, 99, &[]);
        assert_eq!(params.archive_mode, 2);
        assert_eq!(params.archive, 99);
        assert_eq!(params.lookup_archive_count, 0);
        assert!(params.lookup_archives.is_null());
    }
}
