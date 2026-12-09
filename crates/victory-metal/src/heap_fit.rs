//! `VM_HeapNewTextureFit` (`native/victorymetal/src/winemetal_thunks.h`):
//! a heap's `maxAvailableSizeWithAlignment:` and, when the texture fits, its
//! `newTexture` in one unix call instead of two.

/// `struct vm_heap_new_texture_fit_params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HeapNewTextureFitParams {
    pub heap: u64,
    /// A `WMTTextureInfo *`; its `gpu_resource_id` is written back.
    pub info: u64,
    pub size: u64,
    /// A power of two.
    pub align: u64,
    /// Out: the +1 texture, or 0.
    pub texture: u64,
    /// Out: `maxAvailableSizeWithAlignment:align` before allocating.
    pub max_available: u64,
}

#[cfg(windows)]
pub(crate) type HeapNewTextureFit = unsafe extern "C" fn(*mut HeapNewTextureFitParams) -> u64;

/// The fused entry point, when victorymetal.dll has it.
#[cfg(windows)]
pub(crate) fn export() -> Option<HeapNewTextureFit> {
    use std::sync::OnceLock;
    static F: OnceLock<usize> = OnceLock::new();
    let f = *F.get_or_init(|| crate::sys::symbol(b"VM_HeapNewTextureFit\0") as usize);
    // SAFETY: winemetal_thunks.h's signature.
    (f != 0).then(|| unsafe { core::mem::transmute::<usize, HeapNewTextureFit>(f) })
}

#[cfg(test)]
mod tests {
    use super::HeapNewTextureFitParams;
    use core::mem::offset_of;

    /// Field for field the C struct (its `_Static_assert` checks the size).
    #[test]
    fn params_match_the_c_layout() {
        assert_eq!(size_of::<HeapNewTextureFitParams>(), 48);
        assert_eq!(offset_of!(HeapNewTextureFitParams, info), 8);
        assert_eq!(offset_of!(HeapNewTextureFitParams, size), 16);
        assert_eq!(offset_of!(HeapNewTextureFitParams, align), 24);
        assert_eq!(offset_of!(HeapNewTextureFitParams, texture), 32);
        assert_eq!(offset_of!(HeapNewTextureFitParams, max_available), 40);
        let header = include_str!("../../../native/victorymetal/src/winemetal_thunks.h");
        assert!(header.contains("sizeof(struct vm_heap_new_texture_fit_params) == 48"));
        let fields: Vec<&str> = header
            .split("struct vm_heap_new_texture_fit_params {")
            .nth(1)
            .and_then(|body| body.split("};").next())
            .expect("the C struct")
            .lines()
            .filter_map(|line| line.trim().strip_prefix("uint64_t "))
            .collect();
        assert_eq!(fields, ["heap;", "info;", "size;", "align;", "texture;", "max_available;"]);
    }
}
