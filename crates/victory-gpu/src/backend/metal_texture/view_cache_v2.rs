//! `VICTORY_METAL_VIEW_CACHE_V2=1` (off by default): plain texture views
//! made outside the descriptor path (the ambient stand-in's per-frame image,
//! depth, sky and volume views) come from the backend's allocation view
//! cache (`MetalBackend::views`), the one `texture_entry` and `whole_view`
//! already use, instead of a new `newTextureView` bridge call each frame.
//!
//! The cache is keyed by the allocation's handle and the full view shape
//! (format, type, levels, slices, swizzle), and an allocation's views leave
//! it with the allocation (`release_retired_with_heaps` takes them): a hit
//! is always a view of the live allocation it was asked of. A view handed
//! out is a Rust clone of the cached `Object` (no bridge call); the caller's
//! clone keeps it alive past a release, as a fresh view would. When to
//! cache, and the per-allocation cap, are `metal_view_cache_v2` (host-tested).
//!
//! A cached view is one Metal object for every caller: a caller that told
//! fresh views apart by handle must tell them apart some other way (the
//! ambient stand-in's gather memo keys by its own per-view token).

use victory_metal::sys::{self, WMTPixelFormat, WMTTextureSwizzle, WMTTextureSwizzleChannels, WMTTextureType};
use victory_metal::{Object, Pool};

use super::super::metal_view_cache_v2::{enabled, note, through};
use super::{IDENTITY_SWIZZLE, MetalTexture, TextureViewKey};

/// A plain (identity-swizzle) view of `t`'s allocation in `format` and
/// `type_` over Metal `levels` and `slices` (first, count): with the switch
/// on, from the backend's view cache or made into it; off, or with no
/// backend, `None`, and the caller makes its own view as before. A view
/// Metal gave no GPU resource ID is handed out uncached (the descriptor
/// path reads the cached ID as the slot's texture); past the cap, too.
pub(crate) fn plain_view(
    t: &MetalTexture,
    format: WMTPixelFormat,
    type_: WMTTextureType,
    levels: (u16, u16),
    slices: (u16, u16),
) -> Option<Option<Object>> {
    if !enabled() {
        return None;
    }
    let backend = super::super::metal::BACKEND.get()?.as_ref()?;
    let parent = t.texture.handle();
    let key = TextureViewKey { format, type_, levels, slices, swizzle: IDENTITY_SWIZZLE.map(WMTTextureSwizzle) };
    let make = || {
        let _pool = Pool::new();
        let [r, g, b, a] = IDENTITY_SWIZZLE.map(WMTTextureSwizzle);
        let mut id = 0;
        // SAFETY: a live texture (the caller holds `t`) and a view shape the
        // caller validated against it; a cached view is kept in the cache.
        let raw = unsafe {
            sys::MTLTexture_newTextureView(
                parent, format, type_, levels.0, levels.1, slices.0, slices.1,
                WMTTextureSwizzleChannels { r, g, b, a }, &mut id,
            )
        };
        let view = Object::adopt_with_gpu_resource_id(raw, id)?;
        let id = if id == 0 { view.gpu_resource_id() } else { id };
        Some((view, id))
    };
    let (view, outcome) = through(true, &backend.views, parent, key, make, |&(_, id)| id != 0);
    note(outcome);
    Some(view.map(|(view, _)| view))
}
