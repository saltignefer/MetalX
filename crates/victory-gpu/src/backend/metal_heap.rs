//! Title views as Metal Shader Converter descriptor entries: what the Metal
//! backend writes into its view heap (bind point 0) for each slot of a
//! title heap. Buffers are title memory seen through the backend (no copy);
//! textures and samplers come with the render path (P2) and give `None`
//! here for now, as do typed buffer views (they need a texture buffer view).

use victory_metal::ir::DescriptorEntry;

use super::metal_views::buffer_request;
use crate::descriptor::View;
use crate::object::This;

/// Why a view has no entry yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Missing {
    /// Textures, samplers: the render path (P2).
    NotYet,
    /// A typed buffer view: needs a texture buffer view of this title
    /// range in this DXGI format ([`super::metal::MetalBackend`] makes it).
    Typed { va: u64, bytes: u64, format: u32 },
    /// The memory is not wrapped (not mapped, outside the chunk range).
    Unmapped,
    /// A description we cannot read.
    Unreadable,
    /// Its guest mapping lock was busy. The slot kept its previous entry
    /// and is retried ([`super::metal::MetalBackend::process_guest_remaps`]).
    Contended,
}

/// The `BufferViewPast` / `BufferViewCut` counts of resolves whose answer
/// may be dropped (W12-70 workers): the pass counts them only for an
/// answer it publishes, so a rejected one, resolved again serially, is not
/// counted twice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Clamps {
    past: u32,
    cut: u32,
}

impl Clamps {
    fn of(clamp: super::metal_views::Clamp) -> Self {
        let mut clamps = Self::default();
        clamps.note(clamp);
        clamps
    }

    fn note(&mut self, clamp: super::metal_views::Clamp) {
        use super::metal_views::Clamp;
        match clamp {
            Clamp::Past => self.past += 1,
            Clamp::Cut => self.cut += 1,
            Clamp::Whole => {}
        }
    }

    /// Adds them to the picture counts.
    pub(crate) fn count(self) {
        use super::metal_picture::{Count, count};
        if self.past > 0 { count(Count::BufferViewPast, u64::from(self.past)); }
        if self.cut > 0 { count(Count::BufferViewCut, u64::from(self.cut)); }
    }

    /// Encodes whether `past` and/or `cut` occurred (bit 0 = past, bit 1 = cut).
    #[inline]
    pub(crate) fn to_bits(self) -> u8 {
        u8::from(self.past > 0) | (u8::from(self.cut > 0) << 1)
    }

    /// Adds clamps encoded by [`Self::to_bits`] to the picture counts.
    #[inline]
    pub(crate) fn count_bits(bits: u8) {
        use super::metal_picture::{Count, count};
        if bits & 1 != 0 { count(Count::BufferViewPast, 1); }
        if bits & 2 != 0 { count(Count::BufferViewCut, 1); }
    }
}

thread_local! {
    static HELD_CLAMPS: std::cell::Cell<Option<Clamps>> = const { std::cell::Cell::new(None) };
}

/// Runs `resolve` with this thread's [`Clamps`] held, not counted, and
/// returns them beside its result (also cleared if `resolve` unwinds).
pub(crate) fn holding_clamps<R>(resolve: impl FnOnce() -> R) -> (R, Clamps) {
    struct Hold(Option<Clamps>);
    impl Drop for Hold {
        fn drop(&mut self) { HELD_CLAMPS.set(self.0); }
    }
    let _restore = Hold(HELD_CLAMPS.replace(Some(Clamps::default())));
    let result = resolve();
    (result, HELD_CLAMPS.get().unwrap_or_default())
}

/// The entry for `view`.
pub(crate) fn entry(view: &View, wrap: &mut impl FnMut(u64, u64) -> u64) -> Result<DescriptorEntry, Missing> {
    entry_named(view, view_buffer(view), wrap)
}

/// The memory and size of the buffer a shader or unordered view names;
/// `None` for a texture, no resource or another view.
pub(crate) fn view_buffer(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(resource, _) | View::Unordered(resource, _, _) =>
            crate::resource::buffer_bytes(*resource as This).map(|(data, width)| (data as u64, width)),
        _ => None,
    }
}

/// [`entry`] with what [`view_buffer`] answered for `view`, read before
/// (under the views lock, for a view a thread reads after the title may
/// have released its resource): nothing here reads the resource.
pub(crate) fn entry_named(view: &View, named: Option<(u64, u64)>, wrap: &mut impl FnMut(u64, u64) -> u64) -> Result<DescriptorEntry, Missing> {
    use super::metal_views::{NoRange, Request};
    let (request, clamp) = buffer_request(view, named, crate::descriptor::raw_view::clamp_enabled());
    // Counted before the request's own outcome, as one pass always did;
    // held instead on a speculative resolve ([`holding_clamps`]).
    HELD_CLAMPS.with(|held| match held.get() {
        Some(mut clamps) => {
            clamps.note(clamp);
            held.set(Some(clamps));
        }
        None => Clamps::of(clamp).count(),
    });
    let request = request.map_err(|why| match why {
        NoRange::NotYet => Missing::NotYet,
        NoRange::Typed { va, bytes, format } => Missing::Typed { va, bytes, format },
        NoRange::Unreadable => Missing::Unreadable,
    })?;
    match request {
        Request::Null => Ok(DescriptorEntry::NULL),
        Request::Range { va, bytes } => {
            let gpu = wrap(va, bytes);
            if gpu == 0 {
                return Err(Missing::Unmapped);
            }
            Ok(DescriptorEntry::buffer(gpu, bytes))
        }
    }
}
