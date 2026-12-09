//! Window, typed-view and sampler caches: descriptor and fast windows with their scopes, typed buffer
//! views and the typed mirror, persistent windows, sampler entries and static sampler tables.
use super::*;

impl<'a> PersistentFastScope<'a> {
    pub(super) fn enter(
        backend: &'a MetalBackend,
        typed_out: &'a mut super::metal_ordinary_fast_v4::TypedMirror,
        persist_windows: bool,
    ) -> Self {
        let force_clear = backend.persistent_windows_must_clear();
        let installed_windows = if persist_windows {
            let epochs = backend.current_window_epochs();
            let (windows, radix, dropped) = backend
                .persistent_windows
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take_for_boundary(epochs, force_clear);
            // Drop cleared buffers outside the lock without calling `touch_spans`.
            drop(dropped);
            let installed = FAST_WINDOWS.with(|cache| {
                cache.try_borrow_mut().is_ok_and(|mut cache| {
                    if cache.is_none() {
                        *cache = Some(windows);
                        true
                    } else {
                        false
                    }
                })
            });
            if installed {
                FAST_RADIX.with(|r| {
                    if let Ok(mut r) = r.try_borrow_mut() {
                        *r = radix;
                    }
                });
            }
            installed
        } else {
            false
        };
        let mut mirror = std::mem::take(typed_out);
        if force_clear {
            mirror.clear();
        } else {
            mirror.sync(
                std::ptr::from_ref(backend) as usize,
                backend.typed_evict_gen.load(Ordering::Acquire),
            );
        }
        let installed_typed = TYPED_MIRROR.with(|cell| {
            cell.try_borrow_mut().is_ok_and(|mut cell| {
                if cell.is_none() {
                    *cell = Some(mirror);
                    true
                } else {
                    false
                }
            })
        });
        Self { backend, typed_out, installed_windows, installed_typed }
    }
}

/// Counts a guest wrapper answering a buffer descriptor over a range the
/// registry resolves as `TitleRange::Alias` (`provenance`, read only for a
/// guest answer with the frame profile on): those pages have a second GPU
/// name, their section buffer or alias wrapper.
fn count_guest_over_alias(buffer: &Buffer, provenance: impl FnOnce() -> TitleRange) {
    use super::metal_frame_profile::{self as frame_profile, Counter};
    if buffer.guest && frame_profile::enabled() && matches!(provenance(), TitleRange::Alias { .. }) {
        frame_profile::count(Counter::GuestOverAlias, 1);
    }
}

/// A stable wrapper is valid over its window's mapping extent; a section
/// alias over the title pages that map that section linearly. A guest
/// wrapper answers only its own request ([`super::metal_fast_slots::Fill::new`]).
fn fast_check_range(window: &TitleWindow, va: u64, bytes: u64) -> Option<(u64, u64)> {
    /// The largest alias wrapper (`victory_metal::chunks`).
    const ALIAS_WINDOW: u64 = 16 << 20;
    match window.provenance {
        TitleRange::Direct { .. } => window.bounds,
        TitleRange::Alias { .. } => super::title_memory::linear_alias_extent(
            va, va.saturating_sub(ALIAS_WINDOW), va.checked_add(bytes)?.saturating_add(ALIAS_WINDOW)),
        TitleRange::Guest { .. } | TitleRange::Host | TitleRange::Remappable => None,
    }
}

impl MetalBackend {
    /// [`Self::descriptor_window`] whose slow bind takes `checked`, the
    /// provenance the caller already observed and checked, instead of
    /// resolving the range again: a remap since fails the bind's validation
    /// ([`Self::bind_title_window`]), so no wrapper of what the range names
    /// now (a guest wrapper) is admitted to residency or cached for it.
    pub(super) fn descriptor_window_from(&self, va: u64, bytes: u64, guest: &mut SlotGuest, checked: Option<TitleRange>) -> Option<(Buffer, u64)> {
        use super::metal_frame_profile::{self as frame_profile, DeferredSub};
        use super::metal_prepare_ordinary::Seen;
        // `VICTORY_METAL_PREPARE_ORDINARY=shadow` alone reads how this answered.
        let seen = |how: Seen| if super::metal_prepare_ordinary::mode() == super::metal_prepare_ordinary::Mode::Shadow { WINDOW_SEEN.set(how) };
        let generation = super::title_memory::title_memory_generation();
        if DESCRIPTOR_HOLES.with_borrow(|holes| holes.contains(va, bytes, generation)) {
            seen(Seen::Hole);
            guest.range = Some((va, va.checked_add(bytes)?));
            guest.miss.awaits_remap = true;
            return None;
        }
        let fast = FAST_WINDOWS.with_borrow(Option::is_some);
        if fast && let Some(hit) = Self::fast_window(va, bytes) {
            seen(Seen::Fast { clean: hit.direct && !hit.buffer.in_pool() && !hit.buffer.guest });
            let hit = guest.fast_hit(va, bytes, hit);
            super::metal_dual_name::note_resolved(va, bytes, hit.0.gpu_address + hit.1);
            if victory_metal::pool::alias_active() && hit.0.in_pool() { victory_metal::pool::note_fast_hit(); }
            count_guest_over_alias(&hit.0, || super::title_memory::title_memory_resolve(va, bytes));
            return Some(hit);
        }
        seen(Seen::Slow);
        let resolving = frame_profile::sub(DeferredSub::WindowResolve);
        let fast_request = fast.then(|| SlotMemory::for_range(va, bytes));
        let before = matches!(guest.scope, Some(SlotScope::Global)).then(|| SlotMemory::for_range(va, bytes));
        let window = checked.map_or_else(|| TitleWindow::resolve(va, bytes), |provenance| TitleWindow::observed(va, bytes, provenance));
        // Keep holes and aliases indexed too. A remap can change what a
        // descriptor names even when it did not bind a guest wrapper.
        if !matches!(window.provenance, TitleRange::Host) {
            guest.range = va.checked_add(bytes).map(|end| (va, end));
        }
        if let (Some(before), Some((start, end))) = (before, window.bounds) {
            let generation = SlotMemory::for_range(start, end - start);
            if before == SlotMemory::for_range(va, bytes) {
                guest.scope = Some(SlotScope::Range(start, end - start, generation));
            }
        }
        // Read before binding, as the slot's own scope: a change while the
        // wrapper is found leaves the window stale.
        let fast_check = fast_request.and_then(|_| fast_check_range(&window, va, bytes))
            .map(|check| (check, SlotMemory::for_range(check.0, check.1 - check.0)));
        drop(resolving);
        let provenance = window.provenance;
        let binding = frame_profile::sub(DeferredSub::WindowBind);
        let result = self.bind_title_window(window, &mut guest.miss, None);
        if let Some((buffer, offset)) = &result { super::metal_dual_name::note_resolved(va, bytes, buffer.gpu_address + offset); }
        drop(binding);
        if let Some((buffer, _)) = &result { count_guest_over_alias(buffer, || provenance); }
        if result.is_none() && guest.miss.awaits_remap && guest.range.is_some() {
            DESCRIPTOR_HOLES.with_borrow_mut(|holes| holes.record(va, bytes, generation, super::title_memory::title_memory_generation()));
            super::metal_picture::count_hole(va, bytes, true);
        }
        if let Some((buffer, _)) = &result && buffer.guest {
            guest.range = buffer.cpu_address.map(|at| (at, at + buffer.len));
        }
        if let (Some(request), Some((check, memory)), Some((buffer, offset))) = (fast_request, fast_check, &result) {
            let direct = matches!(provenance, TitleRange::Direct { .. });
            let unchanged = Self::fast_fill(va, bytes, buffer, *offset, check, memory, generation, request, direct);
            if CAPTURE_WINDOW_GUARD.get() && unchanged && !buffer.guest && check.0 < check.1 {
                guest.window_guard = Some((check.0, check.1 - check.0, memory, buffer.in_pool()));
            }
        }
        result
    }

    /// A request inside a window this refresh already resolved
    /// ([`super::metal_fast_slots`]).
    fn fast_window(va: u64, bytes: u64) -> Option<super::metal_fast_slots::Hit<Buffer>> {
        Self::fast_window_if(va, bytes, |_| true).ok()
    }

    /// [`Self::fast_window`] for a caller that takes only some hits: a hit
    /// is counted only when `accept` takes it (a refused one is looked up
    /// again by the full path). `Err(true)`: a hit `accept` refused.
    pub(super) fn fast_window_if(va: u64, bytes: u64, accept: impl FnOnce(&super::metal_fast_slots::Hit<Buffer>) -> bool)
        -> Result<super::metal_fast_slots::Hit<Buffer>, bool> {
        use super::metal_fast_slots::Lookup;
        use super::metal_frame_profile::{self as frame_profile, DeferredSub, FastEvent};
        let _lookup = frame_profile::sub(DeferredSub::FastWindow);
        // A window the chunk index names alone; anything else asks the fast windows.
        if super::metal_va_radix::enabled() && FAST_WINDOWS.with_borrow(Option::is_some)
            && let Some(Lookup::Hit(hit)) = FAST_RADIX.with(|radix| Some(radix.try_borrow_mut().ok()?.lookup(va, bytes, &SummedWindows))) {
            if !accept(&hit) { return Err(true); }
            frame_profile::fast_event(FastEvent::Hit);
            if super::metal_ordinary_fast_v4::on() {
                super::metal_ordinary_fast_v4::count(super::metal_ordinary_fast_v4::Count::WindowHits, 1);
            }
            return Ok(hit);
        }
        let lookup = FAST_WINDOWS.with(|cache| {
            let mut cache = cache.try_borrow_mut().ok()?;
            Some(cache.as_mut()?.lookup(va, bytes, &LiveWindows))
        }).ok_or(false)?;
        match lookup {
            Lookup::Hit(hit) if accept(&hit) => {
                frame_profile::fast_event(FastEvent::Hit);
                if super::metal_ordinary_fast_v4::on() {
                    super::metal_ordinary_fast_v4::count(super::metal_ordinary_fast_v4::Count::WindowHits, 1);
                }
                Ok(hit)
            }
            Lookup::Hit(_) => Err(true),
            Lookup::Stale => {
                frame_profile::fast_event(FastEvent::Stale);
                Err(false)
            }
            Lookup::Miss => Err(false),
        }
    }

    /// Remembers a slow resolution, unless anything it depends on moved
    /// while it ran: the title memory registry (`generation`), the request
    /// range or the window range (`memory`, read before binding).
    #[allow(clippy::too_many_arguments)]
    fn fast_fill(va: u64, bytes: u64, buffer: &Buffer, offset: u64, check: (u64, u64), memory: SlotMemory,
        generation: u64, request: SlotMemory, direct: bool) -> bool {
        use super::metal_frame_profile::{self as frame_profile, DeferredSub, FastEvent};
        let _fill = frame_profile::sub(DeferredSub::FastWindow);
        let unchanged = super::title_memory::title_memory_generation() == generation
            && SlotMemory::for_range(va, bytes) == request
            && SlotMemory::for_range(check.0, check.1 - check.0) == memory
            && buffer.span_live();
        let Some(fill) = super::metal_fast_slots::Fill::new(va, bytes, buffer.clone(), offset, buffer.len, check, memory, buffer.guest)
            .filter(|_| unchanged).map(|fill| fill.with_direct(direct)) else { return unchanged };
        let radix = super::metal_va_radix::enabled().then(|| fill.clone());
        // `Some(restarted)` once the fast windows took it.
        let filled = FAST_WINDOWS.with(|cache| {
            cache.try_borrow_mut().ok().and_then(|mut cache| cache.as_mut().map(|cache| cache.fill(fill)))
        });
        if filled.is_some() { frame_profile::fast_event(FastEvent::Fill); }
        if let (Some(restarted), Some(fill)) = (filled, radix) {
            use super::metal_fast_slots::Validity;
            let mapping = SummedWindows.mapping(check.0, check.1 - check.0);
            // The index follows every fill and restart of the fast windows.
            FAST_RADIX.with(|radix| if let Ok(mut radix) = radix.try_borrow_mut() { radix.follow(fill, mapping, restarted) });
        }
        unchanged
    }

    /// The typed buffer view of `bytes` at `offset` in `buffer` in
    /// `format`, from the typed view map (key: GPU address, bytes, format)
    /// or made and kept there; whether it was made now. The view starts at
    /// an aligned offset; the rest goes in the entry's metadata as an
    /// offset in elements (at most 255, MSC's field). The general path asks
    /// it over the wrapper its range resolves to, the pure pass
    /// (`VICTORY_METAL_PURE_TYPED`) over the same pool section.
    pub(in crate::backend) fn typed_view(&self, buffer: &Buffer, offset: u64, bytes: u64, format: u32)
        -> Result<(DescriptorEntry, bool), super::metal_pure_typed::Refusal> {
        use super::metal_pure_typed::Refusal;
        use victory_metal::sys::{WMTPixelFormat, WMTTextureType, WMTTextureUsage};
        use victory_metal::texture::TextureDescriptor;
        let key = (buffer.gpu_address + offset, bytes, format);
        let v4_mode = super::metal_ordinary_fast_v4::mode();
        let backend_id = std::ptr::from_ref(self) as usize;
        let (gen_before, mirror_hit) = if v4_mode != super::metal_ordinary_fast_v4::Mode::Off {
            let gb = self.typed_evict_gen.load(Ordering::Acquire);
            match self.typed_mirror_get(backend_id, gb, key) {
                super::metal_ordinary_fast_v4::MirrorLookup::Hit(entry) => {
                    if v4_mode == super::metal_ordinary_fast_v4::Mode::On {
                        super::metal_ordinary_fast_v4::count(super::metal_ordinary_fast_v4::Count::TypedMirrorHits, 1);
                        return Ok((Self::words_entry(entry), false));
                    }
                    (Some(gb), Some(entry))
                }
                super::metal_ordinary_fast_v4::MirrorLookup::Miss => {
                    super::metal_ordinary_fast_v4::count(super::metal_ordinary_fast_v4::Count::TypedMirrorMisses, 1);
                    (Some(gb), None)
                }
                super::metal_ordinary_fast_v4::MirrorLookup::Inactive => (None, None),
            }
        } else {
            (None, None)
        };
        if let Some((_, e)) = self.typed.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
            let entry = *e;
            let ew = Self::entry_words(entry);
            if let Some(gb) = gen_before {
                let ga = self.typed_evict_gen.load(Ordering::Acquire);
                if v4_mode == super::metal_ordinary_fast_v4::Mode::Shadow
                    && let Some(mirrored) = mirror_hit
                {
                    super::metal_ordinary_fast_v4::count(super::metal_ordinary_fast_v4::Count::TypedMirrorHits, 1);
                    if gb == ga && mirrored != ew {
                        super::metal_ordinary_fast_v4::note_mismatch("typed_mirror", 0, 0, ew, mirrored);
                    }
                }
                self.typed_mirror_insert(backend_id, gb, ga, key, ew);
            }
            return Ok((entry, false));
        }
        let pixel = super::metal_map::map_pixel_format(format as i32).ok_or(Refusal::Format)?;
        let props = super::metal_map::format_props(format as i32).ok_or(Refusal::Format)?;
        let elem = u64::from(props.block_size_bytes);
        if elem == 0 {
            return Err(Refusal::Format);
        }
        let pixel = WMTPixelFormat(pixel as u32);
        let align = self.device.minimum_linear_texture_alignment(pixel).max(1);
        let super::metal_pure_typed::Geometry { skip, start, width } = super::metal_pure_typed::geometry(offset, bytes, elem, align)?;
        let desc = TextureDescriptor {
            pixel_format: pixel,
            width,
            height: 1,
            depth: 1,
            array_length: 1,
            type_: WMTTextureType::WMTTextureTypeTextureBuffer,
            mipmap_level_count: 1,
            sample_count: 1,
            usage: WMTTextureUsage(1 | 2), // shader read | write
            // As the buffer was made: a pool section's heap buffer is
            // untracked (Shared for every no-copy wrapper, as by default).
            options: buffer.resource_options(),
        };
        let row = (u64::from(width) * elem).next_multiple_of(align);
        // SAFETY: the view lies inside the buffer (the caller's buffer
        // covers offset..offset+bytes); the buffer lives in the chunk
        // manager, the pool or the pin table, and the view keeps it alive.
        let view = unsafe { buffer.new_texture(&desc, start, row) }.ok().filter(|view| view.gpu_resource_id() != 0);
        let Some(view) = view else {
            super::metal_retire::TYPED_REFUSALS.note(buffer.in_pool(), || {
                tracing::warn!(format, pixel_format = pixel.0, offset = start, bytes_per_row = row, width, len = bytes,
                    buffer_len = buffer.len, options = buffer.resource_options().0, pool = buffer.in_pool(),
                    "Metal refused a typed buffer view; its descriptor slot reads as NULL (first refusal; counted per frame on the guest memory line while the Metal page pool is on)");
            });
            return Err(Refusal::Metal);
        };
        let class = super::metal_retire::typed_class(crate::descriptor::host::integer_format_kind(format), props);
        super::metal_retire::TYPED_MADE[class].fetch_add(1, Ordering::Relaxed);
        let id = view.gpu_resource_id();
        let entry = DescriptorEntry::typed_buffer(buffer.gpu_address + offset, bytes, id, skip as u32);
        let mut typed = self.typed.lock().unwrap_or_else(|e| e.into_inner());
        let entry = typed.entry(key).or_insert((view, entry)).1;
        if super::metal_pure_typed::setting() != super::metal_pure_typed::Typed::Off {
            super::metal_pure_typed::note_map_len(typed.len());
        }
        drop(typed);
        if let Some(gb) = gen_before {
            let ga = self.typed_evict_gen.load(Ordering::Acquire);
            self.typed_mirror_insert(backend_id, gb, ga, key, Self::entry_words(entry));
        }
        Ok((entry, true))
    }

    /// Drops all `Buffer` clones held in `self.persistent_windows` immediately
    /// (outside the lock and without calling `touch_spans`) so `Chunks::evict_lru`
    /// and `Chunks::has_evictable` never see artificial strong references.
    pub(in crate::backend) fn clear_persistent_windows(&self) {
        if !super::metal_ordinary_fast_v4::on() {
            return;
        }
        let dropped = self.persistent_windows.lock().unwrap_or_else(|e| e.into_inner()).clear();
        if !dropped.is_empty() {
            super::metal_ordinary_fast_v4::count(super::metal_ordinary_fast_v4::Count::WindowInvalidations, 1);
        }
        drop(dropped);
    }

    /// Evicts typed views overlapping `ranges` from `self.typed` and bumps
    /// `typed_evict_gen` with `Ordering::Release` BEFORE releasing `self.typed`.
    pub(in crate::backend) fn evict_typed_locked(&self, ranges: &[(u64, u64)]) -> Vec<(victory_metal::texture::Texture, DescriptorEntry)> {
        let mut typed = self.typed.lock().unwrap_or_else(|e| e.into_inner());
        let views = super::metal_retire::evict_typed(&mut typed, ranges);
        if !views.is_empty() {
            self.typed_evict_gen.fetch_add(1, Ordering::Release);
        }
        views
    }

    fn typed_mirror_insert(&self, backend_id: usize, gen_before: u64, gen_after: u64, key: (u64, u64, u32), entry: super::metal_ordinary_fast_v4::EntryWords) {
        TYPED_MIRROR.with(|cell| {
            if let Ok(mut cell) = cell.try_borrow_mut()
                && let Some(mirror) = cell.as_mut()
            {
                mirror.insert(backend_id, gen_before, gen_after, key, entry);
            }
        });
    }

    /// Looks up an already-created typed view in `TYPED_MIRROR` (zero lock on
    /// hit under `ORDINARY_FAST_V4=1`), falling back to `self.typed.lock()` on
    /// miss and populating the mirror.
    pub(in crate::backend) fn typed_existing_fast(&self, key: (u64, u64, u32)) -> Option<DescriptorEntry> {
        let v4_mode = super::metal_ordinary_fast_v4::mode();
        let backend_id = std::ptr::from_ref(self) as usize;
        let (gen_before, mirror_hit) = if v4_mode != super::metal_ordinary_fast_v4::Mode::Off {
            let gb = self.typed_evict_gen.load(Ordering::Acquire);
            match self.typed_mirror_get(backend_id, gb, key) {
                super::metal_ordinary_fast_v4::MirrorLookup::Hit(entry) => {
                    if v4_mode == super::metal_ordinary_fast_v4::Mode::On {
                        super::metal_ordinary_fast_v4::count(super::metal_ordinary_fast_v4::Count::TypedMirrorHits, 1);
                        return Some(Self::words_entry(entry));
                    }
                    (Some(gb), Some(entry))
                }
                super::metal_ordinary_fast_v4::MirrorLookup::Miss => {
                    super::metal_ordinary_fast_v4::count(super::metal_ordinary_fast_v4::Count::TypedMirrorMisses, 1);
                    (Some(gb), None)
                }
                super::metal_ordinary_fast_v4::MirrorLookup::Inactive => (None, None),
            }
        } else {
            (None, None)
        };
        let entry = self.typed.lock().unwrap_or_else(|e| e.into_inner()).get(&key).map(|(_, e)| *e);
        if let (Some(gb), Some(entry)) = (gen_before, entry) {
            let ew = Self::entry_words(entry);
            let ga = self.typed_evict_gen.load(Ordering::Acquire);
            if v4_mode == super::metal_ordinary_fast_v4::Mode::Shadow
                && let Some(mirrored) = mirror_hit
            {
                super::metal_ordinary_fast_v4::count(super::metal_ordinary_fast_v4::Count::TypedMirrorHits, 1);
                if gb == ga && mirrored != ew {
                    super::metal_ordinary_fast_v4::note_mismatch("typed_existing", 0, 0, ew, mirrored);
                }
            }
            self.typed_mirror_insert(backend_id, gb, ga, key, ew);
        }
        entry
    }

    /// The heap entry of the sampler description `w`; `None` (a null
    /// descriptor) when Metal cannot express it or refuses the state.
    pub(super) fn sampler_entry(&self, w: &[u32; 13]) -> Option<DescriptorEntry> {
        let entry = self.make_sampler_entry(w);
        if entry.is_none() {
            static FAILED: AtomicU64 = AtomicU64::new(0);
            let failed = FAILED.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
            if failed.is_power_of_two() {
                tracing::warn!(failed, filter = format_args!("{:#x}", w[0]), address = ?[w[1], w[2], w[3]],
                    comparison = w[6], max_anisotropy = w[5], border = ?[w[7], w[8], w[9], w[10]],
                    "Metal: a sampler state could not be made; its descriptor stays null");
            }
        }
        entry
    }

    fn make_sampler_entry(&self, w: &[u32; 13]) -> Option<DescriptorEntry> {
        use super::metal_map::{map_address_mode, map_border_color, map_compare_function, map_sampler_filter};
        use victory_metal::sampler::SamplerDescriptor;
        use victory_metal::sys::{WMTCompareFunction, WMTSamplerAddressMode, WMTSamplerBorderColor, WMTSamplerMinMagFilter, WMTSamplerMipFilter};
        if let Some((_, e)) = self.samplers.lock().unwrap_or_else(|e| e.into_inner()).get(w) {
            return Some(*e);
        }
        let f = map_sampler_filter(w[0] as i32)?;
        if !f.native_reduction_supported() {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| tracing::warn!(reduction = ?f.reduction,
                "Metal sampler bridge supports weighted-average filtering only"));
        }
        let addr = |v: u32| map_address_mode(v as i32).map(|m| WMTSamplerAddressMode(m as _));
        let lod_bias = f32::from_bits(w[4]);
        let rgba = [f32::from_bits(w[7]), f32::from_bits(w[8]), f32::from_bits(w[9]), f32::from_bits(w[10])];
        let border = map_border_color(rgba);
        let compare = if f.compare { map_compare_function(w[6] as i32)? as u32 } else { 7 }; // MTLCompareFunctionAlways
        if !border.exact {
            use super::metal_picture::{Count, count};
            count(Count::InexactBorderSamplers, 1);
            if super::metal_map::red_only_border(rgba) {
                count(if f.compare { Count::RedBorderCompareSamplers } else { Count::RedBorderPlainSamplers }, 1);
            }
        }
        let desc = SamplerDescriptor {
            min_filter: WMTSamplerMinMagFilter(f.min_filter as _),
            mag_filter: WMTSamplerMinMagFilter(f.mag_filter as _),
            mip_filter: WMTSamplerMipFilter(f.mip_filter as _),
            s_address_mode: addr(w[1])?,
            t_address_mode: addr(w[2])?,
            r_address_mode: addr(w[3])?,
            border_color: WMTSamplerBorderColor(border.border_color as _),
            compare_function: WMTCompareFunction(compare as _),
            lod_min_clamp: f32::from_bits(w[11]).max(0.0),
            lod_max_clamp: f32::from_bits(w[12]).min(1000.0),
            max_anisotropy: if f.anisotropic { w[5].clamp(1, 16) } else { 1 },
            normalized_coords: true,
            lod_average: false,
            support_argument_buffers: true,
        };
        let key = [
            desc.min_filter.0 as u32,
            desc.mag_filter.0 as u32,
            desc.mip_filter.0 as u32,
            desc.s_address_mode.0 as u32,
            desc.t_address_mode.0 as u32,
            desc.r_address_mode.0 as u32,
            desc.border_color.0 as u32,
            desc.compare_function.0 as u32,
            desc.lod_min_clamp.to_bits(),
            desc.lod_max_clamp.to_bits(),
            desc.max_anisotropy,
        ];
        let state = {
            let mut states = self.sampler_states.lock().unwrap_or_else(|e| e.into_inner());
            match states.get(&key) {
                Some(s) => s.clone(),
                None => {
                    let s = self.device.new_sampler_state(&desc).ok()?;
                    states.insert(key, s.clone());
                    let n = states.len();
                    if n == 768 || n == 1024 || (n > 1024 && n.is_power_of_two()) {
                        tracing::warn!(distinct = n, "Metal: distinct sampler states (Apple7 samples wrong past 1024)");
                    }
                    s
                }
            }
        };
        let id = state.gpu_resource_id();
        if id == 0 {
            return None;
        }
        let entry = DescriptorEntry::sampler(id, lod_bias);
        self.samplers.lock().unwrap_or_else(|e| e.into_inner()).insert(*w, (state, entry));
        // Whether the title biases its samplers: Metal Shader Converter adds
        // the bias to every sample but SampleGrad and SampleCmpLevelZero.
        static MADE: AtomicU64 = AtomicU64::new(0);
        static BIASED: AtomicU64 = AtomicU64::new(0);
        let made = MADE.fetch_add(1, Ordering::Relaxed) + 1;
        let biased = BIASED.load(Ordering::Relaxed) + u64::from(lod_bias != 0.0);
        if lod_bias != 0.0 {
            BIASED.fetch_add(1, Ordering::Relaxed);
            if biased <= 16 {
                tracing::info!(lod_bias, filter = format_args!("{:#x}", w[0]), max_anisotropy = w[5],
                    min_lod = f32::from_bits(w[11]), max_lod = f32::from_bits(w[12]), "Metal biased sampler");
            }
        }
        if made.is_power_of_two() {
            tracing::info!(made, biased, "Metal sampler descriptions");
        }
        Some(entry)
    }
}
