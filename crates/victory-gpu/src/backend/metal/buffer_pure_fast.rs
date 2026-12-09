//! `VICTORY_METAL_BUFFER_PURE_FAST` (C3): the general path's buffer misses
//! (`MetalBackend::refresh_slots_locked`) without the work the slot's record
//! already answered. `1` or `on`; unset, `0` or anything else off (the
//! default: nothing here runs).
//!
//! On, a slot whose record reads, under the views lock
//! ([`super::SlotRecord::resolved`]), as a *plain buffer view* ([`plain_buffer`]:
//! a constant buffer, a shader or unordered view of a live buffer resource,
//! or a placed buffer view, with no sampled alias address) is written by
//! [`MetalBackend::write_plain_buffer`], which differs from `write_slot`
//! only in what it does not compute again:
//! - the freshness scope is `SlotScope::Global`, as `resource_slot_scope`
//!   answers every plain buffer view (no texture bucket, no sampler);
//! - the view table words are `SlotFacts::table`, which is `table_entry` of
//!   the same view read under the views lock (no second `buffer_range` of
//!   the resource);
//! - the entry is the general arm of `encode_slot_indexed` with the buffer
//!   `SlotFacts::buffer` read under the views lock
//!   (`metal_heap::entry_named`, as the refresh-ahead helper's rest writes
//!   do): no `buffer_bytes` guard of the texture arms and no second
//!   `view_buffer`, so no read of a title resource after the views lock;
//! - no provisional state is read back after encoding: only a texture
//!   lookup through the upload batch sets it, which a buffer view never
//!   reaches (the take before encoding still clears what an earlier writer
//!   left, as `resolve_slot` does).
//!
//! Everything else is `resolve_slot` and `finish_write_record` as they are:
//! the same `encoded` record lookup and insert, guest range and scope,
//! freshness invalidation, side tables and entry write. Two more cuts
//! apply to every slot write while the switch is on:
//! - [`Hot`]: consecutive slots of one heap reuse its `MetalHeaps` entry
//!   (`heap_entry` hashes the heap and touches its title `OnceLock` once per
//!   run of slots instead of once per slot);
//! - [`views_absent`]: a write whose old and new entries are both not
//!   textures skips the depth and writeback view lookups. A slot is in
//!   either map only while its entry is a texture: both are inserted only
//!   with a texture entry (`finish_write_record`, `pure_write`), every
//!   writer that turns a texture entry into anything else removes the slot
//!   from both, and the writers that null entries directly (retirement,
//!   wrapper eviction, decommit) only null buffer entries (`gpu_slots`,
//!   pool sets, a GPU address).

use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_metal::ir::DescriptorEntry;

use crate::descriptor::{SlotScope, View};

use super::{EncodedView, HeapViews, MetalBackend, MetalHeap, ResolvedSlot, SlotGuest, SlotRecord, SlotWrite, texture_id};

/// The switch's value: on by default (Wave 8 pack, Series S ABBA
/// `wave8-1b-ss-clean-pack-abba`); `0`, `off` or `false` turns it off
/// ([`crate::backend::metal_switch::default_on`]).
pub(super) fn fast_for(value: Option<&str>) -> bool {
    crate::backend::metal_switch::default_on(value)
}

/// The switch, read once.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = fast_for(std::env::var("VICTORY_METAL_BUFFER_PURE_FAST").ok().as_deref());
        if on {
            tracing::info!("Metal: plain buffer slot misses are written from what their record read under the views lock \
                (VICTORY_METAL_BUFFER_PURE_FAST)");
        }
        on
    })
}

/// Whether a view read under the views lock is a plain buffer view: one
/// `encode_slot_indexed` sends to its general (buffer) arm, past every
/// texture and sampler arm, and `resource_slot_scope` scopes `Global`.
/// `sampled`: its sampled alias address (`sampled_alias_address`), `named`:
/// its buffer (`metal_heap::view_buffer`), both read with it.
pub(super) fn plain_buffer(view: &View, sampled: Option<u64>, named: Option<(u64, u64)>) -> bool {
    if sampled.is_some() { return false; }
    match view {
        View::Constant(..) => true,
        // A live buffer resource (`buffer_bytes` is `Some`): not the texture arms.
        View::Shader(..) | View::Unordered(..) => named.is_some(),
        // A placed buffer: neither the placed texture arm nor a texture scope.
        View::Placed(_, _, desc) => desc[1] == 1 && !super::super::metal_views::placed_texture(desc),
        View::Sampler(_) | View::ConsoleSampler(_) => false,
    }
}

/// Whether a write of `entry` over `old` may skip the depth and writeback
/// view lookups (module docs): neither entry is a texture, and the switch
/// is on.
pub(super) fn views_absent(old: DescriptorEntry, entry: DescriptorEntry, on: bool) -> bool {
    on && texture_id(old).is_none() && texture_id(entry).is_none()
}

/// The `MetalHeaps` entry of the heap the previous slot named, for a run of
/// slots of one heap ([`MetalBackend::refresh_slots_locked`]).
pub(super) struct Hot<T> {
    at: Option<(usize, NonNull<T>)>,
}

impl<T> Default for Hot<T> {
    fn default() -> Self {
        Self { at: None }
    }
}

impl<T> Hot<T> {
    /// `key`'s value: the remembered one when the previous call answered
    /// `key` and `enabled`, else `miss()`'s (remembered when `enabled`).
    ///
    /// # Safety
    ///
    /// While this `Hot` is used, the map `miss` borrows is reached only
    /// through `miss` (so no value moves except during a `miss`, after which
    /// only its answer is remembered), and no reference an earlier call
    /// returned is used once `get` is called again.
    pub(super) unsafe fn get<'a>(&mut self, key: usize, enabled: bool, miss: impl FnOnce() -> Option<&'a mut T>) -> Option<&'a mut T> {
        if enabled && let Some((at, value)) = self.at && at == key {
            // SAFETY: the caller's contract: nothing moved or borrowed the
            // value since `miss` returned it.
            return Some(unsafe { &mut *value.as_ptr() });
        }
        // A `miss` may move values (an insert): nothing remembered survives it.
        self.at = None;
        let value = NonNull::from(miss()?);
        self.at = enabled.then_some((key, value));
        // SAFETY: the reference `miss` just returned, rederived from its
        // pointer so the remembered pointer stays the latest borrow of it.
        Some(unsafe { &mut *value.as_ptr() })
    }
}

/// Plain buffer writes taken and declined (a record not a plain buffer
/// view, or no record) since start.
static WRITES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Adds one batch's plain writes and fallbacks; logs every 2^k writes from 64Ki on.
pub(super) fn note(plain: u64, fallback: u64) {
    if plain == 0 && fallback == 0 { return; }
    let before = WRITES[0].fetch_add(plain, Ordering::Relaxed);
    let declined = WRITES[1].fetch_add(fallback, Ordering::Relaxed) + fallback;
    let after = before + plain;
    if after >= 1 << 16 && (before == 0 || before.ilog2() != after.ilog2()) {
        tracing::info!(plain = after, declined, "Metal: plain buffer slot writes (VICTORY_METAL_BUFFER_PURE_FAST)");
    }
}

impl MetalBackend {
    /// `write_slot` for a plain buffer view (module docs); `None`, having
    /// done nothing but resolve the record (as `resource_slot_scope` would
    /// have), for any other record.
    pub(super) fn write_plain_buffer<'a>(
        &'a self,
        heap: &mut MetalHeap,
        encoded: &mut HeapViews,
        index: u32,
        record: &SlotRecord,
        uploads: &mut Option<super::super::metal_texture::TextureUploads<'a>>,
    ) -> Option<SlotWrite> {
        use super::super::metal_frame_profile::{self as frame_profile, DeferredSub};
        let key = record.key?;
        let ((view, sampled), facts) = {
            let _record = frame_profile::sub(DeferredSub::Record);
            record.resolved()?
        };
        if !plain_buffer(view, *sampled, facts.buffer) { return None; }
        // As `write_slot`, in its order: the upload batch, the view tables, the entry.
        let uploads = uploads.get_or_insert_with(|| self.texture_upload_batch());
        if let Some(tables) = &mut heap.tables {
            let _record = frame_profile::sub(DeferredSub::Record);
            tables.tables.set(index, facts.table.0, facts.table.1);
        }
        let resolved = self.resolve_plain_buffer(encoded, key, view, facts.buffer, uploads);
        if super::super::metal_ordinary_fast_v4::on()
            && resolved.missing.is_none()
            && resolved.entry.gpu_va != 0
            && resolved.sampled_address.is_none()
            && !resolved.denied
            && resolved.provisional.is_none()
            && resolved.shown_nothing.is_none()
            && !resolved.guest.miss.retries_next_submission(false, resolved.guest.range.is_some())
            && let Some(guest_range) = resolved.guest.range
            && let Some(write) = self.write_direct_or_typed_fast(
                heap,
                encoded,
                index,
                key,
                resolved.entry,
                guest_range,
                facts.table,
                resolved.guest.scope.unwrap_or(SlotScope::Global),
            )
        {
            return Some(write);
        }
        Some(self.finish_write_record(heap, encoded, index, resolved, true, false).0)
    }

    /// `resolve_slot` for a live plain buffer view's record `key` whose
    /// scope is `Global` (see [`plain_buffer`]).
    fn resolve_plain_buffer(&self, encoded: &mut HeapViews, key: [u32; 2], view: &View, named: Option<(u64, u64)>,
        uploads: &mut super::super::metal_texture::TextureUploads<'_>) -> ResolvedSlot {
        use super::super::metal_frame_profile::{self as frame_profile, DeferredSub};
        use super::super::metal_texture::{take_shown_nothing, take_transient_denial};
        let mut guest = SlotGuest { scope: Some(SlotScope::Global), ..SlotGuest::default() };
        take_transient_denial();
        take_shown_nothing();
        let (entry, sampled_address, missing) = if !crate::descriptor::record_is_live(key) {
            (DescriptorEntry::NULL, None, None)
        } else if let Some(view) = encoded.records.get(&key) {
            (view.entry, view.sampled_address, None)
        } else {
            // What an earlier writer left in the batch goes, as before any
            // encode; a buffer view leaves nothing to read back.
            uploads.take_provisional();
            uploads.take_provisional_token();
            let encoding = frame_profile::sub(DeferredSub::Encode);
            let encoded_entry = self.encode_plain_buffer(view, named, &mut guest);
            drop(encoding);
            match encoded_entry {
                Ok(entry) => {
                    if entry.gpu_va == 0 {
                        encoded.insert(key, EncodedView { entry, sampled_address: None });
                    }
                    (entry, None, None)
                }
                Err(why) => (DescriptorEntry::NULL, None, Some(why)),
            }
        };
        let denied = take_transient_denial() && missing.is_some();
        let shown_nothing = take_shown_nothing().filter(|_| missing.is_none());
        ResolvedSlot {
            key: Some(key),
            entry,
            sampled_address,
            missing,
            provisional: None,
            provisional_token: None,
            denied,
            shown_nothing,
            guest,
        }
    }

    /// The general arm of `encode_slot_indexed` for a plain buffer view,
    /// its buffer `named` read under the views lock, with the same counts of
    /// an entry it could not make.
    fn encode_plain_buffer(&self, view: &View, named: Option<(u64, u64)>, guest: &mut SlotGuest)
        -> Result<DescriptorEntry, super::super::metal_heap::Missing> {
        use super::super::metal_dual_name::{Site, at};
        use super::super::metal_heap::Missing;
        let kind = super::empty_kind(view);
        let uav = matches!(view, View::Unordered(..) | View::Placed(true, ..));
        let entry = at(Site::Slot, uav, || super::super::metal_heap::entry_named(view, named, &mut |va, bytes| {
            let gpu = self.descriptor_window(va, bytes, guest).map_or(0, |(buffer, offset)| buffer.gpu_address + offset);
            if uav {
                super::super::metal_depth_uav_scope::note_gpu_write_range_with_gpu_va(va, Some(bytes), gpu);
            }
            gpu
        }));
        let entry = match entry {
            Err(Missing::Typed { va, bytes, format }) => {
                let typed = self.typed_entry(va, bytes, format, guest).ok_or(Missing::Typed { va, bytes, format });
                if uav {
                    let gpu = typed.as_ref().map_or(0, |e| e.gpu_va);
                    super::super::metal_depth_uav_scope::note_gpu_write_range_with_gpu_va(va, Some(bytes), gpu);
                }
                typed
            }
            entry => entry,
        };
        if let Err(why) = entry {
            super::EMPTY[kind].fetch_add(1, Ordering::Relaxed);
            if let Some(what) = super::super::metal_picture::slot_null(why, false) {
                super::super::metal_picture::count(what, 1);
            }
        }
        entry
    }
}

#[cfg(test)]
#[path = "buffer_pure_fast_tests.rs"]
mod tests;
