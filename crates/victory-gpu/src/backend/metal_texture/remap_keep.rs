//! `VICTORY_METAL_REMAP_KEEP`: a title texture whose memory the title
//! remapped stays in the cache instead of being made again.
//!
//! Off (`0`), a remap takes every title-filled texture made over
//! it out of the cache (`evict_remapped_textures`); its next use makes a new
//! one and uploads the whole chain. In the census run, a third of those
//! re-makes found the same bytes (K/ergo-wave/d-remapcensus).
//!
//! - `1` or unset (default since Stage 1): at the boundary that would take it out, an eligible texture stays
//!   cached. Every subresource is marked written, as a title write marks it,
//!   and each one with a known hash waits for a check. Its next staging
//!   (`stage_texture`) hashes the bytes the memory shows then. That is the
//!   moment a re-made texture would read them. A subresource whose bytes
//!   hash to what was last uploaded into it is clean again. The others
//!   upload as after a write. A kept texture still waiting after
//!   [`AGE_MS`] is evicted as before. So are all of them under memory
//!   pressure. One that would take the parked bytes past [`MAX_BYTES`] is
//!   evicted at once.
//! - `shadow`: evicts as before. It remembers what keeping would have
//!   checked. At the first staging of the re-made texture, it counts what
//!   would have been skipped. A skipped subresource whose staged bytes
//!   differ from the bytes the check read counts as a mismatch.
//!
//! Both record a hash per subresource at every upload. That hash is what
//! the GPU holds once the upload ran.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Bytes kept textures may hold while they wait for their check.
pub(crate) const MAX_BYTES: u64 = 512 << 20;
/// How long a kept texture may wait for its check.
pub(crate) const AGE_MS: u64 = 1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Shadow,
    On,
}

impl Mode {
    /// Whether uploads record their subresource hashes.
    pub(crate) fn records(self) -> bool {
        self != Self::Off
    }
}

pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        None | Some("1" | "on") => Mode::On,
        Some("shadow") => Mode::Shadow,
        _ => Mode::Off,
    }
}

/// The mode now: the side's value under `VICTORY_AB`, which may change at
/// every 3D present, else the variable's for the whole run. A texture kept
/// on one side is checked and expires on either side.
pub(crate) fn mode() -> Mode {
    if let Some(value) = crate::ab::value(crate::ab::Lever::RemapKeep) {
        return parse(Some(value));
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("VICTORY_METAL_REMAP_KEEP").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, max_mib = MAX_BYTES >> 20, age_ms = AGE_MS,
                "Metal: remapped title textures kept and checked per subresource (VICTORY_METAL_REMAP_KEEP)");
        }
        mode
    })
}

/// Whether uploads record their subresource hashes: on both sides when
/// `VICTORY_AB` switches the lever, so the side that keeps finds them.
pub(crate) fn records() -> bool {
    crate::ab::value(crate::ab::Lever::RemapKeep).is_some() || mode().records()
}

/// Milliseconds since the first call, for the parked ages.
pub(crate) fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    u64::try_from(START.get_or_init(Instant::now).elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// The hash of one subresource's title bytes; never 0, which means unknown.
#[cfg(windows)]
pub(crate) fn band_hash(bytes: &[u8]) -> u64 {
    xxhash_rust::xxh3::xxh3_64(bytes).max(1)
}

/// After [`super::MetalBackend::check_kept`]: a hash match that showed a
/// hidden level again moves the heap epoch, so a bindless slot left null
/// for it is made again now, not at some unrelated epoch change.
pub(crate) fn after_check(heap_epoch: &std::sync::atomic::AtomicU64, shown_again: bool) {
    if shown_again {
        heap_epoch.fetch_add(1, Ordering::Release);
    }
}

/// A copy left out: its source level holds a kept remap's unchecked pixels.
pub(crate) fn note_unverified_copy(site: &'static str) {
    static LEFT_OUT: AtomicUsize = AtomicUsize::new(0);
    let n = LEFT_OUT.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(site, total = n, "Metal REMAP_KEEP: copy from an unchecked kept level left out");
    }
}

/// The band-skip rule. A subresource waiting for its check needs no
/// upload only when the bytes the memory shows now hash to what was last
/// uploaded into it. An unknown hash (0) never matches.
pub(crate) fn may_skip(kept: u64, fresh: u64) -> bool {
    kept != 0 && kept == fresh
}

/// What each subresource of a texture holds: the hash of the title bytes
/// last uploaded into it, 0 if unknown. Also which subresources wait for
/// their check since a remap kept the texture. Indexed like `Validity`'s
/// subresources. Empty until an upload recorded a hash.
#[derive(Clone, Debug, Default)]
pub(crate) struct Bands {
    sums: Vec<u64>,
    verify: Vec<bool>,
}

impl Bands {
    /// Subresource `index` of `count` now holds bytes hashing to `sum`
    /// (`None`: bytes of unknown hash). It no longer waits for a check.
    pub(crate) fn uploaded(&mut self, index: usize, count: usize, sum: Option<u64>) {
        if self.sums.is_empty() {
            if sum.is_none() {
                return;
            }
            self.sums = vec![0; count];
            self.verify = vec![false; count];
        }
        if let Some(slot) = self.sums.get_mut(index) {
            *slot = sum.unwrap_or(0);
        }
        if let Some(waits) = self.verify.get_mut(index) {
            *waits = false;
        }
    }

    /// Subresource `index` holds bytes of unknown hash now (a GPU write, a
    /// failed upload).
    pub(crate) fn forget(&mut self, index: usize) {
        self.uploaded(index, 0, None);
    }

    /// A remap kept the texture: every subresource with a known hash waits
    /// for its check. Returns how many do.
    pub(crate) fn hold_for_check(&mut self) -> usize {
        let mut held = 0;
        for (waits, &sum) in self.verify.iter_mut().zip(&self.sums) {
            *waits = sum != 0;
            held += usize::from(*waits);
        }
        held
    }

    /// The hash subresource `index` must still show, if it waits for its check.
    pub(crate) fn pending_sum(&self, index: usize) -> Option<u64> {
        (self.verify.get(index).copied() == Some(true)).then(|| self.sums[index]).filter(|&sum| sum != 0)
    }

    /// Subresource `index` was checked (it stays, or it uploads).
    pub(crate) fn checked(&mut self, index: usize) {
        if let Some(waits) = self.verify.get_mut(index) {
            *waits = false;
        }
    }

    /// Whether some subresource still waits for its check.
    #[cfg(test)]
    pub(crate) fn pending(&self) -> bool {
        self.verify.iter().any(|&waits| waits)
    }

    /// The hashes, by subresource (0: unknown).
    pub(crate) fn sums(&self) -> &[u64] {
        &self.sums
    }
}

struct Entry<T> {
    key: usize,
    item: T,
    bytes: u64,
    at_ms: u64,
}

/// Kept textures waiting for their check, oldest first, bounded by bytes
/// and by age.
pub(crate) struct Parked<T> {
    entries: VecDeque<Entry<T>>,
    bytes: u64,
    max_bytes: u64,
    age_ms: u64,
}

impl<T> Parked<T> {
    pub(crate) const fn new(max_bytes: u64, age_ms: u64) -> Self {
        Self { entries: VecDeque::new(), bytes: 0, max_bytes, age_ms }
    }

    /// Parks `item` (`bytes`) for resource `key` at `now_ms`. Returns false,
    /// parking nothing, if that would take the pool past its bytes. A key
    /// already parked takes the new item but keeps its first time, so
    /// repeated remaps never extend its wait.
    pub(crate) fn park(&mut self, key: usize, item: T, bytes: u64, now_ms: u64) -> bool {
        if let Some(entry) = self.entries.iter_mut().find(|entry| entry.key == key) {
            entry.item = item;
            self.bytes = self.bytes - entry.bytes + bytes;
            entry.bytes = bytes;
            return true;
        }
        if bytes > self.max_bytes.saturating_sub(self.bytes) {
            return false;
        }
        self.entries.push_back(Entry { key, item, bytes, at_ms: now_ms });
        self.bytes += bytes;
        true
    }

    /// The entry of `key` leaves: checked, or the resource is gone.
    pub(crate) fn take(&mut self, key: usize) -> Option<T> {
        self.take_if(key, |_| true)
    }

    /// [`Self::take`], only if `ours` says its item is the caller's.
    pub(crate) fn take_if(&mut self, key: usize, ours: impl FnOnce(&T) -> bool) -> Option<T> {
        let index = self.entries.iter().position(|entry| entry.key == key)?;
        if !ours(&self.entries[index].item) {
            return None;
        }
        let entry = self.entries.remove(index)?;
        self.bytes -= entry.bytes;
        Some(entry.item)
    }

    pub(crate) fn get_mut(&mut self, key: usize) -> Option<&mut T> {
        self.entries.iter_mut().find(|entry| entry.key == key).map(|entry| &mut entry.item)
    }

    /// The entries that waited more than the age limit at `now_ms`; under
    /// `pressure`, every entry.
    pub(crate) fn expired(&mut self, now_ms: u64, pressure: bool) -> Vec<(usize, T)> {
        let mut out = Vec::new();
        while let Some(front) = self.entries.front() {
            if !pressure && now_ms.saturating_sub(front.at_ms) <= self.age_ms {
                break;
            }
            let entry = self.entries.pop_front().expect("a parked entry");
            self.bytes -= entry.bytes;
            out.push((entry.key, entry.item));
        }
        out
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// `shadow`: what keeping a remapped texture would have held, until the
/// texture made again in its place is staged.
pub(crate) struct ShadowEntry {
    /// The hashes the evicted texture held, by subresource.
    pub(crate) sums: Vec<u64>,
    /// Microseconds its re-make took (0 until made).
    pub(crate) make_us: u64,
}

static SHADOW: Mutex<Parked<ShadowEntry>> = Mutex::new(Parked::new(MAX_BYTES, AGE_MS));
static SHADOW_LEN: AtomicUsize = AtomicUsize::new(0);

/// Whether a remapped texture's shadow waits for its re-make (never
/// unless `shadow`).
pub(crate) fn shadow_pending() -> bool {
    SHADOW_LEN.load(Ordering::Acquire) != 0
}

pub(crate) fn with_shadow<R>(f: impl FnOnce(&mut Parked<ShadowEntry>) -> R) -> R {
    let mut shadow = SHADOW.lock().unwrap_or_else(|e| e.into_inner());
    let out = f(&mut shadow);
    SHADOW_LEN.store(shadow.len(), Ordering::Release);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_values() {
        assert_eq!(parse(None), Mode::On);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("")), Mode::Off);
        assert_eq!(parse(Some("1")), Mode::On);
        assert_eq!(parse(Some(" shadow ")), Mode::Shadow);
        assert!(!Mode::Off.records() && Mode::Shadow.records() && Mode::On.records());
    }

    #[test]
    fn band_skip_rule_needs_a_known_equal_hash() {
        assert!(may_skip(0x5eed, 0x5eed));
        assert!(!may_skip(0x5eed, 0x5eee), "changed bytes upload");
        assert!(!may_skip(0, 0), "unknown never matches");
        assert!(!may_skip(0, 7) && !may_skip(7, 0));
        #[cfg(windows)]
        {
            let sum = band_hash(b"texels");
            assert_ne!(band_hash(&[]), 0);
            assert!(may_skip(sum, band_hash(b"texels")) && !may_skip(sum, band_hash(b"texelz")));
        }
    }

    #[test]
    fn only_known_subresources_wait_for_a_check() {
        let mut bands = Bands::default();
        bands.uploaded(1, 4, None);
        assert!(bands.sums().is_empty(), "an unknown hash allocates nothing");
        bands.uploaded(1, 4, Some(7));
        bands.uploaded(3, 4, Some(9));
        assert_eq!(bands.sums(), &[0, 7, 0, 9]);
        assert!(!bands.pending());
        assert_eq!(bands.hold_for_check(), 2);
        assert_eq!((bands.pending_sum(0), bands.pending_sum(1), bands.pending_sum(3)), (None, Some(7), Some(9)));
        bands.checked(1);
        assert_eq!(bands.pending_sum(1), None);
        assert!(bands.pending());
        // An upload replaces the hash and ends the wait; a GPU write forgets it.
        bands.uploaded(3, 4, Some(11));
        assert!(!bands.pending());
        bands.forget(1);
        assert_eq!(bands.sums(), &[0, 0, 0, 11]);
        assert_eq!(bands.hold_for_check(), 1);
        assert_eq!(bands.pending_sum(3), Some(11));
    }

    #[test]
    fn parked_pool_caps_bytes_and_keeps_the_first_time() {
        let mut parked = Parked::new(100, 50);
        assert!(parked.park(1, 'a', 60, 0));
        assert!(!parked.park(2, 'b', 41, 1), "past the byte cap");
        assert!(parked.park(2, 'b', 40, 10));
        assert_eq!((parked.len(), parked.bytes()), (2, 100));
        // Parked again: new item and size, same time.
        assert!(parked.park(1, 'c', 30, 40));
        assert_eq!(parked.bytes(), 70);
        assert!(parked.expired(50, false).is_empty());
        assert_eq!(parked.expired(51, false), vec![(1, 'c')]);
        assert_eq!(parked.bytes(), 40);
        assert_eq!(parked.take_if(2, |&item| item == 'x'), None, "not ours: stays");
        *parked.get_mut(2).unwrap() = 'b';
        assert_eq!(parked.take(2), Some('b'));
        assert_eq!(parked.take(2), None);
        assert!(parked.is_empty() && parked.bytes() == 0);
        assert!(parked.park(3, 'd', 100, 60), "a whole-cap entry fits an empty pool");
        assert!(!parked.park(4, 'e', 1, 60));
    }

    #[test]
    fn pressure_expires_every_parked_entry() {
        let mut parked = Parked::new(MAX_BYTES, AGE_MS);
        for key in 0..4 {
            assert!(parked.park(key, key * 10, 1 << 20, key as u64));
        }
        assert!(parked.expired(5, false).is_empty());
        let all: Vec<_> = parked.expired(5, true).into_iter().map(|(key, _)| key).collect();
        assert_eq!(all, vec![0, 1, 2, 3]);
        assert_eq!(parked.bytes(), 0);
        assert!(!parked.park(9, 0, MAX_BYTES + 1, 6), "bigger than the cap never parks");
    }
}
