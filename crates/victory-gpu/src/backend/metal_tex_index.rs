//! `VICTORY_METAL_TEX_INDEX_LEAN=1` (off by default): the side indexes a
//! texture slot write updates under the heaps lock hash with Fx instead of
//! SipHash, and a texture ID one slot names keeps that slot inline instead
//! of in a set of its own.
//!
//! Every texture slot the boundary writes (`texture_write` in the pure pass,
//! `write_record` in the general path) looks its record up in the records
//! cache and moves the slot between the cells of two IDs in up to three
//! reverse indexes: `texture_cells` (texture ID to heap cells, which a
//! texture's release nulls), `AliasSlots::by_address` (title address to
//! slots, which a new color target re-encodes) and `texture_keys` (slot to
//! record, which idle eviction re-resolves). With SipHash and a `HashSet`
//! per ID, a slot moving off an ID that names it alone frees a set and one
//! moving onto a new ID allocates one: four to six SipHash rounds and one or
//! two heap calls per slot. Wave 12.2's real frames write 2.2k (Series S) and
//! 5.0k (Series X RT) texture slots in the pure pass alone.
//!
//! Lossless: each index holds the same cells for the same writes in both
//! modes ([`RefIndex::cells`]); only the hash function and the storage of a
//! one-cell ID change. The switch is read once per process, so every map
//! of a run has the same mode. Off, the maps are what they were: SipHash
//! with a per-map random key, and a set per ID.

use std::collections::hash_map::{DefaultHasher, Entry, RandomState};
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::OnceLock;

/// Whether the switch is on: `1` turns it on; anything else, or unset, leaves it off.
pub(crate) fn lean_for(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim() == "1")
}

/// `VICTORY_METAL_TEX_INDEX_LEAN`, read once.
pub(crate) fn lean() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = lean_for(std::env::var("VICTORY_METAL_TEX_INDEX_LEAN").ok().as_deref());
        if on {
            tracing::info!("Metal: texture slot indexes hash with Fx and keep one-slot IDs inline (VICTORY_METAL_TEX_INDEX_LEAN=1)");
        }
        on
    })
}

/// The hasher of the texture slot indexes: SipHash with a random key per
/// map (off, as `RandomState`), or Fx (on).
#[derive(Clone, Debug)]
pub(crate) struct TexHash(Option<RandomState>);

impl TexHash {
    pub(crate) fn with(lean: bool) -> Self {
        Self((!lean).then(RandomState::new))
    }
}

impl Default for TexHash {
    fn default() -> Self {
        Self::with(lean())
    }
}

pub(crate) enum TexHasher {
    Sip(DefaultHasher),
    Fx(crate::fx::Fx),
}

impl Hasher for TexHasher {
    fn finish(&self) -> u64 {
        match self {
            Self::Sip(hasher) => hasher.finish(),
            Self::Fx(hasher) => hasher.finish(),
        }
    }

    fn write(&mut self, bytes: &[u8]) {
        match self {
            Self::Sip(hasher) => hasher.write(bytes),
            // Eight bytes a round (record keys hash as one 8-byte slice).
            Self::Fx(hasher) => {
                let mut words = bytes.chunks_exact(8);
                for word in &mut words {
                    hasher.write_u64(u64::from_le_bytes(word.try_into().expect("eight bytes")));
                }
                hasher.write(words.remainder());
            }
        }
    }

    fn write_u32(&mut self, word: u32) {
        match self {
            Self::Sip(hasher) => hasher.write_u32(word),
            Self::Fx(hasher) => hasher.write_u32(word),
        }
    }

    fn write_u64(&mut self, word: u64) {
        match self {
            Self::Sip(hasher) => hasher.write_u64(word),
            Self::Fx(hasher) => hasher.write_u64(word),
        }
    }

    fn write_usize(&mut self, word: usize) {
        match self {
            Self::Sip(hasher) => hasher.write_usize(word),
            Self::Fx(hasher) => hasher.write_usize(word),
        }
    }
}

impl BuildHasher for TexHash {
    type Hasher = TexHasher;

    fn build_hasher(&self) -> TexHasher {
        match &self.0 {
            Some(sip) => TexHasher::Sip(sip.build_hasher()),
            None => TexHasher::Fx(crate::fx::Fx::default()),
        }
    }
}

/// A map of the texture slot indexes.
pub(crate) type TexMap<K, V> = HashMap<K, V, TexHash>;

/// The cells naming one ID: inline for 1..=3 cells (on only), a set otherwise.
#[derive(Debug)]
enum Cells<T> {
    One(T),
    Few([T; 3], u8),
    Many(HashSet<T, TexHash>),
}

fn set_of<T: Copy + Eq + Hash>(lean: bool, cells: &[T]) -> HashSet<T, TexHash> {
    let mut set = if lean {
        HashSet::with_capacity_and_hasher(cells.len().max(4), TexHash::with(true))
    } else {
        HashSet::with_hasher(TexHash::with(false))
    };
    set.extend(cells.iter().copied());
    set
}

/// References to each ID (a Metal texture or view ID, or a title address)
/// by the cells naming it. The caller holds the heaps lock for replacing a
/// cell's entry and its references together.
#[derive(Debug)]
pub(crate) struct RefIndex<T> {
    ids: HashMap<u64, Cells<T>, TexHash>,
    lean: bool,
}

impl<T> Default for RefIndex<T> {
    fn default() -> Self {
        Self::with_mode(lean())
    }
}

impl<T> RefIndex<T> {
    pub(crate) fn with_mode(lean: bool) -> Self {
        Self { ids: HashMap::with_hasher(TexHash::with(lean)), lean }
    }

    /// Whether no ID is named.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

impl<T: Copy + Eq + Hash> RefIndex<T> {
    /// `cell` moves from naming `old` to naming `new` (either may be none).
    pub(crate) fn replace(&mut self, cell: T, old: Option<u64>, new: Option<u64>) {
        if old == new { return; }
        if let Some(id) = old && let Entry::Occupied(mut named) = self.ids.entry(id) {
            let emptied = match named.get_mut() {
                Cells::One(only) => *only == cell,
                Cells::Few(items, len) => {
                    let n = *len as usize;
                    if let Some(pos) = items[..n].iter().position(|&c| c == cell) {
                        let new_len = n - 1;
                        items[pos] = items[new_len];
                        if new_len == 1 {
                            *named.get_mut() = Cells::One(items[0]);
                            false
                        } else {
                            *len = new_len as u8;
                            new_len == 0
                        }
                    } else {
                        false
                    }
                }
                Cells::Many(cells) => {
                    cells.remove(&cell);
                    cells.is_empty()
                }
            };
            if emptied { named.remove(); }
        }
        if let Some(id) = new {
            let lean = self.lean;
            match self.ids.entry(id) {
                Entry::Vacant(vacant) => {
                    vacant.insert(if lean { Cells::One(cell) } else { Cells::Many(set_of(lean, &[cell])) });
                }
                Entry::Occupied(mut named) => {
                    match named.get_mut() {
                        Cells::One(only) if *only == cell => {}
                        Cells::One(only) => {
                            let first = *only;
                            *named.get_mut() = if lean {
                                Cells::Few([first, cell, cell], 2)
                            } else {
                                Cells::Many(set_of(lean, &[first, cell]))
                            };
                        }
                        Cells::Few(items, len) => {
                            let n = *len as usize;
                            if items[..n].contains(&cell) {
                                return;
                            }
                            if n < 3 {
                                items[n] = cell;
                                *len = (n + 1) as u8;
                            } else {
                                let promoted = [items[0], items[1], items[2], cell];
                                *named.get_mut() = Cells::Many(set_of(lean, &promoted));
                            }
                        }
                        Cells::Many(cells) => {
                            cells.insert(cell);
                        }
                    }
                }
            }
        }
    }

    /// The cells naming `id`.
    pub(crate) fn cells(&self, id: u64) -> impl Iterator<Item = T> + '_ {
        let (one, few, many) = match self.ids.get(&id) {
            Some(Cells::One(only)) => (Some(*only), None, None),
            Some(Cells::Few(items, len)) => (None, Some(items[..*len as usize].iter().copied()), None),
            Some(Cells::Many(cells)) => (None, None, Some(cells.iter().copied())),
            None => (None, None, None),
        };
        one.into_iter().chain(few.into_iter().flatten()).chain(many.into_iter().flatten())
    }

    /// IDs with their cells inline, and IDs with a set (tests and the model replay).
    #[cfg(test)]
    pub(crate) fn shape(&self) -> (usize, usize) {
        let one = self.ids.values().filter(|cells| matches!(cells, Cells::One(_))).count();
        (one, self.ids.len() - one)
    }
}

#[cfg(test)]
#[path = "metal_tex_index_tests.rs"]
mod tests;
