use super::*;

/// What a heap of `n` cells names, as `RefIndex` callers keep it: each
/// write passes the cell's previous ID as `old`.
struct Heap {
    cells: Vec<Option<u64>>,
    index: RefIndex<u32>,
}

impl Heap {
    fn new(n: usize, lean: bool) -> Self {
        Self { cells: vec![None; n], index: RefIndex::with_mode(lean) }
    }

    fn write(&mut self, cell: u32, id: Option<u64>) {
        let old = std::mem::replace(&mut self.cells[cell as usize], id);
        self.index.replace(cell, old, id);
    }

    /// A texture's release: every cell its index names is nulled.
    fn release(&mut self, id: u64) {
        let named: Vec<u32> = self.index.cells(id).collect();
        for cell in named { self.write(cell, None); }
    }

    fn named(&self, id: u64) -> Vec<u32> {
        let mut cells: Vec<u32> = self.index.cells(id).collect();
        cells.sort_unstable();
        cells
    }

    fn scan(&self, id: u64) -> Vec<u32> {
        (0..self.cells.len() as u32).filter(|&cell| self.cells[cell as usize] == Some(id)).collect()
    }
}

struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[test]
fn the_switch_is_off_unless_one() {
    assert!(!lean_for(None));
    assert!(!lean_for(Some("")));
    assert!(!lean_for(Some("0")));
    assert!(!lean_for(Some("on")));
    assert!(lean_for(Some("1")));
    assert!(lean_for(Some(" 1 ")));
}

/// Both modes, in lockstep with an exhaustive scan of the heap, through
/// random writes and releases: every ID names exactly the cells holding it,
/// and the two modes name the same cells (`IndexExact`, `ModeParity`).
#[test]
fn both_modes_name_exactly_what_a_scan_finds() {
    let mut rng = XorShift(0x2545_f491_4f6c_dd1d);
    let (mut off, mut on) = (Heap::new(96, false), Heap::new(96, true));
    for step in 0..40_000u32 {
        let cell = (rng.next() % 96) as u32;
        let id = (rng.next() % 9 != 0).then(|| 1 + rng.next() % 12);
        if rng.next() % 50 == 0 {
            let id = 1 + rng.next() % 12;
            off.release(id);
            on.release(id);
            assert!(off.scan(id).is_empty() && on.scan(id).is_empty(), "step {step}: a released ID is still named");
        } else {
            off.write(cell, id);
            on.write(cell, id);
        }
        for id in 1..=12 {
            let scan = off.scan(id);
            assert_eq!(off.named(id), scan, "step {step}: off, id {id}");
            assert_eq!(on.named(id), scan, "step {step}: lean, id {id}");
        }
    }
    for cell in 0..96 {
        off.write(cell, None);
        on.write(cell, None);
    }
    assert!(off.index.is_empty() && on.index.is_empty(), "an emptied ID stays indexed");
}

/// Off keeps a set per ID, as before the switch (`OffStructure`); on keeps a
/// one-cell ID inline and makes a set for the second cell only.
#[test]
fn off_never_inlines_and_on_inlines_one_cell_ids() {
    let (mut off, mut on) = (Heap::new(8, false), Heap::new(8, true));
    for (cell, id) in [(0, 1), (1, 2), (2, 2), (3, 3)] {
        off.write(cell, Some(id));
        on.write(cell, Some(id));
    }
    assert_eq!(off.index.shape(), (0, 3));
    assert_eq!(on.index.shape(), (2, 1));
}

/// TLC `MutPromoteDropsFirst`: an inline ID gaining a second cell keeps
/// its first one; the release then nulls both.
#[test]
fn tlc_promotion_keeps_the_first_cell() {
    let mut heap = Heap::new(4, true);
    heap.write(0, Some(7));
    heap.write(1, Some(7));
    assert_eq!(heap.named(7), [0, 1]);
    heap.release(7);
    assert_eq!(heap.cells, [None; 4]);
    assert!(heap.index.is_empty());
}

/// TLC `MutPromoteOverwrites`: the same cell written again with its own ID
/// is not a second cell.
#[test]
fn tlc_rewriting_the_inline_cell_keeps_it_inline() {
    let mut heap = Heap::new(4, true);
    heap.write(2, Some(5));
    heap.index.replace(2, None, Some(5));
    assert_eq!(heap.index.shape(), (1, 0));
    assert_eq!(heap.named(5), [2]);
}

/// TLC `MutOneRemovesAny`: removing another cell from an inline ID leaves it.
#[test]
fn tlc_removing_another_cell_leaves_the_inline_one() {
    let mut heap = Heap::new(4, true);
    heap.write(1, Some(3));
    heap.index.replace(0, Some(3), None);
    assert_eq!(heap.named(3), [1]);
}

/// TLC `MutKeepEmpty` / `MutNoRemoveOld`: a cell moving to another ID leaves
/// the old one, and an ID left with no cell leaves the index, in both modes.
#[test]
fn tlc_moving_a_cell_leaves_its_old_id() {
    for lean in [false, true] {
        let mut heap = Heap::new(4, lean);
        heap.write(0, Some(1));
        heap.write(1, Some(1));
        heap.write(0, Some(2));
        assert_eq!(heap.named(1), [1], "lean {lean}");
        assert_eq!(heap.named(2), [0], "lean {lean}");
        heap.write(1, None);
        assert!(heap.named(1).is_empty(), "lean {lean}");
        assert_eq!(heap.index.shape().0 + heap.index.shape().1, 1, "lean {lean}: an emptied ID stays");
    }
}

/// The off hasher is SipHash with the map's own key (as `RandomState`); the
/// Fx one hashes equal keys equally, whether written whole or in words.
#[test]
fn hashers_match_their_definitions() {
    let sip = RandomState::new();
    let off = TexHash(Some(sip.clone()));
    for key in [[0u32, 0], [1, 2], [7, u32::MAX]] {
        assert_eq!(off.hash_one(key), sip.hash_one(key));
    }
    assert_eq!(off.hash_one((0x1000usize, 9u32)), sip.hash_one((0x1000usize, 9u32)));
    let fx = TexHash::with(true);
    assert!(fx.0.is_none());
    assert_eq!(fx.hash_one([3u32, 4]), fx.hash_one([3u32, 4]));
    assert_ne!(fx.hash_one([3u32, 4]), fx.hash_one([4u32, 3]));
    let mut whole = fx.build_hasher();
    whole.write(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    let mut parts = fx.build_hasher();
    parts.write_u64(u64::from_le_bytes([1, 2, 3, 4, 5, 6, 7, 8]));
    parts.write(&[9]);
    assert_eq!(whole.finish(), parts.finish());
}

/// A `TexMap` answers as a plain map in both modes (records cache, slot keys).
#[test]
fn tex_maps_answer_as_plain_maps() {
    for lean in [false, true] {
        let mut map: TexMap<[u32; 2], u64> = TexMap::with_hasher(TexHash::with(lean));
        let mut plain = std::collections::BTreeMap::new();
        let mut rng = XorShift(0x9e37_79b9_7f4a_7c15);
        for _ in 0..20_000 {
            let key = [(rng.next() % 300) as u32, (rng.next() % 3) as u32];
            if rng.next() % 4 == 0 {
                assert_eq!(map.remove(&key), plain.remove(&key));
            } else {
                let value = rng.next();
                assert_eq!(map.insert(key, value), plain.insert(key, value));
            }
        }
        assert_eq!(map.len(), plain.len());
        assert!(plain.iter().all(|(key, value)| map.get(key) == Some(value)));
    }
}

/// TLC `MutManyInsertLost`: a third cell joins an ID's set; the release
/// then nulls all three.
#[test]
fn tlc_a_set_takes_every_further_cell() {
    let mut heap = Heap::new(4, true);
    for cell in 0..3 { heap.write(cell, Some(9)); }
    assert_eq!(heap.named(9), [0, 1, 2]);
    heap.release(9);
    assert!(heap.scan(9).is_empty() && heap.index.is_empty());
}

/// Inserting a duplicate cell into `Cells::Few` (at len 2 or len 3) must neither
/// duplicate the entry nor promote prematurely to `Cells::Many`.
#[test]
fn few_duplicate_insert_does_not_duplicate_or_promote() {
    let mut heap = Heap::new(8, true);
    heap.write(0, Some(10));
    heap.write(1, Some(10));
    assert!(matches!(heap.index.ids.get(&10), Some(Cells::Few(_, 2))));
    heap.index.replace(0, None, Some(10));
    assert!(matches!(heap.index.ids.get(&10), Some(Cells::Few(_, 2))));
    assert_eq!(heap.named(10), [0, 1]);

    heap.write(2, Some(10));
    assert!(matches!(heap.index.ids.get(&10), Some(Cells::Few(_, 3))));
    heap.index.replace(1, None, Some(10));
    assert!(matches!(heap.index.ids.get(&10), Some(Cells::Few(_, 3))));
    assert_eq!(heap.named(10), [0, 1, 2]);
}

/// Removing an absent cell from `Cells::Few` must leave all present cells intact.
#[test]
fn few_removing_absent_cell_leaves_present_cells_intact() {
    let mut heap = Heap::new(8, true);
    heap.write(1, Some(20));
    heap.write(2, Some(20));
    heap.write(3, Some(20));
    assert!(matches!(heap.index.ids.get(&20), Some(Cells::Few(_, 3))));

    heap.index.replace(7, Some(20), None);
    assert!(matches!(heap.index.ids.get(&20), Some(Cells::Few(_, 3))));
    assert_eq!(heap.named(20), [1, 2, 3]);

    heap.write(3, None);
    assert!(matches!(heap.index.ids.get(&20), Some(Cells::Few(_, 2))));
    heap.index.replace(7, Some(20), None);
    assert!(matches!(heap.index.ids.get(&20), Some(Cells::Few(_, 2))));
    assert_eq!(heap.named(20), [1, 2]);
}
