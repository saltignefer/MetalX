use super::*;

const SENTINEL: u64 = 0xdead_0000;
const GPU: u64 = 0x7000_0000_0000;

/// Committed ranges `[start, end)` and wraps that fail, as title memory.
#[derive(Default)]
struct FakeTitle {
    committed: Vec<(u64, u64)>,
    refuse: Vec<u64>,
    wraps: Vec<(u64, u64)>,
    owned: Vec<(u64, u64)>,
    aliases: Vec<(u64, u64, u64)>,
}

impl FakeTitle {
    fn with(ranges: &[(u64, u64)]) -> Self {
        Self { committed: ranges.to_vec(), ..Self::default() }
    }
}

impl Title for FakeTitle {
    type Span = (u64, u64);

    fn resolve(&self, va: u64, len: u64) -> TitleRange {
        if let Some(&(guest, end, alias)) = self.aliases.iter().find(|&&(guest, end, _)| guest <= va && va < end) {
            if va + len > end {
                return TitleRange::Remappable;
            }
            return TitleRange::Alias { address: alias + va - guest, start: alias & !(W - 1), end: (alias & !(W - 1)) + W };
        }
        if let Some(&(start, end)) = self.owned.iter().find(|&&(start, end)| start <= va && va + len <= end) {
            return TitleRange::Direct { start, end };
        }
        if va < TITLE_FLOOR {
            TitleRange::Host
        } else {
            TitleRange::Direct { start: TITLE_FLOOR, end: u64::MAX }
        }
    }

    fn wrap_alias(&mut self, va: u64, len: u64, _start: u64, _end: u64) -> Option<(Self::Span, u64)> {
        self.wrap(va, len)
    }

    fn committed(&mut self, va: u64, max: u64) -> u64 {
        self.committed.iter().find(|&&(s, e)| s <= va && va < e).map_or(0, |&(_, e)| e.min(va + max) - va)
    }

    fn wrap(&mut self, va: u64, len: u64) -> Option<((u64, u64), u64)> {
        if self.refuse.contains(&va) {
            return None;
        }
        self.wraps.push((va, len));
        Some(((va, len), GPU + va))
    }
}

fn directory() -> Directory<(u64, u64)> {
    Directory::new(Words::owned(2 * MEMORY_PAGES as usize), Words::owned(MEMORY_FAULTS as usize), SENTINEL)
}

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
/// Where title memory starts: every directory test address is past it.
const T: u64 = TITLE_FLOOR;
const W: u64 = WINDOW;

#[test]
fn a_page_is_entered_with_its_view_number_and_offset() {
    let mut d = directory();
    let mut t = FakeTitle::with(&[(T + W, T + 3 * W)]);
    let address = T + W + 3 * PAGE + 0x123;
    assert_eq!(d.map(&mut t, address), Mapped::New(1));
    // The whole committed 16 MiB window from its start.
    assert_eq!(t.wraps, vec![(T + W, W)]);
    for p in 0..W / PAGE {
        assert_eq!(d.entry((T + W) / PAGE + p), (1, (p * PAGE) as u32));
    }
    assert_eq!(d.entry((T + 2 * W) / PAGE), (0, 0));
    assert_eq!(d.map(&mut t, address + PAGE), Mapped::Already);
    assert_eq!(d.stats.views, 1);
    assert_eq!(d.stats.pages, W / PAGE);
}

#[test]
fn a_window_whose_start_is_not_committed_through_the_page_starts_at_the_page() {
    let mut d = directory();
    let b = T + 2 * W;
    // Committed: the first 64 KiB of the window, a gap, then from 1 MiB on.
    let mut t = FakeTitle::with(&[(b, b + PAGE), (b + MIB, b + 2 * W)]);
    let address = b + MIB + 2 * PAGE + 8;
    assert_eq!(d.map(&mut t, address), Mapped::New(1));
    let page = address & !(PAGE - 1);
    // To the window's end, not past it.
    assert_eq!(t.wraps, vec![(page, b + W - page)]);
    assert_eq!(d.entry(page / PAGE), (1, 0));
    assert_eq!(d.entry(page / PAGE + 1), (1, PAGE as u32));
    // The page before the gap's end is not in the view.
    assert_eq!(d.entry(page / PAGE - 1), (0, 0));
}

#[test]
fn naming_maps_the_window_and_the_one_after_it() {
    let mut d = directory();
    let c = T + 4 * W;
    let mut t = FakeTitle::with(&[(c, c + 4 * W)]);
    assert_eq!(d.name(&mut t, c + W + 5 * MIB), Mapped::New(1));
    assert_eq!(t.wraps, vec![(c + W, W), (c + 2 * W, W)]);
    assert_eq!(d.entry((c + 2 * W) / PAGE), (2, 0));
    assert_eq!(d.stats.named_new, 1);
    assert_eq!(d.views(), 2);
}

#[test]
fn null_unmapped_and_out_of_range_addresses_stay_on_the_sentinel() {
    let mut d = directory();
    let mut t = FakeTitle::with(&[(T + W, T + W + 4 * MIB)]);
    assert_eq!(d.name(&mut t, 0), Mapped::Miss(Miss::Null));
    assert_eq!(d.name(&mut t, T + 8 * W), Mapped::Miss(Miss::Uncommitted));
    assert_eq!(d.name(&mut t, LAST * PAGE), Mapped::Miss(Miss::OutOfRange));
    assert_eq!(d.name(&mut t, u64::MAX), Mapped::Miss(Miss::OutOfRange));
    assert!(t.wraps.is_empty());
    assert_eq!(d.entry((T + 8 * W) / PAGE), (0, 0));
    assert_eq!(d.entry(LAST), (0, 0));
    assert_eq!((d.stats.named_null, d.stats.named_uncommitted, d.stats.named_out_of_range), (1, 1, 2));
    // The null view is the sentinel: a real buffer, bounds 0.
    let run = d.run(1);
    assert_eq!(run.from, 0);
    assert_eq!(run.slots, vec![Slot { gpu: SENTINEL, len: 0 }]);
}

/// Run 140f's crash read a host texture record whose fields were
/// overwritten (`victory.exe+0x2a648e`, `metal_writeback::Targets::add`):
/// a view is a GPU-writable wrapper, and below 4 GiB lies the host's own
/// committed memory (Wine's heap held that record, at 0x2dc9a610), which
/// shaders reached through stray pointers.
#[test]
fn host_memory_below_the_title_floor_gets_no_view_however_it_is_named() {
    let mut d = directory();
    let mut t = FakeTitle::with(&[(0x1_0000, 0x3000_0000), (T, T + W)]);
    d.begin(&mut t, 1);
    for address in [0x2dc9_a610, 0x1_0000, 0x9_0000, T - 2 * W] {
        assert_eq!(d.name(&mut t, address), Mapped::Miss(Miss::Host), "{address:#x}");
    }
    // As faults: the pages run 140f's shaders touched.
    for (i, page) in [0x1_0000u64, 0x5_0000, 0x8_0000, 0x9_0000].into_iter().enumerate() {
        d.faults.gpu_store(i + 1, (page / PAGE) as u32);
    }
    d.begin(&mut t, 2);
    assert!(t.wraps.is_empty(), "no wrapper over host memory: {:x?}", t.wraps);
    assert_eq!(d.views(), 0);
    assert_eq!(d.stats.named_host, 4);
    assert_eq!((d.stats.fault_pages, d.stats.fault_null, d.stats.fault_unresolved), (4, 4, 0));
    assert_eq!(d.entry(0x2dc9_a610 / PAGE), (0, 0));
    // Title memory from the floor on still does.
    assert_eq!(d.map(&mut t, T), Mapped::New(1));
    assert_eq!(t.wraps, vec![(T, W)]);
}

/// Series X: 13.5 GiB of title memory from 4 GiB on, named 4 MiB apart as
/// a title's root arguments name it. 4 MiB windows needed 3456 views and
/// ran out at 1024 (run 140f: named_full=1693); 16 MiB windows need 864.
#[test]
fn series_x_title_memory_past_4_gib_is_covered_without_running_out_of_views() {
    let title = 27 * GIB / 2;
    assert!(title / (4 * MIB) > u64::from(COPIES));
    let mut d = directory();
    let mut t = FakeTitle::with(&[(T, T + title)]);
    let mut address = T;
    while address < T + title {
        assert!(matches!(d.name(&mut t, address + 0x40), Mapped::New(_) | Mapped::Already), "{address:#x}");
        address += 4 * MIB;
    }
    assert_eq!(d.views() as u64, title / W);
    assert!(d.views() <= COPIES as usize);
    assert_eq!(d.stats.named_full, 0);
    // Every page of it has a view, the last too, its offset in 32 bits.
    let last = (T + title) / PAGE - 1;
    assert_eq!(d.entry(last), (d.views() as u32, (W - PAGE) as u32));
    for page in (T / PAGE..=last).step_by(97) {
        assert_ne!(d.entry(page).0, 0, "page {page:#x}");
    }
    assert_eq!(d.stats.pages, title / PAGE);
    // Every view is one window, wrapped whole: no copy, no overlap.
    assert!(t.wraps.iter().all(|&(start, len)| start % W == 0 && len == W));
}

#[test]
fn the_directory_s_last_page_is_never_filled() {
    let mut d = directory();
    let top = LAST * PAGE;
    let window = (top - PAGE) & !(WINDOW - 1);
    let mut t = FakeTitle::with(&[(window, top + 2 * MIB)]);
    assert_eq!(d.map(&mut t, top - PAGE), Mapped::New(1));
    // The committed window, short of the last page.
    assert_eq!(t.wraps, vec![(window, top - window)]);
    assert_eq!(top - window, WINDOW - PAGE);
    assert_eq!(d.entry(LAST - 1).0, 1);
    assert_eq!(d.entry(LAST), (0, 0));
}

#[test]
fn uncommitted_and_refused_pages_are_asked_once_a_frame() {
    let mut d = directory();
    let mut t = FakeTitle::with(&[(T + W, T + 2 * W)]);
    t.refuse.push(T + W);
    d.begin(&mut t, 1);
    assert_eq!(d.map(&mut t, T + W + PAGE), Mapped::Miss(Miss::WrapRefused));
    t.refuse.clear();
    assert_eq!(d.map(&mut t, T + W + PAGE), Mapped::Miss(Miss::WrapRefused));
    assert!(t.wraps.is_empty());
    assert!(d.begin(&mut t, 2));
    assert!(!d.begin(&mut t, 2));
    assert_eq!(d.map(&mut t, T + W + PAGE), Mapped::New(1));
}

#[test]
fn view_numbers_run_out_at_copies() {
    let mut d = directory();
    let mut t = FakeTitle::with(&[(0x1_0000_0000, 0x1_0000_0000 + u64::from(COPIES + 1) * WINDOW)]);
    for i in 0..u64::from(COPIES) {
        assert_eq!(d.map(&mut t, 0x1_0000_0000 + i * WINDOW), Mapped::New(i as u32 + 1));
    }
    let last = 0x1_0000_0000 + u64::from(COPIES) * WINDOW;
    assert_eq!(d.map(&mut t, last), Mapped::Miss(Miss::Full));
    assert_eq!(d.entry(last / PAGE), (0, 0));
    assert_eq!(d.run(7).slots.len() as u32, RUN_SLOTS);
}

#[test]
fn a_heap_s_run_is_written_once_then_only_new_views() {
    let mut d = directory();
    let mut t = FakeTitle::with(&[(T + W, T + 3 * W)]);
    d.map(&mut t, T + W);
    let run = d.run(5);
    assert_eq!(run.from, 0);
    assert_eq!(run.slots, vec![Slot { gpu: SENTINEL, len: 0 }, Slot { gpu: GPU + T + W, len: W }]);
    d.written(5, &run);
    assert!(d.run(5).slots.is_empty());
    d.map(&mut t, T + 2 * W);
    let next = d.run(5);
    assert_eq!(next.from, 2);
    assert_eq!(next.slots, vec![Slot { gpu: GPU + T + 2 * W, len: W }]);
    // Another heap gets every slot.
    assert_eq!(d.run(6).from, 0);
    assert_eq!(d.run(6).slots.len(), 3);
    // An older, shorter write does not move a heap back.
    d.written(5, &next);
    d.written(5, &run);
    assert!(d.run(5).slots.is_empty());
}

#[test]
fn a_remap_reuses_stable_alias_views_and_keeps_heap_slots() {
    let mut d = directory();
    let guest = T + W;
    let alias = 1 << 40;
    let mut t = FakeTitle::with(&[(alias, alias + 2 * W)]);
    t.aliases = vec![(guest, guest + W, alias), (guest + W, guest + 2 * W, alias + W)];
    assert_eq!(d.map(&mut t, guest), Mapped::New(1));
    assert_eq!(d.map(&mut t, guest + W), Mapped::New(2));
    let run = d.run(5);
    d.written(5, &run);

    // Remap one page to a different physical window that is already resident.
    let remapped = guest + MIB;
    t.aliases = vec![
        (guest, remapped, alias),
        (remapped, remapped + PAGE, alias + W + 2 * PAGE),
        (remapped + PAGE, guest + W, alias + MIB + PAGE),
        (guest + W, guest + 2 * W, alias + W),
    ];
    assert_eq!(d.remapped(&t, remapped, PAGE), 1);
    assert_eq!(d.entry(guest / PAGE), (1, 0));
    assert_eq!(d.entry(remapped / PAGE), (2, (2 * PAGE) as u32));
    assert_eq!(d.entry(remapped / PAGE + 1), (1, (MIB + PAGE) as u32));
    assert_eq!(d.map(&mut t, remapped), Mapped::Already);
    assert_eq!(d.entry(remapped / PAGE), (2, (2 * PAGE) as u32));
    assert_eq!(t.wraps, vec![(alias, W), (alias + W, W)]);
    assert_eq!(d.views(), 2);
    assert!(d.run(5).slots.is_empty());
    assert_eq!(d.stats.retired_views, 0);
}

#[test]
fn low_graphics_reservation_is_named_without_wrapping_neighbouring_host_memory() {
    let mut d = directory();
    let base = 0x10000;
    let mut t = FakeTitle::with(&[(base, base + 4 * PAGE)]);
    t.owned.push((base + PAGE, base + 3 * PAGE));
    assert_eq!(d.map(&mut t, base), Mapped::Miss(Miss::Host));
    assert_eq!(d.map(&mut t, base + PAGE), Mapped::New(1));
    assert_eq!(t.wraps, vec![(base + PAGE, 2 * PAGE)]);
    assert_eq!(d.entry(base / PAGE), (0, 0));
    assert_eq!(d.entry(base / PAGE + 1), (1, 0));
    assert_eq!(d.entry(base / PAGE + 3), (0, 0));
}

#[test]
fn a_remap_keeps_pages_another_view_holds() {
    let mut d = directory();
    let b = T + 2 * W;
    let mut t = FakeTitle::with(&[(b, b + PAGE), (b + MIB, b + 2 * W)]);
    // View 1 from a page inside the window, view 2 over the window after.
    d.map(&mut t, b + MIB);
    d.map(&mut t, b + W);
    assert_eq!(d.remapped(&t, b + W, PAGE), 1);
    assert_eq!(d.entry((b + MIB) / PAGE), (1, 0));
    assert_eq!(d.entry((b + W) / PAGE), (0, 0));
}

#[test]
fn faults_are_taken_once_a_frame_and_counted_by_outcome() {
    let mut d = directory();
    let mut t = FakeTitle::with(&[(T + W, T + W + 8 * MIB)]);
    d.begin(&mut t, 1);
    let resolved = ((T + W) / PAGE) as u32;
    let late = ((T + W) / PAGE + 1) as u32;
    let null = ((T + 20 * W) / PAGE) as u32;
    let host = (0x9_0000 / PAGE) as u32;
    d.faults.gpu_store(1, resolved);
    d.faults.gpu_store(2, late);
    d.faults.gpu_store(9, null);
    d.faults.gpu_store(10, host);
    d.faults.gpu_store(MEMORY_FAULTS as usize - 1, LAST as u32);
    // The same frame: not looked at yet.
    d.begin(&mut t, 1);
    assert_eq!(d.stats.fault_pages, 0);
    d.begin(&mut t, 2);
    assert_eq!(d.stats.fault_pages, 5);
    assert_eq!(d.stats.fault_resolved, 1);
    assert_eq!(d.stats.fault_late, 1);
    assert_eq!(d.stats.fault_null, 3);
    assert_eq!(d.stats.fault_unresolved, 0);
    assert_eq!(d.entry(u64::from(resolved)).0, 1);
    for i in 0..MEMORY_FAULTS as usize {
        assert_eq!(d.faults.get(i), 0);
    }
}

#[test]
fn a_fault_on_committed_memory_without_a_number_left_is_unresolved() {
    let mut d = directory();
    let mut t = FakeTitle::with(&[(T + W, T + W + 8 * MIB)]);
    t.refuse.push(T + W);
    d.begin(&mut t, 1);
    d.faults.gpu_store(3, ((T + W) / PAGE) as u32);
    d.begin(&mut t, 2);
    assert_eq!((d.stats.fault_unresolved, d.stats.fault_null), (1, 0));
}

#[test]
fn root_constants_that_are_addresses_are_named() {
    // A pair (low dword, then bits 32 to 39), a 256-byte unit address and
    // small constants that are neither.
    let named = named(&[0, 0x12_3456_0000], &[0x0002_0000, 0x12, 7, 0x0300_0000, 0x100]);
    assert_eq!(named, vec![0x12_3456_0000, 0x12_0002_0000, 0x0003_0000_0000]);
    // A high dword past bit 39 is not an address pair.
    assert_eq!(super::named(&[], &[0x0002_0000, 0x100]), Vec::<u64>::new());
}

#[test]
fn ready_binds_the_memory_roots_and_base() {
    let r = Ready { directory: 0x1000, faults: 0x2000, base: 77 };
    assert_eq!(r.root(true, SLOT_MEMORY), Some(0x1000));
    assert_eq!(r.root(false, SLOT_FAULTS), Some(0x2000));
    // The other kind of root at the same number is the title's.
    assert_eq!(r.root(false, SLOT_MEMORY), None);
    assert_eq!(r.root(true, SLOT_FAULTS), None);
    assert_eq!(r.root(true, 3), None);
}

#[test]
fn shaders_with_any_memory_input_want_the_directory() {
    assert!(wants(&[SLOT_MEMORY], &[], []));
    assert!(wants(&[], &[SLOT_FAULTS], []));
    assert!(wants(&[], &[], [RootType::Constants, RootType::Other(USER_MEMORY_BASE)]));
    assert!(!wants(&[1, 2], &[0], [RootType::Other(victory_shader::emit::USER_VIEW_BIAS)]));
}

#[test]
fn drop_reasons_are_distinct() {
    let reasons: std::collections::HashSet<_> = MemoryDrop::ALL.iter().map(|d| d.reason()).collect();
    assert_eq!(reasons.len(), MemoryDrop::ALL.len());
}

fn tables(count: u32) -> ViewTables {
    ViewTables::new(Words::owned(ViewTables::bytes(count) / 4), count)
}

#[test]
fn view_tables_hold_each_slot_s_address_and_stride() {
    use victory_shader::emit::VIEW_INTEGER;
    let mut t = tables(3);
    t.set(0, 0x12_3456_7890, 16);
    t.set(2, 0xff_0000_0004, 4 | VIEW_INTEGER);
    assert_eq!(t.get(0), (0x12_3456_7890, 16));
    assert_eq!(t.get(1), (0, 0));
    assert_eq!(t.get(2), (0xff_0000_0004, 4 | VIEW_INTEGER));
    // A slot rewritten with no buffer view reads 0 again.
    t.set(0, 0, 0);
    assert_eq!(t.get(0), (0, 0));
}

#[test]
fn the_clamp_slot_s_entry_and_slots_past_the_heap_stay_zero() {
    let mut t = tables(3);
    // Slot 3 is where shaders clamp view indices (`USER_VIEW_COUNT`).
    t.set(3, 0x1000, 4);
    t.set(SLOT_STRIDES_COUNT + 5, 0x1000, 4);
    assert_eq!(t.get(3), (0, 0));
    assert_eq!(t.get(4), (0, 0));
}

#[test]
fn the_strides_follow_the_addresses_on_a_page_and_run_the_whole_table() {
    assert_eq!(ViewTables::strides_at(0), PAGE as usize);
    assert_eq!(ViewTables::strides_at(8191), PAGE as usize);
    assert_eq!(ViewTables::strides_at(8192), 2 * PAGE as usize);
    // Shaders clamp stride indices to the table's last dword.
    assert_eq!(ViewTables::bytes(3), PAGE as usize + SLOT_STRIDES_COUNT as usize * 8);
    let roots = tables(3).roots(0x5000_0000);
    assert_eq!(roots, TableRoots { addresses: 0x5000_0000, strides: 0x5000_0000 + PAGE, count: 3 });
    assert_eq!(roots.root(SLOT_VIEW_ADDRESSES), Some(0x5000_0000));
    assert_eq!(roots.root(SLOT_STRIDES), Some(0x5000_0000 + PAGE));
    assert_eq!(roots.root(SLOT_MEMORY), None);
}

#[test]
fn min_lod_follows_the_strides_and_is_cleared_on_overwrite() {
    let mut t = tables(2);
    let at = ViewTables::strides_at(2) / 4 + SLOT_STRIDES_COUNT as usize;
    t.set(1, 0x1000, 16);
    t.set_min_lod(0, 1.75);
    t.set_min_lod(2, 1.0);
    assert_eq!(t.words.get(at), 448);
    assert_eq!(t.words.get(at + 2), 0);
    assert_eq!(t.get(1), (0x1000, 16));

    t.set_min_lod(0, 0.0);
    assert_eq!(t.words.get(at), 0);
}

#[test]
fn a_clamped_heap_is_logged_once_and_only_with_the_switch() {
    let clamps = [RootType::Other(USER_VIEW_COUNT)];
    let (first, second) = (std::sync::atomic::AtomicBool::new(false), std::sync::atomic::AtomicBool::new(false));
    assert!(!note_index_clamp(&first, false, 0x1000, 8, clamps));
    assert!(!note_index_clamp(&first, true, 0x1000, 8, [RootType::Other(USER_MEMORY_BASE)]));
    assert!(note_index_clamp(&first, true, 0x1000, 8, clamps));
    assert!(!note_index_clamp(&first, true, 0x1000, 8, clamps));
    assert!(note_index_clamp(&second, true, 0x2000, 8, clamps));
}

#[test]
fn shaders_that_read_slots_by_number_want_the_tables_and_count() {
    let none: [RootType; 0] = [];
    assert!(wants_tables(&[SLOT_STRIDES]));
    assert!(wants_tables(&[SLOT_VIEW_ADDRESSES]));
    assert!(!wants_tables(&[SLOT_MEMORY]));
    assert!(wants_count(&[SLOT_STRIDES], none));
    assert!(wants_count(&[], [RootType::Other(USER_VIEW_COUNT)]));
    assert!(!wants_count(&[SLOT_MEMORY], [RootType::Other(USER_MEMORY_BASE)]));
}

#[test]
fn title_slots_clamp_slot_twins_and_run_never_overlap() {
    for (count, twins) in [(0, 0), (0, 4096), (3, 4096), (1_000_000, 4096), (1_000_000, 0), (7, 1)] {
        let l = HeapLayout::new(count, twins).unwrap();
        let (clamp, tw, run) = (l.clamp(), l.twins(), l.run());
        // Title slots [0, count), then the clamp slot, the twins and the run
        // in that order, each starting where the one before ends.
        assert_eq!(clamp, count);
        assert_eq!(tw.start, clamp + 1);
        assert_eq!(tw.len() as u32, twins);
        assert_eq!(run.start, tw.end);
        assert_eq!(run.len() as u32, RUN_SLOTS);
        let rt = l.rt();
        assert_eq!(rt.start, run.end, "the run's place does not move");
        assert_eq!(rt.len() as u32, RT_SLOTS);
        assert_eq!(l.capacity(), rt.end);
        assert_eq!(l.capacity(), count + 1 + twins + RUN_SLOTS + RT_SLOTS);
        let mut owner = vec![0u8; l.capacity() as usize];
        let regions = [0..count, clamp..clamp + 1, tw, run, rt];
        for (k, r) in regions.into_iter().enumerate() {
            for i in r {
                assert_eq!(owner[i as usize], 0, "slot {i} of {count}+{twins} in two regions");
                owner[i as usize] = k as u8 + 1;
            }
        }
        assert!(owner.iter().all(|&o| o != 0), "every slot belongs to one region");
    }
    // Twin slots give way where slot numbers would end; the clamp slot and
    // the run never do.
    let l = HeapLayout::new(u32::MAX - 1 - RUN_SLOTS - RT_SLOTS - 10, 4096).unwrap();
    assert_eq!(l.twins().len(), 10);
    assert_eq!(l.capacity(), u32::MAX);
    assert!(HeapLayout::new(u32::MAX - RUN_SLOTS, 0).is_none());
}

/// C4: nine ray-tracing slots right after the run, where `USER_RT_BASE`
/// points (`metal_rt_bridge::slot_base`), for any heap.
#[test]
fn rt_slots_follow_the_run() {
    assert_eq!(RT_SLOTS, 9);
    for count in [0, 1, 4096, 1_000_000] {
        let l = HeapLayout::new(count, crate::backend::metal_views::HALF_TWINS).unwrap();
        assert_eq!(l.rt().start, l.run().end);
        assert_eq!(l.rt().len(), 9);
        assert!(l.rt().start > l.clamp() && !l.twins().contains(&l.rt().start));
        assert_eq!(crate::backend::metal_rt_bridge::slot_base(count), Some(l.rt().start));
    }
    assert!(HeapLayout::new(u32::MAX - RUN_SLOTS - RT_SLOTS, 0).is_none());
}

#[test]
fn twins_handed_out_stay_inside_the_twin_slots() {
    use crate::backend::metal_views::HalfTwins;
    let l = HeapLayout::new(100, 3).unwrap();
    let mut twins = HalfTwins::new(l.twins().start, l.twins().len() as u32);
    let given: Vec<u32> = [5, 9, 5, 42].iter().filter_map(|&t| twins.slot(t)).collect();
    assert_eq!(given, [101, 102, 101, 103]);
    assert!(given.iter().all(|s| l.twins().contains(s)));
    assert_eq!(twins.slot(77), None, "none past the capacity");
    // The bias a shader adds reaches the twin from the title slot.
    assert_eq!(9u32.wrapping_add(HalfTwins::bias(9, 102)), 102);
}

#[test]
fn our_root_slots_and_host_words_are_distinct_and_clear_of_upstream() {
    use victory_shader::emit::{
        USER_DISPATCH_THREADS_X, USER_GROUP_BASE, USER_HALF_TWIN, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
    };
    use victory_shader::emit::SLOT_SAMPLER_HEAP;
    let slots = [SLOT_STRIDES, SLOT_MEMORY, SLOT_FAULTS, SLOT_VIEW_ADDRESSES, SLOT_SAMPLER_HEAP];
    // Our host words from before upstream took 0x107..=0x108 (they share
    // 0x100..=0x106 with upstream's by meaning), and the ones added after.
    let shared = [USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_ADDRESS + 1, USER_VIEW_BIAS, USER_GROUP_BASE, USER_DISPATCH_THREADS_X];
    let ours = [
        USER_VIEW_COUNT,
        USER_HALF_TWIN,
        victory_shader::emit::USER_CONST_WINDOW_HEAP,
        victory_shader::emit::USER_CONST_WINDOW_ROWS,
    ];
    let words: Vec<u32> = shared.iter().chain(&ours).copied().collect();
    for (i, a) in slots.iter().enumerate() {
        assert!(slots[i + 1..].iter().all(|b| a != b));
    }
    for (i, a) in words.iter().enumerate() {
        assert!(words[i + 1..].iter().all(|b| a != b), "host word {a:#x} taken twice");
    }
    // MetalVI-upstream takes root slots 248..=255 and host words
    // 0x100..=0x108 (SLOT_PRIM_IBO 252 .. SLOT_DIAG 248, USER_GROUP_COUNT_X/Y
    // 0x107, 0x108).
    assert!(!(248..=255).contains(&SLOT_VIEW_ADDRESSES));
    assert!(!(248..=255).contains(&SLOT_SAMPLER_HEAP));
    for w in ours {
        assert!(!(0x100..=0x108).contains(&w), "host word {w:#x} is upstream's");
    }
    assert!(shared.iter().all(|w| (0x100..=0x106).contains(w)));
    // The marks of programs made from loose pieces (0x200 range) are ours
    // too: distinct, and no host word reads as one.
    use victory_shader::native::{COMPUTE_PIECES, PIXEL_PIECES, VERTEX_BUFFERS};
    let pieces = [VERTEX_BUFFERS, PIXEL_PIECES, COMPUTE_PIECES];
    for (i, a) in pieces.iter().enumerate() {
        assert!(pieces[i + 1..].iter().all(|b| a != b));
        assert_eq!(a >> 8, 2, "a pieces mark outside the 0x200 range");
        assert!(!words.contains(a));
        assert!(!(0x100..=0x108).contains(a));
    }
    assert!(words.iter().all(|w| w >> 8 == 1), "a host word in the pieces range");
}

#[test]
fn our_root_slots_and_host_words_are_distinct_and_clear_of_upstream_in_shader_source() {
    use std::collections::BTreeMap;

    let source = include_str!("../../../victory-shader/src/emit/shader.rs");
    let mut slots = BTreeMap::new();
    let mut words = BTreeMap::new();
    for declaration in source.split("pub const ").skip(1) {
        let (name, rest) = declaration.split_once(':').unwrap();
        let name = name.trim();
        let (kind, rest) = rest.split_once('=').unwrap();
        let entries = match (name, kind.trim()) {
            ("SLOT_STRIDES_COUNT" | "USER_DATA_SPACE", _) => continue,
            (name, "u8") if name.starts_with("SLOT_") => &mut slots,
            (name, "u32") if name.starts_with("USER_") => &mut words,
            _ => continue,
        };
        let literal = rest.split_once(';').unwrap().0.trim().replace('_', "");
        let value = if let Some(hex) = literal.strip_prefix("0x") {
            u32::from_str_radix(hex, 16)
        } else {
            literal.parse()
        }
        .unwrap_or_else(|error| panic!("cannot parse {name} = {literal}: {error}"));
        assert!(
            entries.insert(name, value).is_none(),
            "duplicate ABI declaration {name}"
        );
    }
    assert!(slots.len() >= 4, "parsed too few root slots: {slots:?}");
    assert!(words.len() >= 7, "parsed too few host words: {words:?}");
    words.insert("USER_VIEW_ADDRESS + 1", words["USER_VIEW_ADDRESS"] + 1);

    let shared_slots = [("SLOT_FAULTS", 253), ("SLOT_MEMORY", 254), ("SLOT_STRIDES", 255)];
    // Upstream also reserves 0x105, which VIctory leaves unused.
    let shared_words = [
        ("USER_MEMORY_BASE", 0x100),
        ("USER_VIEW_ADDRESS", 0x101),
        ("USER_VIEW_ADDRESS + 1", 0x102),
        ("USER_VIEW_BIAS", 0x103),
        ("USER_GROUP_BASE", 0x104),
        ("USER_DISPATCH_THREADS_X", 0x106),
    ];
    for (entries, shared, available) in [
        (slots, shared_slots.as_slice(), 0..=247),
        (words, shared_words.as_slice(), 0x109..=0x1ff),
    ] {
        for &(name, expected) in shared {
            assert_eq!(entries.get(name), Some(&expected), "legacy ABI value for {name}");
        }
        let mut owners = BTreeMap::new();
        for (name, value) in entries {
            if let Some(other) = owners.insert(value, name) {
                panic!("{name} and {other} both use ABI value {value:#x}");
            }
            assert!(
                shared.contains(&(name, value)) || available.contains(&value),
                "{name} uses reserved ABI value {value:#x}"
            );
        }
    }
}

#[test]
fn released_low_direct_windows_clear_entries_and_reuse_slots() {
    let at = 0x20000;
    let mut d = directory();
    let mut t = FakeTitle::with(&[(at, at + 2 * PAGE)]);
    t.owned.push((at, at + 2 * PAGE));
    assert_eq!(d.map(&mut t, at), Mapped::New(1));
    let old = d.run(1);
    d.written(1, &old);
    assert!(d.overlaps(at, PAGE));
    assert!(d.overlaps(at + PAGE, 2 * PAGE));
    assert!(!d.overlaps(at - PAGE, PAGE));
    assert!(!d.overlaps(at + 2 * PAGE, PAGE));
    assert!(!d.overlaps(at + PAGE, 0));
    assert_eq!(d.evict(at, 2 * PAGE), vec![(at, 2 * PAGE)]);
    assert!(!d.overlaps(at, 2 * PAGE));
    assert_eq!(d.entry(at / PAGE), (0, 0));
    assert_eq!(d.entry(at / PAGE + 1), (0, 0));
    assert_eq!(d.views(), 0);
    assert_eq!(d.run(1).slots[1], Slot { gpu: SENTINEL, len: 0 });
    assert_eq!(d.map(&mut t, at), Mapped::New(1));
    assert_eq!(t.wraps.len(), 2);
    assert_eq!(d.entry(at / PAGE), (1, 0));
    assert!(d.run(1).generation > old.generation);
}

#[test]
fn retired_alias_window_clears_every_guest_page_that_names_it() {
    let guest = T + W;
    let alias = T + 8 * W;
    let mut d = directory();
    let mut t = FakeTitle::with(&[(alias, alias + W)]);
    t.aliases = vec![(guest, guest + PAGE, alias), (guest + W, guest + W + PAGE, alias)];
    assert_eq!(d.map(&mut t, guest), Mapped::New(1));
    assert_eq!(d.map(&mut t, guest + W), Mapped::Already);
    assert_eq!(d.evict(alias, W), vec![(alias, W)]);
    assert_eq!(d.entry(guest / PAGE), (0, 0));
    assert_eq!(d.entry((guest + W) / PAGE), (0, 0));
    assert_eq!(d.views(), 0);
}
