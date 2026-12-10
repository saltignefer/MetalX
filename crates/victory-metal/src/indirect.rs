//! GPU translation of ExecuteIndirect arguments to Metal and MSC draw records.

use crate::msc::GeometryConfig;

#[path = "indirect/arena.rs"]
mod arena;
#[path = "indirect/batch.rs"]
mod batch;
#[cfg(windows)]
#[path = "indirect/encode.rs"]
mod encode;
pub use batch::SiteStats as IndirectSiteStats;
#[cfg(windows)]
pub use encode::{ClampCounter, IndirectBatch, IndirectCounts, IndirectRecord, IndirectSitePlan, IndirectSource, IndirectTranslator};
#[cfg(windows)]
pub type IndirectArena = arena::Arena<crate::Buffer>;
#[cfg(windows)]
pub type IndirectSubmission<'a> = arena::Submission<'a, crate::Buffer>;

const SOURCE: &str = include_str!("indirect.metal");
const RECORD_BYTES: u64 = 64;
const DRAW_INFO_OFFSET: u64 = 24;
const GRID_OFFSET: u64 = 48;
const THREADS: u64 = 64;
const OPTIONS_BYTES: usize = 68;
const GROUPS_PER_AXIS: u32 = 65_535;
const DISPATCH_GROUPS: u32 = 1 << 24;
/// The most groups in x that an indirect dispatch runs whole; a record that
/// asks for more still runs [`GROUPS_PER_AXIS`]. A garbage record past
/// `WIDE_X` keeps the old bound, and [`DISPATCH_GROUPS`] still bounds the
/// whole grid (port of edsuuu/VI-BR-PORT 84eae35).
const WIDE_X: u32 = 1 << 20;
/// The `count_work` options word: count the work (`clamps[1..=9]`), tag
/// the record as a ray-resolve dispatch's (`clamps[8..=9]`), and as a
/// probed encoder's dispatch (`clamps[10..=12]`, [`tag_particle`]).
const COUNT_WORK: u32 = 1;
const COUNT_WORK_RESOLVE: u32 = 2;
const COUNT_WORK_PARTICLE: u32 = 4;
/// Tags a dispatch record `VICTORY_METAL_DIRECT_INDIRECT_COMPUTE` could
/// dispatch untranslated: when its grid is bounded it counts in
/// `clamps[13]` ([`tag_direct`]), whether work is counted or not.
const COUNT_WORK_DIRECT: u32 = 8;
/// `VICTORY_METAL_MESH_ZERO_AXIS`: a mesh record `(x, 0, 0)` with `x > 0`
/// (either of y, z zero) runs as `(x, 1, 1)`, as a direct `DispatchMeshX`
/// does ([`tag_mesh_zero_axis`]). Off, Metal launches no group for it.
const COUNT_WORK_MESH_ZERO_AXIS: u32 = 16;
/// Bits 16..=23 of `count_work` hold a 1-based head slot (`1..=EMPTY_HEAD_SLOTS`)
/// for `VICTORY_METAL_BARRIER_ACCESS_CENSUS=1` (`empty_by_head`). Zero = off.
const COUNT_WORK_EMPTY_HEAD_SHIFT: u32 = 16;
const COUNT_WORK_EMPTY_HEAD_MASK: u32 = 0xff << COUNT_WORK_EMPTY_HEAD_SHIFT;
pub const EMPTY_HEAD_SLOTS: usize = 128;
/// Byte offset of the `count_work` word in the options.
const COUNT_WORK_OFFSET: usize = 64;

fn mesh_groups(apple_family: u32) -> u32 {
    match apple_family {
        10.. => (1 << 22) - 1,
        9 => (1 << 20) - 1,
        _ => 1024,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct IndirectIndex {
    /// Capacity of the logical index view in elements, excluding window padding.
    pub capacity: u32,
    /// Metal index type: 0 for u16 or 1 for u32.
    pub index_type: u8,
    pub gpu_address: u64,
}

#[derive(Clone, Copy, Debug)]
pub enum IndirectKind {
    Draw,
    DrawIndexed(IndirectIndex),
    Dispatch,
    DrawMesh,
    Rectangles(GeometryConfig),
    IndexedRectangles(GeometryConfig, IndirectIndex),
    /// A console quad list or quad strip, which the host lacks, drawn from a
    /// u32 index list of `capacity` indices made on the CPU (victory-gpu's
    /// `primitive::ListExpansion`): from the whole index view when
    /// `indexed`, else from vertices 0, 1, 2, ... The records keep the
    /// title's layout and come out as indexed records into that list.
    Expanded { capacity: u32, strip: bool, indexed: bool },
}

// Options and record layout are shared with indirect.metal.
struct Layout {
    kind: u32,
    record_words: u32,
    index_capacity: u32,
    object_stride: u32,
    info: [u8; 24],
}

impl Layout {
    fn new(kind: IndirectKind) -> Option<Self> {
        if let IndirectKind::Expanded { capacity, strip, indexed } = kind {
            return Some(Self {
                kind: 6 + u32::from(strip) + 2 * u32::from(!indexed),
                record_words: if indexed { 5 } else { 4 },
                index_capacity: capacity,
                object_stride: 0,
                info: [0; 24],
            });
        }
        let (kind, record_words, index, geometry) = match kind {
            IndirectKind::Draw => (0, 4, None, None),
            IndirectKind::DrawIndexed(index) => (1, 5, Some(index), None),
            IndirectKind::Dispatch => (2, 3, None, None),
            IndirectKind::DrawMesh => (3, 3, None, None),
            IndirectKind::Rectangles(config) => (4, 4, None, Some(config)),
            IndirectKind::IndexedRectangles(config, index) => (5, 5, Some(index), Some(config)),
            IndirectKind::Expanded { .. } => unreachable!("handled above"),
        };
        if index.is_some_and(|i| i.index_type > 1 || i.gpu_address == 0) {
            return None;
        }
        let (index_type, address, index_capacity) = index.map_or((0, 0, 0), |i| {
            (u16::from(i.index_type) + 1, i.gpu_address, i.capacity)
        });
        let (object_stride, info) = if let Some(config) = geometry {
            let stride = config.object_vertex_stride()?;
            (stride, config.draw_info(stride, index_type, address))
        } else {
            (0, [0; 24])
        };
        Some(Self {
            kind,
            record_words,
            index_capacity,
            object_stride,
            info,
        })
    }

    fn input_bytes(&self, stride: u32, count: u32) -> Option<u64> {
        let record_bytes = self.record_words * 4;
        (stride >= record_bytes && stride.is_multiple_of(4)).then(|| {
            u64::from(count.saturating_sub(1)) * u64::from(stride) + u64::from(record_bytes)
        })
    }

    /// `wide_x`: [`WIDE_X`], used by dispatch records only.
    /// `count_work`: gates the `clamps[1..=5]` work-count atomics in `indirect.metal`
    /// (`clamps[0]` clamp tracking stays always-on).
    fn options(&self, stride: u32, count: u32, has_count: bool, max_mesh_groups: u32, wide_x: u32, count_work: bool) -> [u8; OPTIONS_BYTES] {
        let words = [
            self.kind,
            self.record_words,
            stride / 4,
            count,
            u32::from(has_count),
            self.index_capacity,
            self.object_stride,
        ];
        let mut bytes = [0; OPTIONS_BYTES];
        for (out, value) in bytes.chunks_exact_mut(4).zip(words) {
            out.copy_from_slice(&value.to_le_bytes());
        }
        bytes[28..52].copy_from_slice(&self.info);
        let max_groups = match self.kind {
            2 => DISPATCH_GROUPS,
            3 => max_mesh_groups,
            _ => 0,
        };
        // (Mesh grids keep every axis to the per-axis bound.)
        let wide_x = if self.kind == 2 { wide_x.max(GROUPS_PER_AXIS) } else { GROUPS_PER_AXIS };
        bytes[52..56].copy_from_slice(&GROUPS_PER_AXIS.to_le_bytes());
        bytes[56..60].copy_from_slice(&max_groups.to_le_bytes());
        bytes[60..64].copy_from_slice(&wide_x.to_le_bytes());
        let count_work = if count_work { COUNT_WORK } else { 0 };
        bytes[COUNT_WORK_OFFSET..COUNT_WORK_OFFSET + 4].copy_from_slice(&count_work.to_le_bytes());
        bytes
    }
}

/// Tags a counted dispatch's options as a ray-resolve dispatch's: its
/// records count in `clamps[8..=9]` instead of `clamps[6..=7]`. Options
/// that count nothing, or are no dispatch's, stay as they are.
#[cfg_attr(not(windows), allow(dead_code))]
fn tag_ray_resolve(options: &mut [u8; OPTIONS_BYTES]) {
    tag_dispatch(options, COUNT_WORK_RESOLVE);
}

/// Tags a counted dispatch's options as a probed encoder's
/// (`VICTORY_METAL_PARTICLE_EMPTY_PROBE`): its records count again in
/// `clamps[10..=11]` by emptiness (non-empty, empty) and the groups of the
/// non-empty ones in `clamps[12]`. Options that count nothing, or are no
/// dispatch's, stay as they are.
#[cfg_attr(not(windows), allow(dead_code))]
fn tag_particle(options: &mut [u8; OPTIONS_BYTES]) {
    tag_dispatch(options, COUNT_WORK_PARTICLE);
}

/// Tags a dispatch's options as one the direct path could take
/// ([`COUNT_WORK_DIRECT`]). Options of other kinds stay as they are.
#[cfg_attr(not(windows), allow(dead_code))]
fn tag_direct(options: &mut [u8; OPTIONS_BYTES]) {
    let word = |at: usize| u32::from_le_bytes(options[at..at + 4].try_into().expect("4 bytes"));
    if word(0) == 2 {
        let count_work = word(COUNT_WORK_OFFSET) | COUNT_WORK_DIRECT;
        options[COUNT_WORK_OFFSET..COUNT_WORK_OFFSET + 4].copy_from_slice(&count_work.to_le_bytes());
    }
}

/// Tags a mesh draw's options to run its zero-axis records one-dimensional
/// ([`COUNT_WORK_MESH_ZERO_AXIS`]). Options of other kinds stay as they are.
#[cfg_attr(not(windows), allow(dead_code))]
fn tag_mesh_zero_axis(options: &mut [u8; OPTIONS_BYTES]) {
    let word = |at: usize| u32::from_le_bytes(options[at..at + 4].try_into().expect("4 bytes"));
    if word(0) == 3 {
        let count_work = word(COUNT_WORK_OFFSET) | COUNT_WORK_MESH_ZERO_AXIS;
        options[COUNT_WORK_OFFSET..COUNT_WORK_OFFSET + 4].copy_from_slice(&count_work.to_le_bytes());
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn tag_empty_head(options: &mut [u8; OPTIONS_BYTES], slot: u8) {
    if usize::from(slot) >= EMPTY_HEAD_SLOTS {
        return;
    }
    let word = |at: usize| u32::from_le_bytes(options[at..at + 4].try_into().expect("4 bytes"));
    let count_work = word(COUNT_WORK_OFFSET);
    if word(0) == 2 && count_work & COUNT_WORK != 0 {
        let tagged = (count_work & !COUNT_WORK_EMPTY_HEAD_MASK) | ((u32::from(slot) + 1) << COUNT_WORK_EMPTY_HEAD_SHIFT);
        options[COUNT_WORK_OFFSET..COUNT_WORK_OFFSET + 4].copy_from_slice(&tagged.to_le_bytes());
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn tag_dispatch(options: &mut [u8; OPTIONS_BYTES], bit: u32) {
    fn word(options: &[u8; OPTIONS_BYTES], at: usize) -> u32 {
        u32::from_le_bytes(options[at..at + 4].try_into().expect("4 bytes"))
    }
    let count_work = word(options, COUNT_WORK_OFFSET);
    if word(options, 0) == 2 && count_work & COUNT_WORK != 0 {
        options[COUNT_WORK_OFFSET..COUNT_WORK_OFFSET + 4].copy_from_slice(&(count_work | bit).to_le_bytes());
    }
}

fn groups(count: u32) -> [u64; 3] {
    [u64::from(count).div_ceil(THREADS), 1, 1]
}

fn record_offsets(base: u64, index: u32) -> (u64, u64, u64) {
    let args = base + u64::from(index) * RECORD_BYTES;
    (args, args + DRAW_INFO_OFFSET, args + GRID_OFFSET)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draw_and_indexed_argument_windows_and_dispatch_grid() {
        let vertex = Layout::new(IndirectKind::Draw).unwrap();
        let index = IndirectIndex {
            capacity: 73,
            index_type: 0,
            gpu_address: 0x1234,
        };
        let indexed = Layout::new(IndirectKind::DrawIndexed(index)).unwrap();
        assert_eq!(vertex.input_bytes(16, 2), Some(32));
        assert_eq!(indexed.input_bytes(16, 2), None);
        assert_eq!(indexed.input_bytes(24, 4), Some(92));
        assert_eq!(indexed.input_bytes(21, 1), None);
        assert_eq!(
            indexed.options(24, 4, true, 1024, WIDE_X, false)[..28],
            [1u32, 5, 6, 4, 1, 73, 0].map(u32::to_le_bytes).concat()
        );
        assert_eq!(groups(1), [1, 1, 1]);
        assert_eq!(groups(65), [2, 1, 1]);
        assert_eq!(record_offsets(0, 2), (128, 152, 176));
        assert_eq!(record_offsets(256, 2), (384, 408, 432));
    }

    #[test]
    fn rectangle_translation_uses_the_same_draw_info_as_direct() {
        let config = GeometryConfig {
            vertex_output_size: 256,
            max_input_primitives: 32,
            max_payload_size: 16384,
        };
        let index = IndirectIndex {
            capacity: 320,
            index_type: 1,
            gpu_address: 0x4321_1234,
        };
        let vertex = Layout::new(IndirectKind::Rectangles(config)).unwrap();
        let indexed = Layout::new(IndirectKind::IndexedRectangles(config, index)).unwrap();
        let direct = config.draw(129, 3, 6, 2, None).unwrap();
        let direct_indexed = config
            .draw(129, 3, 6, 2, Some((1, index.gpu_address, -5)))
            .unwrap();
        assert_eq!(vertex.options(16, 2, false, 1024, WIDE_X, false)[28..52], direct.info);
        let options = indexed.options(24, 2, true, 1024, WIDE_X, true);
        assert_eq!(
            options[..28],
            [5u32, 5, 6, 2, 1, 320, 63].map(u32::to_le_bytes).concat()
        );
        assert_eq!(options[28..52], direct_indexed.info);
        assert_eq!(direct_indexed.groups, [3, 3, 1]);
        assert_eq!(direct_indexed.object_threads, [63, 1, 1]);
        assert_eq!(direct_indexed.mesh_threads, [32, 1, 1]);
    }

    #[test]
    fn compute_and_mesh_have_counted_three_word_records_with_grid_limits() {
        let dispatch = Layout::new(IndirectKind::Dispatch).unwrap();
        let mesh = Layout::new(IndirectKind::DrawMesh).unwrap();
        for (layout, kind, total, wide) in [(dispatch, 2u32, 1 << 24, WIDE_X), (mesh, 3, 1024, 65535)] {
            assert_eq!(layout.input_bytes(16, 65), Some(1036));
            assert_eq!(layout.input_bytes(8, 1), None);
            let options = layout.options(16, 65, true, 1024, WIDE_X, true);
            assert_eq!(&options[..20], [kind, 3, 4, 65, 1].map(u32::to_le_bytes).concat());
            assert_eq!(&options[52..68], [65535u32, total, wide, 1].map(u32::to_le_bytes).concat());
            let off = layout.options(12, 1, false, 1024, WIDE_X, false);
            assert_eq!(&off[16..20], &[0; 4]);
            assert_eq!(&off[64..68], &[0; 4]);
        }
    }

    #[test]
    fn mesh_ceiling_matches_apple_gpu_family() {
        assert_eq!(mesh_groups(7), 1024);
        assert_eq!(mesh_groups(8), 1024);
        assert_eq!(mesh_groups(9), 1_048_575);
        assert_eq!(mesh_groups(10), 4_194_303);
        assert_eq!(mesh_groups(11), 4_194_303);
    }

    // CPU reference for the grid words written by translate_indirect.
    fn grid_record(
        options: &[u8; OPTIONS_BYTES],
        count_buffer: u32,
        record: u32,
        read_grid: impl FnOnce() -> [u32; 3],
    ) -> ([u32; 3], bool) {
        let word = |offset| u32::from_le_bytes(options[offset..offset + 4].try_into().unwrap());
        let mut active = word(12);
        if word(16) != 0 {
            active = active.min(count_buffer);
        }
        if record >= active {
            return ([0; 3], false);
        }
        let original = read_grid();
        let mut grid = original.map(|axis| axis.min(word(52)));
        if original[0] <= word(60) {
            grid[0] = original[0];
        }
        if !grid.contains(&0) {
            let mut remaining = word(56);
            for axis in &mut grid {
                *axis = (*axis).min(remaining);
                remaining /= *axis;
            }
        }
        let changed = grid != original;
        if changed && grid.contains(&0) {
            grid = [0; 3];
        }
        (grid, changed)
    }

    #[test]
    fn inactive_grid_records_are_zero_without_reading_the_source_or_charging_clamps() {
        for kind in [IndirectKind::Dispatch, IndirectKind::DrawMesh] {
            let layout = Layout::new(kind).unwrap();
            let options = layout.options(16, 65, true, mesh_groups(9), WIDE_X, false);
            assert_eq!(grid_record(&options, 0, 0, || unreachable!()), ([0; 3], false));
            assert_eq!(grid_record(&options, 1, 1, || unreachable!()), ([0; 3], false));
            assert_eq!(grid_record(&options, u32::MAX, 65, || unreachable!()), ([0; 3], false));
            assert_eq!(grid_record(&options, u32::MAX, 64, || [8, 16, 2]), ([8, 16, 2], false));
            let options = layout.options(16, 65, false, mesh_groups(9), WIDE_X, false);
            assert_eq!(grid_record(&options, 0, 64, || [8, 16, 2]), ([8, 16, 2], false));
        }
    }

    #[test]
    fn dispatch_grid_preserves_valid_work_and_bounds_extreme_axes_without_overflow() {
        let options = Layout::new(IndirectKind::Dispatch).unwrap().options(12, 1, false, mesh_groups(9), WIDE_X, false);
        for (asked, expected) in [
            ([65535, 16, 1], ([65535, 16, 1], false)),
            ([1024, 1024, 1], ([1024, 1024, 1], false)),
            ([2048, 1024, 1], ([2048, 1024, 1], false)),
            ([4096, 4096, 1], ([4096, 4096, 1], false)),
            ([4096, 4096, 2], ([4096, 4096, 1], true)),
            ([u32::MAX; 3], ([65535, 256, 1], true)),
            ([1, u32::MAX, 1], ([1, 65535, 1], true)),
            ([1, 1, 4_157_236_911], ([1, 1, 65535], true)),
            ([10, 0, 4_157_236_911], ([0, 0, 0], true)),
            ([10, 0, 1], ([10, 0, 1], false)),
        ] {
            assert_eq!(grid_record(&options, 0, 0, || asked), expected, "{asked:?}");
        }
    }

    /// Tile lists of more than 65,535 groups in x run whole; y and z, a
    /// garbage x, and the whole grid keep their bounds; the switch restores
    /// the per-axis bound.
    #[test]
    fn wide_dispatches_run_whole_in_x() {
        assert_eq!(WIDE_X, 1 << 20);
        assert_eq!(GROUPS_PER_AXIS, 65_535);
        let dispatch = Layout::new(IndirectKind::Dispatch).unwrap();
        let wide = dispatch.options(12, 1, false, mesh_groups(9), WIDE_X, false);
        for (asked, expected) in [
            ([67_440, 1, 1], ([67_440, 1, 1], false)),
            ([115_200, 1, 1], ([115_200, 1, 1], false)),
            ([1 << 20, 16, 1], ([1 << 20, 16, 1], false)),
            ([1 << 20, 17, 1], ([1 << 20, 16, 1], true)),
            ([(1 << 20) + 1, 1, 1], ([65_535, 1, 1], true)),
            ([u32::MAX, 1, 1], ([65_535, 1, 1], true)),
            ([4, 67_440, 1], ([4, 65_535, 1], true)),
            ([115_200, 1, 4_157_236_911], ([115_200, 1, 145], true)),
        ] {
            assert_eq!(grid_record(&wide, 0, 0, || asked), expected, "{asked:?}");
        }
        let narrow = dispatch.options(12, 1, false, mesh_groups(9), GROUPS_PER_AXIS, false);
        assert_eq!(grid_record(&narrow, 0, 0, || [115_200, 1, 1]), ([65_535, 1, 1], true));
        // A mesh grid's x keeps the per-axis bound.
        let mesh = Layout::new(IndirectKind::DrawMesh).unwrap().options(12, 1, false, mesh_groups(10), WIDE_X, false);
        assert_eq!(grid_record(&mesh, 0, 0, || [115_200, 1, 1]), ([65_535, 1, 1], true));
    }

    #[test]
    fn mesh_grid_bounds_the_product_for_each_hardware_family() {
        let mesh = Layout::new(IndirectKind::DrawMesh).unwrap();
        let older = mesh.options(12, 1, false, mesh_groups(8), WIDE_X, false);
        let newer = mesh.options(12, 1, false, mesh_groups(9), WIDE_X, false);
        let asked = [32, 32, 32];
        assert_eq!(grid_record(&older, 0, 0, || asked), ([32, 32, 1], true));
        assert_eq!(grid_record(&newer, 0, 0, || asked), (asked, false));
        assert_eq!(grid_record(&newer, 0, 0, || [65535, 65535, 65535]), ([65535, 16, 1], true));
    }

    /// CPU mirror of the `clamps[0..6]` atomics in `indirect.metal`:
    /// `clamps[0]` stays always-on for clamped grids, while `clamps[1..=5]`
    /// run only when `opts.count_work & 1`.
    fn clamp_atomics(options: &[u8; OPTIONS_BYTES], args: [u32; 4], live: bool) -> [u32; 6] {
        let word = |offset| u32::from_le_bytes(options[offset..offset + 4].try_into().unwrap());
        let (kind, count_work) = (word(0), word(64));
        let mut clamps = [0u32; 6];
        let mut out = args;
        if live && (kind == 2 || kind == 3) {
            let (grid, clamped) = grid_record(options, 1, 0, || [args[0], args[1], args[2]]);
            if clamped {
                clamps[0] += 1;
            }
            out[..3].copy_from_slice(&grid);
        }
        if count_work & COUNT_WORK != 0 && live {
            if kind == 2 || kind == 3 {
                let work = out[0].wrapping_mul(out[1]).wrapping_mul(out[2]);
                if work != 0 {
                    if kind == 3 {
                        clamps[1] += 1;
                        clamps[2] += work;
                    } else {
                        clamps[3] += work;
                    }
                }
            } else if out[0] != 0 && out[1] != 0 {
                clamps[4] += 1;
                clamps[5] += out[1];
            }
        }
        clamps
    }

    /// CPU mirror of the `clamps[6..=9]` dispatch record atomics in
    /// `indirect.metal`: one count per record of a counted dispatch, by
    /// whether its bounded grid launches a group and by the resolve tag.
    fn dispatch_record_atomics(options: &[u8; OPTIONS_BYTES], count_buffer: u32, record: u32, asked: [u32; 3]) -> [u32; 4] {
        let word = |offset| u32::from_le_bytes(options[offset..offset + 4].try_into().unwrap());
        let (kind, count_work) = (word(0), word(COUNT_WORK_OFFSET));
        let mut counts = [0; 4];
        if count_work & COUNT_WORK != 0 && kind == 2 {
            let (grid, _) = grid_record(options, count_buffer, record, || asked);
            let empty = grid.contains(&0);
            let at = if count_work & COUNT_WORK_RESOLVE != 0 { 2 } else { 0 };
            counts[at + usize::from(empty)] += 1;
        }
        counts
    }

    #[test]
    fn dispatch_records_count_empty_grids_apart_and_resolve_by_tag() {
        let dispatch = Layout::new(IndirectKind::Dispatch).unwrap();
        let counted = dispatch.options(12, 2, true, mesh_groups(9), WIDE_X, true);
        // Live with work, live with an empty axis, past the count.
        assert_eq!(dispatch_record_atomics(&counted, 2, 0, [4, 2, 1]), [1, 0, 0, 0]);
        assert_eq!(dispatch_record_atomics(&counted, 2, 1, [4, 0, 1]), [0, 1, 0, 0]);
        assert_eq!(dispatch_record_atomics(&counted, 1, 1, [4, 2, 1]), [0, 1, 0, 0]);
        let mut resolve = counted;
        tag_ray_resolve(&mut resolve);
        assert_eq!(&resolve[COUNT_WORK_OFFSET..], (COUNT_WORK | COUNT_WORK_RESOLVE).to_le_bytes());
        assert_eq!(resolve[..COUNT_WORK_OFFSET], counted[..COUNT_WORK_OFFSET]);
        assert_eq!(dispatch_record_atomics(&resolve, 2, 0, [4, 2, 1]), [0, 0, 1, 0]);
        assert_eq!(dispatch_record_atomics(&resolve, 0, 0, [4, 2, 1]), [0, 0, 0, 1]);
        // Nothing counted: the tag stays off and no record counts.
        let quiet = dispatch.options(12, 2, true, mesh_groups(9), WIDE_X, false);
        let mut tagged = quiet;
        tag_ray_resolve(&mut tagged);
        assert_eq!(tagged, quiet);
        assert_eq!(dispatch_record_atomics(&quiet, 2, 0, [4, 2, 1]), [0; 4]);
        // Only dispatches take the tag.
        let mesh = Layout::new(IndirectKind::DrawMesh).unwrap().options(12, 1, false, mesh_groups(9), WIDE_X, true);
        let mut mesh_tagged = mesh;
        tag_ray_resolve(&mut mesh_tagged);
        assert_eq!(mesh_tagged, mesh);
        // The kernel source counts at these words under the same gates.
        let gate_at = SOURCE.find("if ((opts.count_work & 1u) != 0u && opts.kind == 2u)").expect("dispatch record gate");
        let tail = &SOURCE[gate_at..];
        assert!(tail.contains("(opts.count_work & 2u) != 0u ? 8u : 6u"));
        assert!(tail.contains("atomic_fetch_add_explicit(clamps + at, 1u"));
        assert!(gate_at < SOURCE.find("dst[id] = result;").unwrap());
    }

    /// CPU mirror of the `clamps[14..=15]` ray-resolve atomics in
    /// `indirect.metal`: the groups of non-empty resolve records and the
    /// resolve records whose grid was bounded.
    fn resolve_atomics(options: &[u8; OPTIONS_BYTES], count_buffer: u32, record: u32, asked: [u32; 3]) -> [u32; 2] {
        let word = |offset| u32::from_le_bytes(options[offset..offset + 4].try_into().unwrap());
        let (kind, count_work) = (word(0), word(COUNT_WORK_OFFSET));
        let mut counts = [0; 2];
        if count_work & COUNT_WORK != 0 && kind == 2 && count_work & COUNT_WORK_RESOLVE != 0 {
            let (grid, clamped) = grid_record(options, count_buffer, record, || asked);
            if !grid.contains(&0) {
                counts[0] += grid[0] * grid[1] * grid[2];
            }
            counts[1] += u32::from(clamped);
        }
        counts
    }

    #[test]
    fn resolve_records_count_their_groups_and_clamps() {
        let dispatch = Layout::new(IndirectKind::Dispatch).unwrap();
        let counted = dispatch.options(12, 2, true, mesh_groups(9), WIDE_X, true);
        // Untagged: nothing in the resolve words.
        assert_eq!(resolve_atomics(&counted, 2, 0, [4, 2, 1]), [0, 0]);
        let mut resolve = counted;
        tag_ray_resolve(&mut resolve);
        assert_eq!(resolve_atomics(&resolve, 2, 0, [4, 2, 1]), [8, 0]);
        assert_eq!(resolve_atomics(&resolve, 2, 1, [4, 0, 1]), [0, 0]);
        assert_eq!(resolve_atomics(&resolve, 1, 1, [4, 2, 1]), [0, 0]);
        // A grid past the per-axis bound is clamped and launches its bounded groups.
        let (bounded, clamped) = grid_record(&resolve, 2, 0, || [1, GROUPS_PER_AXIS + 1, 1]);
        assert!(clamped);
        assert_eq!(resolve_atomics(&resolve, 2, 0, [1, GROUPS_PER_AXIS + 1, 1]), [bounded.iter().product(), 1]);
        // The kernel source counts at these words inside the dispatch record gate.
        let gate_at = SOURCE.find("if ((opts.count_work & 1u) != 0u && opts.kind == 2u)").expect("dispatch record gate");
        let tail = &SOURCE[gate_at..SOURCE.find("dst[id] = result;").unwrap()];
        assert!(tail.contains("if ((opts.count_work & 2u) != 0u) {"));
        assert!(tail.contains("if (!empty) atomic_fetch_add_explicit(clamps + 14,"));
        assert!(tail.contains("if (clamped) atomic_fetch_add_explicit(clamps + 15, 1u"));
        let set_at = SOURCE.find("clamped = true;").expect("clamped flag");
        assert!(set_at < SOURCE.find("atomic_fetch_add_explicit(clamps, 1u").unwrap());
    }

    /// CPU mirror of the `clamps[10..=12]` probed dispatch atomics in
    /// `indirect.metal`: non-empty and empty records, and the groups of
    /// the non-empty ones, under the particle tag.
    fn particle_atomics(options: &[u8; OPTIONS_BYTES], count_buffer: u32, record: u32, asked: [u32; 3]) -> [u32; 3] {
        let word = |offset| u32::from_le_bytes(options[offset..offset + 4].try_into().unwrap());
        let (kind, count_work) = (word(0), word(COUNT_WORK_OFFSET));
        let mut counts = [0; 3];
        if count_work & COUNT_WORK != 0 && kind == 2 && count_work & COUNT_WORK_PARTICLE != 0 {
            let (grid, _) = grid_record(options, count_buffer, record, || asked);
            if grid.contains(&0) {
                counts[1] += 1;
            } else {
                counts[0] += 1;
                counts[2] += grid[0] * grid[1] * grid[2];
            }
        }
        counts
    }

    #[test]
    fn particle_tag_counts_probed_records_by_emptiness_and_groups() {
        let dispatch = Layout::new(IndirectKind::Dispatch).unwrap();
        let counted = dispatch.options(12, 2, true, mesh_groups(9), WIDE_X, true);
        // Untagged: nothing in the probe words.
        assert_eq!(particle_atomics(&counted, 2, 0, [4, 2, 1]), [0; 3]);
        let mut tagged = counted;
        tag_particle(&mut tagged);
        assert_eq!(&tagged[COUNT_WORK_OFFSET..], (COUNT_WORK | COUNT_WORK_PARTICLE).to_le_bytes());
        assert_eq!(tagged[..COUNT_WORK_OFFSET], counted[..COUNT_WORK_OFFSET]);
        // Live with work, live empty, past the count.
        assert_eq!(particle_atomics(&tagged, 2, 0, [4, 2, 1]), [1, 0, 8]);
        assert_eq!(particle_atomics(&tagged, 2, 1, [4, 0, 1]), [0, 1, 0]);
        assert_eq!(particle_atomics(&tagged, 1, 1, [4, 2, 1]), [0, 1, 0]);
        // The general dispatch words still count it as before.
        assert_eq!(dispatch_record_atomics(&tagged, 2, 0, [4, 2, 1]), [1, 0, 0, 0]);
        // Both tags combine: a probed ray-resolve dispatch.
        let mut both = tagged;
        tag_ray_resolve(&mut both);
        assert_eq!(&both[COUNT_WORK_OFFSET..], (COUNT_WORK | COUNT_WORK_RESOLVE | COUNT_WORK_PARTICLE).to_le_bytes());
        // Nothing counted, or no dispatch: the tag stays off.
        let quiet = dispatch.options(12, 2, true, mesh_groups(9), WIDE_X, false);
        let mut quiet_tagged = quiet;
        tag_particle(&mut quiet_tagged);
        assert_eq!(quiet_tagged, quiet);
        let mesh = Layout::new(IndirectKind::DrawMesh).unwrap().options(12, 1, false, mesh_groups(9), WIDE_X, true);
        let mut mesh_tagged = mesh;
        tag_particle(&mut mesh_tagged);
        assert_eq!(mesh_tagged, mesh);
        // The kernel source counts at these words inside the dispatch record gate.
        let gate_at = SOURCE.find("if ((opts.count_work & 1u) != 0u && opts.kind == 2u)").expect("dispatch record gate");
        let tail = &SOURCE[gate_at..SOURCE.find("dst[id] = result;").unwrap()];
        assert!(tail.contains("if ((opts.count_work & 4u) != 0u)"));
        assert!(tail.contains("clamps + (empty ? 11u : 10u)"));
        assert!(tail.contains("if (!empty) atomic_fetch_add_explicit(clamps + 12,"));
    }

    #[test]
    fn work_count_atomics_are_gated_on_count_work_while_clamps_stay_always_on() {
        let mesh = Layout::new(IndirectKind::DrawMesh).unwrap();
        let dispatch = Layout::new(IndirectKind::Dispatch).unwrap();
        let draw = Layout::new(IndirectKind::Draw).unwrap();

        // Off: clamps[1..=5] stay zero, while clamps[0] still increments on clamped grids.
        let mesh_off = mesh.options(12, 1, false, mesh_groups(8), WIDE_X, false);
        assert_eq!(u32::from_le_bytes(mesh_off[64..68].try_into().unwrap()), 0);
        assert_eq!(clamp_atomics(&mesh_off, [32, 32, 32, 0], true), [1, 0, 0, 0, 0, 0]);
        let draw_off = draw.options(16, 1, false, mesh_groups(9), WIDE_X, false);
        assert_eq!(clamp_atomics(&draw_off, [36, 7, 0, 0], true), [0, 0, 0, 0, 0, 0]);

        // On: clamps[1..=5] count mesh/dispatch/draw work AND clamps[0] counts clamps.
        let mesh_on = mesh.options(12, 1, false, mesh_groups(8), WIDE_X, true);
        assert_eq!(u32::from_le_bytes(mesh_on[64..68].try_into().unwrap()), 1);
        assert_eq!(clamp_atomics(&mesh_on, [32, 32, 32, 0], true), [1, 1, 1024, 0, 0, 0]);
        let dispatch_on = dispatch.options(12, 1, false, mesh_groups(9), WIDE_X, true);
        assert_eq!(clamp_atomics(&dispatch_on, [4, 5, 2, 0], true), [0, 0, 0, 40, 0, 0]);
        let draw_on = draw.options(16, 1, false, mesh_groups(9), WIDE_X, true);
        assert_eq!(clamp_atomics(&draw_on, [36, 7, 0, 0], true), [0, 0, 0, 0, 1, 7]);

        // Kernel source gates work-count atomics on opts.count_work and keeps clamps[0] outside.
        assert!(SOURCE.contains("uint max_axis, max_groups, wide_x, count_work;"));
        let gate_at = SOURCE.find("if ((opts.count_work & 1u) != 0u && id < live)").expect("count_work gate");
        let clamp_at = SOURCE.find("atomic_fetch_add_explicit(clamps, 1u").expect("clamps[0] atomic");
        assert!(clamp_at < gate_at, "clamps[0] must stay outside count_work");
        for slot in ["clamps + 1", "clamps + (opts.kind == 3u ? 2u : 3u)", "clamps + 4", "clamps + 5"] {
            assert!(SOURCE[gate_at..].contains(slot), "{slot} must sit under count_work gate");
        }
    }

    /// The direct tag counts a bounded record in `clamps[13]` alone: it
    /// leaves the work counters off, and only dispatch options take it.
    #[test]
    fn direct_tag_counts_bounded_dispatch_records_apart() {
        let dispatch = Layout::new(IndirectKind::Dispatch).unwrap();
        let quiet = dispatch.options(12, 1, false, mesh_groups(9), WIDE_X, false);
        let mut tagged = quiet;
        tag_direct(&mut tagged);
        assert_eq!(&tagged[COUNT_WORK_OFFSET..], COUNT_WORK_DIRECT.to_le_bytes());
        assert_eq!(tagged[..COUNT_WORK_OFFSET], quiet[..COUNT_WORK_OFFSET]);
        // Work counting stays off for a record tagged only for the direct path.
        assert_eq!(clamp_atomics(&tagged, [4, 2, 1, 0], true), [0; 6]);
        assert_eq!(dispatch_record_atomics(&tagged, 1, 0, [4, 2, 1]), [0; 4]);
        let counted = dispatch.options(12, 1, false, mesh_groups(9), WIDE_X, true);
        let mut both = counted;
        tag_direct(&mut both);
        assert_eq!(&both[COUNT_WORK_OFFSET..], (COUNT_WORK | COUNT_WORK_DIRECT).to_le_bytes());
        let mesh = Layout::new(IndirectKind::DrawMesh).unwrap().options(12, 1, false, mesh_groups(9), WIDE_X, true);
        let mut untouched = mesh;
        tag_direct(&mut untouched);
        assert_eq!(untouched, mesh);
        // The kernel counts it inside the clamp branch, after `clamps[0]`.
        let clamp_at = SOURCE.find("atomic_fetch_add_explicit(clamps, 1u").expect("clamps[0] atomic");
        let direct_at = SOURCE.find("if ((opts.count_work & 8u) != 0u) atomic_fetch_add_explicit(clamps + 13, 1u").expect("direct atomic");
        assert!(clamp_at < direct_at && direct_at < SOURCE.find("for (uint axis = 0; axis < 3; ++axis) result.args[axis]").unwrap());
    }

    /// CPU mirror of E1's mesh record census in `indirect.metal`: the record
    /// after `VICTORY_METAL_MESH_ZERO_AXIS` (before the grid bound) and
    /// `clamps[18..=19]`, from the record as the title wrote it.
    fn mesh_axes(options: &[u8; OPTIONS_BYTES], asked: [u32; 3]) -> ([u32; 3], [u32; 2]) {
        let word = |offset| u32::from_le_bytes(options[offset..offset + 4].try_into().unwrap());
        let (kind, count_work) = (word(0), word(COUNT_WORK_OFFSET));
        let mut counts = [0; 2];
        let mut out = asked;
        if kind == 3 {
            let zero_axis = asked[0] > 0 && (asked[1] == 0 || asked[2] == 0);
            if count_work & COUNT_WORK != 0 {
                counts[0] += u32::from(zero_axis);
                counts[1] += u32::from(asked[1] > 1 || asked[2] > 1);
            }
            if zero_axis && count_work & COUNT_WORK_MESH_ZERO_AXIS != 0 {
                out[1] = out[1].max(1);
                out[2] = out[2].max(1);
            }
        }
        (out, counts)
    }

    /// The whole mesh record: the census and switch, then the grid bound.
    fn mesh_record(options: &[u8; OPTIONS_BYTES], asked: [u32; 3]) -> ([u32; 3], [u32; 2], bool) {
        let (args, counts) = mesh_axes(options, asked);
        let (grid, clamped) = grid_record(options, 1, 0, || args);
        (grid, counts, clamped)
    }

    #[test]
    fn mesh_records_with_a_zero_axis_are_counted_and_run_one_dimensional_only_when_switched() {
        let mesh = Layout::new(IndirectKind::DrawMesh).unwrap();
        let counted = mesh.options(12, 1, false, mesh_groups(9), WIDE_X, true);
        // Off (the default): the records launch what they did before; only the census moves.
        for (asked, grid, counts) in [
            ([5, 0, 0], [5, 0, 0], [1, 0]),
            ([5, 1, 1], [5, 1, 1], [0, 0]),
            ([5, 2, 1], [5, 2, 1], [0, 1]),
            ([0, 0, 0], [0, 0, 0], [0, 0]),
            ([5, 0, 3], [5, 0, 3], [1, 1]),
            ([0, 2, 2], [0, 2, 2], [0, 1]),
        ] {
            assert_eq!(mesh_record(&counted, asked), (grid, counts, false), "{asked:?}");
        }
        let quiet = mesh.options(12, 1, false, mesh_groups(9), WIDE_X, false);
        assert_eq!(mesh_record(&quiet, [5, 0, 0]), ([5, 0, 0], [0, 0], false));
        // On: (x, 0, 0) runs as (min(x, axis), 1, 1), counted from what the title wrote.
        let mut switched = counted;
        tag_mesh_zero_axis(&mut switched);
        assert_eq!(&switched[COUNT_WORK_OFFSET..], (COUNT_WORK | COUNT_WORK_MESH_ZERO_AXIS).to_le_bytes());
        assert_eq!(switched[..COUNT_WORK_OFFSET], counted[..COUNT_WORK_OFFSET]);
        for (asked, grid, counts, clamped) in [
            ([5, 0, 0], [5, 1, 1], [1, 0], false),
            ([5, 1, 1], [5, 1, 1], [0, 0], false),
            ([5, 2, 1], [5, 2, 1], [0, 1], false),
            ([0, 0, 0], [0, 0, 0], [0, 0], false),
            ([70_000, 0, 0], [65_535, 1, 1], [1, 0], true),
            // A zero y or z runs as 1; the other axis stays as written.
            ([5, 0, 3], [5, 1, 3], [1, 1], false),
            ([5, 2, 0], [5, 2, 1], [1, 1], false),
        ] {
            assert_eq!(mesh_record(&switched, asked), (grid, counts, clamped), "{asked:?}");
        }
        // Other kinds never take the switch.
        for kind in [IndirectKind::Dispatch, IndirectKind::Draw] {
            let options = Layout::new(kind).unwrap().options(16, 1, false, mesh_groups(9), WIDE_X, true);
            let mut tagged = options;
            tag_mesh_zero_axis(&mut tagged);
            assert_eq!(tagged, options);
        }
        // The kernel: census and switch on the record as read, before the grid bound.
        let census = SOURCE.find("if (opts.kind == 3u) {").expect("mesh census");
        let block = &SOURCE[census..SOURCE.find("if (opts.max_groups != 0) {").unwrap()];
        assert!(SOURCE.find("result.args[i] = args[i];").unwrap() < census);
        assert!(block.contains("bool zero_axis = result.args[0] > 0u && (result.args[1] == 0u || result.args[2] == 0u);"));
        assert!(block.contains("if (zero_axis) atomic_fetch_add_explicit(clamps + 18, 1u"));
        assert!(block.contains("if (result.args[1] > 1u || result.args[2] > 1u) atomic_fetch_add_explicit(clamps + 19, 1u"));
        assert!(block.contains("if (zero_axis && (opts.count_work & 16u) != 0u) {"));
        assert!(block.contains("result.args[1] = max(result.args[1], 1u);"));
        assert_eq!(COUNT_WORK_MESH_ZERO_AXIS, 16);
    }

    /// CPU mirror of E1's bound on plain draw records in `indirect.metal`:
    /// the record's (count, instances) after it, and `clamps[0]`,
    /// `clamps[16]` (max), `clamps[17]` (max) and `clamps[20]`.
    fn draw_bound(options: &[u8; OPTIONS_BYTES], args: [u32; 2]) -> ([u32; 2], [u32; 4]) {
        let word = |offset| u32::from_le_bytes(options[offset..offset + 4].try_into().unwrap());
        let (kind, object_stride, count_work) = (word(0), word(24), word(COUNT_WORK_OFFSET));
        let mut counts = [0; 4];
        if object_stride != 0 || kind == 2 || kind == 3 {
            return (args, counts);
        }
        let drawn = u64::from(args[0]) * u64::from(args[1]);
        if count_work & COUNT_WORK != 0 {
            counts[1] = args[1];
            counts[2] = drawn.min(u64::from(u32::MAX)) as u32;
        }
        if args[1] > 1 << 20 || drawn > 1 << 26 {
            counts[0] += 1;
            if count_work & COUNT_WORK != 0 {
                counts[3] += 1;
            }
            return ([0, 0], counts);
        }
        (args, counts)
    }

    #[test]
    fn draw_records_past_the_instance_bounds_draw_nothing() {
        let index = IndirectIndex { capacity: 1 << 30, index_type: 1, gpu_address: 0x1000 };
        for kind in [IndirectKind::Draw, IndirectKind::DrawIndexed(index), IndirectKind::Expanded { capacity: 1 << 30, strip: false, indexed: true }] {
            let options = Layout::new(kind).unwrap().options(20, 1, false, mesh_groups(9), WIDE_X, true);
            for (asked, kept, counts) in [
                ([36, 7], [36, 7], [0, 7, 252, 0]),
                ([0, 0], [0, 0], [0, 0, 0, 0]),
                ([64, 1 << 20], [64, 1 << 20], [0, 1 << 20, 1 << 26, 0]),
                ([1, (1 << 20) + 1], [0, 0], [1, (1 << 20) + 1, (1 << 20) + 1, 1]),
                ([0, (1 << 20) + 1], [0, 0], [1, (1 << 20) + 1, 0, 1]),
                ([1 << 26, 1], [1 << 26, 1], [0, 1, 1 << 26, 0]),
                ([(1 << 26) + 1, 1], [0, 0], [1, 1, (1 << 26) + 1, 1]),
                ([1 << 13, 1 << 13], [1 << 13, 1 << 13], [0, 1 << 13, 1 << 26, 0]),
                ([(1 << 13) + 1, 1 << 13], [0, 0], [1, 1 << 13, (1 << 26) + (1 << 13), 1]),
                ([u32::MAX, 1 << 20], [0, 0], [1, 1 << 20, u32::MAX, 1]),
                ([u32::MAX, u32::MAX], [0, 0], [1, u32::MAX, u32::MAX, 1]),
            ] {
                assert_eq!(draw_bound(&options, asked), (kept, counts), "{kind:?} {asked:?}");
            }
            // Uncounted: the bound and clamps[0] stay, the census does not.
            let quiet = Layout::new(kind).unwrap().options(20, 1, false, mesh_groups(9), WIDE_X, false);
            assert_eq!(draw_bound(&quiet, [1, (1 << 20) + 1]), ([0, 0], [1, 0, 0, 0]));
            assert_eq!(draw_bound(&quiet, [36, 7]), ([36, 7], [0; 4]));
        }
        // Rectangles (their own stricter bound), meshes and dispatches are left out.
        let config = GeometryConfig { vertex_output_size: 256, max_input_primitives: 32, max_payload_size: 16384 };
        for kind in [IndirectKind::Rectangles(config), IndirectKind::DrawMesh, IndirectKind::Dispatch] {
            let options = Layout::new(kind).unwrap().options(16, 1, false, mesh_groups(9), WIDE_X, true);
            assert_eq!(draw_bound(&options, [1, u32::MAX]), ([1, u32::MAX], [0; 4]), "{kind:?}");
        }
        // The kernel: after the index-capacity trim, before the rectangles' block.
        let at = SOURCE.find("if (opts.object_stride == 0u && opts.kind != 2u && opts.kind != 3u && id < live) {").expect("draw bound");
        assert!(SOURCE.find("if (opts.kind == 1 || opts.kind >= 5) {").unwrap() < at);
        let block = &SOURCE[at..SOURCE.find("if (opts.object_stride != 0) {").unwrap()];
        assert!(block.contains("ulong drawn = ulong(result.args[0]) * result.args[1];"));
        assert!(block.contains("atomic_fetch_max_explicit(clamps + 16, result.args[1]"));
        assert!(block.contains("atomic_fetch_max_explicit(clamps + 17, uint(min(drawn, 0xfffffffful))"));
        assert!(block.contains("if (result.args[1] > (1u << 20) || drawn > (1ul << 26)) {"));
        assert!(block.contains("atomic_fetch_add_explicit(clamps, 1u"));
        assert!(block.contains("if ((opts.count_work & 1u) != 0u) atomic_fetch_add_explicit(clamps + 20, 1u"));
    }

    #[test]
    fn tag_empty_head_sets_high_slot_bits_only_on_counted_dispatches() {
        let mut counted = Layout::new(IndirectKind::Dispatch).unwrap().options(12, 1, false, mesh_groups(9), WIDE_X, true);
        tag_ray_resolve(&mut counted);
        tag_empty_head(&mut counted, 5);
        assert_eq!(
            &counted[COUNT_WORK_OFFSET..],
            (COUNT_WORK | COUNT_WORK_RESOLVE | (6u32 << COUNT_WORK_EMPTY_HEAD_SHIFT)).to_le_bytes()
        );
        // Out-of-range slot is ignored.
        tag_empty_head(&mut counted, EMPTY_HEAD_SLOTS as u8);
        assert_eq!(
            &counted[COUNT_WORK_OFFSET..],
            (COUNT_WORK | COUNT_WORK_RESOLVE | (6u32 << COUNT_WORK_EMPTY_HEAD_SHIFT)).to_le_bytes()
        );
        // Uncounted dispatch and non-dispatch kinds stay untouched.
        let mut quiet = Layout::new(IndirectKind::Dispatch).unwrap().options(12, 1, false, mesh_groups(9), WIDE_X, false);
        tag_empty_head(&mut quiet, 0);
        assert_eq!(&quiet[COUNT_WORK_OFFSET..], 0u32.to_le_bytes());
        let mut draw = Layout::new(IndirectKind::Draw).unwrap().options(16, 1, false, mesh_groups(9), WIDE_X, true);
        tag_empty_head(&mut draw, 0);
        assert_eq!(&draw[COUNT_WORK_OFFSET..], COUNT_WORK.to_le_bytes());
        assert!(SOURCE.contains("atomic_fetch_add_explicit(clamps + 20u + head_slot, 1u, memory_order_relaxed);"));
    }
}
