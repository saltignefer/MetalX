//! Constant windows at submission (`VICTORY_SHADER_CONST_WINDOW`,
//! `victory_shader::emit::const_window`): what the root CBV
//! `b<SLOT_CONST_WINDOWS + k>` of a translated stage and its
//! `USER_CONST_WINDOW_HEAP` word get.
//!
//! Recording takes no lock and reads no view. The window's expression,
//! evaluated on the user data the stage binds (the very words its `b0`
//! holds), gives the heap slot the shader's heap path would read; the stage
//! keeps that slot, the place of the root's address in the top-level buffer
//! and the window's bytes ([`StageWindows`]), and the slot joins the
//! command's deferred and exact slots, so every submission refreshes its
//! Metal heap entry and keeps what it names resident, as for a table view.
//! The top-level buffer is recorded with the zero buffer at the root and
//! every window's heap bit set (the heap path: what the windows-off
//! translation reads).
//!
//! At each submission, once the boundary has refreshed the heap slots
//! (`MetalBackend::boundary_slots`), the live entries the windows name are
//! read under the heaps lock ([`Entries`]), and the staged copy of each top-level
//! buffer is patched ([`patch`]) from them ([`bind`]):
//! - A buffer view at least the window's bytes long: its address; the shader
//!   reads the root CBV.
//! - A buffer view shorter than the window (`partial`), a typed buffer view,
//!   or a slot the boundary did not read: the window's heap bit, and the zero
//!   buffer at the root. The shader takes the heap path (in a uniform
//!   branch), which reads exactly what the windows-off translation reads,
//!   bounds included; its unconditional root CBV read stays inside the zero
//!   buffer. Nothing reads past a short view through the window.
//! - A null entry, a texture, a slot past the title's heap or the host's
//!   null slot, a missing heap: the zero buffer and no heap bit, which reads 0
//!   like a bounds-checked null entry. (Unchecked, the heap path's null
//!   entry reads address 0 + byte.)
//!
//! The zero buffer is the backend's own (`MetalBackend::const_window_zero`):
//! [`ZERO_BYTES`] of zeros, resident, bound only here and only as constant
//! memory. It is not the memory directory's sentinel, which unchecked
//! global stores can reach.
//!
//! The recorded command never changes: each submission patches its staged
//! copy, so a list executed again after its descriptors changed binds the
//! new buffers.
//!
//! The shadow mode's root UAV (`SLOT_CONST_WINDOW_FAULTS`) gets a buffer of
//! the backend's own; its count of loads whose window and heap reads
//! differed (heap bit clear), sampled each time recording binds that root,
//! is logged when it moves, with the binding counters.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

#[cfg(windows)]
use victory_metal::ir::DescriptorEntry;
#[cfg(not(windows))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DescriptorEntry {
    pub(crate) gpu_va: u64,
    pub(crate) texture_view_id: u64,
    pub(crate) metadata: u64,
}
#[cfg(not(windows))]
impl DescriptorEntry {
    pub(crate) const NULL: Self = Self { gpu_va: 0, texture_view_id: 0, metadata: 0 };
    #[cfg(test)]
    pub(crate) fn buffer(gpu_va: u64, size: u64) -> Self {
        Self { gpu_va, texture_view_id: 0, metadata: size.min(BUFFER_SIZE) }
    }
    #[cfg(test)]
    pub(crate) fn typed_buffer(gpu_va: u64, size: u64, texture_view_id: u64, first_element: u32) -> Self {
        Self {
            gpu_va,
            texture_view_id,
            metadata: size.min(BUFFER_SIZE) | (u64::from(first_element) & 0x7fff_ffff) << 32 | TYPED_BUFFER,
        }
    }
    #[cfg(test)]
    pub(crate) fn texture(resource_id: u64, min_lod_clamp: f32, metadata: u32) -> Self {
        Self {
            gpu_va: 0,
            texture_view_id: resource_id,
            metadata: u64::from(min_lod_clamp.to_bits()) | u64::from(metadata) << 32,
        }
    }
}
use victory_shader::emit::ConstantWindow;
use victory_shader::emit::const_window::{MAX_BYTES, Mode};

/// Bytes of the zero buffer: every window's reads fit.
pub(crate) const ZERO_BYTES: u64 = MAX_BYTES as u64;
// One page-granular allocation of its own (`metal_memory`'s `Own`).
const _: () = assert!(ZERO_BYTES >= MAX_BYTES as u64 && ZERO_BYTES % (64 << 10) == 0);

/// The `USER_CONST_WINDOW_HEAP` word a stage is recorded with: every window
/// through the heap, until a submission binds them.
pub(crate) const HEAP_WORD_RECORDED: u32 = u32::MAX;

/// Whether translations may have windows (the variable, and the host flag
/// the Metal backend sets): off, the submission does nothing for them.
pub(crate) fn enabled() -> bool {
    victory_shader::emit::const_window::effective() != Mode::Off
}

/// The heap slot `window` names given the stage's user data (`user`: index →
/// dword), or `None` where the shader's heap path reads the null slot: at or
/// past the title's `count` slots, or the host's null slot `limit` (0: none).
pub(crate) fn heap_slot(window: &ConstantWindow, user: impl Fn(u32) -> u32, count: u32, limit: u32) -> Option<u32> {
    let slot = window.heap_index(user);
    (slot < count && (limit == 0 || slot < limit)).then_some(slot)
}

/// One window of a recorded stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WindowBinding {
    /// Where the root CBV's address lies in the stage's top-level buffer.
    pub(crate) at: u32,
    /// The window's number `k`: its bit in the heap word.
    pub(crate) bit: u8,
    /// Bytes the shader reads through the window.
    pub(crate) bytes: u32,
    /// The title view heap (its address) and the slot the window names;
    /// `None` where the heap path reads the null slot.
    pub(crate) slot: Option<(usize, u32)>,
}

/// The windows of a recorded stage (none for programs without).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StageWindows {
    /// Where the `USER_CONST_WINDOW_HEAP` word lies in the top-level buffer.
    pub(crate) word_at: Option<u32>,
    pub(crate) windows: Vec<WindowBinding>,
    /// Bounded windows (`VICTORY_SHADER_CONST_WINDOW_BOUNDED`): window `k`
    /// and where its `USER_CONST_WINDOW_ROWS` word lies in the top-level
    /// buffer. A window without one has the heap fallback.
    pub(crate) rows_at: Vec<(u8, u32)>,
}

impl StageWindows {
    pub(crate) fn is_empty(&self) -> bool {
        self.windows.is_empty()
    }

    /// Emptied, its allocation kept (a recycled command's).
    pub(crate) fn reuse(previous: Option<&mut Self>) -> Self {
        let mut windows = previous.map(std::mem::take).unwrap_or_default();
        windows.word_at = None;
        windows.windows.clear();
        windows.rows_at.clear();
        windows
    }

    /// Where bounded window `bit`'s rows word lies, `None` for a window with
    /// the heap fallback.
    pub(crate) fn rows_at(&self, bit: u8) -> Option<u32> {
        self.rows_at.iter().find(|&&(k, _)| k == bit).map(|&(_, at)| at)
    }
}

/// Why a window reads its heap slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fallback {
    /// A buffer view shorter than the window's reads.
    Short,
    /// A typed buffer view (a texture buffer to Metal).
    Typed,
    /// The submission read no entry at the slot.
    Unresolved,
}

/// Why a window reads the zero buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Zero {
    /// The slot is past the heap, or no view heap is bound.
    OutOfHeap,
    /// A null entry (an empty or unmapped view, or no Metal heap).
    Null,
    /// A texture.
    NotBuffer,
    /// A bounded window over a view it may not read through its root: an
    /// unresolved slot, or a view under one row long ([`NoRowsWhy`]).
    NoRows,
}

/// What a window binds at a submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bind {
    /// The view's buffer, from `va`, at least the window's bytes long.
    Window { va: u64 },
    /// The heap path; the zero buffer at the root.
    Heap(Fallback),
    /// The zero buffer through the window.
    Zero(Zero),
}

const BUFFER_SIZE: u64 = 0xffff_ffff;
const TYPED_BUFFER: u64 = 1 << 63;

/// What a window of `bytes` binds for the live heap entry at its slot
/// (`slot`: whether it names one; `entry`: what the submission read there).
pub(crate) fn bind(slot: bool, entry: Option<DescriptorEntry>, bytes: u32) -> Bind {
    if !slot {
        return Bind::Zero(Zero::OutOfHeap);
    }
    let Some(entry) = entry else {
        return Bind::Heap(Fallback::Unresolved);
    };
    if entry.gpu_va == 0 {
        return Bind::Zero(if entry.texture_view_id != 0 { Zero::NotBuffer } else { Zero::Null });
    }
    if entry.metadata & TYPED_BUFFER != 0 || entry.texture_view_id != 0 {
        return Bind::Heap(Fallback::Typed);
    }
    if entry.metadata & BUFFER_SIZE < u64::from(bytes) {
        return Bind::Heap(Fallback::Short);
    }
    Bind::Window { va: entry.gpu_va }
}

/// The live Metal heap entries at the slots of one submission's windows,
/// read under the heaps lock after the boundary's last slot write.
#[derive(Default)]
pub(crate) struct Entries {
    entries: crate::fx::Map<(usize, u32), DescriptorEntry>,
    /// The zero buffer's address.
    zero: u64,
}

impl Entries {
    /// Reads `entry` (the Metal heap entry at a slot of a title heap, `None`:
    /// no such heap or slot, read as null) at every slot `stages` name;
    /// `zero` the zero buffer's address.
    pub(crate) fn fill<'a>(
        &mut self,
        stages: impl IntoIterator<Item = &'a StageWindows>,
        zero: u64,
        mut entry: impl FnMut(usize, u32) -> Option<DescriptorEntry>,
    ) {
        self.zero = zero;
        self.entries.clear();
        for key in stages.into_iter().flat_map(|stage| &stage.windows).filter_map(|w| w.slot) {
            self.entries.entry(key).or_insert_with(|| entry(key.0, key.1).unwrap_or(DescriptorEntry::NULL));
        }
    }

    fn get(&self, key: (usize, u32)) -> Option<DescriptorEntry> {
        self.entries.get(&key).copied()
    }

    /// [`Self::fill`] from `buffer`: slot → `(gpu_va, metadata)` of the
    /// entry there (no texture view id).
    #[cfg(test)]
    pub(crate) fn of<'a>(
        stages: impl IntoIterator<Item = &'a StageWindows>, zero: u64, buffer: impl Fn(usize, u32) -> Option<(u64, u64)>,
    ) -> Self {
        let mut entries = Self::default();
        entries.fill(stages, zero, |heap, slot| {
            buffer(heap, slot).map(|(gpu_va, metadata)| DescriptorEntry { gpu_va, texture_view_id: 0, metadata })
        });
        entries
    }

    /// What `w` binds at this submission ([`patch`] writes exactly this),
    /// and the entry it was bound from (`None`: no slot, or none read).
    pub(crate) fn bound(&self, w: &WindowBinding) -> (Bind, Option<DescriptorEntry>) {
        let entry = w.slot.and_then(|key| self.get(key));
        (bind(w.slot.is_some(), entry, w.bytes), entry)
    }

    /// [`Self::bound`] for a window of `stage`: what a bounded window
    /// ([`StageWindows::rows_at`]) binds instead ([`bounded`]), and its rows.
    pub(crate) fn bound_in(&self, stage: &StageWindows, w: &WindowBinding) -> (Bind, Option<DescriptorEntry>, Option<u32>) {
        let (bind, entry) = self.bound(w);
        if stage.rows_at(w.bit).is_none() {
            return (bind, entry, None);
        }
        let (bind, rows) = bounded(bind, entry, w.bytes);
        (bind, entry, Some(rows))
    }
}

/// What a bounded window of `bytes` (`VICTORY_SHADER_CONST_WINDOW_BOUNDED`)
/// binds where the fallback window would bind `bind` from `entry`, and its
/// rows word: the shader has no heap path, so a short or typed view's own
/// buffer (from its address, as raw bytes: a CBV the title placed in the
/// slot reads it so) goes to the root with the whole rows it holds (rows
/// past them read 0, and nothing past them is read), and a view it may not
/// read through a root (unresolved, under one row) the zero buffer with no
/// rows.
pub(crate) fn bounded(bind: Bind, entry: Option<DescriptorEntry>, bytes: u32) -> (Bind, u32) {
    match (bind, entry) {
        (Bind::Window { va }, _) => (Bind::Window { va }, bytes >> 4),
        (Bind::Heap(Fallback::Short | Fallback::Typed), Some(e)) if e.gpu_va != 0 => {
            match (view_bytes(e, bytes) >> 4) as u32 {
                0 => (Bind::Zero(Zero::NoRows), 0),
                rows => (Bind::Window { va: e.gpu_va }, rows),
            }
        }
        (Bind::Heap(_), _) => (Bind::Zero(Zero::NoRows), 0),
        (zero @ Bind::Zero(_), _) => (zero, 0),
    }
}

/// The bytes of `e` a window of `bytes` may read: its size, at most `bytes`.
fn view_bytes(e: DescriptorEntry, bytes: u32) -> u64 {
    (e.metadata & BUFFER_SIZE).min(u64::from(bytes))
}

/// Why a bounded window binds no rows (the shader reads 0 for each load).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoRowsWhy {
    /// The slot is past the heap, or no view heap is bound.
    OutOfHeap,
    /// A null entry.
    Null,
    /// A texture.
    Texture,
    /// A buffer view of size 0.
    ZeroSize,
    /// A buffer view of 1 to 15 bytes.
    UnderRow,
    /// The submission read no entry at the slot.
    Unresolved,
}

impl NoRowsWhy {
    const ALL: [Self; 6] = [Self::OutOfHeap, Self::Null, Self::Texture, Self::ZeroSize, Self::UnderRow, Self::Unresolved];

    /// Why a bounded window that the fallback window would bind as `bind`
    /// from `entry` binds `rows` rows, if none.
    pub(crate) fn of(bind: Bind, entry: Option<DescriptorEntry>, rows: u32) -> Option<Self> {
        if rows != 0 {
            return None;
        }
        Some(match bind {
            Bind::Zero(Zero::OutOfHeap) => Self::OutOfHeap,
            Bind::Zero(Zero::Null) => Self::Null,
            Bind::Zero(Zero::NotBuffer) => Self::Texture,
            Bind::Heap(Fallback::Unresolved) | Bind::Zero(Zero::NoRows) => Self::Unresolved,
            Bind::Heap(Fallback::Short | Fallback::Typed) | Bind::Window { .. } => match entry {
                Some(e) if e.metadata & BUFFER_SIZE == 0 => Self::ZeroSize,
                Some(_) => Self::UnderRow,
                None => Self::Unresolved,
            },
        })
    }
}

/// Bounded windows' outcomes that the fallback counters do not show: short
/// and typed views read through the root, views whose last row the window
/// drops (a size not a multiple of 16, under the window's bytes: the
/// partial row reads 0), and windows with no rows by [`NoRowsWhy`].
pub(crate) struct BoundedTally {
    short: AtomicU64,
    typed: AtomicU64,
    tail: AtomicU64,
    no_rows: [AtomicU64; NoRowsWhy::ALL.len()],
}

impl BoundedTally {
    pub(crate) const fn new() -> Self {
        Self {
            short: AtomicU64::new(0),
            typed: AtomicU64::new(0),
            tail: AtomicU64::new(0),
            no_rows: [const { AtomicU64::new(0) }; NoRowsWhy::ALL.len()],
        }
    }

    /// Counts a bounded window of `bytes` bound as `through` with `rows`
    /// ([`bounded`]) where the fallback window binds `bind` from `entry`.
    pub(crate) fn note(&self, bind: Bind, entry: Option<DescriptorEntry>, through: Bind, rows: u32, bytes: u32) {
        if let Some(why) = NoRowsWhy::of(bind, entry, rows) {
            self.no_rows[why as usize].fetch_add(1, Relaxed);
            return;
        }
        let (Bind::Window { .. }, Some(e)) = (through, entry) else {
            return;
        };
        match bind {
            Bind::Heap(Fallback::Short) => self.short.fetch_add(1, Relaxed),
            Bind::Heap(Fallback::Typed) => self.typed.fetch_add(1, Relaxed),
            _ => return,
        };
        if view_bytes(e, bytes) & 15 != 0 {
            self.tail.fetch_add(1, Relaxed);
        }
    }

    pub(crate) fn no_rows(&self, why: NoRowsWhy) -> u64 {
        self.no_rows[why as usize].load(Relaxed)
    }
}

/// Whether a heap read of `bytes` through the entry `(gpu_va, metadata)`
/// stays inside its view without the converter's bounds checks: an untyped
/// buffer view at least `bytes` long.
pub(crate) fn covers(gpu_va: u64, metadata: u64, bytes: u32) -> bool {
    gpu_va != 0 && metadata & TYPED_BUFFER == 0 && metadata & BUFFER_SIZE >= u64::from(bytes)
}

/// Binds `stage`'s windows in `top`, the staged copy of its top-level buffer
/// for one submission: each root CBV's address, and the heap word.
pub(crate) fn patch(top: &mut [u8], stage: &StageWindows, entries: &Entries) {
    patch_with_tally(top, stage, entries, true);
}

/// Same byte patching as [`patch`] without updating global telemetry counters
/// (used by `VICTORY_METAL_E5_PARALLEL_DRAW=shadow` verification so counters
/// are not double-counted against the already-run serial pass).
#[cfg(windows)]
pub(crate) fn patch_uncounted(top: &mut [u8], stage: &StageWindows, entries: &Entries) {
    patch_with_tally(top, stage, entries, false);
}

fn patch_with_tally(top: &mut [u8], stage: &StageWindows, entries: &Entries, tally: bool) {
    let mut word = 0u32;
    for w in &stage.windows {
        let (bind, entry) = entries.bound(w);
        if tally {
            note(bind);
        }
        if let Some(at) = stage.rows_at(w.bit) {
            let (through, rows) = bounded(bind, entry, w.bytes);
            if tally {
                BOUNDED.note(bind, entry, through, rows, w.bytes);
            }
            let address = match through {
                Bind::Window { va } => va,
                Bind::Heap(_) | Bind::Zero(_) => entries.zero,
            };
            put(top, w.at, &address.to_le_bytes());
            put(top, at, &rows.to_le_bytes());
            continue;
        }
        let address = match bind {
            Bind::Window { va } => va,
            Bind::Heap(_) => {
                word |= 1 << w.bit;
                entries.zero
            }
            Bind::Zero(_) => entries.zero,
        };
        put(top, w.at, &address.to_le_bytes());
    }
    if let Some(at) = stage.word_at {
        put(top, at, &word.to_le_bytes());
    }
}

fn put(top: &mut [u8], at: u32, bytes: &[u8]) {
    let at = at as usize;
    if let Some(dst) = top.get_mut(at..at + bytes.len()) {
        dst.copy_from_slice(bytes);
    }
}

/// Bindings by outcome, for the periodic line.
static BOUND: AtomicU64 = AtomicU64::new(0);
static HEAP: AtomicU64 = AtomicU64::new(0);
static ZERO: AtomicU64 = AtomicU64::new(0);
static PARTIAL: AtomicU64 = AtomicU64::new(0);
static TYPED: AtomicU64 = AtomicU64::new(0);
static UNRESOLVED: AtomicU64 = AtomicU64::new(0);
/// Bounded windows (short and typed views are counted in `partial` and
/// `typed` too).
static BOUNDED: BoundedTally = BoundedTally::new();
/// The shadow buffer's mismatch count and window mask, as last read.
static MISMATCHES: AtomicU32 = AtomicU32::new(0);
static MISMATCH_WINDOWS: AtomicU32 = AtomicU32::new(0);

/// Counts one window's binding.
fn note(bind: Bind) {
    match bind {
        Bind::Window { .. } => BOUND.fetch_add(1, Relaxed),
        Bind::Heap(why) => {
            match why {
                Fallback::Short => PARTIAL.fetch_add(1, Relaxed),
                Fallback::Typed => TYPED.fetch_add(1, Relaxed),
                Fallback::Unresolved => UNRESOLVED.fetch_add(1, Relaxed),
            };
            HEAP.fetch_add(1, Relaxed)
        }
        Bind::Zero(_) => ZERO.fetch_add(1, Relaxed),
    };
    let n = BOUND.load(Relaxed) + HEAP.load(Relaxed) + ZERO.load(Relaxed);
    if n == 1 || n % (1 << 16) == 0 {
        tracing::info!(
            bound = BOUND.load(Relaxed),
            heap = HEAP.load(Relaxed),
            zero = ZERO.load(Relaxed),
            partial = PARTIAL.load(Relaxed),
            typed = TYPED.load(Relaxed),
            unresolved = UNRESOLVED.load(Relaxed),
            bounded_short = BOUNDED.short.load(Relaxed),
            bounded_typed = BOUNDED.typed.load(Relaxed),
            bounded_tail = BOUNDED.tail.load(Relaxed),
            no_rows_out_of_heap = BOUNDED.no_rows(NoRowsWhy::OutOfHeap),
            no_rows_null = BOUNDED.no_rows(NoRowsWhy::Null),
            no_rows_texture = BOUNDED.no_rows(NoRowsWhy::Texture),
            no_rows_zero_size = BOUNDED.no_rows(NoRowsWhy::ZeroSize),
            no_rows_under_row = BOUNDED.no_rows(NoRowsWhy::UnderRow),
            no_rows_unresolved = BOUNDED.no_rows(NoRowsWhy::Unresolved),
            mismatches = MISMATCHES.load(Relaxed),
            mismatch_windows = format_args!("{:#x}", MISMATCH_WINDOWS.load(Relaxed)),
            "constant windows (VICTORY_SHADER_CONST_WINDOW)"
        );
    }
}

/// The shadow buffer's words as read now: logs when the mismatch count moved.
pub(crate) fn note_faults([count, windows]: [u32; 2]) {
    MISMATCH_WINDOWS.store(windows, Relaxed);
    let before = MISMATCHES.swap(count, Relaxed);
    if count != before && (before == 0 || count.is_power_of_two()) {
        tracing::warn!(
            mismatches = count,
            windows = format_args!("{windows:#x}"),
            "VICTORY_SHADER_CONST_WINDOW=shadow: window reads differ from the heap reads"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use victory_shader::emit::{SLOT_CONST_WINDOWS, WindowTerm};

    fn window(terms: &[(u32, u8)], add: u32) -> ConstantWindow {
        ConstantWindow {
            slot: SLOT_CONST_WINDOWS,
            terms: terms.iter().map(|&(user, shl)| WindowTerm { user, shl }).collect(),
            add,
            shift: 5,
            bytes: 64,
        }
    }

    /// The slot is the shader's: its expression on the words the stage binds.
    #[test]
    fn windows_name_the_slot_the_shader_would_read() {
        // User data as packed: dword 0 a table's byte offset in the heap,
        // dword 3 a root constant.
        let user = |i: u32| match i {
            0 => 0x0000_4000,
            3 => 6,
            _ => 0xdead_beef,
        };
        let table = window(&[(0, 0)], 3232);
        assert_eq!(heap_slot(&table, user, 1 << 20, 0), Some((0x4000 + 3232) >> 5));
        let indexed = window(&[(0, 0), (3, 5)], 32);
        assert_eq!(heap_slot(&indexed, user, 1 << 20, 0), Some((0x4000 + (6 << 5) + 32) >> 5));
        let heap = window(&[], 17 * 32);
        assert_eq!(heap_slot(&heap, user, 1 << 20, 0), Some(17));
        // Past the title's heap or at the host's null slot: the null slot.
        assert_eq!(heap_slot(&heap, user, 17, 0), None);
        assert_eq!(heap_slot(&heap, user, 18, 0), Some(17));
        assert_eq!(heap_slot(&heap, user, 1 << 20, 17), None);
        assert_eq!(heap_slot(&heap, user, 1 << 20, 18), Some(17));
        // Wrapping as the shader's 32-bit sums do.
        let wrap = window(&[(1, 0)], 64);
        assert_eq!(heap_slot(&wrap, |_| 0xffff_ffe0, 4, 0), Some(1));
    }

    const TITLE_HEAP: usize = 0x7000_1000;
    const SLOT: u32 = 17;
    const ZERO_VA: u64 = 0x9_0000_0000;
    /// The memory directory's sentinel in these tests: a buffer unchecked
    /// global stores may write, never to be bound to a window.
    const SENTINEL_VA: u64 = 0xa_0000_0000;
    const BYTES: u32 = 64;

    /// A stage with one window (bytes 8..16 of the top-level buffer) at
    /// `SLOT` of `TITLE_HEAP`, its heap word at byte 0, as recording leaves it.
    fn recorded(slot: Option<(usize, u32)>) -> (Vec<u8>, StageWindows) {
        let stage = StageWindows {
            word_at: Some(0),
            windows: vec![WindowBinding { at: 8, bit: 0, bytes: BYTES, slot }],
            rows_at: Vec::new(),
        };
        let mut top = vec![0u8; 16];
        top[0..4].copy_from_slice(&HEAP_WORD_RECORDED.to_le_bytes());
        top[8..16].copy_from_slice(&ZERO_VA.to_le_bytes());
        (top, stage)
    }

    /// One submission: the boundary's live entries (`heap`, `None`: no Metal
    /// heap), then the staged copy of `top` patched. The root address and
    /// the heap word.
    fn submit(top: &[u8], stage: &StageWindows, heap: Option<&HashMap<u32, DescriptorEntry>>) -> (u64, u32) {
        let mut entries = Entries::default();
        entries.fill([stage], ZERO_VA, |h, slot| {
            assert_eq!(h, TITLE_HEAP);
            heap?.get(&slot).copied()
        });
        let mut staged = top.to_vec();
        patch(&mut staged, stage, &entries);
        let address = u64::from_le_bytes(staged[8..16].try_into().unwrap());
        let word = u32::from_le_bytes(staged[0..4].try_into().unwrap());
        assert_ne!(address, 0, "a window is never bound to address 0");
        assert_ne!(address, SENTINEL_VA, "a window is never bound to the directory's sentinel");
        (address, word)
    }

    fn buffer(va: u64, bytes: u64) -> HashMap<u32, DescriptorEntry> {
        HashMap::from([(SLOT, DescriptorEntry::buffer(va, bytes))])
    }

    /// (a) A descriptor written after the draw was recorded and before the
    /// submission: the submission binds its buffer.
    #[test]
    fn descriptors_written_after_recording_bind_at_submission() {
        let (top, stage) = recorded(Some((TITLE_HEAP, SLOT)));
        // Recorded: the zero buffer and the heap path, whatever the slot held.
        assert_eq!(&top[8..16], &ZERO_VA.to_le_bytes());
        assert_eq!(&top[0..4], &u32::MAX.to_le_bytes());
        // The boundary refreshed the slot from the title's new descriptor.
        assert_eq!(submit(&top, &stage, Some(&buffer(0x1_0000_0040, 256))), (0x1_0000_0040, 0));
    }

    /// (b) The same recorded list executed again after its descriptor
    /// changed: each submission binds what the slot holds then, and the
    /// recorded command stays as recorded.
    #[test]
    fn lists_executed_again_bind_each_submissions_descriptor() {
        let (top, stage) = recorded(Some((TITLE_HEAP, SLOT)));
        let before = top.clone();
        assert_eq!(submit(&top, &stage, Some(&buffer(0x1_0000_0000, 256))).0, 0x1_0000_0000);
        assert_eq!(submit(&top, &stage, Some(&buffer(0x2_0000_0400, 128))).0, 0x2_0000_0400);
        assert_eq!(submit(&top, &stage, Some(&buffer(0x1_0000_0000, 256))).0, 0x1_0000_0000);
        assert_eq!(top, before);
    }

    /// (c) A view unmapped when recorded (its entry null) and mapped by the
    /// submission binds the live buffer; what the submission cannot resolve
    /// binds the zero buffer, never address 0.
    #[test]
    fn unmapped_views_bind_once_mapped_and_nothing_binds_address_zero() {
        let (top, stage) = recorded(Some((TITLE_HEAP, SLOT)));
        let null = HashMap::from([(SLOT, DescriptorEntry::NULL)]);
        assert_eq!(submit(&top, &stage, Some(&null)), (ZERO_VA, 0));
        assert_eq!(submit(&top, &stage, Some(&buffer(0x3_0000_0000, 4096))), (0x3_0000_0000, 0));
        // No entry at the slot, no Metal heap, a texture, an empty view, a
        // slot past the heap: the zero buffer, read as a window (zeros).
        assert_eq!(submit(&top, &stage, Some(&HashMap::new())), (ZERO_VA, 0));
        assert_eq!(submit(&top, &stage, None), (ZERO_VA, 0));
        let texture = HashMap::from([(SLOT, DescriptorEntry::texture(77, 0.0, 0))]);
        assert_eq!(submit(&top, &stage, Some(&texture)), (ZERO_VA, 0));
        let empty = buffer(0, 0);
        assert_eq!(submit(&top, &stage, Some(&empty)), (ZERO_VA, 0));
        let (top, stage) = recorded(None);
        assert_eq!(submit(&top, &stage, Some(&buffer(0x3_0000_0000, 4096))), (ZERO_VA, 0));
        // A slot no boundary read (no entry in the submission's table): the
        // heap path, which reads what the windows-off translation reads.
        let (top, stage) = recorded(Some((TITLE_HEAP, SLOT)));
        let mut staged = top.clone();
        patch(&mut staged, &stage, &Entries { zero: ZERO_VA, ..Entries::default() });
        assert_eq!(&staged[8..16], &ZERO_VA.to_le_bytes());
        assert_eq!(&staged[0..4], &1u32.to_le_bytes());
    }

    /// Title memory and our buffers as a GPU address space: reads outside
    /// the ranges given fail the test.
    struct Memory(Vec<(u64, Vec<u8>)>);

    impl Memory {
        fn dword(&self, at: u64) -> u32 {
            let (base, bytes) = self.0.iter()
                .find(|(base, bytes)| at >= *base && at + 4 <= base + bytes.len() as u64)
                .unwrap_or_else(|| panic!("read of {at:#x} outside any buffer"));
            let at = (at - base) as usize;
            u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
        }

        /// The shader's heap path (windows off): a bounds-checked buffer
        /// entry reads 0 at and past its size.
        fn heap_read(&self, entry: DescriptorEntry, byte: u32) -> u32 {
            if entry.gpu_va == 0 || u64::from(byte) + 4 > entry.metadata & BUFFER_SIZE {
                return 0;
            }
            self.dword(entry.gpu_va + u64::from(byte))
        }

        /// The shader's window path (`scalar_buffer.rs`): the root CBV's row,
        /// read unconditionally, and the heap read where the word's bit is set.
        fn window_read(&self, top: &[u8], w: &WindowBinding, word_at: u32, entry: DescriptorEntry, byte: u32) -> u32 {
            let at = w.at as usize;
            let root = u64::from_le_bytes(top[at..at + 8].try_into().unwrap());
            let at = word_at as usize;
            let word = u32::from_le_bytes(top[at..at + 4].try_into().unwrap());
            let row = byte & !15;
            let window: Vec<u32> = (0..4).map(|d| self.dword(root + u64::from(row + 4 * d))).collect();
            if word & (1 << w.bit) != 0 { self.heap_read(entry, byte) } else { window[((byte >> 2) & 3) as usize] }
        }
    }

    /// (d) A view shorter than the window: the heap path, with the zero
    /// buffer at the root, so no read through the window passes the view's
    /// end, and every byte below it reads the view's data (0 past it, as a
    /// bounds-checked heap entry). A view at least the window's bytes long
    /// reads through the window, the same data.
    #[test]
    fn short_views_never_read_past_their_end_and_keep_their_data() {
        const VA: u64 = 0x5_0000_0000;
        let data: Vec<u8> = (0..BYTES as usize).map(|i| i as u8 ^ 0x5a).collect();
        for size in [0u32, 4, 12, 16, 40, 60, BYTES, BYTES + 16] {
            // Only the view's own bytes exist: anything past them fails the test.
            let view: Vec<u8> = data.iter().copied().chain(std::iter::repeat(0xee)).take(size as usize).collect();
            let memory = Memory(vec![(VA, view), (ZERO_VA, vec![0; ZERO_BYTES as usize])]);
            let entry = DescriptorEntry::buffer(VA, u64::from(size));
            let (top, stage) = recorded(Some((TITLE_HEAP, SLOT)));
            let mut entries = Entries::default();
            entries.fill([&stage], ZERO_VA, |_, _| Some(entry));
            let mut staged = top.clone();
            patch(&mut staged, &stage, &entries);
            let w = &stage.windows[0];
            let expect = if size < BYTES { Bind::Heap(Fallback::Short) } else { Bind::Window { va: VA } };
            assert_eq!(bind(true, Some(entry), BYTES), expect, "size {size}");
            for byte in (0..BYTES).step_by(4) {
                let read = memory.window_read(&staged, w, 0, entry, byte);
                let want = if byte + 4 <= size { u32::from_le_bytes(data[byte as usize..][..4].try_into().unwrap()) } else { 0 };
                assert_eq!(read, want, "size {size} byte {byte}");
                assert_eq!(read, memory.heap_read(entry, byte), "size {size} byte {byte}: as the windows-off read");
            }
        }
    }

    /// Typed buffer views take the heap path too (the windows-off read).
    #[test]
    fn typed_views_take_the_heap_path() {
        let typed = DescriptorEntry::typed_buffer(0x6_0000_0000, 4096, 55, 0);
        assert_eq!(bind(true, Some(typed), BYTES), Bind::Heap(Fallback::Typed));
        let (top, stage) = recorded(Some((TITLE_HEAP, SLOT)));
        assert_eq!(submit(&top, &stage, Some(&HashMap::from([(SLOT, typed)]))), (ZERO_VA, 1));
    }

    /// (e) Every window the submission does not bind to its view's buffer
    /// gets the zero buffer handed to it (the backend's own, not the
    /// directory's sentinel), long enough for every window's reads.
    #[test]
    fn the_zero_buffer_is_ours_and_covers_every_window() {
        let stage = StageWindows {
            word_at: Some(0),
            windows: (0..8u8).map(|k| WindowBinding {
                at: 8 + 8 * u32::from(k),
                bit: k,
                bytes: MAX_BYTES,
                slot: (k != 7).then_some((TITLE_HEAP, u32::from(k))),
            }).collect(),
            rows_at: Vec::new(),
        };
        let heap = HashMap::from([
            (0, DescriptorEntry::NULL),
            (1, DescriptorEntry::texture(9, 0.0, 0)),
            (2, DescriptorEntry::buffer(0x1000, 16)),
            (3, DescriptorEntry::typed_buffer(0x2000, 1 << 20, 3, 0)),
            (4, DescriptorEntry::buffer(0x4_0000_0000, u64::from(MAX_BYTES))),
            (5, DescriptorEntry::buffer(0x5_0000_0000, 1 << 20)),
        ]);
        let mut entries = Entries::default();
        entries.fill([&stage], ZERO_VA, |_, slot| heap.get(&slot).copied());
        let mut top = vec![0u8; 8 + 8 * 8];
        patch(&mut top, &stage, &entries);
        let roots: Vec<u64> = (0..8).map(|k| u64::from_le_bytes(top[8 + 8 * k..][..8].try_into().unwrap())).collect();
        assert_eq!(roots, [ZERO_VA, ZERO_VA, ZERO_VA, ZERO_VA, 0x4_0000_0000, 0x5_0000_0000, ZERO_VA, ZERO_VA]);
        assert!(!roots.contains(&SENTINEL_VA) && !roots.contains(&0));
        // Slot 6 holds nothing (null); 2 is short, 3 typed: the heap path.
        assert_eq!(u32::from_le_bytes(top[0..4].try_into().unwrap()), 0b1100);
    }

    /// (f) Bounded windows (`VICTORY_SHADER_CONST_WINDOW_BOUNDED`): no heap
    /// bit; a short or typed view's own buffer with the whole rows it holds;
    /// the zero buffer and no rows where the root may not read the view.
    #[test]
    fn bounded_windows_bind_short_views_with_their_rows() {
        // Window k at bytes 8 + 8k, its rows word at 72 + 4k; the heap word at 0.
        let stage = StageWindows {
            word_at: Some(0),
            windows: (0..6u8).map(|k| WindowBinding {
                at: 8 + 8 * u32::from(k),
                bit: k,
                bytes: 256,
                slot: Some((TITLE_HEAP, u32::from(k))),
            }).collect(),
            rows_at: (0..6u8).map(|k| (k, 72 + 4 * u32::from(k))).collect(),
        };
        let heap = HashMap::from([
            (0, DescriptorEntry::buffer(0x1000, 4096)),
            (1, DescriptorEntry::buffer(0x2000, 100)),
            (2, DescriptorEntry::buffer(0x3000, 12)),
            (3, DescriptorEntry::typed_buffer(0x4000, 1 << 20, 3, 0)),
            (4, DescriptorEntry::NULL),
            (5, DescriptorEntry::texture(9, 0.0, 0)),
        ]);
        let mut entries = Entries::default();
        entries.fill([&stage], ZERO_VA, |_, slot| heap.get(&slot).copied());
        let mut top = vec![0u8; 72 + 4 * 6];
        top[0..4].copy_from_slice(&HEAP_WORD_RECORDED.to_le_bytes());
        patch(&mut top, &stage, &entries);
        let roots: Vec<u64> = (0..6).map(|k| u64::from_le_bytes(top[8 + 8 * k..][..8].try_into().unwrap())).collect();
        let rows: Vec<u32> = (0..6).map(|k| u32::from_le_bytes(top[72 + 4 * k..][..4].try_into().unwrap())).collect();
        // Long: the window's 16 rows. Short (100 bytes): its 6 whole rows, from
        // its own buffer. Typed (an address): its buffer, the window's rows.
        // Under a row, null, a texture: zeros, no rows.
        assert_eq!(roots, [0x1000, 0x2000, ZERO_VA, 0x4000, ZERO_VA, ZERO_VA]);
        assert_eq!(rows, [16, 6, 0, 16, 0, 0]);
        // No window takes the heap path.
        assert_eq!(u32::from_le_bytes(top[0..4].try_into().unwrap()), 0);
        // What the hazard planner sees: the short view read through its root.
        let (bind, _, rows) = entries.bound_in(&stage, &stage.windows[1]);
        assert_eq!((bind, rows), (Bind::Window { va: 0x2000 }, Some(6)));
        let (bind, _, rows) = entries.bound_in(&stage, &stage.windows[3]);
        assert_eq!((bind, rows), (Bind::Window { va: 0x4000 }, Some(16)));
        let (bind, _, rows) = entries.bound_in(&stage, &stage.windows[2]);
        assert_eq!((bind, rows), (Bind::Zero(Zero::NoRows), Some(0)));
        // A window without a rows word keeps the fallback binding.
        let fallback = StageWindows { rows_at: Vec::new(), ..stage.clone() };
        assert_eq!(entries.bound_in(&fallback, &stage.windows[1]).0, Bind::Heap(Fallback::Short));
    }

    /// A typed view with an address in a bounded window's slot: its own
    /// buffer from that address, the whole rows of the bytes it holds up to
    /// the window's; an unresolved slot still binds no rows.
    #[test]
    fn bounded_windows_bind_typed_views_through_their_address() {
        let long = DescriptorEntry::typed_buffer(0x6_0000_0000, 4096, 55, 2);
        assert_eq!(bounded(bind(true, Some(long), BYTES), Some(long), BYTES), (Bind::Window { va: 0x6_0000_0000 }, BYTES >> 4));
        let short = DescriptorEntry::typed_buffer(0x6_0000_0000, 40, 55, 0);
        assert_eq!(bounded(bind(true, Some(short), BYTES), Some(short), BYTES), (Bind::Window { va: 0x6_0000_0000 }, 2));
        let tiny = DescriptorEntry::typed_buffer(0x6_0000_0000, 8, 55, 0);
        assert_eq!(bounded(bind(true, Some(tiny), BYTES), Some(tiny), BYTES), (Bind::Zero(Zero::NoRows), 0));
        assert_eq!(bounded(Bind::Heap(Fallback::Typed), None, BYTES), (Bind::Zero(Zero::NoRows), 0));
        assert_eq!(bounded(Bind::Heap(Fallback::Unresolved), None, BYTES), (Bind::Zero(Zero::NoRows), 0));
    }

    /// The bounded counters: why a window binds no rows, short and typed
    /// views read through the root, and views whose partial last row reads 0.
    #[test]
    fn bounded_tally_counts_no_rows_by_reason_and_dropped_tails() {
        let tally = BoundedTally::new();
        let count = |slot: bool, entry: Option<DescriptorEntry>| {
            let fallback = bind(slot, entry, BYTES);
            let (through, rows) = bounded(fallback, entry, BYTES);
            tally.note(fallback, entry, through, rows, BYTES);
            (through, rows)
        };
        assert_eq!(count(false, None), (Bind::Zero(Zero::OutOfHeap), 0));
        assert_eq!(count(true, None), (Bind::Zero(Zero::NoRows), 0));
        count(true, Some(DescriptorEntry::NULL));
        count(true, Some(DescriptorEntry::texture(9, 0.0, 0)));
        count(true, Some(DescriptorEntry::buffer(0x1000, 0)));
        count(true, Some(DescriptorEntry::buffer(0x1000, 12)));
        count(true, Some(DescriptorEntry::typed_buffer(0x2000, 4, 3, 0)));
        for why in NoRowsWhy::ALL {
            let want = if why == NoRowsWhy::UnderRow { 2 } else { 1 };
            assert_eq!(tally.no_rows(why), want, "{why:?}");
        }
        // A long view: no tail, not short.
        assert_eq!(count(true, Some(DescriptorEntry::buffer(0x3000, 4096))), (Bind::Window { va: 0x3000 }, BYTES >> 4));
        // Short at a row boundary, short with a tail, typed with a tail,
        // typed past the window (the window's bytes: no tail).
        assert_eq!(count(true, Some(DescriptorEntry::buffer(0x3000, 32))), (Bind::Window { va: 0x3000 }, 2));
        assert_eq!(count(true, Some(DescriptorEntry::buffer(0x3000, 40))), (Bind::Window { va: 0x3000 }, 2));
        assert_eq!(count(true, Some(DescriptorEntry::typed_buffer(0x4000, 20, 3, 0))), (Bind::Window { va: 0x4000 }, 1));
        assert_eq!(count(true, Some(DescriptorEntry::typed_buffer(0x4000, 1 << 20, 3, 0))), (Bind::Window { va: 0x4000 }, BYTES >> 4));
        assert_eq!(tally.short.load(Relaxed), 2);
        assert_eq!(tally.typed.load(Relaxed), 2);
        assert_eq!(tally.tail.load(Relaxed), 2);
        assert_eq!(NoRowsWhy::ALL.iter().map(|&why| tally.no_rows(why)).sum::<u64>(), 7);
    }
}
