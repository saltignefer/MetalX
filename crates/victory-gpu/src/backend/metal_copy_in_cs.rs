//! `VICTORY_METAL_COPY_BUFFER_IN_CS` (on by default; `0` turns it off): a guest buffer copy
//! (`MetalOp::CopyBuffer` the blit takes) between two dispatches of one
//! compute run stays in the run's compute encoder instead of splitting it
//! into `[compute] [barrier] [blit] [barrier] [compute]`, as value writes do
//! under `VICTORY_METAL_WRITE_BUFFER_IN_CS` (`metal_write_in_cs`).
//!
//! In the encoder, the copy is one dispatch of a word copy kernel ([`MSL`])
//! with both buffers bound at their offsets. It joins the value writes'
//! step of the pass plan: ordered after every earlier dispatch and before
//! every later one (a serial encoder by its order, a concurrent one by a
//! fence on both sides and between its helper dispatches), and the encoder
//! gets the memory order event barrier on both sides the blit had. A copy
//! next to value writes keeps its place among them ([`helpers`]).
//!
//! Only what the blit itself would take is kept ([`eligible`]): 4-byte
//! aligned offsets and length, at most [`MAX_LEN`] bytes. Byte copies
//! (unaligned or overlapping ranges) keep their own compute pass. A pass
//! that took copies and failed is encoded again split at them, the copies by
//! their blit, as without the lever (the rollback of `metal_write_in_cs`).

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use super::metal_write_in_cs::{self as write_in_cs, Write};

/// The helper kernel: thread `t` of `n` copies words `t`, `t + n`, `t + 2n`
/// and `t + 3n` below `params.x` from `src` to `dst`, both bound at the
/// copy's offsets. The ranges never overlap (the blit's own rule), so the
/// order of the threads does not matter.
pub(crate) const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void vm_copy_buffer(device uint *dst [[buffer(0)]],
                           device const uint *src [[buffer(1)]],
                           constant uint4 &params [[buffer(2)]],
                           uint tid [[thread_position_in_grid]],
                           uint threads [[threads_per_grid]]) {
    uint words = params.x;
    for (uint k = 0u; k < 4u; ++k) {
        uint w = tid + k * threads;
        if (w < words) {
            dst[w] = src[w];
        }
    }
}
"#;

pub(crate) const FUNCTION: &str = "vm_copy_buffer";
/// Destination buffer slot of [`MSL`].
pub(crate) const DST_INDEX: u8 = 0;
/// Source buffer slot of [`MSL`].
pub(crate) const SRC_INDEX: u8 = 1;
/// `setBytes` slot of [`MSL`]'s word count.
pub(crate) const PARAMS_INDEX: u8 = 2;
/// Threads of one threadgroup.
pub(crate) const THREADS_PER_GROUP: u64 = 64;
/// Words one thread copies.
const WORDS_PER_THREAD: u64 = 4;
/// The largest copy kept: small and medium copies, where the encoder split
/// costs more than the copy. Larger ones keep the blit.
pub(crate) const MAX_LEN: u64 = 1 << 20;

/// `VICTORY_METAL_COPY_BUFFER_IN_CS` on ([`parse`]); read once.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var_os("VICTORY_METAL_COPY_BUFFER_IN_CS").as_deref());
        if on {
            tracing::info!("[vm-copy-buf-cs] on: guest buffer copies between dispatches stay in the compute encoder");
        }
        on
    })
}

/// Unset, empty and `1` (trimmed) are on; `0`, `off` and any other value
/// keep the blit (before the default flip only `1` was on).
fn parse(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| matches!(v.to_str().map(str::trim), Some("" | "1")))
}

/// Whether the kernel can make a copy of `len` bytes from byte `src_offset`
/// of its source buffer to byte `dst_offset` of its destination: a copy
/// the blit takes (`byte_copy` false: the guest ranges are 4-byte aligned
/// and do not overlap) whose buffer offsets and length are multiples of 4
/// (the kernel's buffer bindings are word aligned), of 4 to [`MAX_LEN`]
/// bytes.
pub(crate) fn eligible(src_offset: u64, dst_offset: u64, len: u64, byte_copy: bool) -> bool {
    !byte_copy && len != 0 && len <= MAX_LEN && (src_offset | dst_offset | len).is_multiple_of(4)
}

/// The threadgroups of a copy of `len` bytes: enough threads that four
/// words each cover every word, at least one.
pub(crate) fn groups(len: u64) -> u64 {
    (len / 4).div_ceil(THREADS_PER_GROUP * WORDS_PER_THREAD).max(1)
}

/// The `setBytes` of a copy of `len` bytes: its word count.
pub(crate) fn params(len: u64) -> [u8; 16] {
    debug_assert!(len <= MAX_LEN && len.is_multiple_of(4));
    let mut bytes = [0; 16];
    bytes[..4].copy_from_slice(&((len / 4) as u32).to_le_bytes());
    bytes
}

/// One eligible copy, its buffers named by keys (the buffer handles).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferCopy<K> {
    pub(crate) src: K,
    pub(crate) src_offset: u64,
    pub(crate) dst: K,
    pub(crate) dst_offset: u64,
    pub(crate) len: u64,
}

/// A guest buffer op a compute encoder keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kept<K> {
    Write(Write<K>),
    Copy(BufferCopy<K>),
}

/// One helper dispatch of a run of kept ops, indices into the run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Helper {
    /// The value writes `range` (one buffer) by `metal_write_in_cs`'s kernel.
    Write { range: Range<usize>, params: Vec<u8> },
    /// The copy at `at` by [`MSL`].
    Copy { at: usize, params: [u8; 16], groups: u64 },
}

/// The helper dispatches of `kept`, in op order: each run of value writes
/// as `metal_write_in_cs` batches it, each copy as its own dispatch. A copy
/// between two writes to one buffer splits their batch, so it reads what
/// the first wrote and the second overwrites what it copied, as the blits
/// did.
pub(crate) fn helpers<K: PartialEq + Copy>(kept: &[Kept<K>]) -> Vec<Helper> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < kept.len() {
        match kept[at] {
            Kept::Copy(copy) => {
                out.push(Helper::Copy { at, params: params(copy.len), groups: groups(copy.len) });
                at += 1;
            }
            Kept::Write(_) => {
                let writes: Vec<Write<K>> = kept[at..].iter().map_while(|op| match op {
                    Kept::Write(write) => Some(*write),
                    Kept::Copy(_) => None,
                }).collect();
                for (range, params) in write_in_cs::batches(&writes) {
                    out.push(Helper::Write { range: at + range.start..at + range.end, params });
                }
                at += writes.len();
            }
        }
    }
    out
}

/// One op of a merged compute pass as [`live_passes`] sees it.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PassOp<'a> {
    /// A dispatch, by its shader hash.
    Dispatch(&'a str),
    /// A kept value write or buffer copy.
    Kept,
    /// A title barrier or a skin fill.
    Other,
}

/// One pass live mode would have encoded inside a merged one: its ops and
/// its dispatches, both indices into the merged pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LivePass {
    pub(crate) ops: Range<usize>,
    pub(crate) cmds: Range<usize>,
}

/// The passes live mode would have encoded for the merged pass `ops`, in
/// order. A pass ends after its last dispatch before the first dispatch
/// past a kept op that `joins(head, next)` (the live join rule from that
/// pass's head) refuses; the next pass starts at that dispatch, its own
/// head, and the ops between them go by their blits. The first pass starts
/// at op 0, the last ends with `ops`. Shadow profiling plans each, so a
/// merge it alone made never shows and no live pass goes uncounted.
pub(crate) fn live_passes<'a>(ops: impl IntoIterator<Item = PassOp<'a>>, joins: impl Fn(&str, &str) -> bool) -> Vec<LivePass> {
    let mut passes = Vec::new();
    let mut head: Option<&str> = None;
    let (mut from, mut first_cmd, mut cmds, mut end, mut len, mut seen_kept) = (0, 0, 0, 0, 0, false);
    for (at, op) in ops.into_iter().enumerate() {
        len = at + 1;
        match op {
            PassOp::Dispatch(hash) => {
                if seen_kept && head.is_some_and(|head| !joins(head, hash)) {
                    passes.push(LivePass { ops: from..end, cmds: first_cmd..cmds });
                    (from, first_cmd, head) = (at, cmds, None);
                }
                head = head.or(Some(hash));
                (seen_kept, cmds, end) = (false, cmds + 1, at + 1);
            }
            PassOp::Kept => seen_kept = true,
            PassOp::Other => {}
        }
    }
    passes.push(LivePass { ops: from..len, cmds: first_cmd..cmds });
    passes
}

static IN_CS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static RETRIES: AtomicU64 = AtomicU64::new(0);
static EVENTS: AtomicU64 = AtomicU64::new(0);

/// Counts copies encoded in a compute encoder (`in_cs`, `bytes` of them)
/// and copies between two dispatches that kept the blit (`fallback`). Logs
/// the totals at powers of two.
pub(crate) fn note(in_cs: u64, bytes: u64, fallback: u64) {
    tally(in_cs, bytes, fallback, 0);
}

/// Counts a pass that took copies and failed, encoded again split at them.
pub(crate) fn note_retry() {
    tally(0, 0, 0, 1);
}

fn tally(in_cs: u64, bytes: u64, fallback: u64, retries: u64) {
    let totals = [
        IN_CS.fetch_add(in_cs, Ordering::Relaxed) + in_cs,
        BYTES.fetch_add(bytes, Ordering::Relaxed) + bytes,
        FALLBACK.fetch_add(fallback, Ordering::Relaxed) + fallback,
        RETRIES.fetch_add(retries, Ordering::Relaxed) + retries,
    ];
    let events = EVENTS.fetch_add(1, Ordering::Relaxed) + 1;
    if events.is_power_of_two() || retries != 0 {
        tracing::info!(in_cs = totals[0], bytes = totals[1], fallback = totals[2], retries = totals[3], events, "[vm-copy-buf-cs]");
    }
}

/// The encoder side: the kernel's pipeline and the helper dispatches of a
/// pass's kept ops, over `metal_render`'s ops.
#[cfg(windows)]
mod encoder {
    use std::sync::OnceLock;

    use victory_metal::{Buffer, Device, sys};

    use crate::backend::metal_render::MetalOp;

    /// The buffer copy kernel of `VICTORY_METAL_COPY_BUFFER_IN_CS`, built by
    /// [`build_copy_in_cs_pipeline`] when the first blit copy is made.
    static COPY_IN_CS_PIPELINE: OnceLock<Option<victory_metal::ComputePipeline>> = OnceLock::new();

    /// Builds the buffer copy kernel once, with the lever on. Called where a
    /// blit copy is made (`gpu_copy`), never under the submission locks.
    pub(crate) fn build_copy_in_cs_pipeline(device: &Device) {
        if !super::enabled() { return; }
        COPY_IN_CS_PIPELINE.get_or_init(|| device.compute_pipeline_msl(super::MSL, super::FUNCTION)
            .inspect_err(|error| tracing::warn!(%error, "[vm-copy-buf-cs] copy kernel unavailable: copies keep the blit"))
            .ok());
    }

    /// The buffer copy kernel if already built: `None` with the lever off,
    /// before any blit copy was made or when it failed to build (copies keep
    /// the blit). Never compiles: the encoder calls it under the submission and
    /// ring locks.
    pub(crate) fn copy_in_cs_pipeline() -> Option<&'static victory_metal::ComputePipeline> {
        COPY_IN_CS_PIPELINE.get().and_then(Option::as_ref)
    }

    /// One helper dispatch of the guest buffer ops a compute encoder keeps.
    pub(crate) enum KeptHelper<'a> {
        /// [`crate::backend::metal_write_in_cs`]: destination and `setBytes` list.
        Write { dst: &'a Buffer, params: Vec<u8> },
        /// [`super`]: both buffers at their offsets, the word count and the
        /// threadgroups.
        Copy { src: &'a Buffer, src_offset: u64, dst: &'a Buffer, dst_offset: u64, params: [u8; 16], groups: u64 },
    }

    /// The value writes and buffer copies of `ops[range]` kept in a compute
    /// encoder, as helper dispatches in op order
    /// ([`super::helpers`]).
    pub(crate) fn kept_in_cs_helpers<'a>(ops: &[&'a MetalOp]) -> Vec<KeptHelper<'a>> {
        use super::{BufferCopy, Helper, Kept, helpers};
        use crate::backend::metal_write_in_cs::Write;
        let kept: Vec<Kept<sys::obj_handle_t>> = ops.iter().map(|op| match op {
            MetalOp::WriteBuffer { dst, offset, value, bytes, .. } =>
                Kept::Write(Write { key: dst.handle(), offset: *offset, value: *value, bytes: *bytes }),
            MetalOp::CopyBuffer { src, src_offset, dst, dst_offset, len, .. } => Kept::Copy(BufferCopy {
                src: src.handle(), src_offset: *src_offset, dst: dst.handle(), dst_offset: *dst_offset, len: *len,
            }),
            _ => unreachable!("planned kept buffer ops"),
        }).collect();
        helpers(&kept).into_iter().map(|helper| match helper {
            Helper::Write { range, params } => {
                let MetalOp::WriteBuffer { dst, .. } = ops[range.start] else { unreachable!("a write batch") };
                KeptHelper::Write { dst, params }
            }
            Helper::Copy { at, params, groups } => {
                let MetalOp::CopyBuffer { src, src_offset, dst, dst_offset, .. } = ops[at] else { unreachable!("a copy") };
                KeptHelper::Copy { src, src_offset: *src_offset, dst, dst_offset: *dst_offset, params, groups }
            }
        }).collect()
    }

    /// Whether `op` is a guest buffer op the compute encoder can keep: a value
    /// write with its kernel (`writes`), a blit copy with its (`copies`).
    pub(crate) fn kept_in_cs(op: &MetalOp, writes: bool, copies: bool) -> bool {
        match op {
            MetalOp::WriteBuffer { offset, bytes, .. } => writes && crate::backend::metal_write_in_cs::eligible(*offset, *bytes),
            MetalOp::CopyBuffer { src_offset, dst_offset, len, byte_copy, .. } =>
                copies && super::eligible(*src_offset, *dst_offset, *len, *byte_copy),
            _ => false,
        }
    }

    /// Whether `op` is a guest buffer op a compute pass holds: within a pass's
    /// ops only kept ones ([`kept_in_cs`]) are.
    pub(crate) fn kept_kind(op: &MetalOp) -> bool {
        matches!(op, MetalOp::WriteBuffer { .. } | MetalOp::CopyBuffer { .. })
    }

    /// The bytes of the buffer copies a compute pass's ops `ops` hold, for
    /// the GPU profile: the copy traffic their blit encoder carried.
    pub(crate) fn kept_copy_bytes(ops: &[&MetalOp]) -> u64 {
        ops.iter().map(|op| match op { MetalOp::CopyBuffer { len, .. } => *len, _ => 0 }).sum()
    }

    /// The length of the gap of barriers, skin fills, value writes and copies
    /// between a pass and the next dispatch, `after` the pass, whose writes
    /// (`writes` on) and copies (`copies` on) count as fallbacks once their
    /// blit encodes them: `0` when no dispatch follows the gap.
    pub(crate) fn trailing_fallback_gap(after: &[&MetalOp], writes: bool, copies: bool) -> usize {
        let gap = after.iter().take_while(|op| matches!(op,
            MetalOp::UavBarrier(_) | MetalOp::SkinFill(_) | MetalOp::WriteBuffer { .. } | MetalOp::CopyBuffer { .. })).count();
        if (writes || copies) && matches!(after.get(gap), Some(MetalOp::Compute(_))) { gap } else { 0 }
    }

    /// Counts the value writes (`writes`) and copies (`copies`) of `blitted`,
    /// the part of a buffer blit run in a pass's fallback gap, as fallbacks.
    pub(crate) fn note_blit_fallbacks(blitted: &[&MetalOp], writes: bool, copies: bool) {
        let count = |on: bool, kind: fn(&MetalOp) -> bool| if on { blitted.iter().filter(|op| kind(op)).count() as u64 } else { 0 };
        let written = count(writes, |op| matches!(op, MetalOp::WriteBuffer { .. }));
        let copied = count(copies, |op| matches!(op, MetalOp::CopyBuffer { byte_copy: false, .. }));
        if written != 0 { crate::backend::metal_write_in_cs::note(0, 0, written); }
        if copied != 0 { super::note(0, 0, copied); }
    }

    /// [`super::live_passes`] of a compute pass's ops `ops`.
    pub(crate) fn live_passes_in(ops: &[&MetalOp], joins: impl Fn(&str, &str) -> bool) -> Vec<super::LivePass> {
        super::live_passes(ops.iter().map(|op| match op {
            MetalOp::Compute(cmd) => super::PassOp::Dispatch(cmd.shader.hash.as_str()),
            op if kept_kind(op) => super::PassOp::Kept,
            _ => super::PassOp::Other,
        }), joins)
    }

    /// Counts a pass that took the kept ops in `ops` and failed, encoded again
    /// split at them: once per lever whose ops it held.
    pub(crate) fn note_kept_retry(ops: &[&MetalOp]) {
        if ops.iter().any(|op| matches!(op, MetalOp::WriteBuffer { .. })) {
            crate::backend::metal_write_in_cs::note_retry();
        }
        if ops.iter().any(|op| matches!(op, MetalOp::CopyBuffer { .. })) {
            super::note_retry();
        }
    }
}

#[cfg(windows)]
pub(crate) use encoder::{
    KeptHelper, build_copy_in_cs_pipeline, copy_in_cs_pipeline, kept_copy_bytes, kept_in_cs, kept_in_cs_helpers, kept_kind,
    live_passes_in, note_blit_fallbacks, note_kept_retry, trailing_fallback_gap,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn write(key: u8, offset: u64, value: u64, bytes: usize) -> Kept<u8> {
        Kept::Write(Write { key, offset, value, bytes })
    }

    fn copy(src: u8, src_offset: u64, dst: u8, dst_offset: u64, len: u64) -> Kept<u8> {
        Kept::Copy(BufferCopy { src, src_offset, dst, dst_offset, len })
    }

    type Memory = HashMap<u8, Vec<u8>>;

    fn memory() -> Memory {
        (1..=3u8).map(|key| (key, (0..4096u32).map(|n| (n as u8) ^ key.wrapping_mul(37)).collect())).collect()
    }

    /// What the blits do: each op in order on the bytes.
    fn blits(memory: &mut Memory, kept: &[Kept<u8>]) {
        for op in kept {
            match *op {
                Kept::Write(w) => {
                    let at = w.offset as usize;
                    memory.get_mut(&w.key).unwrap()[at..at + w.bytes].copy_from_slice(&w.value.to_le_bytes()[..w.bytes]);
                }
                Kept::Copy(c) => {
                    let bytes = memory[&c.src][c.src_offset as usize..(c.src_offset + c.len) as usize].to_vec();
                    let at = c.dst_offset as usize;
                    memory.get_mut(&c.dst).unwrap()[at..at + bytes.len()].copy_from_slice(&bytes);
                }
            }
        }
    }

    fn word(memory: &Memory, key: u8, index: usize) -> u32 {
        u32::from_le_bytes(memory[&key][index * 4..index * 4 + 4].try_into().unwrap())
    }

    fn set_word(memory: &mut Memory, key: u8, index: usize, value: u32) {
        memory.get_mut(&key).unwrap()[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn words(bytes: &[u8]) -> Vec<u32> {
        bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
    }

    /// What the helper dispatches do, run as the kernels are written:
    /// `metal_write_in_cs`'s one thread in list order, and every thread of
    /// the copy grid (in reverse, so a race between threads would show).
    fn kernels(memory: &mut Memory, kept: &[Kept<u8>]) {
        for helper in helpers(kept) {
            match helper {
                Helper::Write { range, params } => {
                    let key = match kept[range.start] { Kept::Write(w) => w.key, Kept::Copy(_) => panic!("a write batch") };
                    let list = words(&params);
                    for entry in list[4..].chunks_exact(4).take(list[0] as usize) {
                        set_word(memory, key, entry[0] as usize, entry[2]);
                        if entry[1] == 2 {
                            set_word(memory, key, entry[0] as usize + 1, entry[3]);
                        }
                    }
                }
                Helper::Copy { at, params, groups } => {
                    let Kept::Copy(c) = kept[at] else { panic!("a copy") };
                    let count = words(&params)[0];
                    let threads = (groups * THREADS_PER_GROUP) as u32;
                    let (src, dst) = ((c.src_offset / 4) as usize, (c.dst_offset / 4) as usize);
                    for tid in (0..threads).rev() {
                        for k in 0..4u32 {
                            let w = tid + k * threads;
                            if w < count {
                                let value = word(memory, c.src, src + w as usize);
                                set_word(memory, c.dst, dst + w as usize, value);
                            }
                        }
                    }
                }
            }
        }
    }

    fn assert_parity(kept: &[Kept<u8>]) {
        let (mut expected, mut actual) = (memory(), memory());
        blits(&mut expected, kept);
        kernels(&mut actual, kept);
        assert_eq!(actual, expected, "{kept:?}");
    }

    #[test]
    fn on_unset_empty_or_one_and_off_otherwise() {
        use std::ffi::OsStr;
        assert!(parse(None));
        for on in ["", "1", " 1 ", "1\n"] {
            assert!(parse(Some(OsStr::new(on))), "{on:?}");
        }
        for off in ["0", " 0 ", "off", "OFF", "false", "2", "on", "true", "shadow", "01", "1.0"] {
            assert!(!parse(Some(OsStr::new(off))), "{off:?}");
        }
    }

    #[test]
    fn only_aligned_blit_copies_up_to_the_limit_are_eligible() {
        assert!(eligible(0, 0, 4, false));
        assert!(eligible(4, 0x1_0000, 12, false));
        assert!(eligible(0, 0, MAX_LEN, false));
        // Byte copies (unaligned or overlapping guest ranges) keep their pass.
        assert!(!eligible(0, 0, 4, true));
        // Empty, unaligned sizes and offsets.
        for len in [0, 1, 2, 3, 5, 6, 7, 13] {
            assert!(!eligible(0, 0, len, false), "{len} bytes");
        }
        for offset in [1, 2, 3, 6] {
            assert!(!eligible(offset, 0, 4, false), "src offset {offset}");
            assert!(!eligible(0, offset, 4, false), "dst offset {offset}");
        }
        // Large copies keep the blit.
        assert!(!eligible(0, 0, MAX_LEN + 4, false));
        assert!(!eligible(0, 0, u64::MAX - 3, false));
    }

    #[test]
    fn the_grid_covers_every_word_and_no_more_than_one_group_extra() {
        for len in [4, 8, 252, 256, 1020, 1024, 1028, 4096, 65_536, MAX_LEN - 4, MAX_LEN] {
            let count = len / 4;
            let groups = groups(len);
            let per_group = THREADS_PER_GROUP * WORDS_PER_THREAD;
            assert!(groups * per_group >= count, "{len}");
            assert!((groups - 1) * per_group < count, "{len}");
            assert_eq!(words(&params(len))[0] as u64, count);
            assert_eq!(&params(len)[4..], &[0; 12]);
        }
        assert_eq!(groups(MAX_LEN), MAX_LEN / 4 / 256);
    }

    #[test]
    fn copies_split_write_batches_and_keep_op_order() {
        let kept = [
            write(1, 0, 1, 4), write(1, 4, 2, 4),
            copy(1, 0, 2, 0, 8),
            write(1, 0, 3, 4), write(2, 8, 4, 8),
            copy(2, 0, 3, 64, 16), copy(3, 64, 1, 128, 16),
        ];
        let shape: Vec<_> = helpers(&kept).into_iter().map(|helper| match helper {
            Helper::Write { range, .. } => format!("w{}..{}", range.start, range.end),
            Helper::Copy { at, .. } => format!("c{at}"),
        }).collect();
        assert_eq!(shape, ["w0..2", "c2", "w3..4", "w4..5", "c5", "c6"]);
        assert_parity(&kept);
    }

    #[test]
    fn a_copy_reads_an_earlier_write_and_a_later_write_wins() {
        // Read after write and write after read on the same words.
        assert_parity(&[write(1, 16, 0xDEAD_BEEF, 4), copy(1, 16, 2, 32, 4), write(2, 32, 7, 4)]);
        // Write after write through a copy into the written words.
        assert_parity(&[write(2, 0, 0x1122_3344_5566_7788, 8), copy(1, 0, 2, 0, 16)]);
        // A copy chain through a third buffer.
        assert_parity(&[copy(1, 0, 2, 1024, 512), copy(2, 1024, 3, 0, 512), write(3, 4, 9, 4)]);
    }

    #[test]
    fn disjoint_ranges_of_one_buffer_copy_as_the_blit() {
        // Same buffer, ranges side by side (the blit's non-overlap rule).
        assert_parity(&[copy(1, 0, 1, 256, 256)]);
        assert_parity(&[copy(1, 260, 1, 4, 252)]);
        // Unaligned-to-the-grid sizes copy their tail words and nothing past.
        for len in [4, 12, 1020, 1028, 2044] {
            assert_parity(&[copy(2, 0, 3, 2048, len)]);
        }
    }

    #[test]
    fn writes_alone_batch_as_without_copies() {
        let kept = [write(1, 0, 1, 4), write(1, 8, 2, 8), write(2, 0, 3, 4)];
        let plain: Vec<_> = kept.iter().map(|op| match op { Kept::Write(w) => *w, Kept::Copy(_) => unreachable!() }).collect();
        let expected: Vec<_> = write_in_cs::batches(&plain).into_iter()
            .map(|(range, params)| Helper::Write { range, params }).collect();
        assert_eq!(helpers(&kept), expected);
        assert_parity(&kept);
    }

    /// The live passes of `ops` (`p` a particle dispatch, `u` an unlisted
    /// one, `k` a kept op, `b` a barrier) where only like heads join.
    fn passes(ops: &str) -> Vec<(Range<usize>, Range<usize>)> {
        let ops = ops.chars().map(|op| match op {
            'p' => PassOp::Dispatch("particle"),
            'u' => PassOp::Dispatch("unlisted"),
            'k' => PassOp::Kept,
            _ => PassOp::Other,
        });
        live_passes(ops, |head, next| head == next).into_iter().map(|pass| (pass.ops, pass.cmds)).collect()
    }

    #[test]
    fn every_live_pass_of_a_merged_pass_is_planned() {
        // Both particle pairs, each its own live pass, with the unlisted
        // pair between them under its own head.
        assert_eq!(passes("ppkuukpp"), [(0..2, 0..2), (3..5, 2..4), (6..8, 4..6)]);
        // Barriers before a split go by the blits; the last pass keeps its tail.
        assert_eq!(passes("pbkbubkpb"), [(0..1, 0..1), (4..5, 1..2), (7..9, 2..3)]);
        // A join across a kept op or no kept op at all keeps one pass.
        assert_eq!(passes("ppkpp"), [(0..5, 0..4)]);
        assert_eq!(passes("ppuu"), [(0..4, 0..4)]);
        assert_eq!(passes("bpkpb"), [(0..5, 0..2)]);
        // An unlisted head before a kept op: the particle pair after it is
        // its own pass, under its own head.
        let split = passes("uukpp");
        assert_eq!(split, [(0..2, 0..2), (3..5, 2..4)]);
        let heads: String = split.iter().map(|(ops, _)| char::from(b"uukpp"[ops.start])).collect();
        assert_eq!(heads, "up");
    }

    #[test]
    fn no_ops_no_dispatch() {
        assert!(helpers::<u8>(&[]).is_empty());
    }
}
