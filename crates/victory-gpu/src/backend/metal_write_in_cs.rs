//! `VICTORY_METAL_WRITE_BUFFER_IN_CS` (default on since the Wave 8 Series S
//! ABBA `wave8-1b-ss-clean-pack-abba`; `0`, `off` or `false` turns it off,
//! keeping the blit): a guest immediate
//! value write (`MetalOp::WriteBuffer`) between two dispatches of one compute
//! run stays in the run's compute encoder instead of splitting it into
//! `[compute] [barrier] [blit] [barrier] [compute]`.
//!
//! In the encoder, a contiguous group of such writes becomes one dispatch per
//! destination buffer of a one-thread kernel ([`MSL`]) that stores the writes
//! in order. A serial encoder orders that dispatch after the title dispatch
//! before it and before the one after it; a concurrent one fences it on both
//! sides (`fill_compute_pass_plan`). The encoder itself gets the memory order
//! event barrier on both sides the blit had, so the write is still ordered
//! after every earlier encoder and before every later one. Its CPU-visible
//! value is published only once the encoder was accepted, as for the blit.
//!
//! A write the kernel cannot express ([`eligible`]) keeps the blit. A run
//! takes a write only when the dispatch after it would head an encoder of
//! the run's concurrency mode, and is concurrent only when every part
//! between its writes would be on its own; the guest queue treats a kept
//! (or recorded, eligible) write as not ending the encoder for its list
//! boundary barriers. A pass that took writes and failed (merged depth
//! sync, refused encoder) gives back what it staged and is encoded again
//! split at its writes, as without the lever. Crash-report notes of the
//! writes wait for the buffer's commit.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

/// The helper kernel: `writes[0].x` is the count `n`; `writes[1..=n]` are
/// `(word index, words (1 or 2), low word, high word)`, stored in order by
/// one thread, so a later write to the same word wins as with the blits.
pub(crate) const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void vm_write_buffer(device uint *dst [[buffer(0)]],
                            constant uint4 *writes [[buffer(1)]]) {
    uint count = writes[0].x;
    for (uint k = 1; k <= count; ++k) {
        uint4 w = writes[k];
        dst[w.x] = w.z;
        if (w.y == 2u) {
            dst[w.x + 1u] = w.w;
        }
    }
}
"#;

pub(crate) const FUNCTION: &str = "vm_write_buffer";
/// Destination buffer slot of [`MSL`].
pub(crate) const DST_INDEX: u8 = 0;
/// `setBytes` slot of [`MSL`]'s write list.
pub(crate) const PARAMS_INDEX: u8 = 1;
/// Writes in one dispatch: a header and the entries fill `setBytes`'s 4 KiB.
pub(crate) const MAX_WRITES: usize = 4096 / ENTRY_BYTES - 1;
const ENTRY_BYTES: usize = 16;

/// `VICTORY_METAL_WRITE_BUFFER_IN_CS`, on unless `0`; read once.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var_os("VICTORY_METAL_WRITE_BUFFER_IN_CS").as_deref());
        if on {
            tracing::info!("[vm-write-buf-cs] on: guest value writes between dispatches stay in the compute encoder");
        }
        on
    })
}

/// On unless `0`, `off` or `false` (trimmed, any case;
/// [`super::metal_switch::default_on`]), which keep the blit.
fn parse(value: Option<&std::ffi::OsStr>) -> bool {
    super::metal_switch::default_on(value.map(|v| v.to_str().unwrap_or("")))
}

/// Whether the kernel can make a write of `bytes` at byte `offset` of its
/// buffer: 4 or 8 bytes at a 4-byte aligned offset whose words index with
/// 32 bits. Anything else keeps the blit.
pub(crate) fn eligible(offset: u64, bytes: usize) -> bool {
    matches!(bytes, 4 | 8)
        && offset % 4 == 0
        && offset.checked_add(bytes as u64).is_some_and(|end| end / 4 <= u64::from(u32::MAX))
}

/// One eligible write, its destination named by `key` (the buffer handle).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Write<K> {
    pub(crate) key: K,
    pub(crate) offset: u64,
    pub(crate) value: u64,
    pub(crate) bytes: usize,
}

/// The helper dispatches of `writes`, in order: runs of consecutive writes
/// to one buffer, at most [`MAX_WRITES`] each, with their `setBytes` list.
pub(crate) fn batches<K: PartialEq + Copy>(writes: &[Write<K>]) -> Vec<(Range<usize>, Vec<u8>)> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < writes.len() {
        let key = writes[start].key;
        let len = writes[start..].iter().take(MAX_WRITES).take_while(|w| w.key == key).count();
        let range = start..start + len;
        out.push((range.clone(), params(&writes[range])));
        start += len;
    }
    out
}

fn params<K>(writes: &[Write<K>]) -> Vec<u8> {
    debug_assert!(writes.len() <= MAX_WRITES);
    let mut bytes = Vec::with_capacity((writes.len() + 1) * ENTRY_BYTES);
    let mut word = |w: u32| bytes.extend_from_slice(&w.to_le_bytes());
    for w in [writes.len() as u32, 0, 0, 0] { word(w); }
    for w in writes {
        debug_assert!(eligible(w.offset, w.bytes));
        word((w.offset / 4) as u32);
        word((w.bytes / 4) as u32);
        word(w.value as u32);
        word(if w.bytes == 8 { (w.value >> 32) as u32 } else { 0 });
    }
    bytes
}

static IN_CS: AtomicU64 = AtomicU64::new(0);
static SAVED_SPLITS: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static RETRIES: AtomicU64 = AtomicU64::new(0);
static EVENTS: AtomicU64 = AtomicU64::new(0);

/// Counts writes encoded in a compute encoder (`in_cs`), the blit splits
/// that saved (`saved_splits`: one per contiguous group, each an
/// `[blit] [compute]` pair of encoders) and writes between two dispatches
/// that kept the blit (`fallback`). Logs the totals at powers of two.
pub(crate) fn note(in_cs: u64, saved_splits: u64, fallback: u64) {
    tally(in_cs, saved_splits, fallback, 0);
}

/// Counts a pass that took writes and failed (its merged depth sync or its
/// encoder), encoded again split at its writes (`retries`).
pub(crate) fn note_retry() {
    tally(0, 0, 0, 1);
}

fn tally(in_cs: u64, saved_splits: u64, fallback: u64, retries: u64) {
    let totals = [
        IN_CS.fetch_add(in_cs, Ordering::Relaxed) + in_cs,
        SAVED_SPLITS.fetch_add(saved_splits, Ordering::Relaxed) + saved_splits,
        FALLBACK.fetch_add(fallback, Ordering::Relaxed) + fallback,
        RETRIES.fetch_add(retries, Ordering::Relaxed) + retries,
    ];
    let events = EVENTS.fetch_add(1, Ordering::Relaxed) + 1;
    if events.is_power_of_two() || retries != 0 {
        tracing::info!(in_cs = totals[0], saved_splits = totals[1], fallback = totals[2], retries = totals[3], events, "[vm-write-buf-cs]");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(key: u8, offset: u64, value: u64, bytes: usize) -> Write<u8> {
        Write { key, offset, value, bytes }
    }

    fn words(bytes: &[u8]) -> Vec<u32> {
        bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
    }

    #[test]
    fn the_lever_is_on_unless_turned_off() {
        use std::ffi::OsStr;
        assert!(parse(None), "on by default");
        for on in ["", "1", " 1\n", "on", "true", "2"] {
            assert!(parse(Some(OsStr::new(on))), "{on:?}");
        }
        for off in ["0", " 0 ", "off", "FALSE"] {
            assert!(!parse(Some(OsStr::new(off))), "{off:?}");
        }
    }

    #[test]
    fn only_aligned_four_and_eight_byte_writes_are_eligible() {
        assert!(eligible(0, 4));
        assert!(eligible(4, 8));
        assert!(eligible(0x1_0000, 8));
        // Size: the blit takes everything else.
        for bytes in [0, 1, 2, 3, 5, 6, 7, 12, 16] {
            assert!(!eligible(0, bytes), "{bytes} bytes");
        }
        // Alignment.
        for offset in [1, 2, 3, 6] {
            assert!(!eligible(offset, 4), "offset {offset}");
        }
        // Words past 32 bits.
        let last = u64::from(u32::MAX) * 4;
        assert!(eligible(last - 4, 4));
        assert!(!eligible(last, 4));
        assert!(!eligible(last - 4, 8));
        assert!(!eligible(u64::MAX - 3, 4));
    }

    #[test]
    fn a_batch_lists_its_writes_in_order() {
        let writes = [write(1, 16, 0xAABB_CCDD, 4), write(1, 8, 0x1122_3344_5566_7788, 8), write(1, 16, 7, 4)];
        let out = batches(&writes);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, 0..3);
        assert_eq!(words(&out[0].1), [
            3, 0, 0, 0,
            4, 1, 0xAABB_CCDD, 0,
            2, 2, 0x5566_7788, 0x1122_3344,
            // The same word again: listed after, so it wins.
            4, 1, 7, 0,
        ]);
    }

    #[test]
    fn a_new_buffer_starts_a_new_dispatch_in_order() {
        let writes = [write(1, 0, 1, 4), write(2, 0, 2, 4), write(2, 4, 3, 4), write(1, 4, 4, 4)];
        let ranges: Vec<_> = batches(&writes).into_iter().map(|(range, _)| range).collect();
        assert_eq!(ranges, [0..1, 1..3, 3..4]);
    }

    #[test]
    fn a_long_run_splits_at_the_set_bytes_limit() {
        let writes: Vec<_> = (0..MAX_WRITES as u64 * 2 + 3).map(|n| write(1, n * 4, n, 4)).collect();
        let out = batches(&writes);
        let ranges: Vec<_> = out.iter().map(|(range, _)| range.clone()).collect();
        assert_eq!(ranges, [0..MAX_WRITES, MAX_WRITES..2 * MAX_WRITES, 2 * MAX_WRITES..2 * MAX_WRITES + 3]);
        for (range, bytes) in &out {
            assert!(bytes.len() <= 4096);
            assert_eq!(bytes.len(), (range.len() + 1) * ENTRY_BYTES);
            assert_eq!(words(bytes)[0] as usize, range.len());
        }
    }

    #[test]
    fn no_writes_no_dispatch() {
        assert!(batches::<u8>(&[]).is_empty());
    }
}
