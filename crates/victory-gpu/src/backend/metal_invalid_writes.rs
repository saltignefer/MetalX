//! Guest memory writes of a command buffer that is never committed (its
//! recording failed: a lost fence or event without a stand-in, a batched
//! depth synchronization or retry pass that failed on an encode worker).
//! `VICTORY_METAL_INVALID_CB_WRITES`, on by default (`0` turns it off).
//!
//! The rule: write on the CPU what is known without the GPU, never what the
//! GPU would have computed.
//! - Immediate values (`MetalOp::WriteBuffer`, from `Written::Value`): the
//!   value is written on the CPU after every earlier submission completed
//!   and before any later one is committed (the commit holds the native
//!   state), so a later buffer's write to the same address lands last.
//! - GPU and system timestamps never reach Metal: they are CPU work of the
//!   queue, already run when a failed flight completes. Nothing changes.
//! - Data the GPU would have copied or computed (buffer copies, texture to
//!   buffer copies, byte copies, UAV writeback): nothing is written, memory
//!   keeps its contents; counted with a WARN (first ones) naming the
//!   address. Byte copies are no longer marked written.
//!
//! `VICTORY_METAL_FORCE_INVALID_CB=N` (test switch, off by default): every
//! N-th command buffer that carries an immediate value write is made
//! invalid before its commit, so the path above runs in a real run.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub(crate) fn parse_enabled(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("VICTORY_METAL_INVALID_CB_WRITES").ok().as_deref()))
}

pub(crate) fn parse_force(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(0)
}

/// Whether the command buffer carrying immediate value writes, counted now,
/// is one the test switch makes invalid.
pub(crate) fn force_invalid() -> bool {
    static EVERY: OnceLock<u64> = OnceLock::new();
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let every = *EVERY.get_or_init(|| parse_force(std::env::var("VICTORY_METAL_FORCE_INVALID_CB").ok().as_deref()));
    every != 0 && (SEEN.fetch_add(1, Ordering::Relaxed) + 1).is_multiple_of(every) && {
        COUNTS[Count::Forced as usize].fetch_add(1, Ordering::Relaxed);
        true
    }
}

/// What a recorded command buffer writes into guest memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Effect {
    /// An immediate value the CPU knows.
    Value,
    /// Data only the GPU would have produced.
    Lost(Lost),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lost {
    CopyBuffer,
    CopyTextureToBuffer,
    ByteCopy,
    Writeback,
}

impl Lost {
    fn key(self) -> &'static str {
        match self {
            Self::CopyBuffer => "copy_buffer",
            Self::CopyTextureToBuffer => "copy_texture_to_buffer",
            Self::ByteCopy => "byte_copy",
            Self::Writeback => "writeback",
        }
    }
}

#[derive(Clone, Copy)]
enum Count {
    Values,
    /// Values written before every earlier submission completed (the wait
    /// returned early): their order against earlier writes is not proven.
    OrderUnproven,
    Forced,
    CopyBuffer,
    CopyTextureToBuffer,
    ByteCopy,
    Writeback,
}

static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

fn lost_count(kind: Lost) -> Count {
    match kind {
        Lost::CopyBuffer => Count::CopyBuffer,
        Lost::CopyTextureToBuffer => Count::CopyTextureToBuffer,
        Lost::ByteCopy => Count::ByteCopy,
        Lost::Writeback => Count::Writeback,
    }
}

/// The wait for earlier submissions returned before they completed.
pub(crate) fn note_order_unproven() {
    COUNTS[Count::OrderUnproven as usize].fetch_add(1, Ordering::Relaxed);
}

/// An invalid buffer's immediate value written on the CPU.
pub(crate) fn note_value_written() {
    COUNTS[Count::Values as usize].fetch_add(1, Ordering::Relaxed);
}

/// Guest memory an invalid buffer would have written and did not.
pub(crate) fn note_lost(kind: Lost, address: u64, len: u64) {
    COUNTS[lost_count(kind) as usize].fetch_add(1, Ordering::Relaxed);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < 32 {
        tracing::warn!(kind = kind.key(), address = format_args!("{address:#x}"), len,
            "Metal command buffer never committed: guest memory it would have written keeps its contents");
    }
}

/// Every effect of an invalid buffer, in recording order: the values go to
/// `write` once `wait_earlier` returned (every earlier submission complete);
/// the rest is counted lost. The caller holds the commit order, so no later
/// buffer is committed before this returns.
pub(crate) fn settle(effects: impl IntoIterator<Item = (Effect, u64, u64, u64)>, wait_earlier: impl FnOnce(), mut write: impl FnMut(u64, usize, u64)) {
    let mut waited = Some(wait_earlier);
    for (effect, address, len, value) in effects {
        match effect {
            Effect::Value => {
                if let Some(wait) = waited.take() {
                    wait();
                }
                write(address, len as usize, value);
                note_value_written();
            }
            Effect::Lost(kind) => note_lost(kind, address, len),
        }
    }
}

/// Serials of flights that completed without being committed (or failed):
/// their byte copies are lost, not written.
static LOST_SERIALS: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());

pub(crate) fn lose_serial(serial: u64) {
    let mut lost = LOST_SERIALS.lock().unwrap_or_else(|e| e.into_inner());
    lost.insert(serial);
    // Byte copies are pushed at the end of their submission: a window of
    // serials is enough.
    while lost.len() > 256 {
        lost.pop_first();
    }
}

pub(crate) fn serial_lost(serial: u64) -> bool {
    LOST_SERIALS.lock().unwrap_or_else(|e| e.into_inner()).contains(&serial)
}

/// One line per present while anything was counted.
pub(crate) fn take_line(frame: u64) -> Option<String> {
    let [values, unproven, forced, copy, texture, byte, writeback] = COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    (values + unproven + forced + copy + texture + byte + writeback != 0).then(|| format!(
        "MetalInvalidCbWrites frame={frame} value_writes={values} order_unproven={unproven} forced_invalid={forced} \
         lost_copy_buffer={copy} lost_copy_texture_to_buffer={texture} lost_byte_copy={byte} lost_writeback={writeback}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn on_unless_zero_and_force_off_unless_asked() {
        assert!(parse_enabled(None) && parse_enabled(Some("1")) && !parse_enabled(Some(" 0")));
        assert_eq!(parse_force(None), 0);
        assert_eq!(parse_force(Some("50")), 50);
        assert_eq!(parse_force(Some("x")), 0);
    }

    /// A queue in commit order: committed buffers' writes land on the GPU in
    /// serial order, after the CPU writes of invalid buffers settled before
    /// their commit. Class 1: an invalid buffer's value is written, and a
    /// later successful buffer's write to the same address wins.
    #[test]
    fn values_of_an_invalid_buffer_land_before_later_buffers() {
        let memory: std::cell::RefCell<HashMap<u64, u64>> = Default::default();
        let mut gpu_queue: Vec<Vec<(u64, u64)>> = Vec::new();
        let buffers: [(bool, Vec<(u64, u64)>); 3] = [
            (true, vec![(0x100, 1), (0x200, 1)]),
            (false, vec![(0x100, 2), (0x300, 2)]),
            (true, vec![(0x100, 3)]),
        ];
        for (valid, writes) in buffers {
            if valid {
                gpu_queue.push(writes);
                continue;
            }
            let effects = writes.iter().map(|&(address, value)| (Effect::Value, address, 8, value));
            let earlier = std::mem::take(&mut gpu_queue);
            // Every earlier submission completes before the values land.
            settle(effects, || earlier.into_iter().for_each(|done| memory.borrow_mut().extend(done)),
                |address, _, value| { memory.borrow_mut().insert(address, value); });
        }
        gpu_queue.into_iter().for_each(|done| memory.borrow_mut().extend(done));
        let memory = memory.into_inner();
        assert_eq!(memory[&0x100], 3, "the later buffer's write stays");
        assert_eq!(memory[&0x200], 1);
        assert_eq!(memory[&0x300], 2, "the invalid buffer's own value was written");
    }

    /// Class 3: nothing is written, the loss is counted. Class 2 needs no
    /// test here: timestamps never reach a command buffer (`Written::write`
    /// on the CPU; see `queue` tests).
    #[test]
    fn lost_effects_write_nothing_and_are_counted() {
        let before = COUNTS[Count::ByteCopy as usize].load(Ordering::Relaxed);
        let mut written = Vec::new();
        settle([(Effect::Lost(Lost::ByteCopy), 0x40, 16, 0), (Effect::Lost(Lost::Writeback), 0x80, 4096, 0)],
            || panic!("nothing to wait for without values"), |address, _, value| written.push((address, value)));
        assert!(written.is_empty());
        assert!(COUNTS[Count::ByteCopy as usize].load(Ordering::Relaxed) > before);
        lose_serial(7);
        assert!(serial_lost(7) && !serial_lost(8));
    }
}
