//! `VM_RemapPages` (`native/victorymetal/src/winemetal_thunks.h`): replaces
//! what ranges of this process show from the unix side, with no Wine view,
//! wineserver request or Wine virtual-memory lock, one PE->unix call for a
//! batch. Each range is replaced in one step (`mach_vm_remap`, `copy =
//! FALSE`, `VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE`): shared with the same
//! bytes of its source, or, with source 0, unreachable (anonymous memory
//! whose maximum protection is none).

use std::sync::OnceLock;

/// `struct vm_remap_range`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub dst: u64,
    /// 0: no access.
    pub src: u64,
    pub len: u64,
}

/// `struct vm_remap_pages_params`.
#[repr(C)]
#[derive(Default)]
struct Params {
    ranges: u64,
    count: u32,
    done: u32,
    error: i32,
    pad: u32,
}

const _: () = assert!(size_of::<Range>() == 24 && size_of::<Params>() == 24);

type Call = unsafe extern "C" fn(*mut Params) -> i32;

fn export() -> Option<Call> {
    static F: OnceLock<usize> = OnceLock::new();
    let f = *F.get_or_init(|| crate::sys::symbol(b"VM_RemapPages\0") as usize);
    // SAFETY: winemetal_thunks.h's signature.
    (f != 0).then(|| unsafe { core::mem::transmute::<usize, Call>(f) })
}

/// Whether the bridge has the call (an older victorymetal.dll does not).
pub fn available() -> bool {
    export().is_some()
}

/// A batch stopped at range `done` with the kernel's `error` ([`REFUSED`]:
/// refused whole before the host saw it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Failed {
    pub done: usize,
    pub error: i32,
}

/// [`Failed::error`] of a batch with a destination
/// `victory_core::host_pages::remappable` refuses.
pub const REFUSED: i32 = -1;

/// Replaces `ranges` in order. A batch with a destination outside every
/// host-mapped reservation and every range owned for remapping
/// (`victory_core::host_pages::remappable`) is refused whole, logged and
/// counted (`host_remaps_refused`): the host would replace whatever is
/// there, its own memory too.
///
/// # Safety
/// Every destination is memory the caller owns and nothing else relies on
/// what it shows; every source is mapped for the whole of its length.
pub unsafe fn remap(ranges: &[Range]) -> Result<(), Failed> {
    if ranges.is_empty() {
        return Ok(());
    }
    let Some(f) = export() else {
        return Err(Failed { done: 0, error: 0 });
    };
    for (i, range) in ranges.iter().enumerate() {
        if let Err(refusal) = victory_core::host_pages::remappable(range.dst as usize, range.len as usize) {
            refuse(i, ranges.len(), range, refusal);
            return Err(Failed { done: 0, error: REFUSED });
        }
    }
    let mut params = Params { ranges: ranges.as_ptr() as u64, count: ranges.len() as u32, ..Params::default() };
    // SAFETY: `ranges` outlives the call; the caller vouches for them.
    if unsafe { f(&mut params) } != 0 {
        Ok(())
    } else {
        Err(Failed { done: params.done as usize, error: params.error })
    }
}

#[cold]
fn refuse(index: usize, count: usize, range: &Range, refusal: victory_core::host_pages::Refusal) {
    use victory_core::host_pages::{Event, Refusal, count as count_event, events};
    count_event(Event::RemapRefused, 1);
    let n = events()[Event::RemapRefused as usize];
    if n <= 16 || n.is_power_of_two() {
        let (base, end) = match refusal {
            Refusal::PastReservation { base, end } | Refusal::PastOwned { base, end } => (base, end),
            Refusal::Empty | Refusal::Unknown => (0, 0),
        };
        tracing::warn!(
            dst = format_args!("{:#x}", range.dst),
            end = format_args!("{:#x}", range.dst.wrapping_add(range.len)),
            len = range.len,
            src = format_args!("{:#x}", range.src),
            index,
            count,
            reason = refusal.reason(),
            owner = format_args!("[{base:#x}, {end:#x})"),
            refused = n,
            "host remap refused: the destination is not memory of ours to replace"
        );
    }
}
