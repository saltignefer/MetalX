//! Where the DXIL path hands its finished modules to the direct MSL printer ([`crate::msl`]).
//!
//! The DXIL path calls only this file: [`offer`] and [`offer_fragment`] run a printer
//! that `msl::capture` / `msl::capture_fragments` installed on this thread, and [`reprinting`]
//! tells the translator's counters that a translation runs only to be printed. With no
//! printer installed (every translation whose DXIL a host keeps) nothing of `msl/` runs, so
//! the DXIL cache key leaves the printer's sources out ([`crate::dxil_sources`]).
//! `scripts/formal/dxil_msl_hash_split/check.py` holds every DXIL source to that.

use std::cell::Cell;

use super::bitcode::Module;
use super::container::SigElement;

/// What the emitter knows of a pixel program besides its module and signature.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PixelStage {
    /// The host wave size the DXIL requires (`WaveSize`).
    pub wave: Option<u32>,
    /// The console program runs in 64-lane waves: printed only without a wave-size-dependent
    /// op (`msl::ops::wave_size_dependent`).
    pub guest_wave64: bool,
    /// The DXIL is flagged `EARLY_DEPTH_STENCIL`.
    pub early_depth: bool,
}

/// Prints a finished compute module (its DXIL container, threads, wave size).
pub(crate) type ComputePrinter = fn(&[u8], &Module, [u32; 3], Option<u32>);
/// Prints a finished pixel module (its DXIL container and signature).
pub(crate) type PixelPrinter = fn(&[u8], &Module, &[SigElement], &[SigElement], PixelStage);

thread_local! {
    static COMPUTE: Cell<Option<ComputePrinter>> = const { Cell::new(None) };
    static PIXEL: Cell<Option<PixelPrinter>> = const { Cell::new(None) };
    static REPRINTING: Cell<bool> = const { Cell::new(false) };
}

/// Called by the emitter for each finished compute module. Does nothing unless a printer
/// is installed on this thread ([`with_compute_printer`]).
pub(crate) fn offer(container: &[u8], m: &Module, threads: [u32; 3], wave: Option<u32>) {
    if let Some(print) = COMPUTE.get() {
        print(container, m, threads, wave);
    }
}

/// Called by the emitter for each finished pixel module. Does nothing unless a printer is
/// installed on this thread ([`with_pixel_printer`]).
pub(crate) fn offer_fragment(
    container: &[u8],
    m: &Module,
    inputs: &[SigElement],
    outputs: &[SigElement],
    stage: PixelStage,
) {
    if let Some(print) = PIXEL.get() {
        print(container, m, inputs, outputs, stage);
    }
}

fn with_slot<T: Copy + 'static, R>(
    slot: &'static std::thread::LocalKey<Cell<T>>,
    value: T,
    f: impl FnOnce() -> R,
) -> R {
    struct Restore<T: Copy + 'static>(&'static std::thread::LocalKey<Cell<T>>, T);
    impl<T: Copy + 'static> Drop for Restore<T> {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }
    let _restore = Restore(slot, slot.replace(value));
    f()
}

/// Runs `f` with `print` given every compute module finished on this thread meanwhile.
pub(crate) fn with_compute_printer<R>(print: ComputePrinter, f: impl FnOnce() -> R) -> R {
    with_slot(&COMPUTE, Some(print), f)
}

/// Runs `f` with `print` given every pixel module finished on this thread meanwhile.
pub(crate) fn with_pixel_printer<R>(print: PixelPrinter, f: impl FnOnce() -> R) -> R {
    with_slot(&PIXEL, Some(print), f)
}

/// Whether this thread translates a program again only to print it (`msl::kernel_for`). The
/// translator's diagnostic counters (the instruction census, image float fallbacks, early
/// depth) skip such a translation: the program was counted when it was first translated.
pub(crate) fn reprinting() -> bool {
    REPRINTING.get()
}

/// Runs `f` (a translation of a program already translated) as a reprint: uncounted
/// ([`reprinting`]), and with the thread's last translation ([`super::last_wave`],
/// [`super::last_rt_lift`]) left as it was.
pub(crate) fn reprint<R>(f: impl FnOnce() -> R) -> R {
    with_slot(&REPRINTING, true, || super::keeping_last_translation(f))
}
