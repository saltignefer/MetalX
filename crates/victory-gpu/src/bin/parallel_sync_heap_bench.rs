//! Standalone `parallel_sync_heap_bench` CLI binary (W12-310).
//! Links `victory-gpu`'s `metal_parallel_sync_heap` engine + real `StampPage`,
//! `SlotMetaTable`, `SlotFactsTable`, `PoolRanges`, `GuestSlots`, `FastWindows`,
//! `RadixWindows`, `TypedMirror`, `HeapViewSame`, and `PerTextureGen`.
//! Runs natively on Linux devbox AND cross-compiles to Windows MSVC `.exe`
//! for 2-second M3 Max Rosetta 2 measurement + 100% bit-exact verification.

fn main() {
    std::process::exit(victory_gpu::metal_parallel_sync_heap::bench::main_cli());
}
