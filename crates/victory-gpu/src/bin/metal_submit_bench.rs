//! Standalone `metal_submit_bench` CLI binary (W12-247).
//! Links the real `victory-gpu` production code paths and runs both
//! `--synthetic` (3D#300 heavy frame) and `--trace <path>` (.vmst replay)
//! with zero GPU required, natively on Linux and under Wine+Rosetta 2 on macOS.

fn main() {
    std::process::exit(victory_gpu::metal_submit_bench::main_cli());
}
