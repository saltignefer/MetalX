//! Standalone `encode_parallel_bench` CLI binary (W12-311).
//! Benchmarks `serial (1T)` vs `E5 v1` vs `E5 v2 + Parallel Draw (2T / 4T / 6T)`
//! on SX-RT compute (2,500 dispatches) and Series S draw (3,000 draws), and
//! asserts 100% byte-for-byte verification across all encoded packets.
//! Compiles natively on Linux and as a Windows MSVC `.exe` (Rosetta-ready).

fn main() {
    std::process::exit(victory_gpu::metal_e5_parallel_bench::main_cli());
}
