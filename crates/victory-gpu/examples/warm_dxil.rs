//! Offline DXIL warming on any host, for the native Metal target
//! (`victory_gpu::pipeline::dxil_warm`):
//!
//! ```text
//! cargo run --release -p victory-gpu --example warm_dxil -- \
//!     --corpus <title dir or shader dump> --out <cache_dir> [--jobs N] [--timeout-secs N] \
//!     [--used-graphics <Mac cache_dir>/metal/used-graphics-recipes.v1] [--quad-mask-twins]
//! ```
//!
//! Then copy `<cache_dir>/shaders` over the Mac's `<cache_dir>/shaders`. Exit code 1:
//! the cache is short (an entry not written, a shader timed out or not run).

fn main() {
    // (`exit`: a shader given up on still has its thread)
    std::process::exit(victory_gpu::pipeline::dxil_warm::main(std::env::args_os().skip(1)));
}
