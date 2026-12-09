//! Global mimalloc allocator of `victory.exe` on Windows.

#[cfg(windows)]
pub use mimalloc::MiMalloc as Alloc;

#[cfg(windows)]
pub fn name() -> &'static str {
    "mimalloc"
}
