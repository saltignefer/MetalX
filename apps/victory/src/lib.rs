//! Command-line arguments and shutdown logic shared by the Victory binary and host tests.

pub mod cli;
#[cfg(any(windows, test))]
pub mod shutdown;
