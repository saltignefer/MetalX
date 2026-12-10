//! Shared plumbing for every VIctory crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.
//! * [`host_pages`]: title reservations whose pages the runtime maps itself.
//! * [`input_prompt`]: lock-free active input device family for button prompts.

pub mod config;
pub mod host_pages;
pub mod input_prompt;
pub mod logging;
pub mod policy;

pub use config::Config;
pub use input_prompt::{InputFamily, PromptSlot, active_prompt_family, global_prompt_slot};
pub use policy::{PolicyError, ensure_outside_repo};
