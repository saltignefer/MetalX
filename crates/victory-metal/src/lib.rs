//! Safe Rust side of victorymetal, MetalVI's Wine unixlib for Metal
//! (`native/victorymetal`, the Metal object layer of dxmt's winemetal).
//!
//! Every Metal object is an Objective-C pointer carried as a `u64` handle
//! ([`sys::obj_handle_t`]); the unix side runs the actual Metal call. The
//! PE and unix sides share one address space, so title memory can be handed
//! to Metal as it is ([`Device::wrap`], `newBufferWithBytesNoCopy`).
//!
//! Ownership follows Cocoa: `new*`/`Copy*` calls return an object we own
//! ([`Object::adopt`]); everything else is autoreleased and must be retained
//! to outlive the current [`Pool`] ([`Object::retain`]).

#[cfg(any(windows, test))]
mod intra_fence;
#[cfg(windows)]
pub use intra_fence::RenderWait;

#[cfg(windows)]
include!("windows.rs");

pub mod retire;

#[cfg(windows)]
pub mod heap;
#[cfg(windows)]
pub mod host_remap;
#[cfg(windows)]
pub use heap::Heap;

#[cfg(all(test, not(windows)))]
#[path = "archive/policy.rs"]
mod archive_policy;

#[cfg(all(test, not(windows)))]
#[path = "archive/generations.rs"]
mod archive_generations;

#[cfg(any(windows, test))]
#[path = "render/vertex_abi.rs"]
mod vertex_abi;

#[cfg(any(windows, test))]
pub mod accel;
#[cfg(any(windows, test))]
pub mod bridge_diet;
#[cfg(any(windows, test))]
pub mod byte_copy;
#[cfg(any(windows, test))]
pub mod clear_resolve;
#[cfg(any(windows, test))]
pub mod frame_profile;
pub mod gpu_profile;
#[cfg(any(windows, test))]
mod heap_fit;
#[cfg(any(windows, test))]
pub mod host;
#[cfg(any(windows, test))]
pub mod indirect;
#[cfg(any(windows, test))]
pub mod ir;
#[cfg(any(windows, test))]
pub mod msc;
#[cfg(any(windows, test))]
pub mod pass;
#[cfg(any(windows, test))]
pub mod pool;
#[cfg(any(windows, test))]
pub mod encode_thread;
#[cfg(any(windows, test))]
mod linear_alignment;
#[cfg(any(windows, test))]
mod retained;
#[cfg(any(windows, test))]
mod span_ranges;
#[cfg(any(windows, test))]
mod hole_cache;
#[cfg(any(windows, test))]
pub mod texture_meta;
pub mod thread_counts;
pub mod thread_qos;
#[cfg(any(windows, test))]
pub mod unix_calls;

#[cfg(all(test, not(windows)))]
#[path = "present/convert.rs"]
mod present_convert;

/// Bumped (`Release`) by every insert or removal of a stable wrapper span
/// (`chunks::Chunks::stable_names`'s only input) while the chunks lock is
/// held: a reader that loads it (`Acquire`) before asking and finds it
/// unchanged later knows no stable span came or went in between.
pub static STABLE_SPANS_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(any(windows, test))]
mod residency;
#[cfg(windows)]
pub use residency::ResidencyStats;
#[cfg(windows)]
pub use residency::{CommitTotals, commit_stats_on, commit_totals};
#[cfg(windows)]
pub use residency::{ADD_CAUSES, AddCause, CommitRecord, add_cause, credit_adds, credited_adds, set_commit_observer, take_pending_causes};
