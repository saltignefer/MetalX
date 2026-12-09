//! `VICTORY_METAL_MERGE_PLAN_FAST` (off by default; `1` on, `shadow`
//! compares, W12-148): the merge plan's image-writer gap census
//! (`same_att_v2_writer_head_*`, `VICTORY_METAL_SAME_ATTACH_MERGE=2|3`)
//! asks, for each draw of a run, whether it joins the encoder's depth batch.
//! It built a whole silent [`DepthBatch`](super::metal_depth_access::DepthBatch)
//! for every pass: each new part's native and shadow reads copied into its
//! maps, a whole heap for every draw with unknown read slots, only to answer
//! from the shadow writes. With `1` a
//! [`DepthJoinProbe`](super::metal_depth_access::DepthJoinProbe) keeps only
//! the writes and gives the same answers; with `shadow` both run, the batch
//! decides, and every answer is compared (`mismatch` must stay 0). The
//! planned order and every merge, clear and barrier decision are the
//! same in all modes: the census only counts.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Shadow,
}

impl Mode {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("1" | "on") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Off => "0",
            Self::On => "1",
            Self::Shadow => "shadow",
        }
    }

    /// The reference batch runs (`Off`, `Shadow`).
    pub(crate) fn reference(self) -> bool {
        self != Self::On
    }

    /// The probe runs (`On`, `Shadow`).
    pub(crate) fn probe(self) -> bool {
        self != Self::Off
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = Mode::parse(std::env::var("VICTORY_METAL_MERGE_PLAN_FAST").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(mode = mode.key(),
                "Metal merge plan's writer gap census joins depth by shadow writes only (VICTORY_METAL_MERGE_PLAN_FAST)");
        }
        mode
    })
}

static COMPARED: AtomicU64 = AtomicU64::new(0);
static MISMATCH: AtomicU64 = AtomicU64::new(0);

/// One submission's compared join answers (`shadow`); logs the totals as
/// `[vm-merge-plan-fast]` when they cross a power of two, warns at once on
/// a mismatch.
pub(crate) fn note(compared: u64, mismatch: u64) {
    if compared == 0 {
        return;
    }
    let before = COMPARED.fetch_add(compared, Ordering::Relaxed);
    let after = before + compared;
    let mismatches = MISMATCH.fetch_add(mismatch, Ordering::Relaxed) + mismatch;
    if mismatch != 0 {
        tracing::warn!(mismatch, total = mismatches,
            "Metal merge plan fast depth join differs from the batch; the batch decides (VICTORY_METAL_MERGE_PLAN_FAST=shadow)");
    }
    if (before + 1).next_power_of_two() <= after || mismatch != 0 {
        tracing::info!("[vm-merge-plan-fast] mode=shadow compared={after} mismatch={mismatches}");
    }
}

#[cfg(test)]
mod tests;
