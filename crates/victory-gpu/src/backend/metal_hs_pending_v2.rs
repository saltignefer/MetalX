//! W12-188 `VICTORY_METAL_HS_PENDING_V2` (on by default; `0` turns it off, `shadow`):
//! the boundary's pending drain (`hs_pending`) writes a pending pool alias
//! buffer slot the way the boundary's pure pass writes one of its plan's
//! slots, whatever kind of record the slot holds, instead of the general
//! path.
//!
//! Why: W12-167 (`VICTORY_METAL_HS_PENDING_FAST`) let the drain take answers
//! title threads prepared (`VICTORY_METAL_CBV_WRITE_THROUGH`). On Series S
//! the drain looked up 733,586 table records and found 8 ready answers: the
//! title threads prepared none (`prepared=0`). Their resolve answers only
//! from an alias page (`wt_pool_gpu`: `no_page` for every slot that reached
//! it), it never offers placed records (the bulk of `not_constant`), and it
//! leaves texture table records alone. The pending pool slots (W12-130
//! census: `vs_miss_pool_excl` about 450 a frame, 2 to 4 µs each in the
//! general path) are therefore resolved by the general path every frame.
//!
//! With `1`, after the held test and the prepared-answer take, a pending
//! slot's record is resolved once (the `SlotRecord` the general path reads
//! after, so a slot left to it resolves no twice) and answered by the
//! pass's own resolve (`lean_resolve` with a `LeanRun` kept for the whole
//! drain: the alias page while the registry generation or the page's
//! provenance epoch stands, the section while its span is live, otherwise
//! `pool_gpu` as the pass asks it). An answer is then written by the
//! pass's `pure_write` and published with its Pool stamp, as the pass
//! publishes a plan slot. A pinned Direct answer is taken as the pass takes
//! it at a boundary (`metal_dual_name::note_pin`), except with
//! `VICTORY_METAL_DIRECT_PIN=shadow`. Anything the pass would leave (no
//! live view, a texture, a sampler, a typed view, Guest, Host or remappable
//! memory, a retiring section, a moved registry) goes the general path, as
//! with the lever off.
//!
//! The drain holds the heaps lock throughout (a section retirement takes
//! it), and the slot's pool memory is read before it resolves: what its
//! stamp holds by. That is the pass's argument for its own writes.
//!
//! - `0`, anything else: off, nothing is read.
//! - unset, empty, `1`: pool answers taken as above (the default).
//! - `shadow`: each answer `1` would take is computed, the general path then
//!   writes the slot as with the lever off, and the entry it wrote is
//!   compared with the answer (`shadow_mismatch` must stay 0 while the
//!   range's pool memory is unchanged; `shadow_moved` otherwise; pinned
//!   answers apart, as the general path may name a pinned page another way).
//!
//! Telemetry: `[vm-hs-pending-v2]` on the present line, with the record
//! kinds the drain met (the census W12-167 lacked) and why slots were left.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use super::metal_pure_slots::Fallback;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Shadow,
}

pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        None | Some("" | "1" | "on") => Mode::On,
        Some("shadow") => Mode::Shadow,
        _ => Mode::Off,
    }
}

/// `VICTORY_METAL_HS_PENDING_V2`, read once.
pub(crate) fn mode() -> Mode {
    static MODE: AtomicU8 = AtomicU8::new(0);
    match MODE.load(Ordering::Relaxed) {
        1 => Mode::Off,
        2 => Mode::On,
        3 => Mode::Shadow,
        _ => {
            let mode = parse(std::env::var("VICTORY_METAL_HS_PENDING_V2").ok().as_deref());
            MODE.store(match mode { Mode::Off => 1, Mode::On => 2, Mode::Shadow => 3 }, Ordering::Relaxed);
            match mode {
                Mode::Off => {}
                Mode::On => tracing::info!(
                    "Metal: the pending drain writes pool alias buffer slots as the pure pass does (VICTORY_METAL_HS_PENDING_V2=1)"),
                Mode::Shadow => tracing::info!(
                    "Metal: the pending drain computes the pure pass's answer for pool slots and compares (VICTORY_METAL_HS_PENDING_V2=shadow)"),
            }
            mode
        }
    }
}

/// The drain's mode for this boundary: off unless the pure pass is active
/// (its writes and Pool stamps are the pass's).
pub(crate) fn drain_mode(mode: Mode, pass_active: bool) -> Mode {
    if pass_active { mode } else { Mode::Off }
}

/// The kind of record a pending slot holds (`descriptor` record words).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Constant,
    Table,
    Placed,
}

impl Kind {
    pub(crate) fn of(constant: bool, table: bool) -> Self {
        if constant { Self::Constant } else if table { Self::Table } else { Self::Placed }
    }
}

/// What the pass's resolve answered for a pending slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// No live view (a dead table record, an unknown shape).
    NoView,
    /// The pass would leave it (`Fallback`).
    Refused(Fallback),
    /// A pool alias buffer answer.
    Pool,
    /// A pinned Direct answer.
    Pinned,
}

/// What the drain does with a slot after resolving it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    /// The general path writes it.
    General,
    /// Written by `pure_write`, Pool stamp published.
    Take,
    /// The general path writes it; its entry is compared with the answer.
    Compare,
}

/// The drain's decision (`pin_shadow`: `VICTORY_METAL_DIRECT_PIN=shadow`,
/// whose pinned answers the pass itself does not write).
pub(crate) fn decide(mode: Mode, outcome: Outcome, pin_shadow: bool) -> Decision {
    match (mode, outcome) {
        (Mode::Off, _) | (_, Outcome::NoView | Outcome::Refused(_)) => Decision::General,
        (_, Outcome::Pinned) if pin_shadow => Decision::General,
        (Mode::On, _) => Decision::Take,
        (Mode::Shadow, _) => Decision::Compare,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Count {
    /// Slots resolved at the drain, by record kind.
    LookedConstant,
    LookedTable,
    LookedPlaced,
    /// Taken (`1`), by record kind, and of those pinned.
    TakenConstant,
    TakenTable,
    TakenPlaced,
    TakenPinned,
    /// No live view: the general path writes NULL.
    NoView,
    /// Pinned answers left with `DIRECT_PIN=shadow`.
    PinShadow,
    /// Shadow: compared, differing with the range's memory unchanged (must
    /// be 0), differing after it moved, pinned answers differing.
    Compared,
    Mismatch,
    Moved,
    PinnedDiffers,
}

const OWN: usize = 13;
const COUNTS: usize = OWN + Fallback::ALL.len();
const OWN_NAMES: [&str; OWN] = [
    "looked_constant", "looked_table", "looked_placed", "taken_constant", "taken_table", "taken_placed", "taken_pinned",
    "no_view", "pin_shadow", "compared", "shadow_mismatch", "shadow_moved", "pinned_differs",
];
static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// One drain's counts, added to the shared ones once ([`Self::flush`]).
#[derive(Default)]
pub(crate) struct Tally {
    counts: [u64; COUNTS],
}

impl Tally {
    pub(crate) fn add(&mut self, what: Count) {
        self.counts[what as usize] += 1;
    }

    pub(crate) fn looked(&mut self, kind: Kind) {
        self.add(match kind {
            Kind::Constant => Count::LookedConstant,
            Kind::Table => Count::LookedTable,
            Kind::Placed => Count::LookedPlaced,
        });
    }

    pub(crate) fn taken(&mut self, kind: Kind, pinned: bool) {
        self.add(match kind {
            Kind::Constant => Count::TakenConstant,
            Kind::Table => Count::TakenTable,
            Kind::Placed => Count::TakenPlaced,
        });
        if pinned { self.add(Count::TakenPinned); }
    }

    pub(crate) fn refused(&mut self, why: Fallback) {
        if let Some(at) = Fallback::ALL.iter().position(|&f| f == why) {
            self.counts[OWN + at] += 1;
        }
    }

    #[cfg(test)]
    pub(crate) fn get(&self, what: Count) -> u64 {
        self.counts[what as usize]
    }

    pub(crate) fn flush(&mut self) {
        for (i, n) in self.counts.iter_mut().enumerate() {
            if *n != 0 { COUNTERS[i].fetch_add(std::mem::take(n), Ordering::Relaxed); }
        }
    }
}

/// The first shadow mismatches, as a WARN (shown with INFO off).
pub(crate) fn mismatch(slot: u32, key: [u32; 2], answer: &dyn std::fmt::Debug, written: &dyn std::fmt::Debug) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(slot, ?key, ?answer, ?written,
            "Metal: hs_pending v2 shadow mismatch: the general path wrote another entry than the pure pass's answer (VICTORY_METAL_HS_PENDING_V2)");
    }
}

fn fields(counts: [u64; COUNTS]) -> String {
    let fallback_names = Fallback::ALL.iter().map(|f| f.name());
    let names = OWN_NAMES.iter().copied().map(String::from).chain(fallback_names.map(|n| format!("left_{n}")));
    names.zip(counts).map(|(name, value)| format!("{name}={value}")).collect::<Vec<_>>().join(" ")
}

/// The present line, when anything was counted since the last one.
pub(crate) fn log_present(frame: u64) {
    let counts: [u64; COUNTS] = std::array::from_fn(|i| COUNTERS[i].swap(0, Ordering::Relaxed));
    if counts.iter().all(|&n| n == 0) { return; }
    tracing::info!("[vm-hs-pending-v2] frame={frame} {}", fields(counts));
}

#[cfg(test)]
#[path = "metal_hs_pending_v2_tests.rs"]
mod tests;
