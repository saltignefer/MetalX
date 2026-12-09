//! `VICTORY_SHADER_WAVE32_LDS_V2` (W12-220, off by default): the exchange banks of
//! [`super`] without the LDS they cost.
//!
//! `VICTORY_SHADER_EXCHANGE_BANKS` puts bank `k` of a one-console-wave program's exchanges
//! `k * 64` dwords past the exchange's own 64 (one dword per lane), so three banks add 128
//! dwords to the group's threadgroup memory (bb680856 left it off: +0.97 ms of occupancy).
//! Yet an exchange reads two dwords per batched exchange: lane `i`'s and lane `32 + i`'s,
//! where lane `i` of each half published batch member `i`. The other lanes' stores are never
//! read.
//!
//! Here bank `k` is `2 * m` dwords after the exchange's own: dword `i` for the lower half's
//! member `i`, dword `m + i` for the upper half's. A group (one exchange, or a batch of
//! `n <= m`) in bank `k` stores through
//!
//! ```text
//! t = index - base                    ; the lane, 0..64 (one console wave: pair == base)
//! moved = first + k * 2m + (t >> 5) * m + (t & 31)
//! store at select((t & 31) < n, moved, index)
//! ```
//!
//! and reads `moved` of its read indices (`t = 32 * half + i`, `i < n`). So:
//! - every bank dword has one writer per group: lane `i` (lower) or `32 + i` (upper), and
//!   the store value is the one the lane published before;
//! - the lanes that do not publish keep their own dword of the exchange's 64, which no
//!   compact group reads; the analysis counts that store as a write of an extra bank, the
//!   exchange's own dwords, where groups of more than `m` exchanges stay (unmoved, as
//!   without banks);
//! - the certificate of [`super`] is unchanged: it runs over bank numbers, and the banks
//!   (with the extra one) are disjoint dword ranges.
//!
//! Three banks of `m = 8` add 48 dwords instead of 128. The proof is
//! `scripts/formal/wave32_lds_v2/check.py`.
use super::super::{Bin, Module, Op, pred};
use super::Banks;

/// The exchange's own dwords before the banks: one per lane of its one console wave.
pub(crate) const OWN: u32 = 64;

/// Banks of the compact layout.
pub(crate) const COUNT: u32 = 3;

/// The most exchanges of one batch a compact bank holds (a power of two).
pub(crate) const MEMBERS: u32 = 8;

/// Maximum compact banks under `VICTORY_SHADER_WAVE64_OPT_V2` (up to 6 banks × 16 dwords
/// = 96 dwords past the exchange's own 64, strictly below the 32 KiB threadgroup limit).
pub(crate) const V2_MAX_COUNT: u32 = 6;

/// The dwords the compact banks add past the exchange's own.
pub(crate) const fn dwords() -> u32 {
    COUNT * 2 * MEMBERS
}

/// How many compact banks of `2 * MEMBERS` dwords fit after `base + OWN` strictly below
/// `limit` (leaving room for the wave ticket), capped at `max_count`. Returns `None` if
/// fewer than two banks fit.
pub(crate) const fn count_for(base: u32, limit: u32, max_count: u32) -> Option<u32> {
    let stride = 2 * MEMBERS;
    let first = base + OWN;
    if first >= limit {
        return None;
    }
    let fits = (limit - 1 - first) / stride;
    let count = if fits < max_count { fits } else { max_count };
    if count >= 2 { Some(count) } else { None }
}

thread_local! {
    /// The completions the compact banks removed from the module this thread lowered last.
    static REMOVED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Notes the completions the compact banks removed from the lowering being finished (`0`
/// where they removed none or were not there).
pub(crate) fn note_removed(n: u32) {
    REMOVED.set(n);
}

/// The completions [`note_removed`] noted, once: `bitcode::census::note_form` counts them back
/// in, so the choice between the scheduled and the paired form (`VICTORY_WAVE64_PAIRED_COST`,
/// which reads the scheduled form's barriers) is the one the switch off makes.
pub(crate) fn take_removed() -> u32 {
    REMOVED.replace(0)
}

/// The first dword of compact bank 0.
pub(super) fn first(banks: &Banks) -> u32 {
    banks.base + OWN
}

/// Points GEP `id` (in block `b`, whose body is being rebuilt in order) at its place in
/// compact bank `bank`. `members`: for the group's store, how many lanes of each half
/// publish; the other lanes keep their own dword.
pub(super) fn move_index(
    m: &mut Module,
    b: usize,
    id: u32,
    banks: &Banks,
    bank: u32,
    members: Option<u32>,
) {
    let Op::Gep(_, _, idx) = &m.insts[id as usize].op else { unreachable!("an exchange GEP") };
    let index = idx[1];
    let per_half = banks.compact.expect("compact banks");
    debug_assert!(per_half.is_power_of_two() && banks.stride == 2 * per_half);
    let base = m.i32(banks.base);
    let t = m.bin(b, Bin::Sub, index, base);
    let k31 = m.i32(31);
    let lane = m.bin(b, Bin::And, t, k31);
    let k5 = m.i32(5);
    let half = m.bin(b, Bin::LShr, t, k5);
    let shift = m.i32(per_half.trailing_zeros());
    let upper = m.bin(b, Bin::Shl, half, shift);
    let start = m.i32(first(banks) + bank * banks.stride);
    let at = m.bin(b, Bin::Add, start, upper);
    let mut moved = m.bin(b, Bin::Add, at, lane);
    if let Some(n) = members {
        let n = m.i32(n);
        let publishes = m.cmp(b, pred::IULT, lane, n);
        moved = m.select(b, publishes, moved, index);
    }
    let Op::Gep(_, _, idx) = &mut m.insts[id as usize].op else { unreachable!("an exchange GEP") };
    idx[1] = moved;
}

#[cfg(test)]
#[path = "../../wave32_lds_v2_tests.rs"]
mod tests;
