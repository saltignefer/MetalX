//! Apple AGX (M3 Max / G15) vector-load, ballot, and uniform-atomic optimizations
//! ([`super::Options::agx_vec_ballot`], `VICTORY_SHADER_AGX_VEC_BALLOT_OPT`, W12-294).
//!
//! Default: off (`0`/`off`/unset). Modes:
//! - `1` / `on` / `all` ([`AgxVecBallotOpt::All`]): enables all three parts.
//! - `vec` ([`AgxVecBallotOpt::Vec`]): Part A — vectorized `xyz` (`mask == 0x7`) and `yzw`
//!   (`mask == 0xe`) buffer loads/stores via `vm_ld3` / `vm_st3` (`packed_uint3`) with exact
//!   per-dword OOB tail handling (zero OOB reads/writes).
//! - `ballot` ([`AgxVecBallotOpt::Ballot`]): Part B — native 32-bit `simd_ballot` (no `ulong`
//!   shift for the always-zero high word on 32-lane AGX) and `WavePrefixCountBits` via
//!   `simd_prefix_exclusive_sum(uint(cond))`.
//! - `atomic` ([`AgxVecBallotOpt::Atomic`]): Part C — runtime-guarded SIMD-coalesced
//!   `atomic_fetch_add` on raw/structured UAV buffers in compute shaders (never fragments, where
//!   helper lanes participate in `simd_*` reductions), preserving exact OOB and active-lane
//!   semantics.
//!
//! Off, the printed source is byte-for-byte identical to before. This file is keyed apart
//! (`crate::AGX_VEC_BALLOT_PATH`): only sources printed with the lever on hash it.

use super::Addr;

/// Which AGX vector/ballot/atomic optimizations are enabled for direct MSL printing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum AgxVecBallotOpt {
    #[default]
    Off,
    All,
    Vec,
    Ballot,
    Atomic,
}

impl AgxVecBallotOpt {
    /// Parse a `VICTORY_SHADER_AGX_VEC_BALLOT_OPT` value (trimmed, ASCII case-insensitive).
    /// Only `1`/`on`/`all`, `vec`, `ballot`, and `atomic` turn the lever on; everything else
    /// (including `0`, `off`, empty, and `None`) is [`Self::Off`].
    pub fn parse(value: Option<&str>) -> Self {
        let Some(raw) = value else {
            return Self::Off;
        };
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "on" | "all" => Self::All,
            "vec" => Self::Vec,
            "ballot" => Self::Ballot,
            "atomic" => Self::Atomic,
            _ => Self::Off,
        }
    }

    /// Canonical cache/stamp key for this mode, or `None` when [`Self::Off`].
    pub const fn key(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::All => Some("all"),
            Self::Vec => Some("vec"),
            Self::Ballot => Some("ballot"),
            Self::Atomic => Some("atomic"),
        }
    }

    pub const fn is_on(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Part A: `vm_ld3` / `vm_st3` for `xyz` (`0x7`) and `yzw` (`0xe`).
    pub const fn vec_on(self) -> bool {
        matches!(self, Self::All | Self::Vec)
    }

    /// Part B: 32-bit `simd_ballot` and `simd_prefix_exclusive_sum` for `WavePrefixCountBits`.
    pub const fn ballot_on(self) -> bool {
        matches!(self, Self::All | Self::Ballot)
    }

    /// Part C: runtime-guarded SIMD-coalesced uniform-address `atomic_fetch_add` on buffers.
    pub const fn atomic_on(self) -> bool {
        matches!(self, Self::All | Self::Atomic)
    }
}

/// Canonical mode key for a `VICTORY_SHADER_AGX_VEC_BALLOT_OPT` value string.
pub fn lever_key_for(value: Option<&str>) -> Option<&'static str> {
    AgxVecBallotOpt::parse(value).key()
}

const VEC_WIDE: &str = r#"// AGX Rank #6: 3-dword packed buffer load/store (`xyz` and `yzw`) with exact per-dword OOB tail.
static inline uint3 vm_ld3(VBuf b, ulong off) {
    if (vm_fits(b.size, off, 12ul)) return uint3(*(device const packed_uint3*)(b.p + off));
    if (!vm_in(b.size, off)) return uint3(0u);
    return uint3(*(device const uint*)(b.p + off),
                 vm_fits(b.size, off, 8ul) ? *(device const uint*)(b.p + off + 4ul) : 0u,
                 0u);
}
static inline void vm_st3(VBuf b, ulong off, uint3 v) {
    if (vm_fits(b.size, off, 12ul)) { *(device packed_uint3*)(b.p + off) = packed_uint3(v); return; }
    if (!vm_in(b.size, off)) return;
    *(device uint*)(b.p + off) = v.x;
    if (vm_fits(b.size, off, 8ul)) *(device uint*)(b.p + off + 4ul) = v.y;
}
"#;

pub(super) const VEC_U32: &str = r#"// AGX Rank #6: 3-dword packed buffer load/store (`xyz` and `yzw`) with exact per-dword OOB tail.
static inline uint3 vm_ld3(VBuf b, uint off) {
    if (vm_bfits(b.full, b.size, off, 12u)) return uint3(*(device const packed_uint3*)(b.p + off));
    if (!vm_bin(b.full, b.size, off)) return uint3(0u);
    return uint3(*(device const uint*)(b.p + off),
                 vm_bfits(b.full, b.size, off, 8u) ? *(device const uint*)(b.p + off + 4u) : 0u,
                 0u);
}
static inline void vm_st3(VBuf b, uint off, uint3 v) {
    if (vm_bfits(b.full, b.size, off, 12u)) { *(device packed_uint3*)(b.p + off) = packed_uint3(v); return; }
    if (!vm_bin(b.full, b.size, off)) return;
    *(device uint*)(b.p + off) = v.x;
    if (vm_bfits(b.full, b.size, off, 8u)) *(device uint*)(b.p + off + 4u) = v.y;
}
"#;
const _: () = assert!(super::abi::vm_bfits_widths_ok(VEC_U32), "VEC_U32: a vm_bfits call takes n outside 2..=16");

const VEC_BOUNDS_V2_WIDE: &str = r#"// Bounds v2 + AGX Rank #6 (Wide): single-rem 3-dword vector helpers and non-wrapping root fast paths.
static inline uint3 vm_ld3_v2(VBuf b, ulong off) {
    if (off >= b.size) return uint3(0u);
    ulong rem = b.size - off;
    if (rem >= 12ul) return uint3(*(device const packed_uint3*)(b.p + off));
    if (rem < 4ul) return uint3(0u);
    device const uchar* q = b.p + off;
    bool y = rem >= 8ul;
    uint ly = *(device const uint*)(y ? q + 4ul : q);
    return uint3(*(device const uint*)q, y ? ly : 0u, 0u);
}
static inline void vm_st3_v2(VBuf b, ulong off, uint3 v) {
    if (off >= b.size) return;
    ulong rem = b.size - off;
    if (rem >= 12ul) { *(device packed_uint3*)(b.p + off) = packed_uint3(v); return; }
    if (rem >= 4ul) *(device uint*)(b.p + off) = v.x;
    if (rem >= 8ul) *(device uint*)(b.p + off + 4ul) = v.y;
}
static inline uint3 vm_ld3_nw(VBuf b, ulong off) {
    if (b.size == ~0ul) return uint3(*(device const packed_uint3*)(b.p + off));
    return vm_ld3_v2(b, off);
}
static inline void vm_st3_nw(VBuf b, ulong off, uint3 v) {
    if (b.size == ~0ul) { *(device packed_uint3*)(b.p + off) = packed_uint3(v); return; }
    vm_st3_v2(b, off, v);
}
"#;

const VEC_BOUNDS_V2_U32: &str = r#"// Bounds v2 + AGX Rank #6 (U32): single-rem 3-dword vector helpers and non-wrapping root fast paths.
static inline uint3 vm_ld3_v2(VBuf b, uint off) {
    if (b.full) {
        if (off <= 0xfffffff4u) return uint3(*(device const packed_uint3*)(b.p + off));
        return uint3(off <= 0xfffffffcu ? *(device const uint*)(b.p + off) : 0u,
                     off <= 0xfffffff8u ? *(device const uint*)(b.p + off + 4u) : 0u,
                     0u);
    }
    if (off >= b.size) return uint3(0u);
    uint rem = b.size - off;
    if (rem >= 12u) return uint3(*(device const packed_uint3*)(b.p + off));
    if (rem < 4u) return uint3(0u);
    device const uchar* q = b.p + off;
    bool y = rem >= 8u;
    uint ly = *(device const uint*)(y ? q + 4u : q);
    return uint3(*(device const uint*)q, y ? ly : 0u, 0u);
}
static inline void vm_st3_v2(VBuf b, uint off, uint3 v) {
    if (b.full) {
        if (off <= 0xfffffff4u) { *(device packed_uint3*)(b.p + off) = packed_uint3(v); return; }
        if (off <= 0xfffffffcu) *(device uint*)(b.p + off) = v.x;
        if (off <= 0xfffffff8u) *(device uint*)(b.p + off + 4u) = v.y;
        return;
    }
    if (off >= b.size) return;
    uint rem = b.size - off;
    if (rem >= 12u) { *(device packed_uint3*)(b.p + off) = packed_uint3(v); return; }
    if (rem >= 4u) *(device uint*)(b.p + off) = v.x;
    if (rem >= 8u) *(device uint*)(b.p + off + 4u) = v.y;
}
static inline uint3 vm_ld3_nw(VBuf b, uint off) {
    if (b.full) return uint3(*(device const packed_uint3*)(b.p + off));
    return vm_ld3_v2(b, off);
}
static inline void vm_st3_nw(VBuf b, uint off, uint3 v) {
    if (b.full) { *(device packed_uint3*)(b.p + off) = packed_uint3(v); return; }
    vm_st3_v2(b, off, v);
}
"#;

const ATOMIC_WIDE: &str = r#"// AGX Rank #10: SIMD-coalesced uniform-address buffer atomic_fetch_add (compute only; no helper lanes).
static inline uint vm_atomic_add(VBuf b, ulong off, uint val, bool buf_u) {
    bool in_bounds = vm_in(b.size, off);
    uint lo = uint(off), hi = uint(off >> 32);
    if (buf_u && simd_all(lo == simd_broadcast_first(lo) && hi == simd_broadcast_first(hi))) {
        if (!in_bounds) return 0u;
        uint tot = simd_sum(val);
        uint pre = simd_prefix_exclusive_sum(val);
        uint base = 0u;
        if (simd_is_first()) {
            base = atomic_fetch_add_explicit((device atomic_uint*)(b.p + off), tot, memory_order_relaxed);
        }
        return simd_broadcast_first(base) + pre;
    }
    return in_bounds ? atomic_fetch_add_explicit((device atomic_uint*)(b.p + off), val, memory_order_relaxed) : 0u;
}
"#;

const ATOMIC_U32: &str = r#"// AGX Rank #10: SIMD-coalesced uniform-address buffer atomic_fetch_add (compute only; no helper lanes).
static inline uint vm_atomic_add(VBuf b, uint off, uint val, bool buf_u) {
    bool in_bounds = vm_bin(b.full, b.size, off);
    if (buf_u && simd_all(off == simd_broadcast_first(off))) {
        if (!in_bounds) return 0u;
        uint tot = simd_sum(val);
        uint pre = simd_prefix_exclusive_sum(val);
        uint base = 0u;
        if (simd_is_first()) {
            base = atomic_fetch_add_explicit((device atomic_uint*)(b.p + off), tot, memory_order_relaxed);
        }
        return simd_broadcast_first(base) + pre;
    }
    return in_bounds ? atomic_fetch_add_explicit((device atomic_uint*)(b.p + off), val, memory_order_relaxed) : 0u;
}
"#;

/// The optional `vm_ld3`/`vm_st3` helper slice for `addr` when Part A (`vec`) is enabled.
pub(super) fn vec_helpers(addr: Addr, opt: AgxVecBallotOpt) -> &'static str {
    if !opt.vec_on() {
        return "";
    }
    match addr {
        Addr::Wide => VEC_WIDE,
        Addr::U32 => VEC_U32,
    }
}

/// The optional `vm_ld3_v2`/`vm_st3_v2`/`vm_ld3_nw`/`vm_st3_nw` helper slice for `addr`
/// when both `bounds_v2` and Part A (`vec`) are enabled.
pub(super) fn vec_bounds_v2_helpers(addr: Addr, opt: AgxVecBallotOpt, bounds_v2: bool) -> &'static str {
    if !bounds_v2 || !opt.vec_on() {
        return "";
    }
    match addr {
        Addr::Wide => VEC_BOUNDS_V2_WIDE,
        Addr::U32 => VEC_BOUNDS_V2_U32,
    }
}

/// The optional `vm_atomic_add` helper slice for `addr` when Part C (`atomic`) is enabled.
pub(super) fn atomic_helpers(addr: Addr, opt: AgxVecBallotOpt) -> &'static str {
    if !opt.atomic_on() {
        return "";
    }
    match addr {
        Addr::Wide => ATOMIC_WIDE,
        Addr::U32 => ATOMIC_U32,
    }
}
