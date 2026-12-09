//! Uniform-base AGX fast-bounds CBV helper ([`super::Options::agx_uniform`],
//! `VICTORY_SHADER_AGX_SPILL_UNIFORM=1|uniform`, W12-284).
//!
//! Apple AGX (G15 / M3 Max) has 256×32-bit uniform registers (`u0..u255`) populated by
//! `_agc.main.constant_program`, and `device_load` natively accepts a 64-bit uniform base
//! (`UReg64`) plus a 32-bit offset. Ternary pointer selects like
//! `*(constant packed_uint4*)(off < lim ? b.p + off : (constant uchar*)&vm_row_zero)` force
//! `b.p` out of `u0..u255` into two per-thread VGPRs (`rN_rN+1`) on every load and block
//! hoisting into `_agc.main.constant_program`.
//!
//! Replacing the pointer select with a value-guarded load (`off < lim ? *(...)(b.p + off) : 0`)
//! keeps `b.p` as a pure `UReg64`, preserves bit-exact D3D bounds (including null views
//! `size == 0`, wraparound, and `0xffffffffu`), and eliminates the `vm_row_zero` dummy global.
//! For the buffer prelude under `lean`, [`super::abi`] reuses the plain buffer prelude directly
//! (which already has zero ternary pointer selects).
//!
//! This file is keyed apart (`crate::AGX_UNIFORM_PATH`): only a source printed with
//! `agx_uniform` reads it, and only those keys hash it.

use super::Addr;

macro_rules! uniform_rows_wide {
    () => {
        r#"// Uniform-base fast bounds (W12-284): value-guarded load keeps `b.p` in AGX `UReg64`
// (`u0..u255`) and lets `_agc.main.constant_program` hoist constant-offset CBV loads.
static inline uint4 vm_crow(VCBuf b, ulong off) {
    return off < (b.size & ~15ul) ? uint4(*(constant packed_uint4*)(b.p + off)) : uint4(0u);
}
"#
    };
}

macro_rules! uniform_rows_u32 {
    () => {
        r#"// Uniform-base fast bounds (W12-284): value-guarded load keeps `b.p` in AGX `UReg64`
// (`u0..u255`) and lets `_agc.main.constant_program` hoist constant-offset CBV loads.
static inline uint4 vm_crow(VCBuf b, uint off) {
    uint lim = b.full ? 0xfffffff1u : (b.size & ~15u);
    return off < lim ? uint4(*(constant packed_uint4*)(b.p + off)) : uint4(0u);
}
"#
    };
}

/// Uniform-base fast-bounds row helper (`Addr::Wide`).
pub(super) const ROWS_WIDE: &str = uniform_rows_wide!();

/// Uniform-base fast-bounds row helper (`Addr::U32`).
pub(super) const ROWS_U32: &str = uniform_rows_u32!();

/// The uniform-base row helper of `addr`.
pub(super) fn rows(addr: Addr) -> &'static str {
    match addr {
        Addr::Wide => ROWS_WIDE,
        Addr::U32 => ROWS_U32,
    }
}
