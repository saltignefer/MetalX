//! The fast-bounds form of the printer's constant buffer rows ([`super::Options::fast_bounds`],
//! `VICTORY_SHADER_DMSL_FAST_BOUNDS=1` on the GPU side, W12-242).
//!
//! `cbufferLoadLegacy` reads row `r` of a constant buffer view: the 16 bytes at `r * 16`
//! (`vm_o`, printed by `ops.rs`; with 32-bit offsets 0xffffffff for a row past 2^28). The plain
//! and lean `vm_cld4` bound each dword of the row, so a row at the view's end keeps the dwords
//! inside it: a per-dword tail at every read.
//!
//! D3D12 sizes a constant buffer view in multiples of 256 bytes (`SizeInBytes`,
//! `D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT`), and the backend writes that size into the
//! view's entry unchanged (`metal_views::buffer_request`, `View::Constant`: never clamped). A
//! view whose size leaves no whole dword past its whole rows (`size & 12 == 0`) holds a row at a
//! 16-byte aligned offset whole or not at all, so [`ROWS_WIDE`] and [`ROWS_U32`] read the row
//! with one test against the view's whole rows (`size & ~15`), one address select (the view's
//! bytes or a zero row of the program's own, `vm_row_zero`) and one load: no tail. A null view
//! (size 0) is never read; a root view (unbounded) holds every row a 32-bit offset reaches.
//!
//! The printed reads equal `vm_cld4`'s for every view with `size & 12 == 0` and every offset the
//! printer forms (`scripts/formal/dmsl_fast_bounds/check.py`). Only a view outside that rule,
//! which no valid `CreateConstantBufferView` makes, would read its last part row as 0 ([`ragged`]).
//!
//! This file is keyed apart (`crate::FAST_BOUNDS_PATH`): only a source printed with fast bounds
//! reads it, and only those keys hash it.

use super::Addr;

/// Whether a `VICTORY_SHADER_DMSL_FAST_BOUNDS` value asks for fast bounds: `1` or `on`, trimmed
/// (the GPU backend's reading, `metal_direct_msl_fast_bounds::on_for`, the launcher's
/// `OFF_UNLESS_ON_LEVERS` reading, and `examples/msl_why.rs`'s).
pub fn lever_on(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

/// Whether a constant buffer view of `size` bytes reads a row differently under fast bounds:
/// its last part row holds a whole dword (`size & 12 != 0`). No D3D12 size does.
pub fn ragged(size: u32) -> bool {
    size & 12 != 0
}

macro_rules! rows_wide {
    () => {
        r#"// Fast bounds: a constant buffer row at a 16-byte aligned offset (`row * 16`). D3D12 views are
// whole rows (size a multiple of 256): the row is inside the view exactly when off is below its
// whole rows (size & ~15; a root view, size ~0, holds every 32-bit offset), else no dword of it
// is. One select and one load; a null view (size 0) is never read.
constant uint4 vm_row_zero = uint4(0u);
static inline uint4 vm_crow(VCBuf b, ulong off) {
    return uint4(*(constant packed_uint4*)(off < (b.size & ~15ul) ? b.p + off : (constant uchar*)&vm_row_zero));
}
"#
    };
}

macro_rules! rows_u32 {
    () => {
        r#"// Fast bounds: a constant buffer row at a 16-byte aligned offset (`row * 16`, 0xffffffff past 32
// bits). D3D12 views are whole rows (size a multiple of 256): the row is inside the view exactly
// when off is below its whole rows (size & ~15; a full view: off <= 0xfffffff0), else no dword
// of it is. One select and one load; a null view (size 0) is never read.
constant uint4 vm_row_zero = uint4(0u);
static inline uint4 vm_crow(VCBuf b, uint off) {
    uint lim = b.full ? 0xfffffff1u : (b.size & ~15u);
    return uint4(*(constant packed_uint4*)(off < lim ? b.p + off : (constant uchar*)&vm_row_zero));
}
"#
    };
}

/// The row helper with `ulong` offsets (`Addr::Wide`), after the buffer helpers.
pub(super) const ROWS_WIDE: &str = rows_wide!();

/// The row helper with `uint` offsets (`Addr::U32`), after the buffer helpers.
pub(super) const ROWS_U32: &str = rows_u32!();

/// The row helper of `addr`.
pub(super) fn rows(addr: Addr) -> &'static str {
    match addr {
        Addr::Wide => ROWS_WIDE,
        Addr::U32 => ROWS_U32,
    }
}
