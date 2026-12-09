//! The programs that address LDS past their header's size (`emit::LDS_PAST_HEADER`).

use super::{Lower, NativeProgram, StageIo, THREADGROUP_LDS_LIMIT_DWORDS};

/// The least the host's LDS array holds for `native` (`Shader::lds_floor`): AGX's whole 32 KiB
/// for a compute program named as addressing LDS past its header's size, else nothing. No
/// threadgroup global fits beside it ([`super::scheduled_dispatch_fits`] counts it).
pub(super) fn floor(native: &NativeProgram) -> u32 {
    if crate::emit::lds_past_header() && matches!(native.io, StageIo::Cs(_)) {
        THREADGROUP_LDS_LIMIT_DWORDS
    } else {
        0
    }
}

impl Lower<'_> {
    /// The dwords a console LDS access is bounded by: the program's own `dwords`, or for a
    /// program with a [`floor`] the whole host array (Metal leaves an access past it undefined).
    pub(super) fn lds_bound(&mut self, dwords: u32) -> u32 {
        if self.s.lds_floor == 0 {
            return dwords;
        }
        self.s.lds();
        self.s.lds_dwords
    }

    /// In `entry`, after every wave took its console IDs from the counter in LDS
    /// ([`Lower::wave_base`]): for a program with a [`floor`] that counter's dword is one the
    /// program addresses, so the group meets before any wave runs the program's code.
    pub(super) fn counter_taken(&mut self, entry: usize) {
        if self.s.lds_floor != 0 {
            self.group_sync(entry);
        }
    }
}
