//! Opt-in GPU timing and bridge counters collected by victorymetal
//! (`native/victorymetal/src/frame_profile.h`). Nothing is collected until
//! [`enable`]; after that the unix side times every committed command
//! buffer and counts encoders, allocations and PE->unix calls.

use std::fmt::Write;

static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether [`enable`] turned collection on.
pub fn enabled() -> bool {
    ENABLED.load(std::sync::atomic::Ordering::Relaxed)
}

#[derive(Default)]
pub(crate) struct CommandBufferLabel {
    passes: usize,
    translations: usize,
    events: usize,
    head: String,
}

impl CommandBufferLabel {
    fn note_pass(&mut self, kind: char, hash: &str) {
        if self.passes < 3 {
            if self.passes != 0 {
                self.head.push(' ');
            }
            let _ = write!(self.head, "{kind}:{hash}");
        }
        self.passes += 1;
    }

    fn format(&self, encoders: usize) -> String {
        format!("enc={encoders} passes={} xlat={} events={} head={}",
            self.passes, self.translations, self.events, self.head)
    }
}

#[cfg(windows)]
impl crate::CommandBuffer {
    pub fn profile_pass(&self, kind: char, hash: &str) {
        self.profile.lock().unwrap_or_else(|e| e.into_inner()).note_pass(kind, hash);
    }

    pub fn profile_translation(&self) {
        self.profile.lock().unwrap_or_else(|e| e.into_inner()).translations += 1;
    }

    pub fn profile_event(&self) {
        self.profile.lock().unwrap_or_else(|e| e.into_inner()).events += 1;
    }

    pub(crate) fn set_profile_label(&self) {
        if !enabled() {
            return;
        }
        let label = self.profile.lock().unwrap_or_else(|e| e.into_inner()).format(self.encoder_count());
        self.set_label(&label);
    }
}

/// Totals since the previous [`take`]. GPU times cover the command buffers
/// that completed in the window, so they trail the CPU side by the frames
/// in flight. Same layout as `struct vm_frame_profile_stats`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuTimingStats {
    pub committed_cbs: u64,
    pub completed_cbs: u64,
    pub failed_cbs: u64,
    /// Sum of `GPUEndTime - GPUStartTime`; overlapping buffers count twice.
    pub gpu_exec_ns: u64,
    pub gpu_exec_max_ns: u64,
    /// Sum of `GPUStartTime - kernelStartTime`.
    pub gpu_queue_delay_ns: u64,
    /// Latest end minus earliest start among the completed buffers.
    pub gpu_span_ns: u64,
    pub render_encoders: u64,
    pub compute_encoders: u64,
    pub blit_encoders: u64,
    pub textures: u64,
    pub buffers: u64,
    pub unix_calls: u64,
    /// Thread CPU ns inside the unix side's `VM_Encode*Pass` (native work).
    pub encode_native_cpu_ns: u64,
    /// Wall ns over the same spans; compare [`crate::pass::take_encode_cross_ns`].
    pub encode_native_wall_ns: u64,
}

/// Turns collection on for the process. False when victorymetal.dll is
/// missing or predates the frame profile.
#[cfg(windows)]
pub fn enable() -> bool {
    let f = crate::sys::symbol(b"VM_FrameProfileEnable\0");
    if f.is_null() {
        return false;
    }
    // SAFETY: frame_profile.h's signature.
    let enabled = unsafe {
        core::mem::transmute::<*const core::ffi::c_void, unsafe extern "C" fn() -> i32>(f)() != 0
    };
    ENABLED.store(enabled, std::sync::atomic::Ordering::Relaxed);
    enabled
}

/// Reads and resets the totals; `None` before [`enable`] succeeded.
#[cfg(windows)]
pub fn take() -> Option<GpuTimingStats> {
    use std::sync::OnceLock;
    static F: OnceLock<usize> = OnceLock::new();
    let f = *F.get_or_init(|| crate::sys::symbol(b"VM_TakeGpuTimingStats\0") as usize);
    if f == 0 {
        return None;
    }
    let mut stats = GpuTimingStats::default();
    // SAFETY: frame_profile.h's signature; `stats` matches the C layout.
    let ok = unsafe {
        core::mem::transmute::<usize, unsafe extern "C" fn(*mut GpuTimingStats) -> i32>(f)(
            &mut stats,
        )
    };
    (ok != 0).then_some(stats)
}

#[cfg(test)]
mod tests {
    use super::{CommandBufferLabel, GpuTimingStats};

    #[test]
    fn compact_label_counts_all_passes_and_keeps_first_three_hashes() {
        let mut label = CommandBufferLabel::default();
        for (kind, hash) in [('c', "123"), ('r', "456"), ('c', "789"), ('r', "abc")] {
            label.note_pass(kind, hash);
        }
        label.translations = 2;
        label.events = 3;
        assert_eq!(label.format(12), "enc=12 passes=4 xlat=2 events=3 head=c:123 r:456 c:789");
        assert_eq!(CommandBufferLabel::default().format(0), "enc=0 passes=0 xlat=0 events=0 head=");
    }


    #[test]
    fn layout_matches_the_c_struct() {
        assert_eq!(size_of::<GpuTimingStats>(), 15 * 8);
        assert_eq!(core::mem::offset_of!(GpuTimingStats, gpu_exec_ns), 3 * 8);
        assert_eq!(core::mem::offset_of!(GpuTimingStats, gpu_span_ns), 6 * 8);
        assert_eq!(core::mem::offset_of!(GpuTimingStats, unix_calls), 12 * 8);
        assert_eq!(core::mem::offset_of!(GpuTimingStats, encode_native_cpu_ns), 13 * 8);
        assert_eq!(core::mem::offset_of!(GpuTimingStats, encode_native_wall_ns), 14 * 8);
        let header = include_str!("../../../native/victorymetal/src/frame_profile.h");
        assert!(header.contains("sizeof(struct vm_frame_profile_stats) == 15 * 8"));
        let fields: Vec<&str> = header
            .split("struct vm_frame_profile_stats {")
            .nth(1)
            .and_then(|body| body.split("};").next())
            .expect("the C struct")
            .lines()
            .filter_map(|line| line.trim().strip_prefix("uint64_t "))
            .collect();
        assert_eq!(fields.len(), 15);
        assert_eq!(fields[13..], ["encode_native_cpu_ns;", "encode_native_wall_ns;"]);
    }
}
