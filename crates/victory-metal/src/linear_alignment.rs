//! `minimumLinearTextureAlignmentForPixelFormat:` per device. The answer is
//! fixed for a (device, Metal pixel format) pair, so each format crosses to
//! the unix side once per device instead of once per typed buffer view.

use std::sync::atomic::{AtomicU32, Ordering};

/// Metal pixel formats are below this (the largest, the XR10 and YUV ones,
/// are in the 500s); larger values are asked every time.
const FORMATS: usize = 768;

/// The bits victorymetal keeps of a `WMTPixelFormat` when it hands it to
/// Metal (`ORIGINAL_FORMAT`: the swizzle bits from bit 12 up are dropped).
const ORIGINAL_FORMAT: u32 = (1 << 12) - 1;

/// Alignments by Metal pixel format; 0 = not asked yet.
pub(crate) struct LinearAlignments(Box<[AtomicU32; FORMATS]>);

impl Default for LinearAlignments {
    fn default() -> Self {
        Self(Box::new([const { AtomicU32::new(0) }; FORMATS]))
    }
}

impl std::fmt::Debug for LinearAlignments {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let known = self.0.iter().filter(|a| a.load(Ordering::Relaxed) != 0).count();
        write!(f, "LinearAlignments({known} known)")
    }
}

impl LinearAlignments {
    /// The alignment for `format`, asked of `query` once per Metal format.
    /// A 0 or past-`u32` answer is not kept.
    pub(crate) fn get(&self, format: u32, query: impl FnOnce() -> u64) -> u64 {
        let Some(slot) = self.0.get((format & ORIGINAL_FORMAT) as usize) else {
            return query();
        };
        match slot.load(Ordering::Relaxed) {
            0 => {
                let align = query();
                if let Ok(kept @ 1..) = u32::try_from(align) {
                    slot.store(kept, Ordering::Relaxed);
                }
                align
            }
            known => known.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::LinearAlignments;

    #[test]
    fn each_format_is_asked_once() {
        let cache = LinearAlignments::default();
        let mut asked = 0;
        for _ in 0..3 {
            assert_eq!(cache.get(70, || { asked += 1; 16 }), 16);
        }
        assert_eq!(cache.get(80, || { asked += 1; 256 }), 256);
        assert_eq!(asked, 2);
    }

    /// Swizzled formats share the Metal format's entry, as the unix side
    /// strips the swizzle bits before asking Metal.
    #[test]
    fn swizzle_bits_share_the_metal_format() {
        let cache = LinearAlignments::default();
        assert_eq!(cache.get(80, || 64), 64);
        let bgrx = (0b10 << 12) | 80;
        assert_eq!(cache.get(bgrx, || panic!("asked again for a swizzled format")), 64);
    }

    #[test]
    fn unknown_answers_and_formats_are_not_kept() {
        let cache = LinearAlignments::default();
        assert_eq!(cache.get(9, || 0), 0);
        assert_eq!(cache.get(9, || 4), 4);
        assert_eq!(cache.get(9, || panic!("kept answer asked again")), 4);
        let mut asked = 0;
        for _ in 0..2 {
            assert_eq!(cache.get(800, || { asked += 1; 32 }), 32);
        }
        assert_eq!(asked, 2);
    }
}
