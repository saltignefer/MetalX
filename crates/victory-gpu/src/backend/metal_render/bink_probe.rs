//! Bounded sampling around scene entry and guest Bink conversion passes.

#[cfg(windows)]
#[path = "bink_probe/metal.rs"]
mod metal;
#[cfg(windows)]
pub(super) use metal::{PresentCapture, Probe, Readback, enabled};

const GRID: [u32; 2] = [8, 6];
const SAMPLES: usize = (GRID[0] * GRID[1]) as usize;
const PITCH: usize = 256;

fn points(extent: [u32; 2]) -> [[u32; 2]; SAMPLES] {
    std::array::from_fn(|i| {
        let i = i as u32;
        let cell = [i % GRID[0], i / GRID[0]];
        std::array::from_fn(|axis| (2 * cell[axis] + 1) * extent[axis] / (2 * GRID[axis]))
    })
}

fn unpack<T>(bytes: &[u8], mut pixel: impl FnMut(&[u8]) -> T) -> [T; SAMPLES] {
    std::array::from_fn(|i| pixel(&bytes[i * PITCH..][..PITCH]))
}

fn difference(guest: Option<&[u8; SAMPLES]>, metal: &[u8; SAMPLES]) -> Option<usize> {
    guest.map(|guest| guest.iter().zip(metal).filter(|(a, b)| a != b).count())
}

#[derive(Default)]
struct Timeline {
    first_heavy: Option<u64>,
    last_bink: Option<u64>,
    burst_start: u64,
    bursts: [u8; 2],
    last_draw_capture: Option<u64>,
}

impl Timeline {
    fn bink_draw(&mut self, frame: u64) -> bool {
        let phase = usize::from(self.first_heavy.is_some());
        if self
            .last_bink
            .is_none_or(|last| frame.saturating_sub(last) >= 8)
        {
            self.burst_start = frame;
            self.bursts[phase] = self.bursts[phase].saturating_add(1);
        }
        self.last_bink = Some(frame);
        let ordinal = frame.saturating_sub(self.burst_start);
        let burst = self.bursts[phase];
        let take = self.last_draw_capture != Some(frame)
            && (self
                .first_heavy
                .is_some_and(|first| frame.saturating_sub(first) < 8)
                || (phase == 0 && (1..=2).contains(&burst) && matches!(ordinal, 0 | 1 | 4))
                || (phase == 1
                    && (1..=4).contains(&burst)
                    && matches!(ordinal, 0 | 1 | 2 | 4 | 8 | 16)));
        if take {
            self.last_draw_capture = Some(frame);
        }
        take
    }

    fn present(&self, frame: u64, heavy: bool) -> Option<&'static str> {
        if let Some(first) = self.first_heavy.or(heavy.then_some(frame)) {
            let since = frame.saturating_sub(first);
            if since < 8 {
                return Some("scene-entry");
            }
            if since < 256 && since.is_multiple_of(8) {
                return Some("scene");
            }
        }
        (self.last_draw_capture == Some(frame)).then_some("bink-draw")
    }

    fn presented_heavy(&mut self, frame: u64) {
        self.first_heavy.get_or_insert(frame);
    }
}

/// What the SDR Bink pixel shaders (`PS_BinkNoAlpha`, `PS_Bink`) read from
/// their constant buffer b3: the 4x4 YUV-to-RGB matrix at 0x00..0x3f (four
/// rows of four floats), `Y = max(Y, [0x80])`, and the optional 3D LUT
/// stage (texture t10) taken only when the dword at 0x70 is not 0. The
/// words at 0x40..0x6f are not read by the shader; logged for completeness.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct BinkConstants {
    pub(crate) rows: [[f32; 4]; 4],
    pub(crate) unread: [[f32; 4]; 3],
    pub(crate) lut_flag: u32,
    pub(crate) y_floor: f32,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl BinkConstants {
    /// Bytes of b3 the shaders read.
    pub(crate) const BYTES: usize = 0x90;

    /// From b3's bytes; missing bytes read as 0.
    pub(crate) fn decode(bytes: &[u8]) -> Self {
        let dword = |at: usize| {
            bytes.get(at..at + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
        };
        let row = |at: usize| std::array::from_fn(|i| f32::from_bits(dword(at + 4 * i)));
        Self {
            rows: std::array::from_fn(|r| row(0x10 * r)),
            unread: std::array::from_fn(|r| row(0x40 + 0x10 * r)),
            lut_flag: dword(0x70),
            y_floor: f32::from_bits(dword(0x80)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bink_constants_decode_the_rows_the_lut_flag_and_the_luma_floor() {
        let mut bytes = vec![0u8; BinkConstants::BYTES];
        let mut put = |at: usize, v: u32| bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
        put(0x00, 1.0f32.to_bits());
        put(0x34, (-0.5f32).to_bits());
        put(0x60, 2.0f32.to_bits());
        put(0x70, 1);
        put(0x80, (16.0f32 / 255.0).to_bits());
        let c = BinkConstants::decode(&bytes);
        assert_eq!(c.rows[0], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(c.rows[3], [0.0, -0.5, 0.0, 0.0]);
        assert_eq!(c.unread[2], [2.0, 0.0, 0.0, 0.0]);
        assert_eq!(c.lut_flag, 1);
        assert_eq!(c.y_floor, 16.0 / 255.0);
        // Root constants shorter than the buffer: the rest reads 0.
        let short = BinkConstants::decode(&bytes[..0x10]);
        assert_eq!(short.rows[0], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(short.lut_flag, 0);
    }

    #[test]
    fn bink_probe_samples_guest_at_the_same_grid_points_as_metal() {
        let coords = points([16, 12]);
        assert_eq!(coords[0], [1, 1]);
        assert_eq!(coords[8], [1, 3]);
        assert_eq!(coords[SAMPLES - 1], [15, 11]);
        let mut staging = vec![0xff; SAMPLES * PITCH];
        let guest = std::array::from_fn(|i| 16 + i as u8);
        for (i, &value) in guest.iter().enumerate() {
            staging[i * PITCH] = value;
        }
        assert_eq!(
            difference(Some(&guest), &unpack(&staging, |p| p[0])),
            Some(0)
        );
        staging[8 * PITCH] = 0;
        staging[31 * PITCH] = 0;
        assert_eq!(
            difference(Some(&guest), &unpack(&staging, |p| p[0])),
            Some(2)
        );
        assert_eq!(difference(None, &unpack(&staging, |p| p[0])), None);
    }

    #[test]
    fn bink_probe_captures_scene_entry_without_bink_and_rearms_after_a_gap() {
        let mut timeline = Timeline::default();
        assert!(timeline.bink_draw(42));
        assert!(!timeline.bink_draw(42));
        assert_eq!(timeline.present(42, false), Some("bink-draw"));
        for frame in 43..146 {
            assert_eq!(timeline.bink_draw(frame), matches!(frame, 43 | 46));
        }
        assert_eq!(timeline.present(199, true), Some("scene-entry"));
        assert_eq!(timeline.present(200, true), Some("scene-entry"));
        timeline.presented_heavy(200);
        assert_eq!(timeline.present(207, false), Some("scene-entry"));
        assert_eq!(timeline.present(208, false), Some("scene"));
        assert_eq!(timeline.present(209, true), None);
        assert_eq!(timeline.present(456, true), None);
        for frame in [500, 520, 540, 560] {
            assert!(timeline.bink_draw(frame));
            assert_eq!(timeline.present(frame, false), Some("bink-draw"));
        }
        assert!(!timeline.bink_draw(580));
        assert_eq!(timeline.present(580, true), None);
    }
}
