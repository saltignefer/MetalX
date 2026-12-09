#[cfg(windows)]
pub const PRESENT_MSL: &str = include_str!("convert.metal");

/// Transfer for presenting a sampled scene into an SDR BGRA8Unorm drawable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PresentTransfer {
    Passthrough = 0,
    EncodeSrgb = 1,
    ToneMapScRgb = 2,
}

impl PresentTransfer {
    /// Selects conversion only when the typed DXGI format matches Metal's sampling format.
    pub fn for_format(dxgi: u32, metal: u32) -> Self {
        match (dxgi, metal) {
            (29, 71) | (91 | 93, 81) => Self::EncodeSrgb, // RGBA8/BGRA8 sRGB
            (10, 115) => Self::ToneMapScRgb,              // RGBA16Float
            _ => Self::Passthrough,
        }
    }

    /// `Transfer` in convert.metal. `sharpen` (0 to 1, 0 off) is the
    /// contrast-adaptive sharpening of this plane; the scRGB transfer
    /// ignores it.
    pub fn shader_bytes(self, sharpen: f32) -> [u8; 12] {
        // FP16 sources can carry SDR in 0..1, so reserve highlight headroom
        // only near the top of that range.
        let knee: f32 = if self == Self::ToneMapScRgb { 0.9 } else { 0.0 };
        let mut bytes = [0; 12];
        bytes[..4].copy_from_slice(&(self as u32).to_le_bytes());
        bytes[4..8].copy_from_slice(&knee.to_le_bytes());
        bytes[8..].copy_from_slice(&sharpen.to_le_bytes());
        bytes
    }
}

/// The present's sharpening of the scene plane from `VICTORY_SHARPEN`'s
/// value: 0 to 1, clamped; unset, empty or unparsable is 0 (off). A look
/// choice, not the title's: the title's FidelityFX call asks for no
/// sharpening, and its own sharpen passes belong to the temporal AA it
/// skips when it upscales with FidelityFX.
pub fn sharpen_strength(value: Option<&str>) -> f32 {
    value
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map_or(0.0, |v| v.clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::PresentTransfer::*;
    use super::*;

    #[test]
    fn typed_srgb_samples_are_encoded_and_scrgb_is_tone_mapped() {
        for (dxgi, metal, expected, mode) in [
            (29, 71, EncodeSrgb, 1u32),
            (91, 81, EncodeSrgb, 1),
            (93, 81, EncodeSrgb, 1),
            (10, 115, ToneMapScRgb, 2),
        ] {
            let transfer = PresentTransfer::for_format(dxgi, metal);
            assert_eq!(transfer, expected);
            assert_eq!(transfer.shader_bytes(0.0)[..4], mode.to_le_bytes());
        }
    }

    // CPU reference for the shader's neutral axis, using the uploaded knee.
    fn map_peak(peak: f32) -> f32 {
        let bytes = ToneMapScRgb.shader_bytes(0.0);
        let knee = f32::from_le_bytes(bytes[4..8].try_into().unwrap());
        // The shader's by-the-bits guard: NaN to black, +Inf to FP16's max.
        let peak = match peak.to_bits() {
            0x7f80_0000 => 65_504.0,
            bits if bits & 0x7f80_0000 == 0x7f80_0000 => 0.0,
            _ => peak,
        };
        let peak = peak.max(0.0);
        if peak > knee {
            let headroom = 1.0 - knee;
            let excess = peak - knee;
            1.0 - (headroom * headroom) / (headroom + excess)
        } else {
            peak
        }
    }

    #[test]
    fn scrgb_shoulder_is_finite_for_nan_and_inf() {
        assert_eq!(map_peak(f32::NAN), 0.0);
        assert_eq!(map_peak(f32::NEG_INFINITY), 0.0);
        assert_eq!(map_peak(f32::INFINITY), map_peak(65_504.0));
        for peak in [f32::MAX, 1e30, 65_504.0] {
            let mapped = map_peak(peak);
            assert!(mapped.is_finite() && mapped <= 1.0 && mapped > 0.99, "{peak} maps to {mapped}");
            assert!((mapped / peak).is_finite(), "{peak}: the gain stays finite");
        }
        // The old form gave inf / inf.
        let (headroom, excess) = (0.1_f32, f32::INFINITY);
        assert!((0.9 + headroom * (excess / (headroom + excess))).is_nan());
        assert!(!(1.0 - (headroom * headroom) / (headroom + excess)).is_nan());
        assert!(PRESENT_SOURCE.contains("float mapped = 1.0 - (headroom * headroom) / (headroom + excess);"));
        assert!(PRESENT_SOURCE.contains("bool3 special = (bits & 0x7f800000u) == 0x7f800000u;"));
    }

    const PRESENT_SOURCE: &str = include_str!("convert.metal");

    #[test]
    fn scrgb_preserves_sdr_midtones_and_rolls_off_highlights() {
        assert_eq!(map_peak(0.0), 0.0);
        assert_eq!(map_peak(0.5), 0.5);
        assert_eq!(map_peak(0.9), 0.9);
        assert!((map_peak(1.0) - 0.95).abs() < 1e-6);
        let mut previous = map_peak(1.0);
        for peak in [1.01, 1.25, 2.0, 4.0, 65_504.0] {
            let mapped = map_peak(peak);
            assert!(mapped > previous && mapped < 1.0, "{peak} maps to {mapped}");
            previous = mapped;
        }
    }

    #[test]
    fn unorm_typeless_and_mismatched_formats_use_the_plain_blit() {
        for (dxgi, metal) in [
            (28, 70), (24, 90), (87, 80), (88, 80),
            (27, 71), (9, 115), (29, 70), (28, 71), (10, 70), (0, 0),
        ] {
            assert_eq!(PresentTransfer::for_format(dxgi, metal), Passthrough);
        }
        assert_eq!(Passthrough.shader_bytes(0.0), [0; 12]);
    }

    #[test]
    fn sharpen_strength_is_off_unless_asked_and_clamped() {
        for (value, want) in [
            (None, 0.0), (Some(""), 0.0), (Some("x"), 0.0), (Some("NaN"), 0.0), (Some("inf"), 0.0),
            (Some("0"), 0.0), (Some("-1"), 0.0), (Some(" 0.6 "), 0.6), (Some("2"), 1.0),
        ] {
            assert_eq!(sharpen_strength(value), want, "{value:?}");
        }
    }

    #[test]
    fn sharpen_rides_in_the_third_word_and_skips_scrgb() {
        for transfer in [Passthrough, EncodeSrgb, ToneMapScRgb] {
            let bytes = transfer.shader_bytes(0.6);
            assert_eq!(f32::from_le_bytes(bytes[8..].try_into().unwrap()), 0.6);
        }
        assert!(PRESENT_SOURCE.contains("float sharpen;\n};"));
        assert!(PRESENT_SOURCE.contains("if (transfer.sharpen > 0.0 && transfer.mode != 2) {"));
    }
}
