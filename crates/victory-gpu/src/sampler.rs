//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;

fn console_filter(words: &[u32; 27], aniso_point_mip: bool) -> (i32, u32) {
    let (mag, min, mip) = (words[1], words[2], words[3]);
    let aniso = mag >= 2 || min >= 2;
    // A real comparison (less through greater-or-equal) needs a host
    // comparison sampler. Minimum and maximum reduction take precedence.
    let reduction = match words[5] {
        1 => 2,
        2 => 3,
        _ => i32::from((2..=7).contains(&words[16])),
    };
    let filter = if aniso {
        0x54 | i32::from(mip == 2 || !aniso_point_mip)
    } else {
        let linear = |f| i32::from(f == 1 || f == 3);
        linear(min) << 4 | linear(mag) << 2 | i32::from(mip == 2)
    };
    let max_anisotropy = if aniso { words[13].clamp(1, 16) } else { 1 };
    (reduction << 7 | filter, max_anisotropy)
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
#[cfg(windows)]
pub(crate) fn console(words: &[u32; 27], aniso_point_mip: bool) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    let (filter, max_anisotropy) = console_filter(words, aniso_point_mip);
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER(filter),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(words[6] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(words[7] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(words[8] as i32),
        MipLODBias: f(11),
        MaxAnisotropy: max_anisotropy,
        ComparisonFunc: D3D12_COMPARISON_FUNC(words[16].max(1) as i32),
        BorderColor: [f(17), f(18), f(19), f(20)],
        MinLOD: f(9),
        // Without a mip filter the console samples mip 0 only.
        MaxLOD: if words[3] == 0 { f(9) } else { f(10) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_console_samplers_preserve_mip_filter_with_anisotropy() {
        use crate::backend::metal_map::{
            MtlSamplerMinMagFilter, MtlSamplerMipFilter, MtlSamplerReductionMode,
            map_sampler_filter,
        };

        let mut words = [0; 27];
        words[1] = 3;
        words[2] = 3;
        words[13] = 8;
        for (mip, expected) in [
            (0, MtlSamplerMipFilter::Nearest),
            (1, MtlSamplerMipFilter::Nearest),
            (2, MtlSamplerMipFilter::Linear),
        ] {
            words[3] = mip;
            for (mode, compare, reduction, comparison) in [
                (0, 0, MtlSamplerReductionMode::WeightedAverage, false),
                (0, 4, MtlSamplerReductionMode::WeightedAverage, true),
                (1, 0, MtlSamplerReductionMode::Minimum, false),
                (2, 0, MtlSamplerReductionMode::Maximum, false),
            ] {
                words[5] = mode;
                words[16] = compare;
                let (filter, max_anisotropy) = console_filter(&words, true);
                let metal = map_sampler_filter(filter).unwrap();
                assert_eq!(metal.mip_filter, expected);
                assert_eq!(metal.min_filter, MtlSamplerMinMagFilter::Linear);
                assert_eq!(metal.mag_filter, MtlSamplerMinMagFilter::Linear);
                assert_eq!(metal.reduction, reduction);
                assert_eq!(metal.compare, comparison);
                assert!(metal.anisotropic);
                assert_eq!(max_anisotropy, 8);
            }
        }
        words[3] = 1;
        assert_eq!(console_filter(&words, false).0 & 0x7f, 0x55);
    }

    #[cfg(windows)]
    #[test]
    fn console_descriptions_decode() {
        let mut w = [0u32; 27];
        w[1] = 1; // bilinear magnification
        w[2] = 0; // point minification
        w[3] = 2; // linear mips
        w[6..9].copy_from_slice(&[3, 3, 3]);
        w[10] = 1000.0f32.to_bits();
        let d = console(&w, false);
        assert_eq!(d.Filter.0, 0x5, "min point, mag and mip linear");
        assert_eq!(d.AddressW, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
        assert_eq!(d.MaxLOD, 1000.0);
        // A less-or-equal test makes a comparison sampler; never does not.
        w[16] = 4;
        assert_eq!(console(&w, false).Filter.0, 0x85);
        assert_eq!(
            console(&w, false).ComparisonFunc,
            D3D12_COMPARISON_FUNC_LESS_EQUAL
        );
        w[16] = 1;
        assert_eq!(console(&w, false).Filter.0, 0x5);
    }
}
