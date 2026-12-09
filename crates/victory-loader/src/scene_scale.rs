//! The title's internal scene scale (`VICTORY_SCENE_SCALE`, stock without
//! it). EXPERIMENTAL: not yet A/B-run. The title draws its scene at a fraction
//! of the output and upscales it. The stock fraction is 2/3 on both profiles.
//! This switch picks another fraction from FidelityFX's own ratios, by
//! profile:
//!
//! - Series S (the FidelityFX path, renderer 7): the title sizes the scene in
//!   its upscaler's render-size method (+0x28ef680, slot 10 of the vtable at
//!   +0x6300b50). The method notes the console check's result as the
//!   FidelityFX quality mode, `movzx eax, al; mov [r14+0x90], eax`. On a
//!   Series S that is 1, Quality. While it is non-zero the method takes its
//!   scaled branch, `vmovss xmm0, [rip + disp32]` at +0x28ef6b2. That load
//!   reads 2/3 from a constant in `.rdata` (+0x615d95c) that 57 other places
//!   in the code also read. The method then multiplies the output width and
//!   height by it (1920x1080 -> 1280x720). The patch makes the noted mode
//!   the one of the new scale (`push mode; pop rax` in place of the
//!   `movzx`) and points the scaled load at another of the title's own
//!   read-only constants: 0.5 (+0x5fc6edc) for Performance (3) and 1/1.7
//!   (+0x616e058) for Balanced (2). NativeAA (0) takes the method's native
//!   branch, which loads 1.0 (+0x5fc6ed8); the load is left as it is. The
//!   constants are never written, and the target constant is checked first.
//!   This is DexNom's `prepare_upscaler` sizing patch (DexNom/VIctory,
//!   `apps/victory/src/native_1440p.rs`, GPL-3.0-or-later) cut down to the
//!   profile that already takes this path. Their renderer switch is not
//!   needed here. The title's FidelityFX call then carries the new render
//!   size, and the MetalFX temporal scaler (`victory-gpu`'s `metal_fx.rs`)
//!   takes it as is.
//!
//!   Series S sizes two memory budgets for its own 2/3, and a scale above it
//!   outgrows both, so 1.0 also gives them the Series X sizes. Without them
//!   the title stopped at its own `int3` in Game Init (run blscale1,
//!   2026-12-02). [`TARGET_POOL`] is the third of the nine pool sizes in the
//!   per-console table at +0x6186250 (rows of 0x50 bytes, Series S first,
//!   copied by +0x1e1ced0): the pool render targets come from, 1277 MiB on
//!   Series S and 2199 MiB on Series X. Its allocator treats a failure as
//!   fatal (+0x4fac3c0 calls the `int3` at +0x2219650); at 1.0 a 4224x4224
//!   BC1 texture (0x882000 bytes) failed there. [`PAGE_HEAP`] is a heap
//!   counted in 64 KiB pages, `mov eax, 0x1290` (297 MiB) then `mov esi,
//!   0x2c60` (710 MiB) and a `cmovne` on the console check; the check at
//!   +0x2473e83 stops at the `int3` at +0x2473e88 when a resource outgrows
//!   it. The patch gives Series S the Series X figure in both, checking that
//!   the title's own Series X figure is the one written. Ported from
//!   ProjectLeonida/mandy, `d3d12/crates/leonida-loader/src/hooks.rs`
//!   (`SERIES_S_TARGET_POOL`, `SERIES_S_TRANSIENT_HEAP`, 29016670a;
//!   GPL-3.0-or-later), whose Series S at 1080p ran five minutes into the
//!   world with both and stopped at once with either missing.
//! - Series X (the title's own temporal pass, renderer 6): `mov dword
//!   [rcx+0x90], 0x3f2aaaab` at +0x28f1e78 seeds the temporal pass's scene
//!   scale with 2/3. Its immediate (+0x28f1e7e) is the fourth native 1440p
//!   site of DexNom's fork. The same method stores `max(2/3, scale)` at
//!   +0x94, or `max(1.0, scale)` on a Series S. The pass reads +0x90 clamped
//!   to [0.2, 1.0] (+0x7e9440). The patch writes the scale as the
//!   immediate. No FidelityFX call happens on this path, so the upscale
//!   stays the title's own.
//!
//! Each profile gets only its own sites. Every byte is checked before
//! anything is written: the code around the site, the target constant and
//! the budgets (Series S) and the build. If anything differs, the image is left as it
//! is and the log says so once. The patch goes into the mapped image, after
//! `LoadLibraryExW`. The file under `cache/images` is the prepared copy,
//! written before any loader patch, so it stays the same at every scale.

use std::ffi::OsStr;

use crate::native_1440p::{Layout, Patch, Region, Target, Why, check, is_build_1_0_2_1};

/// The switch: `0.5`, `0.59` (1/1.7) or `1`. Unset or empty means stock.
/// `2/3` (or 0.667) is stock and asks for nothing. Any other value is
/// refused with one warning.
pub const ENV: &str = "VICTORY_SCENE_SCALE";

/// The console profile the title runs as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    SeriesX,
    SeriesS,
}

/// A scene scale the switch accepts: FidelityFX's quality-mode ratios other
/// than the stock Quality (2/3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scale {
    /// 1/2, Performance.
    Half,
    /// 1/1.7, Balanced.
    Balanced,
    /// 1, NativeAA.
    One,
}

impl Scale {
    pub const ALL: [Scale; 3] = [Self::Half, Self::Balanced, Self::One];

    pub const fn value(self) -> f32 {
        match self {
            Self::Half => 0.5,
            // 1/1.7 rounded once, as the title's constant holds it (f32
            // `1.0 / 1.7` is one unit lower).
            Self::Balanced => f32::from_bits(0x3f16_9697),
            Self::One => 1.0,
        }
    }

    /// FidelityFX's quality mode of this ratio
    /// (`FFX_UPSCALE_QUALITY_MODE_*`).
    pub const fn ffx_mode(self) -> u8 {
        match self {
            Self::One => 0,
            Self::Balanced => 2,
            Self::Half => 3,
        }
    }

    /// Whether this scale is above Series S' own 2/3, so that its budgets
    /// ([`TARGET_POOL`], [`PAGE_HEAP`]) need the Series X sizes.
    pub const fn outgrows_series_s_budgets(self) -> bool {
        matches!(self, Self::One)
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Half => "0.5",
            Self::Balanced => "0.588",
            Self::One => "1.0",
        }
    }
}

/// What the switch asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    /// Unset or empty: nothing to do.
    Unset,
    /// 2/3, the title's own scale: nothing to do.
    Stock,
    Scale(Scale),
    /// A value outside the accepted set.
    Unknown,
}

/// Reads the switch's value.
pub fn parse(value: Option<&OsStr>) -> Choice {
    let Some(value) = value.filter(|v| !v.is_empty()) else {
        return Choice::Unset;
    };
    let Some(text) = value.to_str() else {
        return Choice::Unknown;
    };
    if text == "2/3" {
        return Choice::Stock;
    }
    if text == "1/1.7" {
        return Choice::Scale(Scale::Balanced);
    }
    let Ok(x) = text.parse::<f32>() else {
        return Choice::Unknown;
    };
    if (x - 2.0 / 3.0).abs() < 1e-3 {
        return Choice::Stock;
    }
    if (x - 1.0 / 1.7).abs() < 2e-3 {
        return Choice::Scale(Scale::Balanced);
    }
    match x {
        0.5 => Choice::Scale(Scale::Half),
        1.0 => Choice::Scale(Scale::One),
        _ => Choice::Unknown,
    }
}

/// Where the Series S render-size method's mode note starts: `movzx eax,
/// al; mov [r14+0x90], eax; test al, al; jne scaled; vmovss xmm0,
/// [rip+..] (1.0); jmp; scaled: vmovss xmm0, [rip+..] (2/3)`.
pub const SIZING: usize = 0x28ef69a;
/// The native branch's load of 1.0.
pub const NATIVE_LOAD: usize = SIZING + 14;
/// The scaled branch's load.
pub const SCALED_LOAD: usize = SIZING + 24;
/// The stock bytes of [`SIZING`], up to the end of the scaled load.
pub const SIZING_STOCK: [u8; 32] = [
    0x0f, 0xb6, 0xc0, // movzx eax, al
    0x41, 0x89, 0x86, 0x90, 0x00, 0x00, 0x00, // mov [r14+0x90], eax
    0x84, 0xc0, 0x75, 0x0a, // test al, al; jne +0x0a
    0xc5, 0xfa, 0x10, 0x05, 0x28, 0x78, 0x6d, 0x03, // vmovss xmm0, [rip + 0x36d7828] (1.0)
    0xeb, 0x08, // jmp +8
    0xc5, 0xfa, 0x10, 0x05, 0xa2, 0xe2, 0x86, 0x03, // vmovss xmm0, [rip + 0x386e2a2] (2/3)
];
/// The stock constant the scaled load reads (2/3).
pub const STOCK_CONSTANT: usize = 0x615d95c;

/// Where the Series X temporal pass seeds its scale: `mov dword [rcx+0x90], imm32`.
pub const TEMPORAL: usize = 0x28f1e78;
/// The stock bytes of [`TEMPORAL`], imm32 = 2/3.
pub const TEMPORAL_STOCK: [u8; 10] = [0xc7, 0x81, 0x90, 0x00, 0x00, 0x00, 0xab, 0xaa, 0x2a, 0x3f];

/// Series S' render-target pool size in the per-console pool table
/// (`.rdata`): the third size of its row (row +0x6186250, sizes from +8).
pub const TARGET_POOL: usize = 0x6186268;
/// The same size in the Series X row, 0x50 further on.
pub const TARGET_POOL_X: usize = TARGET_POOL + 0x50;
/// [`TARGET_POOL`]'s stock value, 1277 MiB.
pub const TARGET_POOL_STOCK: [u8; 8] = (1277u64 << 20).to_le_bytes();
/// [`TARGET_POOL_X`]'s value, 2199 MiB, which Series S gets.
pub const TARGET_POOL_SERIES_X: [u8; 8] = (2199u64 << 20).to_le_bytes();

/// The 64 KiB-page heap's size by console: `mov eax, 0x1290` (Series S);
/// `mov esi, 0x2c60` (Series X), picked by a `cmovne` after them.
pub const PAGE_HEAP: usize = 0x1d488ac;
/// The stock bytes of [`PAGE_HEAP`].
pub const PAGE_HEAP_STOCK: [u8; 10] = [0xb8, 0x90, 0x12, 0x00, 0x00, 0xbe, 0x60, 0x2c, 0x00, 0x00];
/// [`PAGE_HEAP_STOCK`] with the Series S count made the Series X one.
pub const PAGE_HEAP_SERIES_X: [u8; 10] = [0xb8, 0x60, 0x2c, 0x00, 0x00, 0xbe, 0x60, 0x2c, 0x00, 0x00];

/// The title's read-only constant holding `scale`, which the Series S
/// method loads for it.
pub const fn constant(scale: Scale) -> usize {
    match scale {
        Scale::Half => 0x5fc6edc,
        Scale::Balanced => 0x616e058,
        Scale::One => 0x5fc6ed8,
    }
}

/// [`SIZING_STOCK`] for `scale`: the mode noted as its FidelityFX mode, and
/// the scaled load pointed at its constant (NativeAA takes the native
/// branch, whose load is the stock one).
const fn sizing_to(scale: Scale) -> [u8; 32] {
    let mut b = SIZING_STOCK;
    // push imm8; pop rax: eax = mode, the upper half cleared as `movzx` did.
    b[0] = 0x6a;
    b[1] = scale.ffx_mode();
    b[2] = 0x58;
    if scale.ffx_mode() != 0 {
        let disp = (constant(scale) as i64 - (SCALED_LOAD + 8) as i64) as i32;
        let d = disp.to_le_bytes();
        b[28] = d[0];
        b[29] = d[1];
        b[30] = d[2];
        b[31] = d[3];
    }
    b
}

/// [`TEMPORAL_STOCK`] with the immediate `scale`.
const fn temporal_to(scale: Scale) -> [u8; 10] {
    let v = scale.value().to_le_bytes();
    let mut b = TEMPORAL_STOCK;
    b[6] = v[0];
    b[7] = v[1];
    b[8] = v[2];
    b[9] = v[3];
    b
}

const fn value_bytes(scale: Scale) -> [u8; 4] {
    scale.value().to_le_bytes()
}

const S_WHAT: &str = "scene scale, Series S: the FidelityFX render size's mode and load";
const S_CONSTANT: &str = "scene scale, Series S: the title's constant it now loads";
const X_WHAT: &str = "scene scale, Series X: the temporal pass's seeded scale";
const S_POOL: &str = "scene scale, Series S: the render-target pool as large as Series X's";
const S_POOL_X: &str = "scene scale, Series S: the Series X pool size it takes";
const S_HEAP: &str = "scene scale, Series S: the 64 KiB-page heap as large as Series X's";

/// Series S' budgets at a scale above its own: the pool size and the page
/// count written, the Series X pool size they copy checked only.
const S_BUDGETS: [Patch; 3] = [
    Patch {
        what: S_POOL,
        rva: TARGET_POOL,
        region: Region::Data,
        expect: &TARGET_POOL_STOCK,
        new: &TARGET_POOL_SERIES_X,
    },
    Patch {
        what: S_POOL_X,
        rva: TARGET_POOL_X,
        region: Region::Data,
        expect: &TARGET_POOL_SERIES_X,
        new: &TARGET_POOL_SERIES_X,
    },
    Patch {
        what: S_HEAP,
        rva: PAGE_HEAP,
        region: Region::Code,
        expect: &PAGE_HEAP_STOCK,
        new: &PAGE_HEAP_SERIES_X,
    },
];

/// The Series S patch for one scale: the method (written), the constant it
/// then loads (checked only: `new` is `expect`), then any `extra` sites.
macro_rules! series_s {
    ($scale:expr $(, $extra:expr)*) => {
        [
            Patch {
                what: S_WHAT,
                rva: SIZING,
                region: Region::Code,
                expect: &SIZING_STOCK,
                new: &const { sizing_to($scale) },
            },
            Patch {
                what: S_CONSTANT,
                rva: constant($scale),
                region: Region::Data,
                expect: &const { value_bytes($scale) },
                new: &const { value_bytes($scale) },
            },
            $($extra,)*
        ]
    };
}

macro_rules! series_x {
    ($scale:expr) => {
        [Patch {
            what: X_WHAT,
            rva: TEMPORAL,
            region: Region::Code,
            expect: &TEMPORAL_STOCK,
            new: &const { temporal_to($scale) },
        }]
    };
}

pub static PATCHES_S: [&[Patch]; 3] = [
    &series_s!(Scale::Half),
    &series_s!(Scale::Balanced),
    &series_s!(Scale::One, S_BUDGETS[0], S_BUDGETS[1], S_BUDGETS[2]),
];

pub static PATCHES_X: [[Patch; 1]; 3] = [
    series_x!(Scale::Half),
    series_x!(Scale::Balanced),
    series_x!(Scale::One),
];

/// The sites for `scale` on `profile`, checked in this order.
pub fn patches(profile: Profile, scale: Scale) -> &'static [Patch] {
    let i = Scale::ALL.iter().position(|&s| s == scale).unwrap_or(0);
    match profile {
        Profile::SeriesS => PATCHES_S[i],
        Profile::SeriesX => &PATCHES_X[i],
    }
}

/// What became of the switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Unset,
    Stock,
    Unknown,
    /// Not the 1.0.2.1 executable.
    OtherImage,
    /// A site was not as expected; nothing was written.
    Refused { what: &'static str, why: Why },
    /// The sites could not be written; nothing was.
    Failed(&'static str),
    Applied { profile: Profile, scale: Scale },
}

impl Outcome {
    /// The scene's fraction of the output after this outcome.
    pub const fn value(self) -> f32 {
        match self {
            Self::Applied { scale, .. } => scale.value(),
            _ => 2.0 / 3.0,
        }
    }

    /// A short note for the first 3D frame's log line.
    pub const fn note(self) -> &'static str {
        match self {
            Self::Unset => "unset (stock 2/3)",
            Self::Stock => "2/3 (stock, nothing patched)",
            Self::Unknown => "refused: value not accepted (stock 2/3)",
            Self::OtherImage => "refused: not the 1.0.2.1 executable (stock 2/3)",
            Self::Refused { .. } => "refused: image differs (stock 2/3)",
            Self::Failed(_) => "refused: write failed (stock 2/3)",
            Self::Applied { scale, .. } => match scale {
                Scale::Half => "0.5 (patched)",
                Scale::Balanced => "0.588 (patched)",
                Scale::One => "1.0 (patched)",
            },
        }
    }
}

/// Applies `choice` for `profile` if the image is the 1.0.2.1 executable and
/// every site checks out; nothing otherwise. Check-only sites are not written.
pub fn run(
    choice: Choice,
    profile: Profile,
    hash: &blake3::Hash,
    layout: &Layout<'_>,
    target: &mut impl Target,
) -> Outcome {
    let scale = match choice {
        Choice::Unset => return Outcome::Unset,
        Choice::Stock => return Outcome::Stock,
        Choice::Unknown => return Outcome::Unknown,
        Choice::Scale(scale) => scale,
    };
    if !is_build_1_0_2_1(hash) {
        return Outcome::OtherImage;
    }
    let sites = patches(profile, scale);
    if let Err((what, why)) = check(sites, layout, target) {
        return Outcome::Refused { what, why };
    }
    let writes: Vec<Patch> = sites.iter().filter(|p| p.new != p.expect).copied().collect();
    match target.write(&writes) {
        Ok(()) => Outcome::Applied { profile, scale },
        Err(why) => Outcome::Failed(why),
    }
}

/// [`run`] on the just-mapped main executable whose original BLAKE3 is
/// `hash`, with the switch read from the environment. Logged once unless
/// unset.
///
/// # Safety
/// `image` is mapped and none of its code has run.
#[cfg(windows)]
pub unsafe fn on_load(
    image: &crate::LoadedImage,
    hash: &blake3::Hash,
    profile: Profile,
) -> Outcome {
    let value = std::env::var_os(ENV);
    let choice = parse(value.as_deref());
    let info = image.info();
    let layout = Layout {
        size_of_image: info.size_of_image as usize,
        sections: &info.sections,
    };
    let mut target = crate::native_1440p::Mapped {
        base: image.base(),
        size: layout.size_of_image,
    };
    let outcome = run(choice, profile, hash, &layout, &mut target);
    match outcome {
        Outcome::Unset => {}
        Outcome::Stock => tracing::info!(?profile, "{ENV}: 2/3 is the title's own scale; nothing patched"),
        Outcome::Unknown => tracing::warn!(
            value = ?value,
            "{ENV}: accepted values are 0.5, 0.59 (1/1.7) and 1 (2/3 is stock); left at stock"
        ),
        Outcome::OtherImage => {
            tracing::warn!("{ENV}: not the 1.0.2.1 executable; nothing patched, scene scale left at stock")
        }
        Outcome::Refused { what, why } => tracing::warn!(
            what,
            ?why,
            ?profile,
            "{ENV}: not patched, the image is not as expected; scene scale left at stock"
        ),
        Outcome::Failed(why) => tracing::warn!(why, ?profile, "{ENV}: not patched"),
        Outcome::Applied { profile, scale } => tracing::warn!(
            ?profile,
            scale = scale.label(),
            series_x_budgets = profile == Profile::SeriesS && scale.outgrows_series_s_budgets(),
            "{ENV}: EXPERIMENTAL, the title's scene is now drawn at this fraction of its output"
        ),
    }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_pe::SectionInfo;

    fn section(name: &str, rva: u32, virtual_size: u32, characteristics: u32) -> SectionInfo {
        SectionInfo {
            name: name.into(),
            rva,
            virtual_size,
            file_offset: 0,
            file_size: virtual_size,
            characteristics,
        }
    }

    /// The 1.0.2.1 executable's first sections (from its headers).
    fn sections() -> Vec<SectionInfo> {
        vec![
            section(".text", 0x1000, 0x5f3f966, 0x6000_0020),
            section(".rdata", 0x5f41000, 0x8a0c0c, 0x4000_0040),
            section(".data", 0x67e2000, 0x43ec398, 0xc000_0040),
        ]
    }

    const SIZE_OF_IMAGE: usize = 0xb06d000;

    fn build() -> blake3::Hash {
        blake3::Hash::from_hex(crate::native_1440p::BUILD_1_0_2_1).unwrap()
    }

    /// Sparse memory: chunks of bytes at their RVAs, nothing elsewhere.
    struct Fake {
        chunks: Vec<(usize, Vec<u8>)>,
        writes: usize,
        fail: Option<&'static str>,
    }

    impl Fake {
        /// The stock bytes at every site and constant this module knows.
        fn stock() -> Self {
            assert_eq!(constant(Scale::Half), constant(Scale::One) + 4);
            let chunks = vec![
                (SIZING, SIZING_STOCK.to_vec()),
                (TEMPORAL, TEMPORAL_STOCK.to_vec()),
                (STOCK_CONSTANT, (2.0f32 / 3.0).to_le_bytes().to_vec()),
                // 1.0 and 0.5 sit side by side in the title's .rdata.
                (constant(Scale::One), [1.0f32.to_le_bytes(), 0.5f32.to_le_bytes()].concat()),
                (constant(Scale::Balanced), [0x97, 0x96, 0x16, 0x3f].to_vec()),
                // The pool table's Series S and Series X rows, 0x50 apart.
                (TARGET_POOL, [&TARGET_POOL_STOCK[..], &[0; 0x48], &TARGET_POOL_SERIES_X].concat()),
                (PAGE_HEAP, PAGE_HEAP_STOCK.to_vec()),
            ];
            Fake { chunks, writes: 0, fail: None }
        }

        fn set(&mut self, rva: usize, bytes: &[u8]) {
            let (start, b) = self
                .chunks
                .iter_mut()
                .find(|(start, b)| *start <= rva && rva + bytes.len() <= *start + b.len())
                .unwrap();
            let from = rva - *start;
            b[from..from + bytes.len()].copy_from_slice(bytes);
        }
    }

    impl Target for Fake {
        fn read(&self, rva: usize, len: usize) -> &[u8] {
            self.chunks
                .iter()
                .find(|(start, b)| *start <= rva && rva + len <= start + b.len())
                .map_or(&[], |(start, b)| &b[rva - start..rva - start + len])
        }

        fn write(&mut self, patches: &[Patch]) -> Result<(), &'static str> {
            if let Some(why) = self.fail {
                return Err(why);
            }
            for p in patches {
                self.set(p.rva, p.new);
                self.writes += 1;
            }
            Ok(())
        }
    }

    fn layout(sections: &[SectionInfo]) -> Layout<'_> {
        Layout { size_of_image: SIZE_OF_IMAGE, sections }
    }

    /// Where `vmovss xmm0, [rip + disp32]` at `at` reads, from its bytes.
    fn rip_target(at: usize, insn: &[u8]) -> usize {
        assert_eq!(insn[..4], [0xc5, 0xfa, 0x10, 0x05]);
        let disp = i32::from_le_bytes(insn[4..8].try_into().unwrap());
        (at as i64 + 8 + i64::from(disp)) as usize
    }

    /// Runs the Series S method's few instructions on `bytes` (as patched or
    /// stock) with the console check's result `al`: the mode it notes and
    /// the constant it loads.
    fn sizing_outcome(bytes: &[u8], al: u8) -> (u32, usize) {
        let mode = match bytes[..3] {
            [0x0f, 0xb6, 0xc0] => u32::from(al),
            [0x6a, imm, 0x58] => u32::from(imm),
            _ => panic!("unexpected mode note {:02x?}", &bytes[..3]),
        };
        assert_eq!(bytes[3..12], SIZING_STOCK[3..12], "mov [r14+0x90], eax; test al, al kept");
        assert_eq!(bytes[12..14], [0x75, 0x0a], "jne kept");
        assert_eq!(bytes[22..24], [0xeb, 0x08], "jmp kept");
        let load = if mode != 0 {
            rip_target(SCALED_LOAD, &bytes[24..32])
        } else {
            rip_target(NATIVE_LOAD, &bytes[14..22])
        };
        (mode, load)
    }

    #[test]
    fn the_switch_accepts_only_the_listed_scales() {
        assert_eq!(parse(None), Choice::Unset);
        assert_eq!(parse(Some(OsStr::new(""))), Choice::Unset);
        for (text, scale) in [
            ("0.5", Scale::Half),
            (".5", Scale::Half),
            ("0.50", Scale::Half),
            ("1/1.7", Scale::Balanced),
            ("0.588", Scale::Balanced),
            ("0.5882", Scale::Balanced),
            ("0.59", Scale::Balanced),
            ("1", Scale::One),
            ("1.0", Scale::One),
        ] {
            assert_eq!(parse(Some(OsStr::new(text))), Choice::Scale(scale), "{text}");
        }
        for stock in ["2/3", "0.667", "0.6667", "0.66666667"] {
            assert_eq!(parse(Some(OsStr::new(stock))), Choice::Stock, "{stock}");
        }
        for bad in [
            "0.4", "0.55", "0.6", "0.7", "0.75", "0.66", "0.9", "2", "0", "-0.5", " 0.5", "0.5 ",
            "half", "nan", "inf", "1/2", "0.333",
        ] {
            assert_eq!(parse(Some(OsStr::new(bad))), Choice::Unknown, "{bad}");
        }
    }

    /// The tables: on Series S each scale notes its FidelityFX mode and
    /// loads a constant holding it; on Series X only the immediate changes.
    #[test]
    fn the_tables_hold_the_bytes_for_each_scale() {
        // Stock, on a Series S (al = 1): Quality, 2/3.
        assert_eq!(sizing_outcome(&SIZING_STOCK, 1), (1, STOCK_CONSTANT));
        assert_eq!(rip_target(NATIVE_LOAD, &SIZING_STOCK[14..22]), constant(Scale::One));
        // The jne skips the native load and its jmp, onto the scaled load.
        assert_eq!(SIZING + 14 + SIZING_STOCK[13] as usize, SCALED_LOAD);
        assert_eq!(f32::from_le_bytes(TEMPORAL_STOCK[6..].try_into().unwrap()), 2.0 / 3.0);
        for (i, scale) in Scale::ALL.into_iter().enumerate() {
            let [method, guard, budgets @ ..] = PATCHES_S[i] else {
                panic!("{scale:?}: the method and its constant first");
            };
            assert!(std::ptr::eq(patches(Profile::SeriesS, scale), PATCHES_S[i]));
            let want: &[Patch] = if scale.outgrows_series_s_budgets() { &S_BUDGETS } else { &[] };
            assert_eq!(
                budgets.iter().map(|p| (p.rva, p.expect, p.new)).collect::<Vec<_>>(),
                want.iter().map(|p| (p.rva, p.expect, p.new)).collect::<Vec<_>>(),
                "{scale:?}: the budgets only above 2/3"
            );
            assert_eq!((method.rva, method.region, method.expect), (SIZING, Region::Code, &SIZING_STOCK[..]));
            // Whatever the console check said, the mode and the load are the scale's.
            for al in [0, 1] {
                assert_eq!(
                    sizing_outcome(method.new, al),
                    (u32::from(scale.ffx_mode()), constant(scale)),
                    "{scale:?} al={al}"
                );
            }
            assert_eq!((guard.rva, guard.region), (constant(scale), Region::Data));
            assert_eq!(guard.expect, guard.new, "the constant is checked, not written");
            assert_eq!(f32::from_le_bytes(guard.expect.try_into().unwrap()), scale.value());
            let [temporal] = &PATCHES_X[i];
            assert!(std::ptr::eq(patches(Profile::SeriesX, scale), &PATCHES_X[i][..]));
            assert_eq!((temporal.rva, temporal.region), (TEMPORAL, Region::Code));
            assert_eq!(temporal.expect, TEMPORAL_STOCK);
            assert_eq!(temporal.new[..6], TEMPORAL_STOCK[..6]);
            assert_eq!(f32::from_le_bytes(temporal.new[6..].try_into().unwrap()), scale.value());
        }
        // Hand-checked bytes (llvm-objdump and the .rdata of the 1.0.2.1 image).
        assert_eq!(PATCHES_S[0][0].new[..3], [0x6a, 0x03, 0x58]);
        assert_eq!(PATCHES_S[0][0].new[28..], [0x22, 0x78, 0x6d, 0x03]);
        assert_eq!(PATCHES_S[1][0].new[..3], [0x6a, 0x02, 0x58]);
        assert_eq!(PATCHES_S[1][0].new[28..], [0x9e, 0xe9, 0x87, 0x03]);
        assert_eq!(PATCHES_S[2][0].new[..3], [0x6a, 0x00, 0x58]);
        assert_eq!(PATCHES_S[2][0].new[3..], SIZING_STOCK[3..]);
        assert_eq!(PATCHES_S[1][1].expect, [0x97, 0x96, 0x16, 0x3f]);
        assert_eq!(PATCHES_X[0][0].new[6..], [0x00, 0x00, 0x00, 0x3f]);
        assert_eq!(PATCHES_X[2][0].new[6..], [0x00, 0x00, 0x80, 0x3f]);
        // The budgets (the 1.0.2.1 image's .rdata row and code; mandy's
        // SERIES_S_TARGET_POOL and SERIES_S_TRANSIENT_HEAP bytes).
        assert_eq!(TARGET_POOL_STOCK, [0x00, 0x00, 0xd0, 0x4f, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(TARGET_POOL_SERIES_X, [0x00, 0x00, 0x70, 0x89, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(PAGE_HEAP_STOCK[..5], [0xb8, 0x90, 0x12, 0x00, 0x00]);
        assert_eq!(PAGE_HEAP_SERIES_X[..5], [0xb8, 0x60, 0x2c, 0x00, 0x00]);
        // The Series S count takes the Series X immediate that follows it.
        assert_eq!(PAGE_HEAP_SERIES_X[1..5], PAGE_HEAP_STOCK[6..]);
        assert_eq!(PAGE_HEAP_SERIES_X[5..], PAGE_HEAP_STOCK[5..]);
        assert_eq!(0x2c60u64 << 16, 710 << 20);
    }

    /// The Series X immediate is DexNom's fourth site: their stock check is
    /// `(2.0f32 / 3.0).to_le_bytes()` at +0x28f1e7e. Their sizing patch
    /// starts at the same +0x28ef69a and keeps 14 bytes.
    #[test]
    fn the_sites_are_the_forks() {
        assert_eq!(TEMPORAL + 6, 0x028f_1e7e);
        assert_eq!(TEMPORAL_STOCK[6..], (2.0f32 / 3.0).to_le_bytes());
        assert_eq!(SIZING, 0x028e_f69a);
        assert_eq!((NATIVE_LOAD, SCALED_LOAD), (0x028e_f6a8, 0x028e_f6b2));
    }

    /// Our stock bytes against the ones DexNom's fork pins by BLAKE3
    /// (`STOCK_UPSCALER_SIZING`, 14 bytes; `STOCK_NATIVE_LOAD`, 10;
    /// `STOCK_SCALED_LOAD`, 8).
    #[test]
    fn the_stock_bytes_match_the_forks_hashes() {
        let hash = |b: &[u8]| blake3::hash(b).to_hex().to_string();
        assert_eq!(hash(&SIZING_STOCK[..14]), "2ae2ac102d12ca003cb218413ef018e4dba68fc2003654a30c1743e13a820ffd");
        assert_eq!(hash(&SIZING_STOCK[14..24]), "2579c24601d173b086a8136edf54ffd82720e6bf186f9139274bb09a45ddadf5");
        assert_eq!(hash(&SIZING_STOCK[24..32]), "e218882c95d2e16163a409d55b3451519414eb87c4d6220785dc09852d4e14f4");
    }

    #[test]
    fn unset_stock_and_unknown_write_nothing() {
        let sections = sections();
        for profile in [Profile::SeriesS, Profile::SeriesX] {
            for choice in [Choice::Unset, Choice::Stock, Choice::Unknown] {
                let mut fake = Fake::stock();
                let before = fake.chunks.clone();
                let outcome = run(choice, profile, &build(), &layout(&sections), &mut fake);
                assert!(matches!(outcome, Outcome::Unset | Outcome::Stock | Outcome::Unknown));
                assert_eq!(outcome.value(), 2.0 / 3.0);
                assert_eq!((fake.writes, &fake.chunks), (0, &before));
            }
        }
    }

    #[test]
    fn each_profile_writes_only_its_own_site() {
        let sections = sections();
        for scale in Scale::ALL {
            let mut fake = Fake::stock();
            let outcome = run(Choice::Scale(scale), Profile::SeriesS, &build(), &layout(&sections), &mut fake);
            assert_eq!(outcome, Outcome::Applied { profile: Profile::SeriesS, scale });
            assert_eq!(outcome.value(), scale.value());
            let raised = scale.outgrows_series_s_budgets();
            assert_eq!(fake.writes, if raised { 3 } else { 1 }, "the constants are not written");
            assert_eq!(sizing_outcome(fake.read(SIZING, 32), 1), (u32::from(scale.ffx_mode()), constant(scale)));
            let (pool, heap) = if raised {
                (TARGET_POOL_SERIES_X, PAGE_HEAP_SERIES_X)
            } else {
                (TARGET_POOL_STOCK, PAGE_HEAP_STOCK)
            };
            assert_eq!(fake.read(TARGET_POOL, 8), pool, "{scale:?}");
            assert_eq!(fake.read(PAGE_HEAP, 10), heap, "{scale:?}");
            assert_eq!(fake.read(TARGET_POOL_X, 8), TARGET_POOL_SERIES_X, "Series X row untouched");
            assert_eq!(fake.read(TEMPORAL, 10), TEMPORAL_STOCK, "Series X site untouched");
            assert_eq!(fake.read(STOCK_CONSTANT, 4), (2.0f32 / 3.0).to_le_bytes(), "shared 2/3 untouched");
            for s in Scale::ALL {
                assert_eq!(fake.read(constant(s), 4), s.value().to_le_bytes());
            }

            let mut fake = Fake::stock();
            assert_eq!(
                run(Choice::Scale(scale), Profile::SeriesX, &build(), &layout(&sections), &mut fake),
                Outcome::Applied { profile: Profile::SeriesX, scale }
            );
            assert_eq!(fake.writes, 1);
            assert_eq!(fake.read(SIZING, 32), SIZING_STOCK, "Series S site untouched");
            assert_eq!(fake.read(TARGET_POOL, 8), TARGET_POOL_STOCK, "Series S budgets untouched");
            assert_eq!(fake.read(PAGE_HEAP, 10), PAGE_HEAP_STOCK, "Series S budgets untouched");
            assert_eq!(fake.read(TEMPORAL + 6, 4), scale.value().to_le_bytes());
        }
    }

    #[test]
    fn a_second_run_is_refused() {
        let sections = sections();
        for profile in [Profile::SeriesS, Profile::SeriesX] {
            let mut fake = Fake::stock();
            let choice = Choice::Scale(Scale::Half);
            assert!(matches!(run(choice, profile, &build(), &layout(&sections), &mut fake), Outcome::Applied { .. }));
            assert!(matches!(
                run(choice, profile, &build(), &layout(&sections), &mut fake),
                Outcome::Refused { why: Why::Differs, .. }
            ));
            assert_eq!(fake.writes, 1);
        }
    }

    /// Any byte of the code site or of the target constant that differs
    /// leaves the image alone.
    #[test]
    fn a_differing_byte_anywhere_refuses_the_patch() {
        let sections = sections();
        for scale in Scale::ALL {
            for profile in [Profile::SeriesS, Profile::SeriesX] {
                for site in patches(profile, scale) {
                    for byte in 0..site.expect.len() {
                        let mut fake = Fake::stock();
                        let mut wrong = site.expect.to_vec();
                        wrong[byte] ^= 0x01;
                        fake.set(site.rva, &wrong);
                        let before = fake.chunks.clone();
                        assert_eq!(
                            run(Choice::Scale(scale), profile, &build(), &layout(&sections), &mut fake),
                            Outcome::Refused { what: site.what, why: Why::Differs },
                            "{scale:?} {profile:?} {} byte {byte}",
                            site.what
                        );
                        assert_eq!((fake.writes, &fake.chunks), (0, &before));
                    }
                }
            }
        }
    }

    #[test]
    fn another_image_wrong_sections_or_a_failed_write_change_nothing() {
        let sections = sections();
        let choice = Choice::Scale(Scale::Half);
        let mut fake = Fake::stock();
        assert_eq!(
            run(choice, Profile::SeriesS, &blake3::hash(b"another build"), &layout(&sections), &mut fake),
            Outcome::OtherImage
        );
        // The constant in an executable section: refused.
        let rdata_exec = [sections[0].clone(), section(".rdata", 0x5f41000, 0x8a0c0c, 0x6000_0020)];
        assert_eq!(
            run(choice, Profile::SeriesS, &build(), &layout(&rdata_exec), &mut fake),
            Outcome::Refused { what: S_CONSTANT, why: Why::WrongSection }
        );
        // No sections at all.
        assert_eq!(
            run(choice, Profile::SeriesX, &build(), &layout(&[]), &mut fake),
            Outcome::Refused { what: X_WHAT, why: Why::OutsideImage }
        );
        fake.fail = Some("not writable");
        assert_eq!(
            run(choice, Profile::SeriesS, &build(), &layout(&sections), &mut fake),
            Outcome::Failed("not writable")
        );
        assert_eq!(fake.writes, 0);
    }

    /// Against the title when `VICTORY_GAME_DIR` holds the 1.0.2.1
    /// executable: every site and constant of every scale checks out on both
    /// profiles. Skipped without it.
    #[test]
    fn the_sites_match_the_title_when_present() {
        let Some(dir) = std::env::var_os("VICTORY_GAME_DIR") else {
            eprintln!("SKIP: VICTORY_GAME_DIR not set");
            return;
        };
        let Ok(data) = std::fs::read(std::path::Path::new(&dir).join("game_scarlett_master.exe")) else {
            eprintln!("SKIP: no game_scarlett_master.exe in VICTORY_GAME_DIR");
            return;
        };
        let hash = blake3::hash(&data);
        if !is_build_1_0_2_1(&hash) {
            eprintln!("SKIP: not the 1.0.2.1 executable ({})", hash.to_hex());
            return;
        }
        let info = victory_pe::ImageInfo::parse(&data).expect("a PE image");
        let chunks: Vec<(usize, Vec<u8>)> = info
            .sections
            .iter()
            .map(|s| {
                let from = s.file_offset as usize;
                (s.rva as usize, data[from..from + s.file_size.min(s.virtual_size) as usize].to_vec())
            })
            .collect();
        let layout = Layout { size_of_image: info.size_of_image as usize, sections: &info.sections };
        for profile in [Profile::SeriesS, Profile::SeriesX] {
            for scale in Scale::ALL {
                let mut image = Fake { chunks: chunks.clone(), writes: 0, fail: None };
                assert_eq!(check(patches(profile, scale), &layout, &image), Ok(()));
                assert_eq!(
                    run(Choice::Scale(scale), profile, &hash, &layout, &mut image),
                    Outcome::Applied { profile, scale }
                );
            }
        }
        eprintln!("checked against {}", hash.to_hex());
    }
}
