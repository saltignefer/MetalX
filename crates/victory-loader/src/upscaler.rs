//! The upscaler the title picks (`VICTORY_UPSCALER`, the title's own pick
//! without it). EXPERIMENTAL and off by default: a choice of look for picture
//! A/B runs, not a fix.
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets): its
//! picker (+0x7e93f0) and the per-frame copy of it (+0x5400190) return 6, its
//! own temporal upscaler, except on a Series S with FidelityFX's capability,
//! where they return 7, AMD FidelityFX (here the dispatch MetalFX temporal
//! runs, `victory-gpu`'s `metal_fx.rs`). The own upscaler draws the scene at
//! the scale its method seeds at +0x28f1e78 (2/3 of the output) and upscales
//! it in the title's own temporal pass; FidelityFX's sizing is
//! `scene_scale.rs`'s Series S site.
//!
//! `VICTORY_UPSCALER=6` makes both return 6, so a Series S upscales with the
//! title's own pass as a Series X does; `7` makes both return 7. Each picker
//! becomes `mov eax, kind; ret`. Every byte is checked first: the picker's
//! whole body to its `ret`, the copy's first six bytes, and that both lie in
//! the code section; an image that is not this build, or any site that
//! differs, is left as it is, and the log says so.
//!
//! Ported from pragyaangaur/VIctory-macOS (`crates/victory-loader/src/
//! resolution.rs`, `PICKER` and `picker_code`, after avatarmanz/VIctory-7900XTX
//! pull request #53) and Linox-IDK/LNX-victory (`crates/victory-game/src/
//! lib.rs`, the per-frame copy), both GPL-3.0-or-later, as this crate is.

use std::ffi::OsStr;

use crate::native_1440p::{Layout, Outcome, Patch, Region, Target, check, is_build_1_0_2_1};

/// The switch: `6` (the title's own upscaler) or `7` (FidelityFX). Unset or
/// empty leaves the title's own pick; any other value is refused with one
/// warning.
pub const ENV: &str = "VICTORY_UPSCALER";

/// An upscaler the title can pick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// 6: the title's own temporal upscaler.
    Own,
    /// 7: AMD FidelityFX.
    FidelityFx,
}

impl Kind {
    pub const fn number(self) -> u8 {
        match self {
            Self::Own => 6,
            Self::FidelityFx => 7,
        }
    }
}

/// What the switch asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    /// Unset or empty: nothing to do.
    Unset,
    Kind(Kind),
    /// A value other than 6 or 7.
    Unknown,
}

/// Reads the switch's value.
pub fn parse(value: Option<&OsStr>) -> Choice {
    let Some(value) = value.filter(|v| !v.is_empty()) else {
        return Choice::Unset;
    };
    match value.to_str().map(str::trim) {
        Some("6") => Choice::Kind(Kind::Own),
        Some("7") => Choice::Kind(Kind::FidelityFx),
        _ => Choice::Unknown,
    }
}

/// The picker.
pub const PICKER: usize = 0x7e93f0;
/// The picker's per-frame copy.
pub const PER_FRAME: usize = 0x5400190;

/// The picker's body to its first `ret`.
const PICKER_BYTES: [u8; 62] = [
    0x48, 0x83, 0xec, 0x28, 0x80, 0x3d, 0x6d, 0xf0, 0x3a, 0x07, 0x00, 0x75, 0x09, 0x83, 0x3d,
    0x68, 0xf0, 0x3a, 0x07, 0x00, 0x74, 0x28, 0xe8, 0x35, 0xbd, 0x88, 0xff, 0x8a, 0x0d, 0x5b,
    0xf0, 0x3a, 0x07, 0x80, 0xe1, 0x40, 0x80, 0xf9, 0x01, 0xb9, 0x07, 0x00, 0x00, 0x00, 0x83,
    0xd9, 0x00, 0x84, 0xc0, 0xb8, 0x06, 0x00, 0x00, 0x00, 0x0f, 0x45, 0xc1, 0x48, 0x83, 0xc4,
    0x28, 0xc3,
];

/// The copy's first bytes: `sub rsp, 0x28; mov ...`.
const PER_FRAME_BYTES: [u8; 6] = [0x48, 0x83, 0xec, 0x28, 0x48, 0x8b];

/// `bytes` with `mov eax, kind; ret` over its start; the rest is left as it
/// was (never reached).
const fn returning<const N: usize>(bytes: [u8; N], kind: u8) -> [u8; N] {
    let mut b = bytes;
    b[0] = 0xb8;
    b[1] = kind;
    b[2] = 0;
    b[3] = 0;
    b[4] = 0;
    b[5] = 0xc3;
    b
}

static PICKER_OWN: [u8; 62] = returning(PICKER_BYTES, 6);
static PICKER_FFX: [u8; 62] = returning(PICKER_BYTES, 7);
static PER_FRAME_OWN: [u8; 6] = returning(PER_FRAME_BYTES, 6);
static PER_FRAME_FFX: [u8; 6] = returning(PER_FRAME_BYTES, 7);

/// The two changes for `kind`, in the order they are checked.
pub fn patches(kind: Kind) -> [Patch; 2] {
    let (picker, per_frame): (&'static [u8], &'static [u8]) = match kind {
        Kind::Own => (&PICKER_OWN, &PER_FRAME_OWN),
        Kind::FidelityFx => (&PICKER_FFX, &PER_FRAME_FFX),
    };
    [
        Patch {
            what: "upscaler: the picker",
            rva: PICKER,
            region: Region::Code,
            expect: &PICKER_BYTES,
            new: picker,
        },
        Patch {
            what: "upscaler: the picker's per-frame copy",
            rva: PER_FRAME,
            region: Region::Code,
            expect: &PER_FRAME_BYTES,
            new: per_frame,
        },
    ]
}

/// Writes both pickers if `choice` names a kind, the image is the 1.0.2.1
/// executable and both sites check out; nothing otherwise.
pub fn run(
    choice: Choice,
    hash: &blake3::Hash,
    layout: &Layout<'_>,
    target: &mut impl Target,
) -> Outcome {
    let Choice::Kind(kind) = choice else {
        return Outcome::Off;
    };
    if !is_build_1_0_2_1(hash) {
        return Outcome::OtherImage;
    }
    let patches = patches(kind);
    if let Err((what, why)) = check(&patches, layout, target) {
        return Outcome::Refused { what, why };
    }
    match target.write(&patches) {
        Ok(()) => Outcome::Applied(patches.len()),
        Err(why) => Outcome::Failed(why),
    }
}

/// [`run`] on the just-mapped title executable whose original BLAKE3 is
/// `hash`, with the switch read from the environment. Said in the log unless
/// it is unset.
///
/// # Safety
/// `image` is mapped and none of its code has run.
#[cfg(windows)]
pub unsafe fn on_load(image: &crate::LoadedImage, hash: &blake3::Hash) -> Outcome {
    let value = std::env::var_os(ENV);
    let choice = parse(value.as_deref());
    if choice == Choice::Unknown {
        tracing::warn!(value = ?value, "{ENV}: accepted values are 6 (the title's own) and 7 (FidelityFX); left as the title picks");
    }
    let info = image.info();
    let layout = Layout {
        size_of_image: info.size_of_image as usize,
        sections: &info.sections,
    };
    let mut target = crate::native_1440p::Mapped {
        base: image.base(),
        size: layout.size_of_image,
    };
    let outcome = run(choice, hash, &layout, &mut target);
    match (outcome, choice) {
        (Outcome::Off, _) => {}
        (Outcome::OtherImage, _) => {
            tracing::warn!("{ENV}: not the 1.0.2.1 executable; nothing patched")
        }
        (Outcome::Refused { what, why }, _) => tracing::warn!(
            what,
            ?why,
            "{ENV}: not patched, the image is not as expected; the title picks as it does"
        ),
        (Outcome::Failed(why), _) => tracing::warn!(why, "{ENV}: not patched"),
        (Outcome::Applied(_), Choice::Kind(kind)) => tracing::warn!(
            kind = kind.number(),
            "{ENV}: EXPERIMENTAL, the title's upscaler picker now returns this kind"
        ),
        (Outcome::Applied(_), _) => {}
    }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_1440p::{BUILD_1_0_2_1, Why};
    use victory_pe::SectionInfo;

    fn sections() -> Vec<SectionInfo> {
        vec![
            SectionInfo {
                name: ".text".into(),
                rva: 0x1000,
                virtual_size: 0x5f3f966,
                file_offset: 0,
                file_size: 0x5f3f966,
                characteristics: 0x6000_0020,
            },
            SectionInfo {
                name: ".rdata".into(),
                rva: 0x5f41000,
                virtual_size: 0x8a0c0c,
                file_offset: 0,
                file_size: 0x8a0c0c,
                characteristics: 0x4000_0040,
            },
        ]
    }

    /// The two sites' bytes, nothing elsewhere.
    struct Fake {
        picker: Vec<u8>,
        per_frame: Vec<u8>,
        written: Vec<(usize, Vec<u8>)>,
    }

    impl Fake {
        fn stock() -> Self {
            Fake { picker: PICKER_BYTES.to_vec(), per_frame: PER_FRAME_BYTES.to_vec(), written: Vec::new() }
        }
    }

    impl Target for Fake {
        fn read(&self, rva: usize, len: usize) -> &[u8] {
            let bytes = match rva {
                PICKER => &self.picker,
                PER_FRAME => &self.per_frame,
                _ => return &[],
            };
            &bytes[..len.min(bytes.len())]
        }

        fn write(&mut self, patches: &[Patch]) -> Result<(), &'static str> {
            self.written.extend(patches.iter().map(|p| (p.rva, p.new.to_vec())));
            Ok(())
        }
    }

    fn run_on(choice: Choice, fake: &mut Fake) -> Outcome {
        let sections = sections();
        let layout = Layout { size_of_image: 0xb06d000, sections: &sections };
        run(choice, &blake3::Hash::from_hex(BUILD_1_0_2_1).unwrap(), &layout, fake)
    }

    #[test]
    fn the_switch_takes_six_or_seven_only() {
        assert_eq!(parse(None), Choice::Unset);
        assert_eq!(parse(Some(OsStr::new(""))), Choice::Unset);
        assert_eq!(parse(Some(OsStr::new("6"))), Choice::Kind(Kind::Own));
        assert_eq!(parse(Some(OsStr::new("7"))), Choice::Kind(Kind::FidelityFx));
        assert_eq!(parse(Some(OsStr::new("5"))), Choice::Unknown);
        assert_eq!(parse(Some(OsStr::new("own"))), Choice::Unknown);
    }

    #[test]
    fn both_pickers_return_the_kind_asked_for() {
        for (kind, n) in [(Kind::Own, 6u8), (Kind::FidelityFx, 7)] {
            let mut fake = Fake::stock();
            assert_eq!(run_on(Choice::Kind(kind), &mut fake), Outcome::Applied(2));
            for (rva, new) in &fake.written {
                assert!(matches!(*rva, PICKER | PER_FRAME));
                assert_eq!(new[..6], [0xb8, n, 0, 0, 0, 0xc3]);
            }
            let picker = &fake.written[0].1;
            assert_eq!(picker.len(), PICKER_BYTES.len());
            assert_eq!(picker[6..], PICKER_BYTES[6..], "the rest of the picker is left as it was");
        }
    }

    #[test]
    fn nothing_is_written_unasked_or_where_the_bytes_differ() {
        let mut fake = Fake::stock();
        assert_eq!(run_on(Choice::Unset, &mut fake), Outcome::Off);
        assert_eq!(run_on(Choice::Unknown, &mut fake), Outcome::Off);
        fake.per_frame[4] = 0x90;
        assert_eq!(
            run_on(Choice::Kind(Kind::Own), &mut fake),
            Outcome::Refused { what: "upscaler: the picker's per-frame copy", why: Why::Differs }
        );
        assert!(fake.written.is_empty());
        let sections = sections();
        let layout = Layout { size_of_image: 0xb06d000, sections: &sections };
        let other = blake3::hash(b"another build");
        assert_eq!(run(Choice::Kind(Kind::Own), &other, &layout, &mut Fake::stock()), Outcome::OtherImage);
    }
}
