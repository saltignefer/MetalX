//! The title's native 2560x1440 output on a Series X (`VICTORY_NATIVE_1440P=1`,
//! off without it). EXPERIMENTAL: not yet A/B-run on the Series X profile, so it
//! stays off unless asked for.
//!
//! Ported from ProjectLeonida/mandy, `d3d12/crates/leonida-loader/src/hooks.rs`
//! (`output_patches` and `scanout_pool_bytes`, at 4938673; GPL-3.0-or-later,
//! as this crate is), which credits vitutu1/leonida-perf and
//! ZigZagBoi1/ScarlettPort, and follows VIctory's native 1440p profile
//! (`runtime/src/display_profile.h`). Differences from it: the one size,
//! 2560x1440; the full BLAKE3 of the build in place of its first 16 digits;
//! every site checked against the mapped image's sections (code in an
//! executable one, the mode row in a non-executable one); all three made
//! writable before any is written.
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets):
//!
//! - Its table of output modes in `.rdata` holds 720p, 936p, 1080p, 1440p and
//!   2160p rows (width, height, refresh, 1), all 60 Hz. The code that builds
//!   the mode list copies the rows, and its two checks for a 4K output look
//!   3840x2160 up in that list. Its last row, at +0x615c100, becomes 2560x1440:
//!   the title then finds no 4K mode and presents 1440p.
//! - `mov ecx, 0x4000000` at +0x247ad4a is what it reserves for its two
//!   scanout buffers off Series S (RGBA8 in 64 KiB tiles, together rounded up
//!   to 2 MiB). Left at the 3840x2160 figure, what is left once the 1440p
//!   buffers are made is over the 2 MiB its own check allows, and it stops at
//!   the `int3` at +0x247af2d (mandy's runs of 2026-11-27, with the mode row
//!   changed alone). It becomes 0x1e00000, the figure for 2560x1440.
//! - The Settings screen reads its viewport, `vmovsd xmm1, [rip + disp32]` at
//!   +0x58048d4, from a 3840x2160 pair of its own in `.data`; the
//!   displacement is pointed at the mode row instead.
//!
//! The three go together or not at all: each one's bytes, and that it lies
//! in the section it should, are checked before anything is written; an image
//! that is not this build, or any site that differs, leaves the image as it
//! is, and says so.

use std::ffi::OsStr;

use victory_pe::SectionInfo;

/// The switch: exactly `1` turns it on; unset, empty, `0` or anything else
/// leaves it off.
pub const ENV: &str = "VICTORY_NATIVE_1440P";

/// The BLAKE3 of the Series X 1.0.2.1 executable (`victory-game`'s
/// `Series 1.0.2.1`), the only build these offsets are of.
pub const BUILD_1_0_2_1: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// `IMAGE_SCN_MEM_EXECUTE`.
const SCN_MEM_EXECUTE: u32 = 0x2000_0000;

/// Whether the switch's value turns the patch on.
pub fn enabled(value: Option<&OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// Whether `hash` is the 1.0.2.1 executable's.
pub fn is_build_1_0_2_1(hash: &blake3::Hash) -> bool {
    hash.to_hex().as_str() == BUILD_1_0_2_1
}

/// What kind of section a site must lie in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Region {
    /// An executable section (`.text`).
    Code,
    /// A non-executable one (`.rdata`).
    Data,
}

/// One change: `rva` must hold exactly `expect`, in a section of `region`,
/// before `new` (as long) is written there.
#[derive(Debug, Clone, Copy)]
pub struct Patch {
    pub what: &'static str,
    pub rva: usize,
    pub region: Region,
    pub expect: &'static [u8],
    pub new: &'static [u8],
}

/// Where the mode row is.
pub const MODE_ROW: usize = 0x615c100;
/// Where the scanout reservation is.
pub const SCANOUT_RESERVATION: usize = 0x247ad4a;
/// Where the Settings screen's viewport load is.
pub const SETTINGS_VIEWPORT: usize = 0x58048d4;

/// The three changes, in the order they are checked.
pub const PATCHES: [Patch; 3] = [
    Patch {
        what: "native 1440p: the 3840x2160 output mode row",
        rva: MODE_ROW,
        region: Region::Data,
        // 3840, 2160 -> 2560, 1440 (u32 each)
        expect: &[0x00, 0x0f, 0x00, 0x00, 0x70, 0x08, 0x00, 0x00],
        new: &[0x00, 0x0a, 0x00, 0x00, 0xa0, 0x05, 0x00, 0x00],
    },
    Patch {
        what: "native 1440p: the scanout buffers' reservation",
        rva: SCANOUT_RESERVATION,
        region: Region::Code,
        // mov ecx, 0x4000000 -> mov ecx, 0x1e00000
        expect: &[0xb9, 0x00, 0x00, 0x00, 0x04],
        new: &[0xb9, 0x00, 0x00, 0xe0, 0x01],
    },
    Patch {
        what: "native 1440p: the Settings screen's viewport",
        rva: SETTINGS_VIEWPORT,
        region: Region::Code,
        // vmovsd xmm1, [rip + 0x513f010] -> [rip + 0x957824] (the mode row)
        expect: &[0xc5, 0xfb, 0x10, 0x0d, 0x10, 0xf0, 0x13, 0x05],
        new: &[0xc5, 0xfb, 0x10, 0x0d, 0x24, 0x78, 0x95, 0x00],
    },
];

/// The mapped image, as its headers describe it.
#[derive(Debug, Clone, Copy)]
pub struct Layout<'a> {
    pub size_of_image: usize,
    pub sections: &'a [SectionInfo],
}

/// Why a site was left alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Why {
    /// Its range is not inside the image, or not inside one section.
    OutsideImage,
    /// It lies in a section of the wrong kind.
    WrongSection,
    /// Its bytes are not the ones expected.
    Differs,
    /// The patch itself is malformed (`new` and `expect` differ in length).
    Malformed,
}

/// What became of the patch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The switch is off.
    Off,
    /// Not the 1.0.2.1 executable (a title DLL, another build).
    OtherImage,
    /// A site was not as expected; nothing was written.
    Refused { what: &'static str, why: Why },
    /// The sites could not be written; nothing was.
    Failed(&'static str),
    /// All of them were written.
    Applied(usize),
}

/// The memory the patch goes into.
pub trait Target {
    /// The `len` bytes at `rva`; shorter (or empty) where there are none.
    /// Only asked for ranges [`check`] found inside the image.
    fn read(&self, rva: usize, len: usize) -> &[u8];
    /// Writes every patch's `new` at its `rva`, all or none.
    fn write(&mut self, patches: &[Patch]) -> Result<(), &'static str>;
}

/// The section `[rva, rva + len)` lies wholly inside, if any.
fn section_of<'a>(layout: &Layout<'a>, rva: usize, len: usize) -> Option<&'a SectionInfo> {
    let end = rva.checked_add(len)?;
    if len == 0 || end > layout.size_of_image {
        return None;
    }
    layout.sections.iter().find(|s| {
        let start = s.rva as usize;
        start <= rva && end <= start + s.virtual_size as usize
    })
}

/// Checks each of `patches` against the image: in bounds, in a section of
/// its kind, its bytes the expected ones. The first one that is not, and why.
pub fn check(
    patches: &[Patch],
    layout: &Layout<'_>,
    target: &impl Target,
) -> Result<(), (&'static str, Why)> {
    for p in patches {
        if p.new.len() != p.expect.len() {
            return Err((p.what, Why::Malformed));
        }
        let section =
            section_of(layout, p.rva, p.expect.len()).ok_or((p.what, Why::OutsideImage))?;
        let executable = section.characteristics & SCN_MEM_EXECUTE != 0;
        if executable != (p.region == Region::Code) {
            return Err((p.what, Why::WrongSection));
        }
        if target.read(p.rva, p.expect.len()) != p.expect {
            return Err((p.what, Why::Differs));
        }
    }
    Ok(())
}

/// Applies [`PATCHES`] if `enabled`, the image is the 1.0.2.1 executable and
/// every site checks out; nothing otherwise.
pub fn run(
    enabled: bool,
    hash: &blake3::Hash,
    layout: &Layout<'_>,
    target: &mut impl Target,
) -> Outcome {
    run_with(&PATCHES, enabled, hash, layout, target)
}

fn run_with(
    patches: &[Patch],
    enabled: bool,
    hash: &blake3::Hash,
    layout: &Layout<'_>,
    target: &mut impl Target,
) -> Outcome {
    if !enabled {
        return Outcome::Off;
    }
    if !is_build_1_0_2_1(hash) {
        return Outcome::OtherImage;
    }
    if let Err((what, why)) = check(patches, layout, target) {
        return Outcome::Refused { what, why };
    }
    match target.write(patches) {
        Ok(()) => Outcome::Applied(patches.len()),
        Err(why) => Outcome::Failed(why),
    }
}

/// A mapped image of this process.
#[cfg(windows)]
pub(crate) struct Mapped {
    pub(crate) base: usize,
    pub(crate) size: usize,
}

#[cfg(windows)]
impl Target for Mapped {
    fn read(&self, rva: usize, len: usize) -> &[u8] {
        if rva.checked_add(len).is_none_or(|end| end > self.size) {
            return &[];
        }
        // SAFETY: inside the mapped image (`Mapped`'s contract, checked above).
        unsafe { std::slice::from_raw_parts((self.base + rva) as *const u8, len) }
    }

    fn write(&mut self, patches: &[Patch]) -> Result<(), &'static str> {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{
            PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualProtect,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        if patches.iter().any(|p| {
            p.rva
                .checked_add(p.new.len())
                .is_none_or(|end| end > self.size)
        }) {
            return Err("outside the image");
        }
        let at = |p: &Patch| (self.base + p.rva) as *mut u8;
        let mut old = Vec::with_capacity(patches.len());
        let restore = |old: &[u32]| {
            for (p, &was) in patches.iter().zip(old).rev() {
                let mut unused = 0;
                // SAFETY: putting back the protection taken below.
                unsafe { VirtualProtect(at(p).cast(), p.new.len(), was, &mut unused) };
            }
        };
        for p in patches {
            let protect = match p.region {
                Region::Code => PAGE_EXECUTE_READWRITE,
                Region::Data => PAGE_READWRITE,
            };
            let mut was = 0;
            // SAFETY: the site's bytes inside the mapped image, made writable
            // for this and put back below.
            if unsafe { VirtualProtect(at(p).cast(), p.new.len(), protect, &mut was) } == 0 {
                restore(&old);
                return Err("Windows would not make a site writable");
            }
            old.push(was);
        }
        for p in patches {
            // SAFETY: writable now, the bytes checked; no title code runs yet.
            unsafe {
                std::ptr::copy_nonoverlapping(p.new.as_ptr(), at(p), p.new.len());
                if p.region == Region::Code {
                    FlushInstructionCache(GetCurrentProcess(), at(p).cast(), p.new.len());
                }
            }
        }
        restore(&old);
        Ok(())
    }
}

/// [`run`] on a just-mapped image whose original BLAKE3 is `hash`, with the
/// switch read from the environment. Said in the log unless it is off or the
/// image is another.
///
/// # Safety
/// `image` is mapped and none of its code has run.
#[cfg(windows)]
pub(crate) unsafe fn on_load(image: &crate::LoadedImage, hash: &blake3::Hash) -> Outcome {
    let value = std::env::var_os(ENV);
    let on = enabled(value.as_deref());
    if let Some(v) = value
        .as_deref()
        .filter(|v| !on && !v.is_empty() && *v != "0")
    {
        tracing::warn!(value = ?v, "{ENV}: only 1 turns it on; left off");
    }
    let info = image.info();
    let layout = Layout {
        size_of_image: info.size_of_image as usize,
        sections: &info.sections,
    };
    let mut target = Mapped {
        base: image.base(),
        size: layout.size_of_image,
    };
    let outcome = run(on, hash, &layout, &mut target);
    match outcome {
        Outcome::Off => {}
        Outcome::OtherImage => {
            tracing::debug!("{ENV}: not the 1.0.2.1 executable; nothing patched")
        }
        Outcome::Refused { what, why } => {
            tracing::warn!(
                what,
                ?why,
                "{ENV}: not patched, the image is not as expected; all three sites left alone"
            )
        }
        Outcome::Failed(why) => tracing::warn!(why, "{ENV}: not patched"),
        Outcome::Applied(n) => {
            tracing::warn!(
                sites = n,
                "{ENV}: EXPERIMENTAL, the title's largest output mode is now 2560x1440"
            )
        }
    }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The title's figure for two scanout buffers of `width` x `height`:
    /// RGBA8 in 64 KiB tiles of 128x128 texels, together rounded up to 2 MiB.
    fn scanout_pool_bytes(width: u32, height: u32) -> u32 {
        const TWO_MIB: u64 = 2 << 20;
        let tiles = u64::from(width.div_ceil(128)) * u64::from(height.div_ceil(128));
        ((tiles * 65536 * 2).div_ceil(TWO_MIB) * TWO_MIB) as u32
    }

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

    /// The 1.0.2.1 executable's sections (from its headers).
    fn sections() -> Vec<SectionInfo> {
        vec![
            section(".text", 0x1000, 0x5f3f966, 0x6000_0020),
            section(".rdata", 0x5f41000, 0x8a0c0c, 0x4000_0040),
            section(".data", 0x67e2000, 0x43ec398, 0xc000_0040),
        ]
    }

    const SIZE_OF_IMAGE: usize = 0xb06d000;

    fn build() -> blake3::Hash {
        blake3::Hash::from_hex(BUILD_1_0_2_1).unwrap()
    }

    /// Sparse memory: a few chunks of bytes, nothing elsewhere.
    struct Fake {
        chunks: Vec<(usize, Vec<u8>)>,
        writes: usize,
        fail: Option<&'static str>,
    }

    impl Fake {
        fn holding(patches: &[Patch], bytes: impl Fn(&Patch) -> Vec<u8>) -> Self {
            // Some bytes of their own around each site, as in an image.
            let chunks = patches
                .iter()
                .map(|p| {
                    let mut b = vec![0xcc; 16];
                    b.extend(bytes(p));
                    b.extend([0xcc; 16]);
                    (p.rva - 16, b)
                })
                .collect();
            Fake {
                chunks,
                writes: 0,
                fail: None,
            }
        }

        fn original() -> Self {
            Self::holding(&PATCHES, |p| p.expect.to_vec())
        }

        fn at(&self, rva: usize, len: usize) -> &[u8] {
            self.read(rva, len)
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
                let (start, b) = self
                    .chunks
                    .iter_mut()
                    .find(|(start, b)| *start <= p.rva && p.rva + p.new.len() <= *start + b.len())
                    .ok_or("outside the image")?;
                let from = p.rva - *start;
                b[from..from + p.new.len()].copy_from_slice(p.new);
                self.writes += 1;
            }
            Ok(())
        }
    }

    fn pair(b: &[u8]) -> (u32, u32) {
        (
            u32::from_le_bytes(b[0..4].try_into().unwrap()),
            u32::from_le_bytes(b[4..8].try_into().unwrap()),
        )
    }

    #[test]
    fn the_switch_is_off_unless_exactly_one() {
        assert!(!enabled(None), "unset: off");
        assert!(enabled(Some(OsStr::new("1"))));
        for off in ["", "0", " 1", "1 ", "true", "on", "yes", "2", "01"] {
            assert!(!enabled(Some(OsStr::new(off))), "{off:?}");
        }
    }

    #[test]
    fn off_writes_nothing_even_on_the_right_image() {
        let sections = sections();
        let layout = Layout {
            size_of_image: SIZE_OF_IMAGE,
            sections: &sections,
        };
        let mut fake = Fake::original();
        assert_eq!(
            run(enabled(None), &build(), &layout, &mut fake),
            Outcome::Off
        );
        assert_eq!(
            run(enabled(Some(OsStr::new("0"))), &build(), &layout, &mut fake),
            Outcome::Off
        );
        assert_eq!(fake.writes, 0);
        for p in &PATCHES {
            assert_eq!(fake.at(p.rva, p.expect.len()), p.expect, "{}", p.what);
        }
    }

    #[test]
    fn on_patches_the_three_sites_of_the_build() {
        let sections = sections();
        let layout = Layout {
            size_of_image: SIZE_OF_IMAGE,
            sections: &sections,
        };
        let mut fake = Fake::original();
        assert_eq!(
            run(enabled(Some(OsStr::new("1"))), &build(), &layout, &mut fake),
            Outcome::Applied(3)
        );
        assert_eq!(fake.writes, 3);
        assert_eq!(pair(fake.at(MODE_ROW, 8)), (2560, 1440));
        assert_eq!(
            fake.at(SCANOUT_RESERVATION, 5),
            [0xb9, 0x00, 0x00, 0xe0, 0x01]
        );
        assert_eq!(fake.at(SETTINGS_VIEWPORT, 8), PATCHES[2].new);
        // The bytes around each site are left as they were.
        for p in &PATCHES {
            assert_eq!(fake.at(p.rva - 16, 16), [0xcc; 16]);
            assert_eq!(fake.at(p.rva + p.new.len(), 16), [0xcc; 16]);
        }
        // Run again (another load of the same image): its bytes are now the
        // new ones, so it is refused and nothing is written twice.
        assert_eq!(
            run(true, &build(), &layout, &mut fake),
            Outcome::Refused {
                what: PATCHES[0].what,
                why: Why::Differs
            }
        );
        assert_eq!(fake.writes, 3);
    }

    #[test]
    fn another_image_is_left_alone() {
        let sections = sections();
        let layout = Layout {
            size_of_image: SIZE_OF_IMAGE,
            sections: &sections,
        };
        let mut fake = Fake::original();
        // Same first 16 digits, another hash: refused all the same.
        let mut near = *build().as_bytes();
        near[31] ^= 1;
        for hash in [
            blake3::hash(b"another build"),
            blake3::Hash::from_bytes(near),
        ] {
            assert_eq!(run(true, &hash, &layout, &mut fake), Outcome::OtherImage);
        }
        assert_eq!(fake.writes, 0);
    }

    /// Any one site with other bytes, and none of the three is written.
    #[test]
    fn one_site_that_differs_leaves_all_three_alone() {
        let sections = sections();
        let layout = Layout {
            size_of_image: SIZE_OF_IMAGE,
            sections: &sections,
        };
        for wrong in 0..PATCHES.len() {
            for byte in 0..PATCHES[wrong].expect.len() {
                let mut fake = Fake::holding(&PATCHES, |p| {
                    let mut b = p.expect.to_vec();
                    if p.rva == PATCHES[wrong].rva {
                        b[byte] ^= 0x01;
                    }
                    b
                });
                let before: Vec<Vec<u8>> = PATCHES
                    .iter()
                    .map(|p| fake.at(p.rva, p.expect.len()).to_vec())
                    .collect();
                assert_eq!(
                    run(true, &build(), &layout, &mut fake),
                    Outcome::Refused {
                        what: PATCHES[wrong].what,
                        why: Why::Differs
                    },
                    "site {wrong}, byte {byte}"
                );
                assert_eq!(fake.writes, 0);
                let after: Vec<Vec<u8>> = PATCHES
                    .iter()
                    .map(|p| fake.at(p.rva, p.expect.len()).to_vec())
                    .collect();
                assert_eq!(before, after);
            }
        }
        // Nothing mapped there at all (a short or zero-filled section).
        let mut empty = Fake {
            chunks: Vec::new(),
            writes: 0,
            fail: None,
        };
        assert_eq!(
            run(true, &build(), &layout, &mut empty),
            Outcome::Refused {
                what: PATCHES[0].what,
                why: Why::Differs
            }
        );
    }

    #[test]
    fn sites_outside_the_image_or_its_sections_are_refused() {
        let what = PATCHES[0].what;
        let refused = |size_of_image: usize, sections: &[SectionInfo]| {
            let mut fake = Fake::original();
            let outcome = run(
                true,
                &build(),
                &Layout {
                    size_of_image,
                    sections,
                },
                &mut fake,
            );
            assert_eq!(fake.writes, 0);
            outcome
        };
        // An image too small for the mode row (it ends inside the row, or before it).
        let all = sections();
        for size in [0, 0x1000, MODE_ROW, MODE_ROW + 7] {
            assert_eq!(
                refused(size, &all),
                Outcome::Refused {
                    what,
                    why: Why::OutsideImage
                },
                "{size:#x}"
            );
        }
        // No sections, or a .rdata that stops short of the row's last byte.
        assert_eq!(
            refused(SIZE_OF_IMAGE, &[]),
            Outcome::Refused {
                what,
                why: Why::OutsideImage
            }
        );
        let short = [
            all[0].clone(),
            section(
                ".rdata",
                0x5f41000,
                (MODE_ROW + 7 - 0x5f41000) as u32,
                0x4000_0040,
            ),
        ];
        assert_eq!(
            refused(SIZE_OF_IMAGE, &short),
            Outcome::Refused {
                what,
                why: Why::OutsideImage
            }
        );
        // The mode row in an executable section, the code in a data one.
        let rdata_executable = [
            all[0].clone(),
            section(".rdata", 0x5f41000, 0x8a0c0c, 0x6000_0020),
        ];
        assert_eq!(
            refused(SIZE_OF_IMAGE, &rdata_executable),
            Outcome::Refused {
                what,
                why: Why::WrongSection
            }
        );
        let text_data = [
            section(".text", 0x1000, 0x5f3f966, 0x4000_0040),
            all[1].clone(),
        ];
        assert_eq!(
            refused(SIZE_OF_IMAGE, &text_data),
            Outcome::Refused {
                what: PATCHES[1].what,
                why: Why::WrongSection
            }
        );
        // An offset that would wrap around.
        let huge = Patch {
            what: "wraps",
            rva: usize::MAX - 2,
            region: Region::Data,
            expect: &[0; 8],
            new: &[1; 8],
        };
        let layout = Layout {
            size_of_image: usize::MAX,
            sections: &all,
        };
        assert_eq!(
            check(&[huge], &layout, &Fake::original()),
            Err(("wraps", Why::OutsideImage))
        );
    }

    #[test]
    fn a_malformed_patch_or_a_failed_write_writes_nothing() {
        let sections = sections();
        let layout = Layout {
            size_of_image: SIZE_OF_IMAGE,
            sections: &sections,
        };
        let odd = [Patch {
            what: "odd",
            rva: MODE_ROW,
            region: Region::Data,
            expect: PATCHES[0].expect,
            new: &[0; 4],
        }];
        let mut fake = Fake::original();
        assert_eq!(
            run_with(&odd, true, &build(), &layout, &mut fake),
            Outcome::Refused {
                what: "odd",
                why: Why::Malformed
            }
        );
        fake.fail = Some("not writable");
        assert_eq!(
            run(true, &build(), &layout, &mut fake),
            Outcome::Failed("not writable")
        );
        assert_eq!(fake.writes, 0);
    }

    /// The bytes written are the title's own arithmetic for 2560x1440.
    #[test]
    fn the_new_bytes_are_the_ones_for_2560x1440() {
        assert_eq!(pair(PATCHES[0].expect), (3840, 2160));
        assert_eq!(pair(PATCHES[0].new), (2560, 1440));
        // mov ecx, imm32: the title's own figure before, the 1440p one after.
        assert_eq!(scanout_pool_bytes(3840, 2160), 0x400_0000);
        assert_eq!(scanout_pool_bytes(2560, 1440), 0x1e0_0000);
        let imm = |b: &[u8]| u32::from_le_bytes(b[1..5].try_into().unwrap());
        assert_eq!((PATCHES[1].expect[0], PATCHES[1].new[0]), (0xb9, 0xb9));
        assert_eq!(imm(PATCHES[1].expect), scanout_pool_bytes(3840, 2160));
        assert_eq!(imm(PATCHES[1].new), scanout_pool_bytes(2560, 1440));
        // vmovsd xmm1, [rip + disp32]: the opcode kept, the displacement taken
        // from the next instruction (+8) to the mode row.
        let disp = |b: &[u8]| i32::from_le_bytes(b[4..8].try_into().unwrap());
        assert_eq!(PATCHES[2].expect[..4], PATCHES[2].new[..4]);
        let next = SETTINGS_VIEWPORT as i64 + 8;
        assert_eq!(next + i64::from(disp(PATCHES[2].new)), MODE_ROW as i64);
        // Before, it read a pair in .data.
        let data = &sections()[2];
        let was = (next + i64::from(disp(PATCHES[2].expect))) as u32;
        assert!(
            (data.rva..data.rva + data.virtual_size).contains(&was),
            "{was:#x}"
        );
        assert!(
            PATCHES
                .iter()
                .all(|p| p.new.len() == p.expect.len() && p.new != p.expect)
        );
    }

    /// Against the title itself when `VICTORY_GAME_DIR` holds the 1.0.2.1
    /// executable: its hash is the one pinned, and the whole patch applies to
    /// its bytes as the headers place them. Skipped without it.
    #[test]
    fn the_sites_match_the_title_when_present() {
        let Some(dir) = std::env::var_os("VICTORY_GAME_DIR") else {
            eprintln!("SKIP: VICTORY_GAME_DIR not set");
            return;
        };
        let Ok(data) = std::fs::read(std::path::Path::new(&dir).join("game_scarlett_master.exe"))
        else {
            eprintln!("SKIP: no game_scarlett_master.exe in VICTORY_GAME_DIR");
            return;
        };
        let hash = blake3::hash(&data);
        if !is_build_1_0_2_1(&hash) {
            eprintln!("SKIP: not the 1.0.2.1 executable ({})", hash.to_hex());
            return;
        }
        let info = victory_pe::ImageInfo::parse(&data).expect("a PE image");
        // Its bytes as mapped: each section's file bytes at its RVA.
        let chunks = info
            .sections
            .iter()
            .map(|s| {
                let from = s.file_offset as usize;
                (
                    s.rva as usize,
                    data[from..from + s.file_size.min(s.virtual_size) as usize].to_vec(),
                )
            })
            .collect();
        let mut image = Fake {
            chunks,
            writes: 0,
            fail: None,
        };
        let layout = Layout {
            size_of_image: info.size_of_image as usize,
            sections: &info.sections,
        };
        assert_eq!(check(&PATCHES, &layout, &image), Ok(()));
        // The title's own int3, the stop the reservation keeps it from.
        assert_eq!(image.at(0x247af2d, 1), [0xcc]);
        assert_eq!(run(true, &hash, &layout, &mut image), Outcome::Applied(3));
        for p in &PATCHES {
            assert_eq!(image.at(p.rva, p.new.len()), p.new, "{}", p.what);
        }
        eprintln!("checked against {}", hash.to_hex());
    }

    #[cfg(windows)]
    #[test]
    fn mapped_memory_takes_all_three_or_none() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READONLY, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        // SAFETY: fresh memory of our own, read and written inside it.
        unsafe {
            let size = 0x3000;
            let place = VirtualAlloc(
                std::ptr::null(),
                size,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READ,
            ) as *mut u8;
            assert!(!place.is_null());
            let mut old = 0;
            VirtualProtect(
                place.cast(),
                size,
                windows_sys::Win32::System::Memory::PAGE_READWRITE,
                &mut old,
            );
            // A small image like the title's: code page, data page.
            let mine = [
                Patch {
                    what: "row",
                    rva: 0x2100,
                    region: Region::Data,
                    expect: PATCHES[0].expect,
                    new: PATCHES[0].new,
                },
                Patch {
                    what: "reservation",
                    rva: 0x1100,
                    region: Region::Code,
                    expect: PATCHES[1].expect,
                    new: PATCHES[1].new,
                },
            ];
            for p in &mine {
                std::ptr::copy_nonoverlapping(p.expect.as_ptr(), place.add(p.rva), p.expect.len());
            }
            VirtualProtect(
                place.add(0x1000).cast(),
                0x1000,
                PAGE_EXECUTE_READ,
                &mut old,
            );
            VirtualProtect(place.add(0x2000).cast(), 0x1000, PAGE_READONLY, &mut old);
            let sections = [
                section(".text", 0x1000, 0x1000, 0x6000_0020),
                section(".rdata", 0x2000, 0x1000, 0x4000_0040),
            ];
            let layout = Layout {
                size_of_image: size,
                sections: &sections,
            };
            let mut target = Mapped {
                base: place as usize,
                size,
            };
            assert_eq!(
                run_with(&mine, false, &build(), &layout, &mut target),
                Outcome::Off
            );
            assert_eq!(
                run_with(&mine, true, &build(), &layout, &mut target),
                Outcome::Applied(2)
            );
            for p in &mine {
                assert_eq!(
                    std::slice::from_raw_parts(place.add(p.rva), p.new.len()),
                    p.new
                );
            }
            // The protection is put back.
            let mut was = 0;
            VirtualProtect(place.add(0x2000).cast(), 1, PAGE_READONLY, &mut was);
            assert_eq!(was, PAGE_READONLY);
            VirtualProtect(place.add(0x1000).cast(), 1, PAGE_EXECUTE_READ, &mut was);
            assert_eq!(was, PAGE_EXECUTE_READ);
            // Its bytes are now the new ones: a second run writes nothing.
            assert!(matches!(
                run_with(&mine, true, &build(), &layout, &mut target),
                Outcome::Refused {
                    why: Why::Differs,
                    ..
                }
            ));
            VirtualFree(place.cast(), 0, MEM_RELEASE);
        }
    }
}
