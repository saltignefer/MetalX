//! What direct MSL fragments (`VICTORY_SHADER_DIRECT_MSL_PS=1`, [`super::metal_direct_msl`])
//! keep between runs: one `.vmsl` entry per pixel program, variant and top-level layout, in
//! the Metal cache folder beside the compute entries ([`super::metal_direct_msl_cache`]).
//!
//! An entry holds the printer's answer before linkage: the complete fragment source and
//! the varyings it reads (what the producer must write, checked per pipeline), or why the
//! program has none. Linkage with a vertex or mesh program is not in it: one pixel program
//! pairs with many producers. `victory.exe warm --metal` with the switch on writes the
//! entries the runtime reads (the same call, the same key), so neither a cold launch nor a
//! W2 capture translates a pixel container again to print it.
//!
//! The key ([`key`]) hashes a version of its own ([`version`]: the compute printer version
//! and this file), the pixel DXIL, the top-level layout, the pixel variant, the console wave
//! size and the math mode the source was printed in (`msl::Fragment::source`, the same mode
//! the caller passes to both), under a domain tag no compute key uses. This file is apart
//! from the compute entries' so that changing it re-keys fragments only.
//!
//! A damaged entry is a miss and is left in place: another worker may just have published
//! a whole one under that name, and the next [`store`] replaces it by an atomic rename.

use std::io::Write;
use std::path::Path;
use std::sync::OnceLock;

use victory_shader::msl::{Binding, Location, MathMode, Varying};

use super::metal_direct_msl_cache as compute;
use crate::shader_cache::PixelVariant;

/// Bumped when the entries' encoding changes (it is in [`version`] through this file too).
const FORMAT: u8 = 1;
const MAGIC: &[u8; 4] = b"VMSF";
const SOURCE: u8 = 0;
const REFUSED: u8 = 1;

/// What identifies the fragment printer and this encoding: the compute printer version
/// (every translator source) and this file.
pub(super) fn version() -> &'static [u8; 32] {
    static VERSION: OnceLock<[u8; 32]> = OnceLock::new();
    VERSION.get_or_init(|| {
        let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL fragment printer version");
        hash.update(compute::printer_version());
        let this = include_str!("metal_direct_msl_fragment_cache.rs");
        hash.update(&(this.len() as u64).to_le_bytes());
        hash.update(this.as_bytes());
        hash.update(&[FORMAT]);
        *hash.finalize().as_bytes()
    })
}

/// The `.vmsl` key of the pixel program translated as `dxil` in `variant`, printed in `math`
/// for the top-level `layout` by the printer `version`; `guest_wave64` is the console wave
/// size. `math` must be the mode the source is printed in.
pub(super) fn key(
    version: &[u8; 32],
    dxil: &[u8],
    layout: &[Location],
    variant: PixelVariant,
    guest_wave64: bool,
    math: MathMode,
) -> blake3::Hash {
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL fragment source v1");
    hash.update(version);
    hash.update(&(dxil.len() as u64).to_le_bytes());
    hash.update(dxil);
    hash.update(&(layout.len() as u32).to_le_bytes());
    for location in layout {
        let (kind, slot) = match location.binding {
            Binding::UserData => (0u8, 0u8),
            Binding::RootCbv(s) => (1, s),
            Binding::RootSrv(s) => (2, s),
            Binding::RootUav(s) => (3, s),
            Binding::TableSrv(s) => (4, s),
            Binding::TableUav(s) => (5, s),
            Binding::StaticSamplers => (6, 0),
        };
        hash.update(&[kind, slot]);
        hash.update(&location.offset.to_le_bytes());
    }
    hash.update(&[
        variant.integer_targets,
        u8::from(variant.rectangle),
        u8::from(variant.quad_mask),
        u8::from(guest_wave64),
        match math {
            MathMode::Safe => 0,
            MathMode::Fast => 1,
        },
    ]);
    hash.finalize()
}

/// A pixel program printed for one layout, before linkage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Printed {
    /// The complete MSL source (`msl::ENTRY`).
    pub source: String,
    /// The varyings it reads, sorted by name.
    pub varyings: Vec<Varying>,
}

impl Printed {
    /// `Ok` when every varying the fragment reads is one `producer` writes at the same type
    /// (as `msl::Fragment::links_with`).
    pub(super) fn links_with(&self, producer: &[Varying]) -> Result<(), String> {
        for v in &self.varyings {
            match producer.iter().find(|p| p.name == v.name) {
                Some(p) if p.ty == v.ty => {}
                Some(p) => {
                    return Err(format!(
                        "direct MSL: user({}) is {} in the fragment, {} in the producer",
                        v.name, v.ty, p.ty
                    ));
                }
                None => return Err(format!("direct MSL: user({}) is not written by the producer", v.name)),
            }
        }
        Ok(())
    }
}

/// The printer's answer for one pixel program and layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Entry {
    Source(Printed),
    /// Why the program has no direct fragment (the MSC fragment is kept).
    Refused(String),
}

fn put(bytes: &mut Vec<u8>, text: &str) {
    bytes.extend((text.len() as u32).to_le_bytes());
    bytes.extend(text.as_bytes());
}

fn take(rest: &mut &[u8]) -> Option<String> {
    let all: &[u8] = *rest;
    let (len, tail) = all.split_first_chunk::<4>()?;
    let len = u32::from_le_bytes(*len) as usize;
    if tail.len() < len {
        return None;
    }
    let (text, tail) = tail.split_at(len);
    *rest = tail;
    String::from_utf8(text.to_vec()).ok()
}

pub(super) fn encode(entry: &Entry) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend(MAGIC);
    bytes.push(FORMAT);
    match entry {
        Entry::Source(printed) => {
            bytes.push(SOURCE);
            bytes.extend((printed.varyings.len() as u32).to_le_bytes());
            for v in &printed.varyings {
                put(&mut bytes, &v.name);
                put(&mut bytes, &v.ty);
            }
            put(&mut bytes, &printed.source);
        }
        Entry::Refused(why) => {
            bytes.push(REFUSED);
            put(&mut bytes, why);
        }
    }
    bytes
}

/// `None` for anything [`encode`] did not write whole.
pub(super) fn decode(bytes: &[u8]) -> Option<Entry> {
    let rest = bytes.strip_prefix(MAGIC)?;
    let (&[format, kind], mut rest) = rest.split_first_chunk::<2>()?;
    if format != FORMAT {
        return None;
    }
    let entry = match kind {
        SOURCE => {
            let (count, tail) = rest.split_first_chunk::<4>()?;
            rest = tail;
            let count = u32::from_le_bytes(*count) as usize;
            // Each varying takes at least its two lengths: a count past that is damage.
            if count > rest.len() / 8 {
                return None;
            }
            let mut varyings = Vec::with_capacity(count);
            for _ in 0..count {
                let name = take(&mut rest)?;
                let ty = take(&mut rest)?;
                varyings.push(Varying { name, ty });
            }
            let source = take(&mut rest)?;
            if source.is_empty() {
                return None;
            }
            Entry::Source(Printed { source, varyings })
        }
        REFUSED => Entry::Refused(take(&mut rest)?),
        _ => return None,
    };
    rest.is_empty().then_some(entry)
}

/// The entry at `path`; `None` when there is none or it does not read back whole. A damaged
/// one is not removed: another worker may have just published a whole entry under that name.
/// The caller prints the program again and [`store`] replaces the file by an atomic rename.
pub(super) fn load(path: &Path) -> Option<Entry> {
    let bytes = crate::read_file(path).ok()?;
    let entry = decode(&bytes);
    if entry.is_none() {
        tracing::debug!(path = %path.display(), "unreadable direct MSL fragment entry; printing again");
    }
    entry
}

/// Writes `entry` at `path` atomically: a reader sees the old entry, none, or the new one.
pub(super) fn store(path: &Path, entry: &Entry) -> Result<(), String> {
    let bytes = encode(entry);
    let mut file = tempfile::Builder::new()
        .prefix("vmsl-")
        .suffix(".tmp")
        .tempfile_in(path.parent().unwrap_or_else(|| Path::new(".")))
        .map_err(|error| format!("creating temp for {}: {error}", path.display()))?;
    file.write_all(&bytes)
        .map_err(|error| format!("writing {}: {error}", file.path().display()))?;
    // Close the handle before renaming (Wine).
    let tmp = file.into_temp_path();
    if let Err(error) = tmp.persist(path) {
        // Another writer's identical entry may hold the name (Wine); accept only that.
        if !crate::read_file(path).is_ok_and(|published| published == bytes) {
            return Err(format!("publishing {}: {error}", path.display()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> Vec<Location> {
        vec![
            Location { binding: Binding::UserData, offset: 0 },
            Location { binding: Binding::TableSrv(1), offset: 8 },
            Location { binding: Binding::StaticSamplers, offset: 16 },
        ]
    }

    fn varying(name: &str, ty: &str) -> Varying {
        Varying { name: name.into(), ty: ty.into() }
    }

    fn printed() -> Printed {
        Printed {
            source: "fragment VmOut vm_main() {}\n".into(),
            varyings: vec![varying("color0", "float4"), varying("texcoord1", "float2")],
        }
    }

    const DXIL: &[u8] = b"DXBC translated pixel program";
    const VERSION: [u8; 32] = [7; 32];

    #[test]
    fn entries_round_trip_through_disk() {
        let dir = tempfile::tempdir().unwrap();
        let k = key(&VERSION, DXIL, &layout(), PixelVariant::default(), false, MathMode::Safe);
        let at = compute::path(dir.path(), &k);
        assert_eq!(at.extension().unwrap(), compute::SUFFIX);
        assert!(load(&at).is_none(), "a cold cache has no entry");

        let source = Entry::Source(printed());
        store(&at, &source).unwrap();
        assert_eq!(load(&at), Some(source));

        let no_varyings = Entry::Source(Printed { varyings: Vec::new(), ..printed() });
        store(&at, &no_varyings).unwrap();
        assert_eq!(load(&at), Some(no_varyings));

        let refused = Entry::Refused("direct MSL: a console wave64 pixel program".into());
        store(&at, &refused).unwrap();
        assert_eq!(load(&at), Some(refused), "a newer entry replaces the old one");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1, "no temporary file is left behind");
    }

    #[test]
    fn damaged_entries_are_misses_and_are_left_for_the_next_store() {
        let dir = tempfile::tempdir().unwrap();
        let at = compute::path(dir.path(), &key(&VERSION, DXIL, &layout(), PixelVariant::default(), false, MathMode::Safe));
        let whole = encode(&Entry::Source(printed()));
        let mut wrong_format = whole.clone();
        wrong_format[4] = FORMAT + 1;
        let mut wrong_kind = whole.clone();
        wrong_kind[5] = 9;
        let mut not_utf8 = whole.clone();
        *not_utf8.last_mut().unwrap() = 0xff;
        let mut huge_count = whole.clone();
        huge_count[6..10].copy_from_slice(&u32::MAX.to_le_bytes());
        let trailing = [whole.clone(), b"x".to_vec()].concat();
        let empty_source = encode(&Entry::Source(Printed { source: String::new(), ..printed() }));
        // A compute entry under a fragment key is not a fragment entry.
        let compute_entry = compute::encode(&compute::Entry::Source("kernel void vm_main() {}".into()));
        let cases: [&[u8]; 10] = [
            &whole[..whole.len() - 1],
            &whole[..6],
            &[],
            &wrong_format,
            &wrong_kind,
            &not_utf8,
            &huge_count,
            &trailing,
            &empty_source,
            &compute_entry,
        ];
        for damaged in cases {
            std::fs::write(&at, damaged).unwrap();
            assert_eq!(load(&at), None, "{damaged:?}");
            assert_eq!(std::fs::read(&at).unwrap(), damaged, "a damaged entry is not removed on read");
        }
        // The next store replaces the damaged entry whole.
        let source = Entry::Source(printed());
        store(&at, &source).unwrap();
        assert_eq!(load(&at), Some(source));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1, "no temporary file is left behind");
        assert_eq!(decode(&encode(&Entry::Refused(String::new()))), Some(Entry::Refused(String::new())));
        // Nor is a fragment entry a compute one.
        assert_eq!(compute::decode(&whole), None);
    }

    #[test]
    fn the_key_covers_version_dxil_layout_variant_and_wave() {
        let at = |dxil: &[u8], layout: &[Location], variant, wave64| {
            key(&VERSION, dxil, layout, variant, wave64, MathMode::Safe)
        };
        let base = at(DXIL, &layout(), PixelVariant::default(), false);
        assert_eq!(base, at(DXIL, &layout(), PixelVariant::default(), false));
        assert_ne!(base, key(&[8; 32], DXIL, &layout(), PixelVariant::default(), false, MathMode::Safe), "version");
        assert_ne!(base, at(b"DXBC another pixel program", &layout(), PixelVariant::default(), false), "DXIL");
        assert_ne!(base, at(DXIL, &layout()[..2], PixelVariant::default(), false), "one root fewer");
        let mut moved = layout();
        moved[1].offset = 24;
        assert_ne!(base, at(DXIL, &moved, PixelVariant::default(), false), "root offset");
        let mut retyped = layout();
        retyped[1].binding = Binding::TableUav(1);
        assert_ne!(base, at(DXIL, &retyped, PixelVariant::default(), false), "root kind");
        let integer = PixelVariant { integer_targets: 0b10, ..PixelVariant::default() };
        let rectangle = PixelVariant { rectangle: true, ..PixelVariant::default() };
        let masked = PixelVariant { quad_mask: true, ..PixelVariant::default() };
        let variants = [integer, rectangle, masked];
        for variant in variants {
            assert_ne!(base, at(DXIL, &layout(), variant, false), "variant");
        }
        assert_ne!(at(DXIL, &layout(), rectangle, false), at(DXIL, &layout(), masked, false));
        assert_eq!(version(), version());
        assert_ne!(version(), compute::printer_version(), "a version of its own");
    }

    /// The wave size is not in the DXIL: a wave64 and a wave32 program can translate to the
    /// same DXIL, and neither may read the other's entry.
    #[test]
    fn wave32_and_wave64_programs_with_one_dxil_have_keys_apart() {
        for variant in [PixelVariant::default(), PixelVariant { integer_targets: 1, ..PixelVariant::default() }] {
            let wave32 = key(&VERSION, DXIL, &layout(), variant, false, MathMode::Safe);
            let wave64 = key(&VERSION, DXIL, &layout(), variant, true, MathMode::Safe);
            assert_ne!(wave32, wave64);
            assert_ne!(compute::path(Path::new("cache"), &wave32), compute::path(Path::new("cache"), &wave64));
        }
    }

    /// One pixel program printed in safe and in fast math: the sources differ by their
    /// pragmas, so the entries never share a key.
    #[test]
    fn safe_and_fast_math_fragments_have_keys_apart() {
        for variant in [PixelVariant::default(), PixelVariant { integer_targets: 1, ..PixelVariant::default() }] {
            for wave64 in [false, true] {
                let safe = key(&VERSION, DXIL, &layout(), variant, wave64, MathMode::Safe);
                let fast = key(&VERSION, DXIL, &layout(), variant, wave64, MathMode::Fast);
                assert_ne!(safe, fast, "integer targets {}, wave64 {wave64}", variant.integer_targets);
                assert_eq!(fast, key(&VERSION, DXIL, &layout(), variant, wave64, MathMode::Fast), "stable");
                assert_ne!(compute::path(Path::new("cache"), &safe), compute::path(Path::new("cache"), &fast));
            }
        }
    }

    /// One DXIL and layout asked for as a compute kernel (either math mode, any threadgroup)
    /// and as a fragment (either math mode, either wave size): the entries never share a key.
    #[test]
    fn fragment_entries_never_share_a_key_with_compute_entries() {
        for seed in 0u8..=63 {
            let dxil = blake3::hash(&[seed]);
            let dxil = dxil.as_bytes();
            let mut fragments = Vec::new();
            let mut printed_fragments = Vec::new();
            for wave64 in [false, true] {
                for math in [MathMode::Safe, MathMode::Fast] {
                    fragments.push(key(&VERSION, dxil, &layout(), PixelVariant::default(), wave64, math));
                    printed_fragments.push(key(version(), dxil, &layout(), PixelVariant::default(), wave64, math));
                }
            }
            for math in [MathMode::Safe, MathMode::Fast] {
                for threads in [[32, 1, 1], [64, 1, 1], [0, 0, 0]] {
                    let kernel = compute::key(&VERSION, dxil, &layout(), threads, math);
                    assert!(!fragments.contains(&kernel), "seed {seed}, {math:?}, {threads:?}");
                    let printer = compute::key(compute::printer_version(), dxil, &layout(), threads, math);
                    assert!(!printed_fragments.contains(&printer), "seed {seed}, {math:?}, {threads:?}");
                }
            }
        }
    }

    #[test]
    fn linkage_matches_names_and_types() {
        let fragment = printed();
        let producer = [varying("color0", "float4"), varying("position1", "float3"), varying("texcoord1", "float2")];
        assert_eq!(fragment.links_with(&producer), Ok(()));
        let retyped = [varying("color0", "float4"), varying("texcoord1", "float4")];
        assert!(fragment.links_with(&retyped).unwrap_err().contains("float2 in the fragment, float4"));
        let missing = [varying("color0", "float4")];
        assert!(fragment.links_with(&missing).unwrap_err().contains("user(texcoord1) is not written"));
        assert_eq!(Printed { varyings: Vec::new(), ..printed() }.links_with(&[]), Ok(()));
    }
}
