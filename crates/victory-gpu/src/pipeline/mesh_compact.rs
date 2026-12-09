//! `VICTORY_METAL_MESH_COMPACT_ALWAYS`: build a mesh pipeline from the mesh
//! program compacted for its pixel program (`paired_shader_cache::mesh_pair`)
//! or, with no pixel program, for none (`mesh_without_pixel`) whenever the
//! mesh program writes a user attribute channel the pixel program never
//! reads, instead of only after Metal refuses the pipeline for exceeding the
//! 32 KiB mesh output limit. Off by default.
//!
//! - `1`, `all` or `on`: with no pixel program, or a pixel program that reads
//!   fewer user attribute channels than the mesh program writes (a primitive
//!   element only when it reads none of it: the pairing keeps or drops a
//!   whole primitive element);
//! - `depth`: only with no pixel program (it never translates the pixel
//!   program to look);
//! - anything else, or unset: off, every pipeline is built as before.
//!
//! A pixel program that reads every channel keeps the shared, standalone mesh
//! program: no extra pipeline permutation. When the compacted pipeline fails
//! in any way, the pipeline is built again exactly as with the lever off.
//!
//! Neither the graphics key nor the archive files change: Metal binary
//! archives find a pipeline by its functions and descriptor, so a compacted
//! and a standalone mesh pipeline never stand in for each other, and the key
//! only picks the shard, the same one in `warm --metal` and in play. Warm and
//! play must set the lever alike for play to hit what warm collected (the
//! macOS launcher forwards it to both); with the lever on, warm also builds
//! mesh records without a pixel program, for their DXIL and MSC cache entries
//! (no binary archive takes a pipeline without a fragment). The PSO failure
//! cache hashes the mode ([`fingerprint`]): a pipeline that failed one way is
//! built again the other.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::{Container, FourCC};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    /// Only mesh pipelines without a pixel program.
    Depth,
    /// Also mesh pipelines whose pixel program leaves an output channel unread.
    All,
}

/// The lever, read once.
pub(crate) fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| mode_from(std::env::var("VICTORY_METAL_MESH_COMPACT_ALWAYS").ok().as_deref()))
}

fn mode_from(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "all" | "on") => Mode::All,
        Some("depth") => Mode::Depth,
        _ => Mode::Off,
    }
}

/// What the PSO failure cache hashes for `mode`: the lever builds other mesh
/// pipelines under the same keys. Nothing when off.
pub(crate) fn fingerprint(mode: Mode) -> Option<&'static [u8]> {
    match mode {
        Mode::Off => None,
        Mode::Depth => Some(&b"VICTORY_METAL_MESH_COMPACT_ALWAYS=depth"[..]),
        Mode::All => Some(&b"VICTORY_METAL_MESH_COMPACT_ALWAYS=all"[..]),
    }
}

/// Whether `warm --metal` builds a pipeline without a pixel program: only a
/// mesh pipeline with the lever on, for its compacted mesh program's DXIL and
/// MSC cache entries (no fragment, so no binary archive entry).
pub(crate) fn warms_fragmentless(mode: Mode, mesh: bool) -> bool {
    mesh && mode != Mode::Off
}

/// Whether to build the mesh program `mesh` (the title's container) compacted
/// for `pixel` (the translated pixel program's DXIL; `None`: no pixel
/// program). A signature that does not read keeps the standalone program.
pub(crate) fn wanted(mode: Mode, mesh: &[u8], pixel: Option<&[u8]>) -> bool {
    match mode {
        Mode::Off => false,
        Mode::Depth if pixel.is_some() => false,
        Mode::Depth | Mode::All => unread_outputs(mesh, pixel).unwrap_or(false),
    }
}

/// Whether the mesh program writes a user (non system value) vertex or
/// primitive channel that `pixel` does not read; `None` for a container or
/// signature that does not parse, or a pixel program without an `ISG1` part.
fn unread_outputs(mesh: &[u8], pixel: Option<&[u8]>) -> Option<bool> {
    let mesh = Container::parse(mesh).ok()?;
    let signature = |fourcc| match mesh.part(fourcc) {
        Some(part) => elements(part.data),
        None => Some(Vec::new()),
    };
    let (vertices, primitives) = (signature(FourCC::OSG1)?, signature(FourCC::PSG1)?);
    let inputs = match pixel {
        Some(dxil) => elements(Container::parse(dxil).ok()?.part(FourCC::ISG1)?.data)?,
        None => Vec::new(),
    };
    Some(any_unread(&vertices, &inputs, false) || any_unread(&primitives, &inputs, true))
}

/// A signature element: its semantic, system value (0: a user attribute),
/// register components and, for a pixel input, the components it reads.
#[derive(Clone, Copy, Debug)]
struct Element<'a> {
    name: &'a [u8],
    index: u32,
    kind: u32,
    mask: u8,
    read: u8,
}

/// The elements of an `ISG1`/`OSG1`/`PSG1` part (32 bytes each, after the
/// count and the table offset; names at offsets into the part).
fn elements(part: &[u8]) -> Option<Vec<Element<'_>>> {
    let word = |at: usize| Some(u32::from_le_bytes(part.get(at..at.checked_add(4)?)?.try_into().ok()?));
    let count = word(0)? as usize;
    let base = word(4)? as usize;
    if base > part.len() || count > (part.len() - base) / 32 {
        return None;
    }
    (0..count)
        .map(|i| {
            let at = base + 32 * i;
            let name = part.get(word(at + 4)? as usize..)?.split(|&b| b == 0).next()?;
            Some(Element {
                name,
                index: word(at + 8)?,
                kind: word(at + 12)?,
                mask: part[at + 24] & 0xF,
                read: part[at + 25] & 0xF,
            })
        })
        .collect()
}

/// `bits` of a register mask moved down to the element's first component.
fn components(mask: u8, bits: u8) -> u8 {
    if mask == 0 { 0 } else { (bits & mask) >> mask.trailing_zeros() }
}

/// The components `output` writes (an output's second mask byte holds the
/// components it never writes), moved down to its first component.
fn written(output: &Element<'_>) -> u8 {
    components(output.mask, output.mask & !output.read)
}

/// Whether a user output writes a component no pixel input reads. A whole
/// `primitive` element stays as long as any of its components is read
/// (`lower_mesh_for_pixel` prunes per element there), so only an element read
/// nowhere counts.
fn any_unread(outputs: &[Element<'_>], inputs: &[Element<'_>], primitive: bool) -> bool {
    outputs.iter().filter(|output| output.kind == 0).any(|output| {
        let read = inputs
            .iter()
            .filter(|input| {
                input.kind == 0 && input.index == output.index && input.name.eq_ignore_ascii_case(output.name)
            })
            .fold(0, |read, input| read | components(input.mask, input.read));
        let wrote = written(output);
        if primitive { wrote != 0 && read == 0 } else { wrote & !read != 0 }
    })
}

/// Mesh pipelines built compacted, kept standalone (the lever on, nothing to
/// compact) and built again standalone after the compacted build failed.
pub(crate) struct Counts {
    compacted: AtomicU64,
    kept: AtomicU64,
    fell_back: AtomicU64,
}

impl Counts {
    const fn new() -> Self {
        Self { compacted: AtomicU64::new(0), kept: AtomicU64::new(0), fell_back: AtomicU64::new(0) }
    }

    pub(crate) fn compacted(&self) {
        self.compacted.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn kept(&self) {
        self.kept.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn fell_back(&self) {
        self.fell_back.fetch_add(1, Ordering::Relaxed);
    }

    /// `[compacted, kept, fell_back]`.
    pub(crate) fn get(&self) -> [u64; 3] {
        [&self.compacted, &self.kept, &self.fell_back].map(|counter| counter.load(Ordering::Relaxed))
    }
}

/// The process counts, reported on the `Metal rectangle cache stats` line as
/// `mesh_compact`.
pub(crate) static COUNTS: Counts = Counts::new();

#[cfg(test)]
mod tests {
    use super::*;

    /// (semantic, index, system value, register mask, read mask)
    type Sig<'a> = (&'a str, u32, u32, u8, u8);

    fn signature(elements: &[Sig<'_>]) -> Vec<u8> {
        let names_at = 8 + 32 * elements.len();
        let mut table = Vec::new();
        let mut names = Vec::new();
        for (register, &(name, index, kind, mask, read)) in elements.iter().enumerate() {
            let name_at = (names_at + names.len()) as u32;
            for word in [0, name_at, index, kind, 3, register as u32] {
                table.extend(word.to_le_bytes());
            }
            table.extend([mask, read, 0, 0]);
            table.extend(0u32.to_le_bytes());
            names.extend(name.as_bytes());
            names.push(0);
        }
        let mut out = (elements.len() as u32).to_le_bytes().to_vec();
        out.extend(8u32.to_le_bytes());
        out.extend(table);
        out.extend(names);
        out
    }

    /// A container laid out as the title's: header, part offsets, then each
    /// part as its tag, its size and its data.
    fn container(parts: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
        let table = 0x20 + 4 * parts.len();
        let total = table + parts.iter().map(|p| 8 + p.1.len()).sum::<usize>();
        let mut out = b"DXBC".to_vec();
        out.extend([0u8; 16]);
        out.extend(1u32.to_le_bytes());
        out.extend((total as u32).to_le_bytes());
        out.extend((parts.len() as u32).to_le_bytes());
        let mut at = table;
        for part in parts {
            out.extend((at as u32).to_le_bytes());
            at += 8 + part.1.len();
        }
        for (tag, data) in parts {
            out.extend(tag);
            out.extend((data.len() as u32).to_le_bytes());
            out.extend(data);
        }
        out
    }

    const POSITION: u32 = 1;

    /// SV_Position, TEXCOORD0.xy, TEXCOORD1.xyzw.
    fn mesh() -> Vec<u8> {
        container(&[(*b"OSG1", signature(&[
            ("SV_Position", 0, POSITION, 0xF, 0),
            ("TEXCOORD", 0, 0, 0x3, 0),
            ("TEXCOORD", 1, 0, 0xF, 0),
        ]))])
    }

    fn pixel(inputs: &[Sig<'_>]) -> Vec<u8> {
        container(&[(*b"ISG1", signature(inputs))])
    }

    #[test]
    fn lever_parses_off_depth_and_all() {
        for value in [None, Some(""), Some("0"), Some("off"), Some("2"), Some("depthonly")] {
            assert_eq!(mode_from(value), Mode::Off, "{value:?}");
        }
        for value in ["1", " 1 ", "all", "ALL", "on"] {
            assert_eq!(mode_from(Some(value)), Mode::All, "{value:?}");
        }
        for value in ["depth", " Depth "] {
            assert_eq!(mode_from(Some(value)), Mode::Depth, "{value:?}");
        }
    }

    #[test]
    fn off_never_compacts() {
        let ps = pixel(&[("TEXCOORD", 0, 0, 0x3, 0x1)]);
        assert!(!wanted(Mode::Off, &mesh(), None));
        assert!(!wanted(Mode::Off, &mesh(), Some(&ps)));
    }

    #[test]
    fn a_mesh_pipeline_without_pixel_program_compacts_its_user_outputs() {
        assert!(wanted(Mode::Depth, &mesh(), None));
        assert!(wanted(Mode::All, &mesh(), None));
        let positions_only = container(&[(*b"OSG1", signature(&[("SV_Position", 0, POSITION, 0xF, 0)]))]);
        assert!(!wanted(Mode::All, &positions_only, None), "nothing to compact");
    }

    #[test]
    fn a_pixel_program_reading_a_subset_compacts_in_all_only() {
        // TEXCOORD1 not read at all.
        let subset = pixel(&[("SV_Position", 0, POSITION, 0xF, 0x3), ("TEXCOORD", 0, 0, 0x3, 0x3)]);
        assert!(wanted(Mode::All, &mesh(), Some(&subset)));
        assert!(!wanted(Mode::Depth, &mesh(), Some(&subset)));
        // Both elements read, TEXCOORD1 only in part (its .x, packed in .z).
        let channel = pixel(&[("texcoord", 0, 0, 0x3, 0x3), ("TEXCOORD", 1, 0, 0xC, 0x4)]);
        assert!(wanted(Mode::All, &mesh(), Some(&channel)));
    }

    #[test]
    fn a_pixel_program_reading_everything_keeps_the_shared_mesh_program() {
        // Packed differently from the mesh outputs: compared by component.
        let all = pixel(&[
            ("SV_Position", 0, POSITION, 0xF, 0x0),
            ("TEXCOORD", 0, 0, 0xC, 0xC),
            ("TEXCOORD", 1, 0, 0xF, 0xF),
        ]);
        assert!(!wanted(Mode::All, &mesh(), Some(&all)));
        // A pixel input the mesh program does not write changes nothing.
        let extra = pixel(&[
            ("TEXCOORD", 0, 0, 0x3, 0x3),
            ("TEXCOORD", 1, 0, 0xF, 0xF),
            ("COLOR", 0, 0, 0xF, 0xF),
        ]);
        assert!(!wanted(Mode::All, &mesh(), Some(&extra)));
    }

    #[test]
    fn per_primitive_outputs_count_and_bad_signatures_keep_the_standalone_program() {
        let with_primitive = container(&[
            (*b"OSG1", signature(&[("SV_Position", 0, POSITION, 0xF, 0)])),
            (*b"PSG1", signature(&[("PRIMID", 0, 0, 0x1, 0)])),
        ]);
        assert!(!wanted(Mode::All, &with_primitive, Some(&pixel(&[("PRIMID", 0, 0, 0x1, 0x1)]))));
        assert!(wanted(Mode::All, &with_primitive, Some(&pixel(&[]))));
        assert!(!wanted(Mode::All, b"not a container", None));
        let mut truncated = signature(&[("TEXCOORD", 0, 0, 0x3, 0)]);
        truncated.truncate(20);
        assert!(!wanted(Mode::All, &container(&[(*b"OSG1", truncated)]), None));
    }

    #[test]
    fn declared_but_unwritten_components_are_not_unread_outputs() {
        // TEXCOORD1 declares .xyzw but never writes .zw (the second mask byte of an output).
        let declared = |kind: [u8; 4]| {
            container(&[(kind, signature(&[
                ("SV_Position", 0, POSITION, 0xF, 0),
                ("TEXCOORD", 1, 0, 0xF, 0xC),
            ]))])
        };
        let xy = pixel(&[("TEXCOORD", 1, 0, 0x3, 0x3)]);
        assert!(!wanted(Mode::All, &declared(*b"OSG1"), Some(&xy)));
        assert!(!wanted(Mode::All, &declared(*b"PSG1"), Some(&xy)));
        // An element that writes nothing has nothing to compact either.
        for kind in [*b"OSG1", *b"PSG1"] {
            let unwritten = container(&[(kind, signature(&[("TEXCOORD", 0, 0, 0x3, 0x3)]))]);
            assert!(!wanted(Mode::All, &unwritten, None), "{kind:?}");
        }
        // Written components left unread still compact.
        let x = pixel(&[("TEXCOORD", 1, 0, 0x1, 0x1)]);
        assert!(wanted(Mode::All, &declared(*b"OSG1"), Some(&x)));
    }

    #[test]
    fn a_per_primitive_element_compacts_only_when_nothing_of_it_is_read() {
        let primitive = container(&[
            (*b"OSG1", signature(&[("SV_Position", 0, POSITION, 0xF, 0)])),
            (*b"PSG1", signature(&[("ATTR", 0, 0, 0xF, 0)])),
        ]);
        // The pixel program pairing keeps the whole element for its .x: nothing saved.
        assert!(!wanted(Mode::All, &primitive, Some(&pixel(&[("ATTR", 0, 0, 0x1, 0x1)]))));
        // Declared by the pixel program, read nowhere: the element goes.
        assert!(wanted(Mode::All, &primitive, Some(&pixel(&[("ATTR", 0, 0, 0xF, 0x0)]))));
        assert!(wanted(Mode::All, &primitive, Some(&pixel(&[("SV_Position", 0, POSITION, 0xF, 0x3)]))));
        // Writes .xy, never .zw; the pixel program reads .z: still read, the pairing keeps it.
        let xy = container(&[
            (*b"OSG1", signature(&[("SV_Position", 0, POSITION, 0xF, 0)])),
            (*b"PSG1", signature(&[("ATTR", 0, 0, 0xF, 0xC)])),
        ]);
        assert!(!wanted(Mode::All, &xy, Some(&pixel(&[("ATTR", 0, 0, 0xF, 0x4)]))));
        assert!(wanted(Mode::All, &xy, Some(&pixel(&[("ATTR", 0, 0, 0xF, 0x0)]))));
        // Neither written nor read: nothing to compact.
        let unwritten = container(&[
            (*b"OSG1", signature(&[("SV_Position", 0, POSITION, 0xF, 0)])),
            (*b"PSG1", signature(&[("ATTR", 0, 0, 0xF, 0xF)])),
        ]);
        assert!(!wanted(Mode::All, &unwritten, Some(&pixel(&[("ATTR", 0, 0, 0xF, 0x0)]))));
    }

    #[test]
    fn warm_builds_fragmentless_mesh_pipelines_only_with_the_lever_on() {
        assert!(!warms_fragmentless(Mode::Off, true));
        assert!(warms_fragmentless(Mode::Depth, true));
        assert!(warms_fragmentless(Mode::All, true));
        for mode in [Mode::Off, Mode::Depth, Mode::All] {
            assert!(!warms_fragmentless(mode, false), "{mode:?}");
        }
    }

    #[test]
    fn a_pixel_program_without_an_input_signature_keeps_the_standalone_program() {
        let no_signature = container(&[(*b"OSG1", signature(&[("SV_Target", 0, 0, 0xF, 0)]))]);
        assert!(!wanted(Mode::All, &mesh(), Some(&no_signature)));
        // A valid, empty input signature reads nothing.
        assert!(wanted(Mode::All, &mesh(), Some(&pixel(&[]))));
    }

    #[test]
    fn the_failure_cache_fingerprint_names_the_mode_only_when_on() {
        assert_eq!(fingerprint(Mode::Off), None);
        assert_ne!(fingerprint(Mode::Depth), fingerprint(Mode::All));
        assert!(fingerprint(Mode::Depth).is_some());
    }

    #[test]
    fn counts_each_outcome_separately() {
        let counts = Counts::new();
        counts.compacted();
        counts.compacted();
        counts.kept();
        counts.fell_back();
        assert_eq!(counts.get(), [2, 1, 1]);
    }
}
