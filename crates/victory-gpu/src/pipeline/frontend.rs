//! The part of a shader's translation every variant shares: the container's
//! hash, its native program found, and the facts read from that program's
//! code. A [`Shader`](super::Shader) keeps one ([`Shader::frontend`]), so its
//! default translation, each pixel variant and its heap accesses
//! (`draw::metal_heap_access`) parse and decode the container once.
//!
//! With `VICTORY_METAL_FAST_SHADER_HIT=1` ([`fast_shader_hit`]) the facts come
//! from a cache entry on disk beside the Metal pipeline cache
//! (`frontend-facts-<key>.bin`, [`facts_key`]), and the program is parsed
//! only when something asks for it ([`Frontend::program`]): a DXIL cache hit
//! then parses no native code. Off, the program is parsed with the facts, as
//! before.
//!
//! The DXIL itself still comes from `shader_cache::host_shader` (or, with the
//! program unparsed, `shader_cache::host_shader_container`, the same keys),
//! which this does not touch. Offline warm-up writes the facts entries too
//! ([`Frontend::kept`]).
//!
//! [`Shader::frontend`]: super::Shader::frontend

use std::sync::OnceLock;

use victory_shader::native::StageIo;
use victory_shader::{Container, HwStage, NativeProgram, ResourceType, RootType, UsedResource};

/// What a translation reads from a program besides its DXIL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Facts {
    /// A compute program's thread group size, when every side is set.
    pub(crate) threads: Option<[u32; 3]>,
    /// The descriptors the program reads.
    pub(crate) used: Vec<UsedResource>,
    /// Whether the code can store to buffer memory; true when it does not decode.
    pub(crate) stores: bool,
    /// Whether the code can store to images; true when it does not decode.
    pub(crate) image_stores: bool,
    /// Whether the program is a compute one ([`HwStage::Cs`]).
    pub(crate) compute: bool,
}

impl Facts {
    pub(crate) fn of(program: &NativeProgram) -> Self {
        let (stores, image_stores) = memory_writes_and_image_stores(&program.patched_code());
        let threads = match &program.io {
            StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
            _ => None,
        };
        Self { threads, used: program.used.clone(), stores, image_stores, compute: program.stage == HwStage::Cs }
    }
}

pub(crate) struct Frontend {
    /// The container's BLAKE3.
    pub(crate) hash: blake3::Hash,
    pub(crate) facts: Facts,
    /// The program the emitter translates: the first VS, PS, MS or CS.
    /// Other hardware stages in the container do not run in this pipeline.
    program: OnceLock<Result<NativeProgram, String>>,
    #[cfg(windows)]
    depth_images: OnceLock<crate::backend::metal_depth_sync::ImageBindings>,
}

/// The first half of a [`Frontend`]: the container's program and hash, with
/// no code decoded. Offline warm-up reads a container's stage from it and
/// decodes the rest ([`Frontend::decode`]) only for a shader it admits.
pub(crate) struct Program {
    pub(crate) program: NativeProgram,
    pub(crate) hash: blake3::Hash,
}

impl Program {
    pub(crate) fn parse(container: &[u8]) -> Result<Self, String> {
        Ok(Self { program: parse_program(container)?, hash: blake3::hash(container) })
    }
}

/// The program the emitter would find; it is handed to the emitter
/// (`emit::translate_program`), which then parses nothing native.
fn parse_program(container: &[u8]) -> Result<NativeProgram, String> {
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    victory_shader::emit::container_program(&c).map_err(|e| e.to_string())
}

impl Frontend {
    /// The frontend in `cell`, parsed from `container` if this is the first ask.
    pub(crate) fn once<'a>(cell: &'a OnceLock<Result<Self, String>>, container: &[u8]) -> &'a Result<Self, String> {
        cell.get_or_init(|| Self::parse(container))
    }

    pub(crate) fn parse(container: &[u8]) -> Result<Self, String> {
        #[cfg(test)]
        PARSES.with(|n| n.set(n.get() + 1));
        #[cfg(windows)]
        if fast_shader_hit() {
            return Self::cached(container, crate::backend::metal::msc_cache_dir());
        }
        Ok(Self::decode(Program::parse(container)?))
    }

    /// The frontend of a container whose program is parsed already: the
    /// store decode is the only work left.
    pub(crate) fn decode(Program { program, hash }: Program) -> Self {
        Self::new(hash, Facts::of(&program), OnceLock::from(Ok(program)))
    }

    /// [`Frontend::decode`] for offline warm-up: with
    /// [`fast_shader_hit`] it also keeps the facts entry a run reads
    /// ([`Frontend::kept`]).
    pub(crate) fn decode_warm(container: &[u8], program: Program) -> Self {
        #[cfg(windows)]
        if fast_shader_hit() {
            return Self::kept(container, crate::backend::metal::msc_cache_dir(), program);
        }
        let _ = container;
        Self::decode(program)
    }

    /// [`Frontend::decode`] of `container`'s parsed `program`, its facts
    /// read from `dir`'s entry or, with none there, decoded and written.
    pub(crate) fn kept(container: &[u8], dir: Option<&std::path::Path>, Program { program, hash }: Program) -> Self {
        let path = facts_path(dir, container);
        let facts = FACTS
            .get_or_build_bounded(path.as_deref(), MAX_ENTRY_BYTES, decode_facts, encode_facts, || {
                Ok::<_, std::convert::Infallible>(Facts::of(&program))
            })
            .unwrap_or_else(|never| match never {});
        Self::new(hash, facts, OnceLock::from(Ok(program)))
    }

    fn new(hash: blake3::Hash, facts: Facts, program: OnceLock<Result<NativeProgram, String>>) -> Self {
        Self {
            hash,
            facts,
            program,
            #[cfg(windows)]
            depth_images: OnceLock::new(),
        }
    }

    /// The frontend of `container` with its facts read from `dir`'s entry,
    /// its program left unparsed; with no entry, parsed and decoded in full
    /// (as [`Frontend::decode`]) and the entry written. A container that does
    /// not parse is the error it always was, and never gets an entry.
    pub(crate) fn cached(container: &[u8], dir: Option<&std::path::Path>) -> Result<Self, String> {
        let hash = blake3::hash(container);
        let path = facts_path(dir, container);
        let mut parsed = None;
        let facts = FACTS.get_or_build_bounded(path.as_deref(), MAX_ENTRY_BYTES, decode_facts, encode_facts, || {
            let program = parse_program(container)?;
            let facts = Facts::of(&program);
            parsed = Some(program);
            Ok::<_, String>(facts)
        })?;
        let program = parsed.map_or_else(OnceLock::new, |program| OnceLock::from(Ok(program)));
        Ok(Self::new(hash, facts, program))
    }

    /// The program, parsed from `container` (the one this frontend is of) on
    /// the first ask when the facts came from disk.
    pub(crate) fn program(&self, container: &[u8]) -> Result<&NativeProgram, String> {
        self.program.get_or_init(|| parse_program(container)).as_ref().map_err(Clone::clone)
    }

    /// The program if it is parsed already (`None` too for one that did not
    /// parse): a DXIL lookup without it parses only on a miss.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn parsed_program(&self) -> Option<&NativeProgram> {
        self.program.get()?.as_ref().ok()
    }

    /// The image slots the program reads and writes, looked up (or analyzed)
    /// once; `container` is the one this was parsed from.
    #[cfg(windows)]
    pub(crate) fn depth_images(&self, container: &[u8]) -> crate::backend::metal_depth_sync::ImageBindings {
        self.depth_images
            .get_or_init(|| {
                let start = std::time::Instant::now();
                let bindings =
                    crate::backend::metal_depth_sync::cached_image_bindings(container, || self.program(container).ok());
                crate::backend::metal_compile_stats::record_image_bindings_time(start.elapsed());
                bindings
            })
            .clone()
    }
}

/// `VICTORY_METAL_FAST_SHADER_HIT=1`: frontend facts and heap accesses from
/// their disk entries, the program parsed only when asked for. Off by default.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn fast_shader_hit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_FAST_SHADER_HIT").is_some_and(|v| v == "1"))
}

static FACTS: crate::rectangle_cache::CacheStats = crate::rectangle_cache::CacheStats::new();

/// The largest facts or heap access entry read (`heap-access-*.bin` too): a
/// real one is a few KiB, so a bigger file is damage, a miss, not read whole.
pub(crate) const MAX_ENTRY_BYTES: u64 = 2 << 20;

/// Raise when the entry format changes. Any edit of this file (where the
/// facts are read from the program) moves the key too ([`facts_key`]).
const FACTS_VERSION: &[u8] = b"frontend facts v1";

fn facts_path(dir: Option<&std::path::Path>, container: &[u8]) -> Option<std::path::PathBuf> {
    dir.map(|dir| dir.join(format!("frontend-facts-{}.bin", facts_key(container).to_hex())))
}

/// The key of `container`'s facts entry: [`FACTS_VERSION`], this file's
/// source and [`entry_key`].
pub(crate) fn facts_key(container: &[u8]) -> blake3::Hash {
    static SOURCE: OnceLock<blake3::Hash> = OnceLock::new();
    let source = SOURCE.get_or_init(|| blake3::hash(include_str!("frontend.rs").as_bytes()));
    entry_key(FACTS_VERSION, source, container, std::env::var_os(HEAP_VIEW).as_deref())
}

/// What a native program's parse reads besides its code: `VICTORY_HEAP_VIEW`
/// set at all, empty too (`victory_shader` pieces, `heap_views_on`).
const HEAP_VIEW: &str = "VICTORY_HEAP_VIEW";

/// The key of a metadata entry of `container` (`version`, the BLAKE3 of the
/// producer's source): the container's key under the translator's identity
/// (`shader_cache::untranslated_key`, which covers the native parser and the
/// translation switches) and `heap_view`, [`HEAP_VIEW`]'s value, where unset
/// and empty differ (the switch hashes them alike, the parser does not).
pub(crate) fn entry_key(
    version: &[u8],
    source: &blake3::Hash,
    container: &[u8],
    heap_view: Option<&std::ffi::OsStr>,
) -> blake3::Hash {
    let mut key = blake3::Hasher::new();
    key.update(version);
    key.update(source.as_bytes());
    key.update(&crate::shader_cache::untranslated_key(container));
    match heap_view {
        None => key.update(&[0]),
        Some(value) => key.update(&[1]).update(&(value.len() as u64).to_le_bytes()).update(value.as_encoded_bytes()),
    };
    key.finalize()
}

/// Little-endian fields and tagged enums, after a BLAKE3 of them.
fn encode_facts(facts: &Facts) -> Vec<u8> {
    let mut body = Vec::with_capacity(32 + facts.used.len() * 22);
    match facts.threads {
        None => body.push(0),
        Some(threads) => {
            body.push(1);
            for n in threads {
                body.extend(n.to_le_bytes());
            }
        }
    }
    body.extend([u8::from(facts.stores), u8::from(facts.image_stores), u8::from(facts.compute)]);
    body.extend((facts.used.len() as u32).to_le_bytes());
    for used in &facts.used {
        let (kind, other) = match used.kind {
            ResourceType::Srv => (0, 0),
            ResourceType::Sampler => (1, 0),
            ResourceType::Cbv => (2, 0),
            ResourceType::Uav => (3, 0),
            ResourceType::Other(n) => (4, n),
        };
        let (root, value) = match used.root {
            RootType::Constants => (0, 0),
            RootType::Descriptor => (1, 0),
            RootType::Table => (2, 0),
            RootType::ImmediateSampler => (3, 0),
            RootType::ResourceHeap => (4, 0),
            RootType::SamplerHeap => (5, 0),
            RootType::Other(n) => (6, n),
        };
        body.extend([kind, other, root]);
        for word in [value, used.table_offset_dwords, used.lower_bound, used.stride] {
            body.extend(word.to_le_bytes());
        }
        body.extend([used.dwords, used.user_data, used.slot]);
    }
    [blake3::hash(&body).as_bytes().as_slice(), &body].concat()
}

fn decode_facts(bytes: &[u8]) -> Option<Facts> {
    struct Reader<'a>(&'a [u8]);
    impl Reader<'_> {
        fn byte(&mut self) -> Option<u8> {
            let (&b, rest) = self.0.split_first()?;
            self.0 = rest;
            Some(b)
        }
        fn word(&mut self) -> Option<u32> {
            let (word, rest) = self.0.split_first_chunk::<4>()?;
            self.0 = rest;
            Some(u32::from_le_bytes(*word))
        }
        fn flag(&mut self) -> Option<bool> {
            match self.byte()? {
                0 => Some(false),
                1 => Some(true),
                _ => None,
            }
        }
    }
    let (checksum, body) = bytes.split_first_chunk::<32>()?;
    if blake3::hash(body).as_bytes() != checksum {
        return None;
    }
    let mut r = Reader(body);
    let threads = match r.byte()? {
        0 => None,
        1 => Some([r.word()?, r.word()?, r.word()?]),
        _ => return None,
    };
    let (stores, image_stores, compute) = (r.flag()?, r.flag()?, r.flag()?);
    let count = r.word()? as usize;
    let mut used = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        let (kind, other, root) = (r.byte()?, r.byte()?, r.byte()?);
        let kind = match (kind, other) {
            (0, 0) => ResourceType::Srv,
            (1, 0) => ResourceType::Sampler,
            (2, 0) => ResourceType::Cbv,
            (3, 0) => ResourceType::Uav,
            (4, n) => ResourceType::Other(n),
            _ => return None,
        };
        let root = match (root, r.word()?) {
            (0, 0) => RootType::Constants,
            (1, 0) => RootType::Descriptor,
            (2, 0) => RootType::Table,
            (3, 0) => RootType::ImmediateSampler,
            (4, 0) => RootType::ResourceHeap,
            (5, 0) => RootType::SamplerHeap,
            (6, n) => RootType::Other(n),
            _ => return None,
        };
        let (table_offset_dwords, lower_bound, stride) = (r.word()?, r.word()?, r.word()?);
        let (dwords, user_data, slot) = (r.byte()?, r.byte()?, r.byte()?);
        used.push(UsedResource { kind, root, table_offset_dwords, lower_bound, stride, dwords, user_data, slot });
    }
    r.0.is_empty().then_some(Facts { threads, used, stores, image_stores, compute })
}

/// Classifies buffer writes and UAV image accesses. A console program can
/// store to buffer memory if it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that does not decode. Control transfers in the native source do not
/// themselves store: the emitter models vertex fetches as inputs and
/// rejects unresolved indirect jumps. Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
fn memory_writes_and_image_stores(code: &[u8]) -> (bool, bool) {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(code) else {
        return (true, true);
    };
    let (mut buffers, mut stores) = (false, false);
    for instruction in code {
        let name = instruction.name();
        buffers |= match instruction.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            _ => false,
        };
        if instruction.encoding == Encoding::Mimg {
            stores |= name.is_none_or(|n| n.starts_with("image_store") || n.starts_with("image_atomic"));
        }
    }
    (buffers, stores)
}

#[cfg(test)]
thread_local! {
    static PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Frontends parsed on this thread so far.
#[cfg(test)]
pub(crate) fn parses() -> usize {
    PARSES.with(std::cell::Cell::get)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_container_that_does_not_parse_is_an_error() {
        let before = parses();
        assert!(Frontend::parse(b"not a container").is_err());
        assert!(Frontend::parse(&[]).is_err());
        assert_eq!(parses() - before, 2);
        let dir = tempfile::tempdir().unwrap();
        assert!(Frontend::cached(b"not a container", Some(dir.path())).is_err());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0, "no entry for an error");
    }

    #[test]
    fn a_shader_keeps_one_frontend_and_one_error() {
        let shader = super::super::shader("pixel", b"frontend test: no DXBC here");
        let before = parses();
        let first = shader.frontend().as_ref().err().expect("garbage does not parse").clone();
        // The default translation and every variant read the same cell.
        assert!(shader.translated_pixel(crate::shader_cache::PixelVariant::default()).is_err());
        let quad = crate::shader_cache::PixelVariant { quad_mask: true, ..Default::default() };
        assert!(shader.translated_pixel(quad).is_err());
        let ints = crate::shader_cache::PixelVariant { integer_targets: 1, ..Default::default() };
        assert_eq!(shader.translated_pixel(ints).err(), Some(first.clone()));
        assert_eq!(shader.frontend().as_ref().err(), Some(&first));
        assert_eq!(parses() - before, 1);
    }

    #[test]
    fn facts_entries_round_trip_every_field_and_reject_damage() {
        let used = |kind, root, n| UsedResource {
            kind,
            root,
            table_offset_dwords: n,
            lower_bound: n + 1,
            stride: n + 2,
            dwords: 8,
            user_data: (n % 200) as u8,
            slot: (n % 7) as u8,
        };
        let facts = Facts {
            threads: Some([64, 1, 2]),
            used: vec![
                used(ResourceType::Srv, RootType::Table, 3),
                used(ResourceType::Sampler, RootType::SamplerHeap, 9),
                used(ResourceType::Cbv, RootType::Descriptor, 11),
                used(ResourceType::Uav, RootType::ResourceHeap, 13),
                used(ResourceType::Other(0xfe), RootType::Other(u32::MAX), 17),
                used(ResourceType::Srv, RootType::Constants, 19),
                used(ResourceType::Srv, RootType::ImmediateSampler, 23),
            ],
            stores: true,
            image_stores: false,
            compute: true,
        };
        let bytes = encode_facts(&facts);
        assert_eq!(decode_facts(&bytes), Some(facts.clone()));
        let empty = Facts { threads: None, used: Vec::new(), stores: false, image_stores: true, compute: false };
        assert_eq!(decode_facts(&encode_facts(&empty)), Some(empty));
        assert_eq!(decode_facts(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode_facts(&[bytes.as_slice(), &[0]].concat()), None);
        let mut flipped = bytes.clone();
        *flipped.last_mut().unwrap() ^= 1;
        assert_eq!(decode_facts(&flipped), None);
        assert_eq!(decode_facts(&[]), None);
    }

    #[test]
    fn facts_key_follows_the_container() {
        let (a, b) = (b"container a".as_slice(), b"container b".as_slice());
        let key = facts_key(a);
        assert_eq!(key, facts_key(a));
        assert_ne!(key, facts_key(b));
    }

    #[test]
    fn entry_keys_tell_heap_view_unset_from_empty() {
        let (source, container) = (blake3::hash(b"source"), b"container".as_slice());
        let key = |value: Option<&str>| entry_key(b"v", &source, container, value.map(std::ffi::OsStr::new));
        let (unset, empty, one) = (key(None), key(Some("")), key(Some("1")));
        assert!(unset != empty && empty != one && unset != one);
        assert_eq!(empty, key(Some("")));
        assert_ne!(entry_key(b"w", &source, container, None), unset);
        assert_ne!(entry_key(b"v", &blake3::hash(b"other"), container, None), unset);
    }

    #[test]
    fn oversized_entries_are_a_miss_not_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("frontend-facts-huge.bin");
        let facts = Facts { threads: None, used: Vec::new(), stores: true, image_stores: true, compute: false };
        let mut huge = encode_facts(&facts);
        huge.resize(MAX_ENTRY_BYTES as usize + 1, 0);
        std::fs::write(&path, &huge).unwrap();
        let stats = crate::rectangle_cache::CacheStats::new();
        let mut built = false;
        let got = stats
            .get_or_build_bounded(Some(&path), MAX_ENTRY_BYTES, decode_facts, encode_facts, || {
                built = true;
                Ok::<_, ()>(facts.clone())
            })
            .unwrap();
        assert!(built, "an entry past the cap is rebuilt");
        assert_eq!(got, facts);
    }

    #[test]
    fn shader_memory_access_ignores_vertex_fetch_control_transfer() {
        let code = [0xbe80_2180u32, 0xbf81_0000].map(u32::to_le_bytes).concat();
        assert_eq!(memory_writes_and_image_stores(&code), (false, false));
    }

    #[test]
    fn shader_memory_access_detects_buffer_stores_and_distinguishes_image_reads() {
        for (instruction, expected) in [
            (0xe070_0000u32, (true, false)), // buffer_store_dword
            (0xf000_0000, (false, false)),    // image_load
            (0xf020_0000, (false, true)),    // image_store
            (0xf044_0000, (false, true)),    // image_atomic_add
        ] {
            let code = [instruction, 0, 0xbf81_0000].map(u32::to_le_bytes).concat();
            assert_eq!(memory_writes_and_image_stores(&code), expected);
        }
    }
}
