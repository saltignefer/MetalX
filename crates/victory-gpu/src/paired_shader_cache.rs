//! On-disk translations of the paired forms Metal render pipelines make
//! beside the single-container DXIL cache ([`crate::shader_cache`]):
//!
//! - `mesh_pair_v1`: a mesh program compacted for its pixel program, and the
//!   pixel program relinked to it (`emit::translate_mesh_pair_with_integer_targets`);
//! - `mesh_only_v1`: a mesh program with no pixel program (`emit::translate_mesh_without_pixel`);
//! - `tri_attr_v1`: a pixel program linked to its vertex program's triangle
//!   attributes, and the geometry stage between them
//!   (`emit::translate_triangle_attribute_shaders`).
//!
//! Without this they were translated again on every launch, warm or not.
//!
//! This is kept out of `shader_cache.rs` because that file's source is part
//! of every DXIL cache key: editing it would drop every warm entry. An entry
//! here is named by its kind, this file's source (the encoding), each
//! container's translator identity ([`crate::shader_cache::untranslated_key`]:
//! the translator build, its switches and the container's paired wave64
//! choice, over the container's bytes) and the variant inputs. An entry that
//! does not read back (another format, another kind, a damaged or short file)
//! is translated again and rewritten. Failed translations are not stored.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use victory_shader::emit::{
    ConstantWindow, HostShader, StaticSampler, TriangleAttributeShaders, UserData, WindowTerm,
};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

use crate::rectangle_cache::CacheStats;

const MAGIC: &[u8; 8] = b"VPSC0001";
/// Maximum serialized cache entry read from disk (64 MiB): an oversized or
/// sparse corrupt file is rejected before reaching EOF and re-translated.
const MAX_ENTRY_BYTES: u64 = 64 << 20;

/// Translator switches whose unset vs explicitly-empty states behave
/// differently in `victory-shader` (`shader_cache::build()` hashes unset and
/// empty identically, so the paired cache records explicit presence bits).
pub(crate) const PRESENCE_SWITCHES: &[&str] = &[
    "VICTORY_STRICT_JOINS",
    "VICTORY_HEAP_VIEW",
    "VICTORY_SHADER_FAULT_STORE_MISS",
];

#[cfg(windows)]
static DIR: OnceLock<PathBuf> = OnceLock::new();
/// Entries read back and translations made since the start.
#[cfg(windows)]
pub(crate) static STATS: CacheStats = CacheStats::new();

/// Keeps paired translations in `dir` (the DXIL cache folder) from now on.
#[cfg(windows)]
pub(crate) fn configure(dir: PathBuf) {
    if crate::make_dir(&dir).is_ok() {
        let _ = DIR.set(dir);
    }
}

/// `emit::translate_mesh_pair_with_integer_targets`, from disk when available.
#[cfg(windows)]
pub(crate) fn mesh_pair(
    mesh: &[u8],
    pixel: &[u8],
    integer_targets: u8,
) -> Result<(HostShader, HostShader), String> {
    let path = DIR.get().map(|dir| {
        mesh_pair_path(dir, &identity(mesh), &identity(pixel), integer_targets)
    });
    mesh_pair_at(&STATS, path.as_deref(), || {
        victory_shader::emit::translate_mesh_pair_with_integer_targets(mesh, pixel, integer_targets)
            .map_err(|error| error.to_string())
    })
}

/// `emit::translate_mesh_without_pixel`, from disk when available.
#[cfg(windows)]
pub(crate) fn mesh_without_pixel(mesh: &[u8]) -> Result<HostShader, String> {
    let path = DIR.get().map(|dir| mesh_only_path(dir, &identity(mesh)));
    mesh_only_at(&STATS, path.as_deref(), || {
        victory_shader::emit::translate_mesh_without_pixel(mesh).map_err(|error| error.to_string())
    })
}

/// `emit::translate_triangle_attribute_shaders`, from disk when available.
#[cfg(windows)]
pub(crate) fn triangle_attribute_shaders(
    vertex: &HostShader,
    pixel: &[u8],
    integer_targets: u8,
) -> Result<TriangleAttributeShaders, String> {
    let path = DIR.get().map(|dir| triangle_path(dir, vertex, &identity(pixel), integer_targets));
    triangle_at(&STATS, path.as_deref(), || {
        victory_shader::emit::translate_triangle_attribute_shaders(vertex, pixel, integer_targets)
            .map_err(|error| error.to_string())
    })
}

/// The container under the translator that would translate it.
#[cfg(windows)]
fn identity(container: &[u8]) -> [u8; 32] {
    crate::shader_cache::untranslated_key(container)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    TriangleAttributes,
    MeshPair,
    MeshOnly,
}

impl Kind {
    fn tag(self) -> &'static str {
        match self {
            Kind::TriangleAttributes => "tri_attr_v1",
            Kind::MeshPair => "mesh_pair_v1",
            Kind::MeshOnly => "mesh_only_v1",
        }
    }

    fn code(self) -> u8 {
        match self {
            Kind::TriangleAttributes => 1,
            Kind::MeshPair => 2,
            Kind::MeshOnly => 3,
        }
    }
}

/// The BLAKE3 of this file: a change to the encoding names new entries.
fn format_fingerprint() -> &'static [u8; 32] {
    static SOURCE: OnceLock<[u8; 32]> = OnceLock::new();
    SOURCE.get_or_init(|| {
        *blake3::hash(include_str!("paired_shader_cache.rs").as_bytes()).as_bytes()
    })
}

fn hash_presence_switches(mut lookup: impl FnMut(&str) -> Option<std::ffi::OsString>) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    for &name in PRESENCE_SWITCHES {
        hash.update(name.as_bytes());
        match lookup(name) {
            None => {
                hash.update(&[0u8]);
            }
            Some(value) => {
                let bytes = value.as_encoded_bytes();
                hash.update(&[1u8]);
                hash.update(&(bytes.len() as u64).to_le_bytes());
                hash.update(bytes);
            }
        }
    }
    *hash.finalize().as_bytes()
}

fn switch_presence_fingerprint() -> &'static [u8; 32] {
    static PRESENCE: OnceLock<[u8; 32]> = OnceLock::new();
    PRESENCE.get_or_init(|| hash_presence_switches(|name| std::env::var_os(name)))
}

fn entry_path_with_presence(dir: &Path, kind: Kind, presence: &[u8; 32], parts: &[&[u8]]) -> PathBuf {
    let mut hash = blake3::Hasher::new();
    hash.update(MAGIC);
    hash.update(kind.tag().as_bytes());
    hash.update(format_fingerprint());
    hash.update(presence);
    for part in parts {
        // length-prefixed, so parts never run into each other
        hash.update(&(part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    dir.join(format!("paired-{}-{}.bin", kind.tag(), hash.finalize().to_hex()))
}

fn entry_path(dir: &Path, kind: Kind, parts: &[&[u8]]) -> PathBuf {
    entry_path_with_presence(dir, kind, switch_presence_fingerprint(), parts)
}

fn mesh_pair_path(dir: &Path, mesh: &[u8; 32], pixel: &[u8; 32], integer_targets: u8) -> PathBuf {
    entry_path(dir, Kind::MeshPair, &[mesh, pixel, &[integer_targets]])
}

fn mesh_only_path(dir: &Path, mesh: &[u8; 32]) -> PathBuf {
    entry_path(dir, Kind::MeshOnly, &[mesh])
}

/// The vertex side is the translated vertex program itself, whole.
fn triangle_path(
    dir: &Path,
    vertex: &HostShader,
    pixel: &[u8; 32],
    integer_targets: u8,
) -> PathBuf {
    let mut encoded = Vec::new();
    put_shader(&mut encoded, vertex);
    let vertex = blake3::hash(&encoded);
    entry_path(dir, Kind::TriangleAttributes, &[vertex.as_bytes(), pixel, &[integer_targets]])
}

fn mesh_pair_at(
    stats: &CacheStats,
    path: Option<&Path>,
    translate: impl FnOnce() -> Result<(HostShader, HostShader), String>,
) -> Result<(HostShader, HostShader), String> {
    let encode = |(mesh, pixel): &(HostShader, HostShader)| encode_mesh_pair(mesh, pixel);
    stats.get_or_build_bounded(path, MAX_ENTRY_BYTES, decode_mesh_pair, encode, translate)
}

fn mesh_only_at(
    stats: &CacheStats,
    path: Option<&Path>,
    translate: impl FnOnce() -> Result<HostShader, String>,
) -> Result<HostShader, String> {
    stats.get_or_build_bounded(path, MAX_ENTRY_BYTES, decode_mesh_only, encode_mesh_only, translate)
}

fn triangle_at(
    stats: &CacheStats,
    path: Option<&Path>,
    translate: impl FnOnce() -> Result<TriangleAttributeShaders, String>,
) -> Result<TriangleAttributeShaders, String> {
    stats.get_or_build_bounded(path, MAX_ENTRY_BYTES, decode_triangle, encode_triangle, translate)
}

// Records: MAGIC, the kind's code, the BLAKE3 of the body, the body
// (little-endian words and length-prefixed lists).

fn record(kind: Kind, body: Vec<u8>) -> Vec<u8> {
    [MAGIC.as_slice(), &[kind.code()], blake3::hash(&body).as_bytes(), &body].concat()
}

fn open(kind: Kind, bytes: &[u8]) -> Option<Reader<'_>> {
    let (&code, rest) = bytes.strip_prefix(MAGIC)?.split_first()?;
    if code != kind.code() {
        return None;
    }
    let (checksum, body) = rest.split_at_checked(32)?;
    (checksum == blake3::hash(body).as_bytes()).then_some(Reader(body))
}

fn encode_mesh_pair(mesh: &HostShader, pixel: &HostShader) -> Vec<u8> {
    let mut body = Vec::with_capacity(mesh.dxil.len() + pixel.dxil.len() + 1024);
    put_shader(&mut body, mesh);
    put_shader(&mut body, pixel);
    record(Kind::MeshPair, body)
}

fn decode_mesh_pair(bytes: &[u8]) -> Option<(HostShader, HostShader)> {
    let mut r = open(Kind::MeshPair, bytes)?;
    let pair = (r.shader()?, r.shader()?);
    r.0.is_empty().then_some(pair)
}

fn encode_mesh_only(mesh: &HostShader) -> Vec<u8> {
    let mut body = Vec::with_capacity(mesh.dxil.len() + 512);
    put_shader(&mut body, mesh);
    record(Kind::MeshOnly, body)
}

fn decode_mesh_only(bytes: &[u8]) -> Option<HostShader> {
    let mut r = open(Kind::MeshOnly, bytes)?;
    let mesh = r.shader()?;
    r.0.is_empty().then_some(mesh)
}

fn encode_triangle(linked: &TriangleAttributeShaders) -> Vec<u8> {
    let TriangleAttributeShaders { fragment, geometry_dxil } = linked;
    let mut body = Vec::with_capacity(fragment.dxil.len() + geometry_dxil.len() + 512);
    put_shader(&mut body, fragment);
    put_bytes(&mut body, geometry_dxil);
    record(Kind::TriangleAttributes, body)
}

fn decode_triangle(bytes: &[u8]) -> Option<TriangleAttributeShaders> {
    let mut r = open(Kind::TriangleAttributes, bytes)?;
    let fragment = r.shader()?;
    let geometry_dxil = r.bytes()?;
    r.0.is_empty().then_some(TriangleAttributeShaders { fragment, geometry_dxil })
}

const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn put_words(out: &mut Vec<u8>, values: impl IntoIterator<Item = u32>) {
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

fn put_bytes(out: &mut Vec<u8>, value: &[u8]) {
    put_words(out, [value.len() as u32]);
    out.extend_from_slice(value);
}

fn put_shader(out: &mut Vec<u8>, shader: &HostShader) {
    // Destructured whole: a field added to HostShader does not compile here
    // until it is encoded.
    let HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        half_views,
        constant_windows,
    } = shader;
    let stage = STAGES.iter().position(|s| s == stage).expect("every stage is listed") as u32;
    put_words(out, [stage]);
    put_bytes(out, dxil);
    put_words(out, [user_data.len() as u32]);
    for user in user_data {
        let (root, other) = match user.root {
            RootType::Constants => (0, 0),
            RootType::Descriptor => (1, 0),
            RootType::Table => (2, 0),
            RootType::ImmediateSampler => (3, 0),
            RootType::ResourceHeap => (4, 0),
            RootType::SamplerHeap => (5, 0),
            RootType::Other(n) => (6, n),
        };
        put_words(out, [user.index, user.slot.into(), root, other, user.dword]);
    }
    put_words(out, [samplers.len() as u32]);
    for &sampler in samplers {
        put_words(out, sampler);
    }
    put_words(out, [static_samplers.len() as u32]);
    for s in static_samplers {
        let [u, v, w] = s.address;
        put_words(out, [
            s.filter,
            u,
            v,
            w,
            s.mip_lod_bias.to_bits(),
            s.max_anisotropy,
            s.comparison,
            s.border,
            s.min_lod.to_bits(),
            s.max_lod.to_bits(),
        ]);
    }
    for slots in [root_cbvs, root_srvs, root_uavs] {
        put_bytes(out, slots);
    }
    put_words(out, [root_indexed_views.len() as u32]);
    for view in root_indexed_views {
        put_words(out, [
            view.table_slot.into(),
            view.constant_slot.into(),
            view.constant_dword,
            view.byte_offset,
            view.shift.into(),
        ]);
    }
    put_words(out, [half_views.len() as u32]);
    for &(slot, dword) in half_views {
        put_words(out, [slot.into(), dword]);
    }
    put_words(out, [constant_windows.len() as u32]);
    for window in constant_windows {
        put_words(out, [window.slot.into(), window.terms.len() as u32]);
        for term in &window.terms {
            put_words(out, [term.user, term.shl.into()]);
        }
        put_words(out, [window.add, window.shift.into(), window.bytes]);
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(len)?;
        self.0 = tail;
        Some(head)
    }

    fn word(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn byte(&mut self) -> Option<u8> {
        u8::try_from(self.word()?).ok()
    }

    fn shift(&mut self) -> Option<u8> {
        self.byte().filter(|&s| s < 32)
    }

    fn bytes(&mut self) -> Option<Vec<u8>> {
        let len = self.word()? as usize;
        Some(self.take(len)?.to_vec())
    }

    /// A counted list; each encoded item is at least `min_item_bytes` wide, so
    /// a count past what remains in the buffer is refused before allocating.
    fn list<T>(&mut self, min_item_bytes: usize, mut item: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        let len = self.word()? as usize;
        if len > self.0.len() / min_item_bytes.max(1) {
            return None;
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(item(self)?);
        }
        Some(out)
    }

    fn shader(&mut self) -> Option<HostShader> {
        let stage = *STAGES.get(self.word()? as usize)?;
        let dxil = self.bytes()?;
        let user_data = self.list(20, |r| {
            let index = r.word()?;
            let slot = r.byte()?;
            let (tag, other) = (r.word()?, r.word()?);
            let root = match (tag, other) {
                (0, 0) => RootType::Constants,
                (1, 0) => RootType::Descriptor,
                (2, 0) => RootType::Table,
                (3, 0) => RootType::ImmediateSampler,
                (4, 0) => RootType::ResourceHeap,
                (5, 0) => RootType::SamplerHeap,
                (6, n) => RootType::Other(n),
                _ => return None,
            };
            Some(UserData { index, slot, root, dword: r.word()? })
        })?;
        let samplers = self.list(16, |r| Some([r.word()?, r.word()?, r.word()?, r.word()?]))?;
        let static_samplers = self.list(40, |r| {
            Some(StaticSampler {
                filter: r.word()?,
                address: [r.word()?, r.word()?, r.word()?],
                mip_lod_bias: f32::from_bits(r.word()?),
                max_anisotropy: r.word()?,
                comparison: r.word()?,
                border: r.word()?,
                min_lod: f32::from_bits(r.word()?),
                max_lod: f32::from_bits(r.word()?),
            })
        })?;
        let root_cbvs = self.bytes()?;
        let root_srvs = self.bytes()?;
        let root_uavs = self.bytes()?;
        let root_indexed_views = self.list(20, |r| {
            Some(RootIndexedView {
                table_slot: r.byte()?,
                constant_slot: r.byte()?,
                constant_dword: r.word()?,
                byte_offset: r.word()?,
                shift: r.shift()?,
            })
        })?;
        let half_views = self.list(8, |r| Some((r.byte()?, r.word()?)))?;
        let constant_windows = self.list(20, |r| {
            let slot = r.byte()?;
            let terms = r.list(8, |r| Some(WindowTerm { user: r.word()?, shl: r.shift()? }))?;
            Some(ConstantWindow {
                slot,
                terms,
                add: r.word()?,
                shift: r.shift()?,
                bytes: r.word()?,
            })
        })?;
        Some(HostShader {
            stage,
            dxil,
            user_data,
            samplers,
            static_samplers,
            root_cbvs,
            root_srvs,
            root_uavs,
            root_indexed_views,
            half_views,
            constant_windows,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

    use super::*;

    fn shader(stage: HwStage, dxil: &[u8]) -> HostShader {
        let mut sampler = StaticSampler::from_words([0x400, 0xc0_0000, 0x18f0_0000, 0]);
        sampler.filter |= 0x80;
        HostShader {
            stage,
            dxil: dxil.to_vec(),
            user_data: vec![
                UserData { index: 8, slot: 3, root: RootType::Table, dword: 4 },
                UserData { index: 9, slot: 1, root: RootType::Other(7), dword: 0 },
            ],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![sampler],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 3,
                constant_slot: 1,
                constant_dword: 12,
                byte_offset: 32,
                shift: 5,
            }],
            half_views: vec![(3, 16), (4, 0)],
            constant_windows: vec![ConstantWindow {
                slot: victory_shader::emit::SLOT_CONST_WINDOWS,
                terms: vec![WindowTerm { user: 8, shl: 0 }, WindowTerm { user: 9, shl: 5 }],
                add: 64,
                shift: 5,
                bytes: 48,
            }],
        }
    }

    fn pair() -> (HostShader, HostShader) {
        (shader(HwStage::Ms, b"compacted mesh"), shader(HwStage::Ps, b"relinked pixel"))
    }

    fn linked() -> TriangleAttributeShaders {
        TriangleAttributeShaders {
            fragment: shader(HwStage::Ps, b"linked fragment"),
            geometry_dxil: b"geometry stage dxil".to_vec(),
        }
    }

    /// `TriangleAttributeShaders` compares as its fields (it has no `PartialEq`).
    fn parts(linked: TriangleAttributeShaders) -> (HostShader, Vec<u8>) {
        (linked.fragment, linked.geometry_dxil)
    }

    /// What `identity` makes of a container under translator build `build`.
    fn id(build: u8, container: &[u8]) -> [u8; 32] {
        let mut hash = blake3::Hasher::new();
        hash.update(&[build]);
        hash.update(container);
        *hash.finalize().as_bytes()
    }

    #[test]
    fn keys_differ_by_build_container_targets_vertex_and_kind() {
        let dir = Path::new("cache");
        let vertex = shader(HwStage::Vs, b"vertex");
        let mut other_vertex = vertex.clone();
        other_vertex.user_data[0].dword += 1;
        let (mesh, pixel) = (b"mesh".as_slice(), b"pixel".as_slice());
        let paths = [
            mesh_pair_path(dir, &id(0, mesh), &id(0, pixel), 0),
            mesh_pair_path(dir, &id(1, mesh), &id(1, pixel), 0),
            mesh_pair_path(dir, &id(0, b"other mesh"), &id(0, pixel), 0),
            mesh_pair_path(dir, &id(0, mesh), &id(0, b"other pixel"), 0),
            mesh_pair_path(dir, &id(0, mesh), &id(0, pixel), 1),
            mesh_pair_path(dir, &id(0, mesh), &id(0, pixel), 2),
            // the two containers swapped
            mesh_pair_path(dir, &id(0, pixel), &id(0, mesh), 0),
            mesh_only_path(dir, &id(0, mesh)),
            mesh_only_path(dir, &id(1, mesh)),
            mesh_only_path(dir, &id(0, b"other mesh")),
            triangle_path(dir, &vertex, &id(0, pixel), 0),
            triangle_path(dir, &vertex, &id(1, pixel), 0),
            triangle_path(dir, &vertex, &id(0, b"other pixel"), 0),
            triangle_path(dir, &vertex, &id(0, pixel), 1),
            triangle_path(dir, &other_vertex, &id(0, pixel), 0),
        ];
        assert_eq!(paths.iter().collect::<HashSet<_>>().len(), paths.len(), "{paths:#?}");
        // the same inputs name the same entry
        assert_eq!(paths[0], mesh_pair_path(dir, &id(0, mesh), &id(0, pixel), 0));
        assert_eq!(paths[10], triangle_path(dir, &vertex.clone(), &id(0, pixel), 0));
        // one kind's parts never name another kind's entry
        let same = [id(0, mesh), id(0, pixel)];
        assert_ne!(
            entry_path(dir, Kind::MeshPair, &[&same[0], &same[1], &[0]]),
            entry_path(dir, Kind::TriangleAttributes, &[&same[0], &same[1], &[0]]),
        );
        let tags = [
            (&paths[0], "mesh_pair_v1"),
            (&paths[7], "mesh_only_v1"),
            (&paths[10], "tri_attr_v1"),
        ];
        for (path, tag) in tags {
            let name = path.file_name().unwrap().to_str().unwrap();
            assert!(name.starts_with(&format!("paired-{tag}-")), "{name}");
        }
    }

    #[test]
    fn identity_separates_containers() {
        assert_ne!(
            crate::shader_cache::untranslated_key(b"mesh container"),
            crate::shader_cache::untranslated_key(b"pixel container"),
        );
    }

    #[test]
    fn records_round_trip_dxil_and_bindings() {
        let (mesh, pixel) = pair();
        assert_eq!(decode_mesh_pair(&encode_mesh_pair(&mesh, &pixel)), Some(pair()));
        assert_eq!(decode_mesh_only(&encode_mesh_only(&mesh)), Some(mesh.clone()));
        assert_eq!(decode_triangle(&encode_triangle(&linked())).map(parts), Some(parts(linked())));
        // every stage and an empty shader survive
        for stage in STAGES {
            let empty = HostShader {
                stage,
                dxil: Vec::new(),
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                root_indexed_views: Vec::new(),
                half_views: Vec::new(),
                constant_windows: Vec::new(),
            };
            assert_eq!(decode_mesh_only(&encode_mesh_only(&empty)), Some(empty));
        }
    }

    #[test]
    fn damaged_short_or_foreign_records_are_misses() {
        let (mesh, pixel) = pair();
        let entry = encode_mesh_pair(&mesh, &pixel);
        // every truncation, including the empty file
        for len in 0..entry.len() {
            assert_eq!(decode_mesh_pair(&entry[..len]), None, "truncated to {len}");
        }
        // trailing bytes
        assert_eq!(decode_mesh_pair(&[entry.as_slice(), &[0]].concat()), None);
        // any flipped byte: magic, kind, checksum or body
        for at in [0, 7, MAGIC.len(), MAGIC.len() + 1, MAGIC.len() + 33, entry.len() - 1] {
            let mut damaged = entry.clone();
            damaged[at] ^= 1;
            assert_eq!(decode_mesh_pair(&damaged), None, "byte {at}");
        }
        // another format version
        let mut version = entry.clone();
        version[7] = b'2';
        assert_eq!(decode_mesh_pair(&version), None);
        // another kind's record
        assert_eq!(decode_mesh_only(&entry), None);
        assert!(decode_triangle(&entry).is_none());
        assert_eq!(decode_mesh_pair(&encode_mesh_only(&mesh)), None);
        assert_eq!(decode_mesh_pair(&encode_triangle(&linked())), None);
        // a well-formed record whose body lies about its lengths
        for body in [
            u32::MAX.to_le_bytes().to_vec(),
            [5u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat(),
            [5u32.to_le_bytes(), 0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat(),
            [8u32.to_le_bytes()].concat(),
        ] {
            assert_eq!(decode_mesh_only(&record(Kind::MeshOnly, body)), None);
        }
        // a root type code past the known ones, and a shift of 32
        let mut bad = Vec::new();
        put_shader(&mut bad, &mesh);
        let root_at = 4 + 4 + mesh.dxil.len() + 4 + 8;
        bad[root_at..root_at + 4].copy_from_slice(&7u32.to_le_bytes());
        assert_eq!(decode_mesh_only(&record(Kind::MeshOnly, bad)), None);
        let mut wide_shift = mesh.clone();
        wide_shift.root_indexed_views[0].shift = 32;
        assert_eq!(decode_mesh_only(&encode_mesh_only(&wide_shift)), None);
    }

    #[test]
    fn a_hit_skips_translation_and_damage_translates_again() {
        let dir = tempfile::tempdir().unwrap();
        let stats = CacheStats::new();
        let runs = AtomicU32::new(0);
        let count = || runs.fetch_add(1, Relaxed);

        let pair_path = mesh_pair_path(dir.path(), &id(0, b"mesh"), &id(0, b"pixel"), 1);
        let only_path = mesh_only_path(dir.path(), &id(0, b"mesh"));
        let vertex = shader(HwStage::Vs, b"vertex");
        let tri_path = triangle_path(dir.path(), &vertex, &id(0, b"pixel"), 1);
        let all = || {
            (
                mesh_pair_at(&stats, Some(&pair_path), || { count(); Ok(pair()) }),
                mesh_only_at(&stats, Some(&only_path), || { count(); Ok(pair().0) }),
                triangle_at(&stats, Some(&tri_path), || { count(); Ok(linked()) }).map(parts),
            )
        };
        let expected: (Result<_, String>, Result<_, String>, Result<_, String>) =
            (Ok(pair()), Ok(pair().0), Ok(parts(linked())));
        assert_eq!(all(), expected);
        assert_eq!(runs.load(Relaxed), 3);
        assert_eq!(stats.counts(), (0, 3));
        // warm: nothing translates
        assert_eq!(all(), expected);
        assert_eq!(runs.load(Relaxed), 3, "the second came from disk");
        assert_eq!(stats.counts(), (3, 3));
        assert_eq!(mesh_pair_at(&stats, Some(&pair_path), || panic!("cache miss")), Ok(pair()));

        // damaged, truncated and foreign entries translate again and are rewritten
        let good = std::fs::read(&pair_path).unwrap();
        for damaged in [b"VPSC0001 broken".to_vec(), good[..good.len() / 2].to_vec(), Vec::new(),
                        std::fs::read(&only_path).unwrap()] {
            std::fs::write(&pair_path, damaged).unwrap();
            let before = runs.load(Relaxed);
            let again = mesh_pair_at(&stats, Some(&pair_path), || {
                count();
                Ok(pair())
            });
            assert_eq!(again, Ok(pair()));
            assert_eq!(runs.load(Relaxed), before + 1);
            assert_eq!(std::fs::read(&pair_path).unwrap(), good);
        }

        // failures are not stored, and no cache folder means translating each time
        let failing = mesh_only_path(dir.path(), &id(0, b"unsupported"));
        for _ in 0..2 {
            let failed = mesh_only_at(&stats, Some(&failing), || {
                count();
                Err("unsupported".into())
            });
            assert!(failed.is_err());
        }
        assert!(!failing.exists());
        let before = runs.load(Relaxed);
        for _ in 0..2 {
            let made = triangle_at(&stats, None, || {
                count();
                Ok(linked())
            });
            assert_eq!(made.map(parts), Ok(parts(linked())));
        }
        assert_eq!(runs.load(Relaxed), before + 2);
    }

    #[test]
    fn presence_bits_distinguish_unset_from_empty_switches() {
        let dir = Path::new("/tmp/paired-presence");
        let base_presence = hash_presence_switches(|_| None);
        let base_path = entry_path_with_presence(dir, Kind::MeshOnly, &base_presence, &[&[7u8; 32]]);
        for &switch in PRESENCE_SWITCHES {
            let empty_presence = hash_presence_switches(|name| {
                (name == switch).then(|| std::ffi::OsString::from(""))
            });
            let empty_path = entry_path_with_presence(dir, Kind::MeshOnly, &empty_presence, &[&[7u8; 32]]);
            assert_ne!(base_path, empty_path, "{switch}: unset and empty must produce distinct keys");
            let one_presence = hash_presence_switches(|name| {
                (name == switch).then(|| std::ffi::OsString::from("1"))
            });
            let one_path = entry_path_with_presence(dir, Kind::MeshOnly, &one_presence, &[&[7u8; 32]]);
            assert_ne!(empty_path, one_path, "{switch}: empty and '1' must produce distinct keys");
        }
    }

    #[test]
    fn oversized_entries_and_narrow_list_claims_fall_back_without_oom() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("oversized.bin");
        let s = shader(HwStage::Gs, &[1, 2, 3, 4]);
        let good = encode_mesh_only(&s);
        // Write a file 1 byte past a tight bound: get_or_build_bounded treats it
        // as a miss, rebuilds, and rewrites the valid entry.
        let limit = (good.len() as u64).max(256);
        std::fs::write(&path, vec![0xAA; limit as usize + 1]).unwrap();
        let stats = CacheStats::new();
        let built = AtomicU32::new(0);
        let res = stats.get_or_build_bounded(
            Some(&path),
            limit,
            decode_mesh_only,
            encode_mesh_only,
            || -> Result<HostShader, String> {
                built.fetch_add(1, Relaxed);
                Ok(s.clone())
            },
        );
        assert_eq!(res, Ok(s));
        assert_eq!(built.load(Relaxed), 1);
        assert_eq!(std::fs::read(&path).unwrap(), good);

        // A claimed list length that fits under 4 bytes/item (e.g. 5 items in
        // 40 bytes) must be rejected before allocating when min_item_bytes = 40.
        let mut buf = Vec::new();
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&[0u8; 40]);
        let mut reader = Reader(&buf);
        let calls = AtomicU32::new(0);
        let list: Option<Vec<u32>> = reader.list(40, |r| {
            calls.fetch_add(1, Relaxed);
            r.word()
        });
        assert!(list.is_none());
        assert_eq!(calls.load(Relaxed), 0);
    }
}
