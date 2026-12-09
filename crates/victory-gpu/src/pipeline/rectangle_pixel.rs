//! On-disk DXIL and binding metadata for the rectangle geometry fragment variant.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use victory_shader::emit::{self, HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, NativeProgram, RootType};

use super::PixelVariant;
use crate::legacy_shader_cache::{
    TRANSLATION_SWITCHES, count_thread_hit, hash_agx_exchange_slim, hash_agx_fp16_sat,
    hash_agx_spill_uniform, hash_remat_v2, hash_remat_v3, hash_switches, hash_wave64_barrier_diet,
};
use crate::rectangle_cache::{CacheStats, PIXEL};

const MAGIC: &[u8; 8] = b"VRPX0002";
static DIR: OnceLock<PathBuf> = OnceLock::new();

#[cfg(windows)]
pub(crate) fn configure(dir: PathBuf) {
    if victory_pipeline::Cache::open(&dir).is_ok() {
        let _ = DIR.set(dir);
    }
}

/// The rectangle linkage of `container`, whose program
/// ([`emit::container_program`]) the caller gives: a disk miss emits from it
/// without parsing the native code again, and a hit does not ask for it.
pub(super) fn translate<'a>(
    container: &[u8],
    native: impl FnOnce() -> Result<&'a NativeProgram, String>,
    variant: PixelVariant,
) -> Result<HostShader, String> {
    let path = DIR
        .get()
        .map(|dir| cache_path(dir, translator_fingerprint(), container, variant));
    // A degraded translation's own entry, under a budget only (the policy of
    // `shader_cache::cached_kept`).
    let degraded = DIR
        .get()
        .filter(|_| victory_shader::budget::translation_budget().is_some())
        .map(|dir| cache_path(dir, &degraded_fingerprint(translator_fingerprint()), container, variant));
    cached(&PIXEL, path.as_deref(), degraded.as_deref(), container, variant, |container, variant| {
        translate_kept(container, native()?, variant)
    })
}

/// The rectangle variant translated from the caller's parsed program, and whether in full (not degraded by the budget).
fn translate_kept(container: &[u8], native: &NativeProgram, variant: PixelVariant) -> Result<(HostShader, bool), String> {
    let (made, observed) = victory_shader::budget::observe(|| {
        emit::translate_rectangle_pixel_program(container, native, variant.integer_targets)
            .map_err(|error| error.to_string())
    });
    made.map(|shader| (shader, observed.full()))
}

/// The fingerprint a degraded translation is kept under: never the
/// full-quality entry's.
fn degraded_fingerprint(fingerprint: &[u8; 32]) -> [u8; 32] {
    *blake3::keyed_hash(fingerprint, b"degraded translation under a budget v1").as_bytes()
}

fn translator_fingerprint() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        // Match shader_cache::build. That file is part of the legacy fingerprint,
        // so keep its source and the rectangle variant's format independent.
        let mut hash = blake3::Hasher::new();
        for source in victory_shader::dxil_sources().chain([include_str!("../shader_cache.rs")])
        {
            hash.update(&(source.len() as u64).to_le_bytes());
            hash.update(source.as_bytes());
        }
        hash.update(victory_shader::DEPENDENCY_HASH.as_bytes());
        hash.update(env!("CARGO_PKG_VERSION").as_bytes());
        for n in [
            emit::loop_limit(),
            emit::view_heap_limit(),
            emit::host_max_wave(),
            u32::from(emit::host_sampler_bias()),
            u32::from(emit::host_const_window()),
            u32::from(emit::group_sync()),
            emit::shader_opt(),
            u32::from(emit::early_depth()),
        ] {
            hash.update(&n.to_le_bytes());
        }
        hash_switches(&mut hash, TRANSLATION_SWITCHES, |name| std::env::var_os(name));
        // (on-only switches outside `TRANSLATION_SWITCHES` key this cache too: W12-241, W12-265, W12-293)
        hash_remat_v2(&mut hash, emit::remat_v2_key());
        hash_wave64_barrier_diet(&mut hash, emit::wave64_barrier_diet_key());
        hash_remat_v3(&mut hash, emit::remat_v3_ir_key());
        // W12-266: typed-buffer CSE (`1`/`on`, default off); hashed only when on.
        if emit::typed_buf_cse() {
            hash.update(b"VICTORY_SHADER_TYPED_BUF_CSE=1\0");
        }
        // W12-318: typed-buffer v2 (`1`/`on`, default off); hashed only when on.
        if emit::typed_buf_v2() {
            hash.update(b"VICTORY_SHADER_TYPED_BUF_V2=1\0");
        }
        // W12-317: lossless pixel shader optimizations (`1`/`on`, default off); hashed only when on.
        if emit::ps_opt_v1() {
            hash.update(b"VICTORY_SHADER_PS_OPT_V1=1\0");
        }
        hash_agx_spill_uniform(&mut hash, emit::agx_spill_uniform_dxil_key());
        hash_agx_exchange_slim(&mut hash, victory_shader::agx_exchange_slim::mode().key());
        hash_agx_fp16_sat(&mut hash, emit::agx_fp16_sat_opt_key());
        *hash.finalize().as_bytes()
    })
}

fn cache_path(
    dir: &Path,
    fingerprint: &[u8; 32],
    container: &[u8],
    variant: PixelVariant,
) -> PathBuf {
    let mut hash = blake3::Hasher::new();
    hash.update(MAGIC);
    hash.update(fingerprint);
    hash.update(blake3::hash(container).as_bytes());
    hash.update(&[variant.integer_targets, u8::from(variant.rectangle)]);
    hash.update(&[u8::from(
        std::env::var_os("VICTORY_FIRST_HALF").is_none_or(|v| v != "0"),
    )]);
    dir.join(format!("geom-pixel-{}.dxil", hash.finalize().to_hex()))
}

/// The rectangle variant from `path`, or from `degraded` while `path` holds
/// none, or translated by `translate` (which says whether its result is
/// full-quality): a degraded one is stored at `degraded` only, never at
/// `path` (`victory_shader::budget`).
fn cached(
    stats: &CacheStats,
    path: Option<&Path>,
    degraded: Option<&Path>,
    container: &[u8],
    variant: PixelVariant,
    translate: impl FnOnce(&[u8], PixelVariant) -> Result<(HostShader, bool), String>,
) -> Result<HostShader, String> {
    let mut built = false;
    let shader = stats.get_or_build_kept(path, degraded, decode, encode, || {
        built = true;
        translate(container, variant)
    })?;
    // Read from the disk: its time is `dxil_hit_us`, as for the other variants.
    if !built {
        count_thread_hit();
    }
    Ok(shader)
}

fn words(out: &mut Vec<u8>, values: impl IntoIterator<Item = u32>) {
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

fn bytes(out: &mut Vec<u8>, value: &[u8]) {
    words(out, [value.len() as u32]);
    out.extend_from_slice(value);
}

fn encode(shader: &HostShader) -> Vec<u8> {
    let mut body = Vec::with_capacity(shader.dxil.len() + 512);
    // Rectangle pixel translations always have the fragment stage.
    bytes(&mut body, &shader.dxil);
    words(&mut body, [shader.user_data.len() as u32]);
    for user in &shader.user_data {
        let (root, other) = match user.root {
            RootType::Constants => (0, 0),
            RootType::Descriptor => (1, 0),
            RootType::Table => (2, 0),
            RootType::ImmediateSampler => (3, 0),
            RootType::ResourceHeap => (4, 0),
            RootType::SamplerHeap => (5, 0),
            RootType::Other(n) => (6, n),
        };
        words(
            &mut body,
            [user.index, user.slot.into(), root, other, user.dword],
        );
    }
    words(&mut body, [shader.samplers.len() as u32]);
    for &sampler in &shader.samplers {
        words(&mut body, sampler);
    }
    words(&mut body, [shader.static_samplers.len() as u32]);
    for s in &shader.static_samplers {
        let [u, v, w] = s.address;
        words(
            &mut body,
            [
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
            ],
        );
    }
    for slots in [&shader.root_cbvs, &shader.root_srvs, &shader.root_uavs] {
        bytes(&mut body, slots);
    }
    words(&mut body, [shader.root_indexed_views.len() as u32]);
    for view in &shader.root_indexed_views {
        words(
            &mut body,
            [
                view.table_slot.into(),
                view.constant_slot.into(),
                view.constant_dword,
                view.byte_offset,
                view.shift.into(),
            ],
        );
    }
    words(&mut body, [shader.half_views.len() as u32]);
    for &(slot, dword) in &shader.half_views {
        words(&mut body, [slot.into(), dword]);
    }
    words(&mut body, [shader.constant_windows.len() as u32]);
    for w in &shader.constant_windows {
        words(&mut body, [w.slot.into(), w.terms.len() as u32]);
        for t in &w.terms {
            words(&mut body, [t.user, t.shl.into()]);
        }
        words(&mut body, [w.add, w.shift.into(), w.bytes]);
    }
    [MAGIC.as_slice(), blake3::hash(&body).as_bytes(), &body].concat()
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

    fn bytes(&mut self) -> Option<Vec<u8>> {
        let len = self.word()? as usize;
        Some(self.take(len)?.to_vec())
    }

    fn list<T>(&mut self, mut item: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        let len = self.word()? as usize;
        (0..len).map(|_| item(self)).collect()
    }
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    let (checksum, body) = bytes.strip_prefix(MAGIC)?.split_at_checked(32)?;
    if checksum != blake3::hash(body).as_bytes() {
        return None;
    }
    let mut r = Reader(body);
    let dxil = r.bytes()?;
    let user_data = r.list(|r| {
        let index = r.word()?;
        let slot = u8::try_from(r.word()?).ok()?;
        let (tag, other) = (r.word()?, r.word()?);
        let root = match tag {
            0 => RootType::Constants,
            1 => RootType::Descriptor,
            2 => RootType::Table,
            3 => RootType::ImmediateSampler,
            4 => RootType::ResourceHeap,
            5 => RootType::SamplerHeap,
            6 => RootType::Other(other),
            _ => return None,
        };
        Some(UserData {
            index,
            slot,
            root,
            dword: r.word()?,
        })
    })?;
    let samplers = r.list(|r| Some([r.word()?, r.word()?, r.word()?, r.word()?]))?;
    let static_samplers = r.list(|r| {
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
    let root_cbvs = r.bytes()?;
    let root_srvs = r.bytes()?;
    let root_uavs = r.bytes()?;
    let root_indexed_views = r.list(|r| {
        Some(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        })
    })?;
    let half_views = r.list(|r| Some((u8::try_from(r.word()?).ok()?, r.word()?)))?;
    let constant_windows = r.list(|r| {
        let slot = u8::try_from(r.word()?).ok()?;
        let terms = r.list(|r| {
            Some(emit::WindowTerm {
                user: r.word()?,
                shl: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
            })
        })?;
        Some(emit::ConstantWindow {
            slot,
            terms,
            add: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
            bytes: r.word()?,
        })
    })?;
    r.0.is_empty().then_some(HostShader {
        stage: HwStage::Ps,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangle_pixel_reopens_the_disk_entry_and_rebuilds_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let container = super::super::tests::pixel_container(true);
        let fingerprint = translator_fingerprint();
        let mut other_build = *fingerprint;
        other_build[0] ^= 1;
        let variant = PixelVariant {
            integer_targets: 2,
            rectangle: true,
            quad_mask: false,
        };
        let path = cache_path(dir.path(), fingerprint, &container, variant);
        for different in [
            cache_path(
                dir.path(),
                fingerprint,
                &container,
                PixelVariant {
                    integer_targets: 0,
                    ..variant
                },
            ),
            cache_path(
                dir.path(),
                fingerprint,
                &container,
                PixelVariant {
                    rectangle: false,
                    ..variant
                },
            ),
            cache_path(dir.path(), &other_build, &container, variant),
            cache_path(dir.path(), fingerprint, b"different container", variant),
        ] {
            assert_ne!(path, different);
        }

        let stats = CacheStats::new();
        let c = victory_shader::Container::parse(&container).unwrap();
        let native = emit::container_program(&c).unwrap();
        let run = || cached(&stats, Some(&path), None, &container, variant, |c, v| translate_kept(c, &native, v)).unwrap();
        // A miss emits from the caller's program: no second native parse.
        let before = victory_shader::native::native_parses();
        let cold = run();
        assert_eq!(victory_shader::native::native_parses() - before, 0);
        let expected = emit::translate_rectangle_pixel_with_integer_targets(&container, 2).unwrap();
        let input_signature = victory_shader::Container::parse(&expected.dxil)
            .unwrap()
            .part(victory_shader::FourCC::ISG1)
            .unwrap()
            .data;
        let primitive = b"VICTORYPRIMID\0";
        assert!(
            input_signature
                .windows(primitive.len())
                .any(|part| part == primitive)
        );
        assert_eq!(cold, expected);
        assert_eq!(stats.counts(), (0, 1));

        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(decode(&bytes).unwrap(), expected);
        assert_eq!(run(), expected);
        assert_eq!(stats.counts(), (1, 1));

        let mut corrupt = bytes.clone();
        *corrupt.last_mut().unwrap() ^= 1;
        std::fs::write(&path, corrupt).unwrap();
        assert_eq!(run(), expected);
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        assert_eq!(stats.counts(), (1, 2));
    }

    /// A degraded rectangle variant is kept apart from the full-quality entry
    /// (read back under a budget only while no full one exists); a full
    /// translation stored later wins.
    #[test]
    fn a_degraded_rectangle_variant_never_poisons_the_full_quality_entry() {
        let dir = tempfile::tempdir().unwrap();
        let container = b"rectangle container".as_slice();
        let variant = PixelVariant { integer_targets: 1, rectangle: true, quad_mask: false };
        let fingerprint = [3u8; 32];
        let full_path = cache_path(dir.path(), &fingerprint, container, variant);
        let degraded_path = cache_path(dir.path(), &degraded_fingerprint(&fingerprint), container, variant);
        assert_ne!(full_path, degraded_path);
        let shader = |dxil: &[u8]| HostShader {
            stage: HwStage::Ps,
            dxil: dxil.to_vec(),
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
        let stats = CacheStats::new();
        let degraded = cached(&stats, Some(&full_path), Some(&degraded_path), container, variant, |_, _| {
            Ok((shader(b"unoptimised"), false))
        });
        assert_eq!(degraded, Ok(shader(b"unoptimised")));
        assert!(!full_path.exists() && degraded_path.exists());
        // (under a budget: read back, nothing translated)
        let again = cached(&stats, Some(&full_path), Some(&degraded_path), container, variant, |_, _| panic!("cached"));
        assert_eq!(again, Ok(shader(b"unoptimised")));
        // (without one the degraded entry is not looked at: the full one is made and stored)
        let full = cached(&stats, Some(&full_path), None, container, variant, |_, _| Ok((shader(b"full"), true)));
        assert_eq!(full, Ok(shader(b"full")));
        assert!(full_path.exists());
        let wins = cached(&stats, Some(&full_path), Some(&degraded_path), container, variant, |_, _| panic!("cached"));
        assert_eq!(wins, Ok(shader(b"full")));
    }

    #[test]
    fn pixel_record_preserves_host_bindings_and_rejects_other_versions() {
        let mut sampler = StaticSampler::from_words([0x400, 0xc0_0000, 0x18f0_0000, 0]);
        sampler.filter |= 0x80;
        let shader = HostShader {
            stage: HwStage::Ps,
            dxil: b"fragment bytecode".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 3,
                root: RootType::Table,
                dword: 4,
            }],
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
            half_views: vec![(3, 16)],
            constant_windows: vec![emit::ConstantWindow {
                slot: emit::SLOT_CONST_WINDOWS,
                terms: vec![emit::WindowTerm { user: 8, shl: 0 }],
                add: 64,
                shift: 5,
                bytes: 48,
            }],
        };
        let mut record = encode(&shader);
        assert_eq!(decode(&record).unwrap(), shader);
        record[7] = b'1';
        assert!(decode(&record).is_none());
    }
}
