//! Inspect the precompiled cache from a user's shader archive and find the
//! shader containers that its records name.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result};
use victory_game::{pso_cache, pso_state, sgd5};
use victory_shader::HwStage;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ShaderId {
    stage: HwStage,
    digest: [u8; 16],
}

struct IndexedShader<'a> {
    #[cfg_attr(not(windows), allow(dead_code))]
    record: sgd5::Record<'a>,
    hash: blake3::Hash,
    #[cfg(windows)]
    size: usize,
}

impl IndexedShader<'_> {
    #[cfg(windows)]
    fn unpack(&self) -> Option<Vec<u8>> {
        let mut bytes = self.record.unpack()?;
        bytes.truncate(self.size);
        Some(bytes)
    }
}

type ShaderIndex<'a> = HashMap<ShaderId, Vec<IndexedShader<'a>>>;

fn index(archive: &[u8]) -> ShaderIndex<'_> {
    let records: Vec<_> = sgd5::records(archive).collect();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let per_thread = records.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let tasks: Vec<_> = records
            .chunks(per_thread)
            .map(|chunk| {
                scope.spawn(|| {
                    chunk
                        .iter()
                        .copied()
                        .filter_map(index_shader)
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut index = ShaderIndex::new();
        for task in tasks {
            for (id, shader) in task.join().unwrap() {
                let entries = index.entry(id).or_default();
                if !entries.iter().any(|other| other.hash == shader.hash) {
                    entries.push(shader);
                }
            }
        }
        index
    })
}

fn index_shader(record: sgd5::Record<'_>) -> Option<(ShaderId, IndexedShader<'_>)> {
    let bytes = record.unpack()?;
    let size = u32::from_le_bytes(bytes.get(0x18..0x1c)?.try_into().ok()?) as usize;
    let bytes = bytes.get(..size)?;
    let digest = pso_cache::container_shader_hash(bytes)?;
    let stage = crate::shader::native_stage(bytes)?;
    Some((
        ShaderId { stage, digest },
        IndexedShader {
            record,
            hash: blake3::hash(bytes),
            #[cfg(windows)]
            size,
        },
    ))
}

fn shader_id(
    cache: &pso_cache::Cache<'_>,
    stage: HwStage,
    (code, meta): (u32, u32),
) -> Result<ShaderId, &'static str> {
    let code = cache.code(code).ok_or("shader code is out of bounds")?;
    let meta = cache.block(meta).unwrap_or_default();
    let digest = pso_cache::stage_shader_hash(code, meta)
        .ok_or("shader digest is missing or inconsistent")?;
    Ok(ShaderId { stage, digest })
}

struct GraphicsRecord {
    #[cfg(windows)]
    state: pso_state::GraphicsDesc,
    primary: ShaderId,
    pixel: Option<ShaderId>,
}

fn decode_graphics(
    cache: &pso_cache::Cache<'_>,
    record: pso_cache::Graphics,
) -> Result<GraphicsRecord, String> {
    let [pixel, vertex, mesh, rest @ ..] = record.stages;
    if rest.iter().any(Option::is_some) {
        return Err("unknown graphics stage slot".to_owned());
    }
    let (stage, primary) = match (vertex, mesh) {
        (Some(vs), None) => (HwStage::Vs, vs),
        (None, Some(ms)) => (HwStage::Ms, ms),
        _ => return Err("expected one vertex or mesh shader".to_owned()),
    };
    let [registers, driver] = record.state.map(|block| cache.block(block));
    let (Some(registers), Some(driver)) = (registers, driver) else {
        return Err("graphics state block is out of bounds".to_owned());
    };
    let state = pso_state::decode(registers, driver).map_err(|error| match error {
        pso_state::Error::Value(field, _) => format!("{field} has no D3D12 value"),
        _ => error.to_string(),
    })?;
    if state.mesh != (stage == HwStage::Ms) {
        return Err("graphics state and shader stages disagree".to_owned());
    }
    if !pso_state::consistent(registers, &state) {
        return Err("graphics formats disagree with SX_PS_DOWNCONVERT".to_owned());
    }
    Ok(GraphicsRecord {
        #[cfg(windows)]
        state,
        primary: shader_id(cache, stage, primary)?,
        pixel: pixel
            .map(|pair| shader_id(cache, HwStage::Ps, pair))
            .transpose()?,
    })
}

impl GraphicsRecord {
    fn resolve<'a, 'b>(
        &self,
        index: &'a ShaderIndex<'b>,
    ) -> Result<(&'a [IndexedShader<'b>], Option<&'a [IndexedShader<'b>]>), &'static str> {
        let lookup = |id| {
            index
                .get(&id)
                .map(Vec::as_slice)
                .ok_or("shader is absent from the archive")
        };
        Ok((lookup(self.primary)?, self.pixel.map(lookup).transpose()?))
    }
}

#[derive(Default)]
struct Count {
    total: usize,
    decoded: usize,
    matched: usize,
}

pub(crate) fn run(game: &Path) -> Result<()> {
    let path = if game.is_dir() {
        game.join("shaders.rpf")
    } else {
        game.to_owned()
    };
    let archive = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let bytes = pso_cache::find_in_archive(&archive)
        .context("v2.d3d12PipelineCache was not found in the shader archive")?;
    let cache = pso_cache::Cache::parse(&bytes).map_err(anyhow::Error::msg)?;
    let index = index(&archive);
    println!(
        "Pipeline cache: {} bytes, build {:?}, driver {:?}",
        bytes.len(),
        cache.build,
        cache.driver
    );
    println!("Shader identities in the archive: {}", index.len());
    let mut kinds = BTreeMap::<&str, Count>::new();
    let mut failures = BTreeMap::<String, usize>::new();

    for record in (0..cache.graphics_count()).filter_map(|i| cache.graphics(i)) {
        let kind = match (record.stages[1].is_some(), record.stages[2].is_some()) {
            (true, false) => "graphics vertex",
            (false, true) => "graphics mesh",
            _ => "graphics other",
        };
        let count = kinds.entry(kind).or_default();
        count.total += 1;
        match decode_graphics(&cache, record) {
            Ok(decoded) => {
                count.decoded += 1;
                match decoded.resolve(&index) {
                    Ok(_) => count.matched += 1,
                    Err(error) => *failures.entry(error.into()).or_default() += 1,
                }
            }
            Err(error) => *failures.entry(error).or_default() += 1,
        }
    }

    let compute = kinds.entry("compute").or_default();
    for record in (0..cache.compute_count()).filter_map(|i| cache.compute(i)) {
        compute.total += 1;
        match shader_id(&cache, HwStage::Cs, (record.code, record.meta)) {
            Ok(id) => {
                compute.decoded += 1;
                if index.contains_key(&id) {
                    compute.matched += 1;
                } else {
                    *failures
                        .entry("shader is absent from the archive".into())
                        .or_default() += 1;
                }
            }
            Err(error) => *failures.entry(error.into()).or_default() += 1,
        }
    }

    println!("  Records   Decoded   Matched  Pipeline kind");
    for (kind, count) in kinds {
        println!(
            "{:>9} {:>9} {:>9}  {kind}",
            count.total, count.decoded, count.matched
        );
    }
    if !failures.is_empty() {
        println!("Records refused:");
        for (reason, count) in failures {
            println!("{count:>9}  {reason}");
        }
    }
    Ok(())
}

#[cfg(windows)]
pub(crate) fn warm(
    archive: &[u8],
    path: &Path,
    warmer: &victory_hle::modules::d3d12x::MetalWarmer<'_>,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<(), String> {
    let Some(bytes) = pso_cache::find_in_archive(archive) else {
        tracing::warn!(path = %path.display(), "precompiled pipeline cache not found");
        return Ok(());
    };
    let cache = pso_cache::Cache::parse(&bytes)?;
    let index = index(archive);
    let total = cache.graphics_count();
    for i in 0..total {
        progress(i, total);
        let Some(record) = cache.graphics(i) else {
            continue;
        };
        if !warmer.wants_graphics_record(record.key) {
            continue;
        }
        let decoded = match decode_graphics(&cache, record) {
            Ok(decoded) => decoded,
            Err(error) => {
                tracing::debug!(key = record.key, %error, "precompiled graphics state refused");
                continue;
            }
        };
        let Ok((primary, pixel)) = decoded.resolve(&index) else {
            continue;
        };
        // A mesh record without a pixel program: the warmer takes it with
        // VICTORY_METAL_MESH_COMPACT_ALWAYS on (`MetalWarmer::graphics`).
        let pixel: Vec<Option<&IndexedShader<'_>>> = match pixel {
            Some(pixel) => pixel.iter().map(Some).collect(),
            None if decoded.state.mesh => vec![None],
            None => continue,
        };
        // Some digests name more than one container. Try the distinct pairs
        // without allowing one ambiguous record to flood the compile queue.
        if primary.len().saturating_mul(pixel.len()) > 64 {
            tracing::debug!(
                key = record.key,
                "precompiled graphics record has too many shader pairs"
            );
            continue;
        }
        for vs in primary {
            for &ps in &pixel {
                let pixel = match ps {
                    Some(ps) => ps.unpack().map(Some),
                    None => Some(None),
                };
                if let (Some(primary), Some(pixel)) = (vs.unpack(), pixel) {
                    warmer.graphics(record.key, &decoded.state, primary, pixel)?;
                }
            }
        }
    }
    progress(total, total);
    Ok(())
}
