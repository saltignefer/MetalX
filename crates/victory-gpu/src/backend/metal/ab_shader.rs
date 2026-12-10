//! `VICTORY_AB` shader levers (`crate::ab::ShaderConfig`): a compute pipeline per side.
//!
//! A program `VICTORY_AB_SHADER_HASHES` admits is paired once ([`dispatch_side`]): each side
//! is translated under its translator switches (`victory_shader::emit::overrides`, on the
//! pairing thread only) or, for `VICTORY_MSC_COMPAT_FLAGS`, is the run's own translation, and
//! converted with its compatibility flags. Both keep their own DXIL, MSC and PSO keys
//! ([`AbPair::keys`]). A side that binds or lays out its root otherwise than the run's own
//! translation, which the dispatch is recorded with, excludes the program.
use super::*;
use crate::ab::{self, Pairing, ShaderLever};

/// The two sides of an admitted compute program.
pub(crate) struct AbPair {
    /// Each side's translation (the run's own for `VICTORY_MSC_COMPAT_FLAGS`).
    sides: [Arc<crate::pipeline::Translated>; 2],
    /// Each side's PSO key: the side and its MSC key (DXIL, root, converter options).
    keys: [PsoKey; 2],
    /// Each side's compatibility flags ([`side_compat`]; `None`: the run's).
    compats: [Option<u32>; 2],
    /// Whether the two sides produced differing code (`Pairing::Paired { differ }`).
    differ: bool,
    /// Each side's pipeline once made, as `Shader::metal_compute_pso` keeps the ordinary one
    /// (`VICTORY_METAL_PLAN_PSO_DEPTH_FAST`): no PSO cache lock on a steady-state dispatch.
    psos: [OnceLock<Arc<MetalCompute>>; 2],
}

/// The side a compute dispatch of `shader` recorded now runs under, or `None` when it runs
/// its ordinary pipeline (no shader lever, not admitted, or excluded). The first ask pairs
/// the program.
pub(crate) fn dispatch_side(shader: &Shader) -> Option<u8> {
    let config = ab::shader_config()?;
    shader.metal_ab_pair.get_or_init(|| pair(shader, config)).as_ref()?;
    Some(ab::record_side())
}

/// Whether the converter bounds-checks buffer views in the code `pso` runs: a
/// `VICTORY_MSC_COMPAT_FLAGS` side and a program `VICTORY_MSC_BOUNDS_SHADERS` lists were
/// converted with their own flags (`MetalCompute::msc_compat`), anything else with the run's
/// (`victory_metal::msc::bounds_checked`). The hazard probes ask per command.
pub(crate) fn bounds_checked(pso: &MetalCompute) -> bool {
    pso.msc_compat.map_or_else(victory_metal::msc::bounds_checked, |flags| flags & ab::MSC_COMPAT_BOUNDS != 0)
}

/// The compatibility flags side `side` of `translated` converts with: a
/// `VICTORY_MSC_COMPAT_FLAGS` side's own, else the program's ([`crate::msc_bounds`]).
fn side_compat(config: &ab::ShaderConfig, side: u8, translated: &crate::pipeline::Translated) -> Option<u32> {
    config.compat(side).or_else(|| crate::msc_bounds::compat(translated.msc_bounds))
}

fn pair(shader: &Shader, config: &ab::ShaderConfig) -> Option<Arc<AbPair>> {
    if shader.stage != "compute" || !ab::admits(&shader.hash) {
        return None;
    }
    match make_pair(shader, config) {
        Ok((pair, pairing)) => {
            ab::note_pairing(&shader.hash, pairing);
            matches!(pairing, Pairing::Paired { .. }).then(|| Arc::new(pair))
        }
        Err(why) => {
            ab::note_pairing(&shader.hash, Pairing::Excluded(why));
            None
        }
    }
}

/// What a dispatch recorded with one translation needs of another to run it.
struct Binding<'a>(&'a crate::pipeline::Translated, &'a Converted);

impl PartialEq for Binding<'_> {
    fn eq(&self, other: &Self) -> bool {
        let (t, o) = (self.0, other.0);
        let (c, d) = (self.1, other.1);
        t.host.same_bindings(&o.host)
            && t.threads == o.threads
            && t.stores == o.stores
            && t.image_stores == o.image_stores
            && c.top_level.layout == d.top_level.layout
            && c.top_level.bytes.len() == d.top_level.bytes.len()
            && c.threadgroup == d.threadgroup
    }
}

fn make_pair(shader: &Shader, config: &ab::ShaderConfig) -> Result<(AbPair, Pairing), &'static str> {
    let own = shader.translated_arc().ok_or("the program did not translate")?;
    if super::metal_direct_msl::wants(&own.host) {
        return Err("direct MSL runs it");
    }
    let values = ab::values().ok_or("no VICTORY_AB")?;
    let own_converted = convert_cached(&own, Stage::Compute).map_err(|_| "the program did not convert")?;
    let side = |side: u8| -> Result<(Arc<crate::pipeline::Translated>, Arc<Converted>, PsoKey, Option<u32>), &'static str> {
        let translated = match config.lever {
            ShaderLever::MscCompatFlags => Arc::clone(&own),
            ShaderLever::Translator(_) => {
                // A side the seed does not hold translates here under the run's budget, and past
                // it comes out with the optional passes off (`victory_shader::budget`); a later
                // run is served that result from the cache without translating. Neither is the
                // lever's code, so no pair: only the full-quality entry on disk tells.
                let set = config.overrides(values, side);
                let (translated, observed) = victory_shader::budget::observe(|| shader.translated_under(&set));
                let full = observed.full()
                    && victory_shader::emit::overrides::with_overrides(&set, || {
                        crate::legacy_shader_cache::entry_path(shader.container(), Default::default())
                            .is_none_or(|path| path.is_file())
                    });
                if !full {
                    return Err("a side has no full-quality translation (its budget ran out)");
                }
                let translated = translated.map_err(|_| "a side did not translate")?;
                // (a side whose switches read as the run's is the run's own translation)
                if translated.host.dxil == own.host.dxil { Arc::clone(&own) } else { Arc::new(translated) }
            }
        };
        let compat = side_compat(config, side, &translated);
        let converted =
            convert_cached_compat(&translated.host, Stage::Compute, compat).map_err(|_| "a side did not convert")?;
        let msc = msc_cache_key(&translated.host.dxil, &root_params(&translated.host), &static_samplers(&translated.host), compat);
        let mut key = blake3::Hasher::new();
        key.update(b"vm-ab-side\0");
        key.update(&[side]);
        key.update(msc.as_bytes());
        Ok((translated, converted, *key.finalize().as_bytes(), compat))
    };
    let (a, b) = (side(0)?, side(1)?);
    let own_binding = Binding(&own, &own_converted);
    let pairing = ab::pairing(
        &own_binding,
        (&Binding(&a.0, &a.1), &a.1.metallib),
        (&Binding(&b.0, &b.1), &b.1.metallib),
    );
    let differ = matches!(pairing, Pairing::Paired { differ: true });
    Ok((AbPair { sides: [a.0, b.0], keys: [a.2, b.2], compats: [a.3, b.3], differ, psos: Default::default() }, pairing))
}

impl MetalBackend {
    /// The compute pipeline of `shader` for side `side` ([`dispatch_side`]); `None`, or a
    /// program without a pair, takes the ordinary one.
    pub(crate) fn compute_pipeline_side(&self, shader: &Arc<Shader>, side: Option<u8>) -> Outcome<MetalCompute> {
        let (Some(side), Some(Some(pair))) = (side, shader.metal_ab_pair.get()) else {
            return self.compute_pipeline_shader(shader);
        };
        let _stage = super::metal_frame_profile::scope(super::metal_frame_profile::Stage::PsoLookup);
        let fast = super::metal_plan_pso_depth_fast::mode() == super::metal_plan_pso_depth_fast::Mode::On;
        let made = &pair.psos[usize::from(side)];
        if fast && let Some(pso) = made.get() {
            return Ok(Arc::clone(pso));
        }
        let key = pair.keys[usize::from(side)];
        let differ = pair.differ;
        let outcome = self.compiler.compute.request_blocking(key, &self.pso_compiler, || {
            let (translated, compat) = (Arc::clone(&pair.sides[usize::from(side)]), pair.compats[usize::from(side)]);
            let shader = Arc::clone(shader);
            Ok(self.compiler.prepare_compute(key, Some(side), differ, move || convert_compute_side(&shader, &translated, compat)))
        });
        match &outcome {
            Ok(pso) if fast => {
                let _ = made.set(Arc::clone(pso));
            }
            Ok(_) => {}
            // (the caller drops this dispatch: the side now does less work than the other)
            Err(_) => ab::note_side_drop(side),
        }
        outcome
    }

    /// Warms both sides' pipelines of `shader` (pairing it first), off the recording thread.
    pub(crate) fn prewarm_sides(&self, shader: &Arc<Shader>) {
        let Some(config) = ab::shader_config() else { return };
        let Some(pair) = shader.metal_ab_pair.get_or_init(|| pair(shader, config)).clone() else { return };
        let differ = pair.differ;
        for side in 0..2u8 {
            let key = pair.keys[usize::from(side)];
            let (translated, compat) = (Arc::clone(&pair.sides[usize::from(side)]), pair.compats[usize::from(side)]);
            let shader = Arc::clone(shader);
            self.compiler.compute.prewarm(key, &self.pso_compiler, true, || {
                Ok(self.compiler.prepare_compute(key, Some(side), differ, move || convert_compute_side(&shader, &translated, compat)))
            });
        }
    }
}

/// [`convert_compute`] of one side: its translation, converted with its flags, never direct MSL.
fn convert_compute_side(
    shader: &Shader,
    translated: &crate::pipeline::Translated,
    compat: Option<u32>,
) -> Result<ConvertedCompute, String> {
    describe_job(|| format!("compute={} ab side", shader.hash));
    set_phase(Phase::Msc);
    let converted = convert_cached_compat(&translated.host, Stage::Compute, compat)?;
    let uav_offsets = super::metal_render::uav_root_offsets(&translated.host, &converted.top_level);
    Ok(ConvertedCompute {
        shader: converted,
        image_stores: translated.image_stores,
        stores: translated.stores,
        uav_offsets,
        direct: None,
        direct_wanted: false,
        compat,
    })
}
