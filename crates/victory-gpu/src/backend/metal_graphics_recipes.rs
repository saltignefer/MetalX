//! Attachment and vertex layout variants observed on live Metal draws.

use std::collections::{BTreeMap, HashSet};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::metal_graphics_variant::GraphicsVariant;
use super::metal_render_map::{PipelineStateInput, RtBlend};

const HEADER: &[u8] = b"VGRCP\x01\r\n";
const MAX_VARIANTS: usize = 16;
/// Record flags: a pixel stage, a rectangle variant, a depthless twin, a
/// trimmed twin.
const PIXEL: u8 = 0b001;
const RECTS: u8 = 0b010;
const DEPTHLESS: u8 = 0b100;
const TRIMMED: u8 = 0b1000;
// Flags, two little-endian shader hashes, static state hash, 42 little-endian
// variant words (depth, stencil, colors, strides), and a four-byte checksum.
const RECORD_SIZE: usize = 1 + 8 + 8 + 32 + 42 * 4 + 4;
const DISABLED_BLEND: RtBlend = RtBlend {
    blend_enable: false,
    logic_op_enable: false,
    src_blend: 2,
    dest_blend: 1,
    blend_op: 1,
    src_blend_alpha: 2,
    dest_blend_alpha: 1,
    blend_op_alpha: 1,
    logic_op: 4,
    render_target_write_mask: 0xf,
};

pub(super) type ShaderPair = (u64, Option<u64>);

/// Whether trimmed twins are warmed: `VICTORY_METAL_TBDR_TRIM_COLOR` on (or `shadow`).
pub(super) fn trimmed_warm() -> bool {
    super::metal_tbdr_trim_color::mode() != super::metal_tbdr_trim_color::Mode::Off
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Recipe {
    state: [u8; 32],
    variant: GraphicsVariant,
}

type Variants = BTreeMap<ShaderPair, BTreeMap<[u8; 32], Vec<GraphicsVariant>>>;

/// Variants of live title draws (`.0`), the depthless twins built for
/// them (`.1`, `VICTORY_METAL_OMIT_UNUSED_DS`) and the trimmed twins (`.2`,
/// `VICTORY_METAL_TBDR_TRIM_COLOR`), each with its own [`MAX_VARIANTS`]: a
/// twin never takes the place of a title variant or of another kind's twin.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
struct Recipes(Variants, Variants, Variants);

impl Recipes {
    fn insert(&mut self, pair: ShaderPair, recipe: Recipe) -> bool {
        Self::insert_in(&mut self.0, pair, recipe)
    }

    fn insert_depthless(&mut self, pair: ShaderPair, recipe: Recipe) -> bool {
        Self::insert_in(&mut self.1, pair, recipe)
    }

    fn insert_trimmed(&mut self, pair: ShaderPair, recipe: Recipe) -> bool {
        Self::insert_in(&mut self.2, pair, recipe)
    }

    fn insert_in(variants: &mut Variants, pair: ShaderPair, recipe: Recipe) -> bool {
        let entries = variants.entry(pair).or_default().entry(recipe.state).or_default();
        if entries.len() >= MAX_VARIANTS || entries.contains(&recipe.variant) {
            return false;
        }
        entries.push(recipe.variant);
        true
    }

    /// The saved variants of `pair`, with its depthless twins if `depthless`
    /// and its trimmed twins if `trimmed`.
    fn entries(&self, pair: &ShaderPair, depthless: bool, trimmed: bool) -> Vec<&BTreeMap<[u8; 32], Vec<GraphicsVariant>>> {
        let twins = if depthless { self.1.get(pair) } else { None };
        let trims = if trimmed { self.2.get(pair) } else { None };
        self.0.get(pair).into_iter().chain(twins).chain(trims).collect()
    }

    fn decode(contents: &[u8]) -> Self {
        let mut recipes = Self::default();
        let Some(records) = contents.strip_prefix(HEADER) else {
            return recipes;
        };
        for record in records.as_chunks::<RECORD_SIZE>().0 {
            let (data, checksum) = record.split_at(RECORD_SIZE - 4);
            if &blake3::hash(data).as_bytes()[..4] != checksum {
                continue;
            }
            let (&[flags], data) = data.split_first_chunk::<1>().unwrap();
            if flags & !(PIXEL | RECTS | DEPTHLESS | TRIMMED) != 0 || flags & DEPTHLESS != 0 && flags & TRIMMED != 0 {
                continue;
            }
            let (primary, data) = data.split_first_chunk::<8>().unwrap();
            let (pixel, data) = data.split_first_chunk::<8>().unwrap();
            let (state, data) = data.split_first_chunk::<32>().unwrap();
            let mut words = data
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes);
            let variant = GraphicsVariant {
                depth: words.next().unwrap(),
                stencil: words.next().unwrap(),
                colors: std::array::from_fn(|_| words.next().unwrap()),
                strides: std::array::from_fn(|_| words.next().unwrap()),
                rects: flags & RECTS != 0,
            };
            let pair = (
                u64::from_le_bytes(*primary),
                (flags & PIXEL != 0).then_some(u64::from_le_bytes(*pixel)),
            );
            let recipe = Recipe {
                state: *state,
                variant,
            };
            if flags & DEPTHLESS != 0 {
                recipes.insert_depthless(pair, recipe);
            } else if flags & TRIMMED != 0 {
                recipes.insert_trimmed(pair, recipe);
            } else {
                recipes.insert(pair, recipe);
            }
        }
        recipes
    }

    fn encode(&self) -> Vec<u8> {
        let mut contents = HEADER.to_vec();
        let all = [(0, &self.0), (DEPTHLESS, &self.1), (TRIMMED, &self.2)];
        for (kind, (&(primary, pixel), entries)) in all.into_iter().flat_map(|(kind, variants)| variants.iter().map(move |e| (kind, e))) {
            for (&state, variant) in entries.iter().flat_map(|(state, variants)| variants.iter().map(move |v| (state, v))) {
                let start = contents.len();
                contents.push(kind | if pixel.is_some() { PIXEL } else { 0 } | if variant.rects { RECTS } else { 0 });
                contents.extend_from_slice(&primary.to_le_bytes());
                contents.extend_from_slice(&pixel.unwrap_or(0).to_le_bytes());
                contents.extend_from_slice(&state);
                for word in [variant.depth, variant.stencil]
                    .into_iter()
                    .chain(variant.colors)
                    .chain(variant.strides)
                {
                    contents.extend_from_slice(&word.to_le_bytes());
                }
                let checksum = blake3::hash(&contents[start..]);
                contents.extend_from_slice(&checksum.as_bytes()[..4]);
            }
        }
        contents
    }
}

pub(super) struct UsedGraphics {
    path: Option<PathBuf>,
    previous_run: Recipes,
    current: Mutex<Current>,
    writer: Mutex<()>,
}

struct Current {
    recipes: Recipes,
    dirty: bool,
    last_attempt: Instant,
}

impl UsedGraphics {
    pub(super) fn open(path: Option<PathBuf>) -> Self {
        let previous_run = match path.as_deref().map(crate::read_file) {
            Some(Ok(contents)) => Recipes::decode(&contents),
            Some(Err(error)) if error.kind() != io::ErrorKind::NotFound => {
                tracing::warn!(%error, ?path, "Metal graphics recipes could not be read");
                Recipes::default()
            }
            _ => Recipes::default(),
        };
        Self {
            path,
            current: Mutex::new(Current {
                recipes: previous_run.clone(),
                dirty: false,
                last_attempt: Instant::now(),
            }),
            previous_run,
            writer: Mutex::new(()),
        }
    }

    /// The variants saved for `pair` in these states; its depthless twins
    /// too if `depthless` (`VICTORY_METAL_OMIT_UNUSED_DS` on).
    pub(super) fn exact_variants<const N: usize>(
        &self,
        pair: ShaderPair,
        states: impl FnOnce() -> [[u8; 32]; N],
        allow_rects: bool,
        depthless: bool,
    ) -> Option<Vec<GraphicsVariant>> {
        let entries = self.previous_run.entries(&pair, depthless, trimmed_warm());
        if entries.is_empty() {
            return None;
        }
        Self::variants_for_states(&entries, states(), allow_rects)
    }

    fn variants_for_states(
        entries: &[&BTreeMap<[u8; 32], Vec<GraphicsVariant>>],
        states: impl IntoIterator<Item = [u8; 32]>,
        allow_rects: bool,
    ) -> Option<Vec<GraphicsVariant>> {
        let mut variants = Vec::new();
        for state in states {
            for &variant in entries.iter().filter_map(|entries| entries.get(&state)).flatten() {
                if (allow_rects || !variant.rects) && !variants.contains(&variant) {
                    variants.push(variant);
                }
            }
        }
        (!variants.is_empty()).then_some(variants)
    }

    pub(super) fn archive_variants<const N: usize>(
        &self,
        pair: Option<ShaderPair>,
        input: PipelineStateInput,
        keys: impl Fn(&PipelineStateInput) -> [[u8; 32]; N],
        allow_rects: bool,
        depthless: bool,
        declared: impl FnOnce() -> GraphicsVariant,
    ) -> Vec<(PipelineStateInput, Vec<GraphicsVariant>)> {
        let entries = pair.map(|pair| self.previous_run.entries(&pair, depthless, trimmed_warm())).unwrap_or_default();
        if entries.is_empty() {
            return vec![(input, vec![declared()])];
        }
        let entries = &entries[..];
        let exact = Self::variants_for_states(entries, keys(&input), allow_rects);
        let mut seen: HashSet<_> = exact.iter().flatten().copied().collect();
        let mut states = Vec::new();
        let first_unused = input.num_render_targets.clamp(1, 8) as usize;

        // The register image and live streams can describe unused blend slots
        // differently. Metal ignores those slots, but the archive key keeps
        // them. Recover the live input only for a saved recipe with its exact
        // state hash. Keep slot zero because it can supply shared blend state.
        for render_target_write_mask in [0xf, 0] {
            let blend = RtBlend {
                render_target_write_mask,
                ..DISABLED_BLEND
            };
            if input.blend.render_targets[first_unused..].iter().all(|rt| *rt == blend) {
                continue;
            }
            let mut live = input.clone();
            live.blend.render_targets[first_unused..].fill(blend);
            if let Some(mut variants) = Self::variants_for_states(entries, keys(&live), allow_rects) {
                variants.retain(|variant| seen.insert(*variant));
                if !variants.is_empty() {
                    states.push((live, variants));
                }
            }
        }

        // Equivalent blend slots give the same Metal descriptor, so prefer a
        // recorded key if it already covers the declared variant.
        if let Some(variants) = exact {
            states.insert(0, (input, variants));
        } else {
            let declared = declared();
            if !seen.contains(&declared) {
                states.insert(0, (input, vec![declared]));
            }
        }
        states
    }

    pub(super) fn record(&self, pair: ShaderPair, state: [u8; 32], variant: GraphicsVariant) {
        if self.path.is_some() {
            let mut current = self.current.lock().unwrap();
            current.dirty |= current.recipes.insert(pair, Recipe { state, variant });
        }
    }

    /// Records a depthless twin once built: its own variants, never in
    /// the place of a live one.
    pub(super) fn record_depthless(&self, pair: ShaderPair, state: [u8; 32], variant: GraphicsVariant) {
        if self.path.is_some() {
            let mut current = self.current.lock().unwrap();
            current.dirty |= current.recipes.insert_depthless(pair, Recipe { state, variant });
        }
    }

    /// Records a trimmed twin once built (`VICTORY_METAL_TBDR_TRIM_COLOR`):
    /// its own variants, warmed only while the switch is on.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn record_trimmed(&self, pair: ShaderPair, state: [u8; 32], variant: GraphicsVariant) {
        if self.path.is_some() {
            let mut current = self.current.lock().unwrap();
            current.dirty |= current.recipes.insert_trimmed(pair, Recipe { state, variant });
        }
    }

    pub(super) fn flush(&self, force: bool) {
        let Some(path) = self.path.as_deref() else {
            return;
        };
        // Serialize flushes so an older snapshot cannot replace a newer one.
        let _writer = self.writer.lock().unwrap();
        let contents = {
            let mut current = self.current.lock().unwrap();
            if !current.dirty
                || (!force && current.last_attempt.elapsed() < Duration::from_secs(30))
            {
                return;
            }
            current.last_attempt = Instant::now();
            current.dirty = false;
            current.recipes.encode()
        };
        if let Err(error) = save(path, &contents) {
            self.current.lock().unwrap().dirty = true;
            tracing::warn!(%error, path = %path.display(), "Metal graphics recipes save failed");
        }
    }
}

fn save(path: &Path, contents: &[u8]) -> io::Result<()> {
    let dir = path.parent().unwrap();
    crate::make_dir(dir)?;
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    temp.write_all(contents)?;
    temp.persist(path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const VERTEX_PIXEL: ShaderPair = (0x0123_4567_89ab_cdef, Some(0));
    const VERTEX_ONLY: ShaderPair = (VERTEX_PIXEL.0, None);
    const MESH_PIXEL: ShaderPair = (0xfedc_ba98_7654_3210, Some(0x1234));
    const STATE: [u8; 32] = [0xa5; 32];
    const OTHER_STATE: [u8; 32] = [0x55; 32];
    const RECT: GraphicsVariant = GraphicsVariant {
        colors: [25, 0, 72, 0, 0, 0, 0, 115],
        depth: 0,
        stencil: 0,
        strides: [
            48, 0, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 96, 0, 0, 0, 0,
            0, 0, 0, 0,
        ],
        rects: true,
    };
    const MESH: GraphicsVariant = GraphicsVariant {
        colors: [80, 0, 0, 0, 0, 0, 0, 0],
        depth: 260,
        stencil: 260,
        strides: [0; 32],
        rects: false,
    };
    const HEURISTIC: GraphicsVariant = GraphicsVariant {
        colors: [115, 0, 0, 0, 0, 0, 0, 0],
        depth: 260,
        stencil: 0,
        strides: [0; 32],
        rects: false,
    };

    #[test]
    fn archive_warm_recovers_recorded_blend_slots_and_keeps_the_declared_job() {
        use super::super::metal_render_map::{
            BlendDesc, DepthStencilDesc, RasterizerDesc, StencilFaceDesc, map_pipeline_state,
        };

        let stencil_face = StencilFaceDesc {
            fail_op: 1,
            depth_fail_op: 1,
            pass_op: 1,
            func: 8,
        };
        let mut blend_targets = [RtBlend {
            render_target_write_mask: 0xa,
            ..DISABLED_BLEND
        }; 8];
        blend_targets[0].blend_enable = true;
        let archive = PipelineStateInput {
            blend: BlendDesc {
                alpha_to_coverage: false,
                independent_blend_enable: true,
                render_targets: blend_targets,
            },
            rasterizer: RasterizerDesc {
                fill_mode: 3,
                cull_mode: 3,
                front_counter_clockwise: true,
                depth_bias: 0,
                depth_bias_clamp: 0.0,
                slope_scaled_depth_bias: 0.0,
                depth_clip_enable: true,
                multisample_enable: false,
                antialiased_line_enable: false,
                forced_sample_count: 0,
                conservative_raster_enable: false,
            },
            depth_stencil: DepthStencilDesc {
                depth_enable: true,
                depth_write_mask: true,
                depth_func: 2,
                stencil_enable: false,
                stencil_read_mask: 0xff,
                stencil_write_mask: 0xff,
                front: stencil_face,
                back: stencil_face,
            },
            rtv_formats: [28, 28, 0, 0, 0, 0, 0, 0],
            num_render_targets: 2,
            dsv_format: 40,
            sample_count: 1,
            primitive_topology_type: 3,
            strip_cut: 0,
            elements: Vec::new(),
        };
        let mut live_default = archive.clone();
        for target in &mut live_default.blend.render_targets[2..] {
            target.render_target_write_mask = 0xf;
        }
        let mut live_zero_mask = live_default.clone();
        for target in &mut live_zero_mask.blend.render_targets[2..] {
            target.render_target_write_mask = 0;
        }
        let mut other_state = live_default.clone();
        other_state.blend.render_targets[1].render_target_write_mask = 0x1;
        let state_hash =
            |input: &PipelineStateInput| *blake3::hash(format!("{input:?}").as_bytes()).as_bytes();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("used-graphics-recipes.v1");
        let recipes = UsedGraphics::open(Some(path.clone()));
        let zero_mask_variant = GraphicsVariant { stencil: 0, ..MESH };
        recipes.record(MESH_PIXEL, state_hash(&live_default), MESH);
        recipes.record(MESH_PIXEL, state_hash(&live_default), RECT);
        recipes.record(MESH_PIXEL, state_hash(&live_zero_mask), zero_mask_variant);
        recipes.record(MESH_PIXEL, state_hash(&other_state), HEURISTIC);
        recipes.flush(true);

        let replay = UsedGraphics::open(Some(path));
        let selected = replay.archive_variants(
            Some(MESH_PIXEL),
            archive.clone(),
            |input| [state_hash(input)],
            false,
            true,
            || HEURISTIC,
        );
        assert_eq!(
            selected,
            vec![
                (archive.clone(), vec![HEURISTIC]),
                (live_default, vec![MESH]),
                (live_zero_mask, vec![zero_mask_variant]),
            ]
        );
        for (input, _) in &selected {
            assert_eq!(map_pipeline_state(input), map_pipeline_state(&archive));
        }
        assert_eq!(
            replay.archive_variants(
                Some(MESH_PIXEL),
                archive.clone(),
                |input| [state_hash(input)],
                false,
                true,
                || MESH,
            ),
            selected[1..]
        );
        assert_eq!(
            replay.archive_variants::<1>(
                Some(VERTEX_PIXEL),
                archive.clone(),
                |_| panic!("hashed a pair with no recipes"),
                true,
                true,
                || HEURISTIC,
            ),
            vec![(archive, vec![HEURISTIC])]
        );
    }

    #[test]
    fn round_trip_replays_exact_variants_for_the_matching_pipeline() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("used-graphics-recipes.v1");
        let recipes = UsedGraphics::open(Some(path.clone()));
        let triangle = GraphicsVariant {
            rects: false,
            ..RECT
        };
        recipes.record(VERTEX_PIXEL, STATE, RECT);
        recipes.record(VERTEX_PIXEL, STATE, triangle);
        recipes.record(VERTEX_PIXEL, STATE, RECT);
        recipes.record(VERTEX_ONLY, STATE, triangle);
        recipes.record(MESH_PIXEL, STATE, MESH);
        recipes.record(VERTEX_PIXEL, OTHER_STATE, HEURISTIC);
        assert_eq!(recipes.exact_variants(VERTEX_PIXEL, || [STATE], true, true), None);
        recipes.flush(false);
        assert!(!path.exists());
        recipes.flush(true);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);

        let replay = UsedGraphics::open(Some(path.clone()));
        let selected = |pair, state| {
            replay
                .exact_variants(pair, || [state], true, true)
                .unwrap_or_else(|| vec![HEURISTIC])
        };
        assert_eq!(selected(VERTEX_PIXEL, STATE), vec![RECT, triangle]);
        assert_eq!(selected(MESH_PIXEL, STATE), vec![MESH]);
        assert_eq!(selected(VERTEX_ONLY, STATE), vec![triangle]);
        assert_eq!(selected(VERTEX_PIXEL, OTHER_STATE), vec![HEURISTIC]);
        assert_eq!(selected((9, None), STATE), vec![HEURISTIC]);
        assert_eq!(replay.exact_variants(VERTEX_PIXEL, || [[0; 32]], true, true), None);
        assert_eq!(
            replay.exact_variants(VERTEX_PIXEL, || [STATE], false, true),
            Some(vec![triangle])
        );

        replay.record(MESH_PIXEL, OTHER_STATE, MESH);
        replay.flush(true);
        let updated = UsedGraphics::open(Some(path));
        assert_eq!(
            updated.exact_variants(MESH_PIXEL, || [OTHER_STATE], true, true),
            Some(vec![MESH])
        );
        assert_eq!(
            updated.exact_variants(VERTEX_PIXEL, || [STATE], true, true),
            Some(vec![RECT, triangle])
        );
    }

    #[test]
    fn corrupt_records_and_partial_tail_leave_valid_recipes_readable() {
        let mut recipes = Recipes::default();
        recipes.insert(
            VERTEX_ONLY,
            Recipe {
                state: STATE,
                variant: HEURISTIC,
            },
        );
        recipes.insert(
            VERTEX_PIXEL,
            Recipe {
                state: STATE,
                variant: RECT,
            },
        );
        recipes.insert(
            MESH_PIXEL,
            Recipe {
                state: STATE,
                variant: MESH,
            },
        );
        let mut bytes = recipes.encode();
        bytes[HEADER.len() + 20] ^= 1;
        bytes.extend_from_slice(&[1; RECORD_SIZE - 1]);
        let decoded = Recipes::decode(&bytes);
        assert_eq!(decoded.0.len(), 2);
        assert_eq!(decoded.0[&VERTEX_PIXEL], recipes.0[&VERTEX_PIXEL]);
        assert_eq!(decoded.0[&MESH_PIXEL], recipes.0[&MESH_PIXEL]);
        bytes[5] = 2;
        assert_eq!(Recipes::decode(&bytes), Recipes::default());
        assert_eq!(Recipes::decode(&bytes[..3]), Recipes::default());
    }

    #[test]
    fn caps_distinct_variants_per_state_when_recorded_and_decoded() {
        let entries: Vec<_> = (0..MAX_VARIANTS as u32 + 4)
            .map(|id| Recipe {
                state: STATE,
                variant: GraphicsVariant { depth: id, ..MESH },
            })
            .collect();
        let mut recorded = Recipes::default();
        for &recipe in &entries {
            assert_eq!(
                recorded.insert(MESH_PIXEL, recipe),
                recipe.variant.depth < MAX_VARIANTS as u32
            );
            assert!(!recorded.insert(MESH_PIXEL, recipe));
        }
        assert!(recorded.insert(
            VERTEX_PIXEL,
            Recipe {
                state: STATE,
                variant: RECT
            }
        ));
        let variants: Vec<_> = entries.into_iter().map(|e| e.variant).collect();
        assert_eq!(recorded.0[&MESH_PIXEL][&STATE], variants[..MAX_VARIANTS]);

        let overfilled = Recipes(BTreeMap::from([(MESH_PIXEL, BTreeMap::from([(STATE, variants)]))]), BTreeMap::new(), BTreeMap::new());
        let decoded = Recipes::decode(&overfilled.encode());
        assert_eq!(decoded.0[&MESH_PIXEL], recorded.0[&MESH_PIXEL]);
    }

    #[test]
    fn depthless_twins_keep_their_own_cap_and_replay_only_when_on() {
        let live = |id: u32| Recipe { state: STATE, variant: GraphicsVariant { depth: 252, stencil: id, ..MESH } };
        let twin = |id: u32| Recipe { state: STATE, variant: GraphicsVariant { depth: 0, stencil: 0, strides: [id; 32], ..MESH } };
        let mut recipes = Recipes::default();
        // Twins recorded first never crowd out the title's own variants.
        for id in 0..MAX_VARIANTS as u32 + 2 {
            assert_eq!(recipes.insert_depthless(MESH_PIXEL, twin(id)), id < MAX_VARIANTS as u32);
        }
        for id in 0..MAX_VARIANTS as u32 {
            assert!(recipes.insert(MESH_PIXEL, live(id)));
        }
        assert!(!recipes.insert(MESH_PIXEL, live(MAX_VARIANTS as u32)));
        assert_eq!(recipes.0[&MESH_PIXEL][&STATE].len(), MAX_VARIANTS);
        assert_eq!(recipes.1[&MESH_PIXEL][&STATE].len(), MAX_VARIANTS);
        // Saved and read back on their own side.
        assert_eq!(Recipes::decode(&recipes.encode()), recipes);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("recipes");
        std::fs::write(&path, recipes.encode()).unwrap();
        let replay = UsedGraphics::open(Some(path));
        let lives: Vec<_> = (0..MAX_VARIANTS as u32).map(|id| live(id).variant).collect();
        let twins: Vec<_> = (0..MAX_VARIANTS as u32).map(|id| twin(id).variant).collect();
        // With VICTORY_METAL_OMIT_UNUSED_DS=0 no twin is warmed.
        assert_eq!(replay.exact_variants(MESH_PIXEL, || [STATE], true, false), Some(lives.clone()));
        assert_eq!(replay.exact_variants(MESH_PIXEL, || [STATE], true, true), Some([lives, twins].concat()));
        // A pair with only twins replays nothing while the switch is off.
        let mut only_twins = Recipes::default();
        only_twins.insert_depthless(VERTEX_PIXEL, twin(1));
        assert!(only_twins.entries(&VERTEX_PIXEL, false, true).is_empty());
        assert_eq!(only_twins.entries(&VERTEX_PIXEL, true, false).len(), 1);
    }

    /// `VICTORY_METAL_TBDR_TRIM_COLOR`'s twins: a bucket of their own (never
    /// the depthless twins' cap), saved with their flag, read only when asked.
    #[test]
    fn trimmed_twins_keep_their_own_cap_and_replay_only_when_on() {
        let twin = |id: u32| Recipe { state: STATE, variant: GraphicsVariant { depth: 0, stencil: 0, strides: [id; 32], ..MESH } };
        let trimmed = |id: u32| Recipe { state: STATE, variant: GraphicsVariant { colors: [id, 0, 0, 0, 0, 0, 0, 0], ..MESH } };
        let mut recipes = Recipes::default();
        for id in 0..MAX_VARIANTS as u32 + 2 {
            assert_eq!(recipes.insert_trimmed(MESH_PIXEL, trimmed(id)), id < MAX_VARIANTS as u32);
        }
        for id in 0..MAX_VARIANTS as u32 {
            assert!(recipes.insert_depthless(MESH_PIXEL, twin(id)), "trimmed twins never take a depthless twin's place");
        }
        assert_eq!(recipes.2[&MESH_PIXEL][&STATE].len(), MAX_VARIANTS);
        assert_eq!(Recipes::decode(&recipes.encode()), recipes);
        // Off (the default), they are not read; on, after the others.
        assert_eq!(recipes.entries(&MESH_PIXEL, true, false).len(), 1);
        let on = recipes.entries(&MESH_PIXEL, true, true);
        assert_eq!(on.len(), 2);
        assert_eq!(on[1][&STATE][0], trimmed(0).variant);
        let mut only = Recipes::default();
        only.insert_trimmed(VERTEX_PIXEL, trimmed(1));
        assert!(only.entries(&VERTEX_PIXEL, true, false).is_empty());
        // A record with both twin flags is dropped.
        let mut both = only.encode();
        let record = HEADER.len()..HEADER.len() + RECORD_SIZE;
        both[record.start] |= DEPTHLESS;
        let checksum = *blake3::hash(&both[record.start..record.end - 4]).as_bytes();
        both[record.end - 4..record.end].copy_from_slice(&checksum[..4]);
        assert_eq!(Recipes::decode(&both), Recipes::default());
        both[record.start] &= !TRIMMED;
        let checksum = *blake3::hash(&both[record.start..record.end - 4]).as_bytes();
        both[record.end - 4..record.end].copy_from_slice(&checksum[..4]);
        assert_eq!(Recipes::decode(&both).1[&VERTEX_PIXEL][&STATE], [trimmed(1).variant], "the same record, a depthless twin");
    }

    #[test]
    fn saturated_shader_pair_still_replays_new_pipeline_states_and_legacy_keys() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("recipes");
        let recipes = UsedGraphics::open(Some(file.clone()));
        for depth in 0..MAX_VARIANTS as u32 {
            recipes.record(MESH_PIXEL, STATE, GraphicsVariant { depth, ..MESH });
        }
        recipes.record(MESH_PIXEL, OTHER_STATE, HEURISTIC);
        recipes.flush(true);
        let replay = UsedGraphics::open(Some(file));
        assert_eq!(replay.exact_variants(MESH_PIXEL, || [[0; 32], OTHER_STATE], true, true), Some(vec![HEURISTIC]));
    }

    #[test]
    fn periodic_flush_retries_failed_replacement() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("used-graphics-recipes.v1");
        let recipes = UsedGraphics::open(Some(path.clone()));
        std::fs::create_dir(&path).unwrap();
        recipes.record(MESH_PIXEL, STATE, MESH);
        recipes.flush(true);
        assert!(path.is_dir());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);

        std::fs::remove_dir(&path).unwrap();
        recipes.current.lock().unwrap().last_attempt -= Duration::from_secs(30);
        recipes.flush(false);
        let replay = UsedGraphics::open(Some(path));
        assert_eq!(
            replay.exact_variants(MESH_PIXEL, || [STATE], true, true),
            Some(vec![MESH])
        );
    }

    /// Offline warming (`pipeline::dxil_warm`) reads the pixel forms of this file on its own.
    #[test]
    fn offline_warming_reads_the_recorded_pixel_forms() {
        use crate::pipeline::dxil_warm::{RecordedPixel, recorded_pixels};

        let mut recipes = Recipes::default();
        recipes.insert(VERTEX_PIXEL, Recipe { state: STATE, variant: RECT });
        recipes.insert(MESH_PIXEL, Recipe { state: STATE, variant: MESH });
        recipes.insert_depthless(MESH_PIXEL, Recipe { state: OTHER_STATE, variant: HEURISTIC });
        recipes.insert(VERTEX_ONLY, Recipe { state: STATE, variant: HEURISTIC });
        let key = |r: &RecordedPixel| (r.primary, r.pixel, r.colors, r.rects);
        let mut expected = vec![
            RecordedPixel { primary: VERTEX_PIXEL.0, pixel: 0, colors: RECT.colors, rects: true },
            RecordedPixel { primary: MESH_PIXEL.0, pixel: 0x1234, colors: MESH.colors, rects: false },
            RecordedPixel { primary: MESH_PIXEL.0, pixel: 0x1234, colors: HEURISTIC.colors, rects: false },
        ];
        expected.sort_by_key(key);
        let contents = recipes.encode();
        let mut read = recorded_pixels(&contents);
        read.sort_by_key(key);
        assert_eq!(read, expected, "every pixel form, twins too; none without a pixel shader");

        let mut corrupt = contents;
        *corrupt.last_mut().unwrap() ^= 1;
        assert_eq!(recorded_pixels(&corrupt).len(), expected.len() - 1);
        assert!(recorded_pixels(b"not recipes").is_empty());
    }
}
