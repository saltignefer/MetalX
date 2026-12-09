//! Opt-in readbacks for deferred lighting, including the street façade transition.

use std::collections::{HashSet, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};

use victory_metal::blit::ReadbackBuffer;

use super::{
    Buffer, CaptureReadback, ComputeGrid, EncoderClass, ExpandedIndirect, IndirectBatch, MetalBackend, MetalCmd, MetalDrawCall,
    MetalDrawCmd, MetalIndirectArgs, MetalOp, MetalTargetRef, MetalTexture, PassBatch, RenderPassDesc,
    Selection, StagedDraw, gpu_profile, memory_order, snapshot_dir, sys,
};
use crate::backend::{
    metal_heap, metal_map::MtlPixelFormat, metal_submit_plan::DeferredSlot, metal_views,
};
use crate::descriptor::View;

const MAX_FRAMES: u64 = 16;
const MAX_PASSES: u32 = 32;
const MAX_BYTES: usize = 2 << 20;
const MAX_VIEW_BYTES: u64 = 256 << 10;
const MAX_CBV_BYTES: u64 = 64;
const MAX_RECORDS: usize = 256;
const MAX_VIEWS: usize = 64;
const MAX_FACADE_PASSES: u32 = 5;
const MAX_MESH_PASSES: u32 = 2;
const MAX_MESH_DRAWS: usize = 128;
const MAX_MESH_ARGS: usize = 4;
const MAX_MESH_BINDINGS: usize = 8;
const MAX_MESH_TOP_BYTES: usize = 512;
const MAX_DEPTH_CLEARS: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scene {
    Facade,
    Intersection,
}

struct Config {
    frames: std::ops::RangeInclusive<u64>,
    relative_3d: bool,
    scene: Option<Scene>,
    facade_mesh: bool,
    first_selected: std::sync::OnceLock<u64>,
    path: PathBuf,
}

fn configs() -> &'static [Config] {
    static CONFIG: std::sync::OnceLock<Vec<Config>> = std::sync::OnceLock::new();
    CONFIG.get_or_init(|| {
        let Ok(value) = std::env::var("VICTORY_METAL_LIGHT_TRACE") else { return Vec::new(); };
        // A joint route can cover the facade and intersection at separate frame ranges.
        let Some((first, second)) = value.split_once(',') else {
            return read_config(&value).into_iter().collect();
        };
        let (Some(first), Some(second)) = (read_config(first), read_config(second)) else {
            return Vec::new();
        };
        if first.relative_3d != second.relative_3d || !disjoint(&first.frames, &second.frames) {
            tracing::warn!(%value, "Metal light trace windows must use disjoint ranges on the same frame clock");
            return Vec::new();
        }
        vec![first, second]
    })
}

fn disjoint(a: &std::ops::RangeInclusive<u64>, b: &std::ops::RangeInclusive<u64>) -> bool {
    a.end() < b.start() || b.end() < a.start()
}

fn read_config(value: &str) -> Option<Config> {
    let (scene, range, folder) = if let Some(range) = value.strip_prefix("facade-mesh:") {
        (Some(Scene::Facade), range, "facade")
    } else if let Some(range) = value.strip_prefix("facade:") {
        (Some(Scene::Facade), range, "facade")
    } else if let Some(range) = value.strip_prefix("intersection:") {
        (Some(Scene::Intersection), range, "intersection")
    } else {
        (None, value, "local-light")
    };
    let relative = range.strip_prefix("3d:");
    let Some(frames) = parse_frames(relative.unwrap_or(range)) else {
        tracing::warn!(%value, max_frames = MAX_FRAMES, "Invalid Metal local-light trace frame range");
        return None;
    };
    let Some(dir) = snapshot_dir() else {
        tracing::warn!("Metal local-light trace needs VICTORY_METAL_SNAP_DIR");
        return None;
    };
    let path = dir.join(folder);
    if let Err(error) = victory_core::ensure_outside_repo(&path) {
        tracing::warn!(%error, "Metal local-light trace directory refused");
        return None;
    }
    if let Err(error) = std::fs::create_dir_all(&path) {
        tracing::warn!(%error, "Metal local-light trace directory unavailable");
        return None;
    }
    Some(Config {
        frames, relative_3d: relative.is_some(), scene, facade_mesh: value.starts_with("facade-mesh:"),
        first_selected: Default::default(), path,
    })
}

fn parse_frames(value: &str) -> Option<std::ops::RangeInclusive<u64>> {
    let Selection::Frames(first, last) = Selection::parse(Some(value))? else {
        return None;
    };
    (last - first < MAX_FRAMES).then_some(first..=last)
}

impl Config {
    fn matches(&self, frame: u64, ordinal: u64) -> bool {
        self.frames.contains(&ordinal)
            && frame.saturating_sub(*self.first_selected.get_or_init(|| frame)) < MAX_FRAMES
    }
}

fn selected(frame: u64) -> Option<&'static Config> {
    configs().iter().find(|config| {
        let ordinal = if config.relative_3d { super::three_d_frame_count() + 1 } else { frame };
        config.matches(frame, ordinal)
    })
}

pub(super) fn wants(frame: u64) -> bool {
    selected(frame).is_some()
}

#[derive(Default)]
pub(super) struct LightTrace {
    directory: Option<&'static Path>,
    frame: u64,
    captured: u32,
    submission: u64,
    scene: Option<SceneTrace>,
}

impl LightTrace {
    pub(super) fn select(&mut self, frame: u64) -> Option<&mut Self> {
        let Some(config) = selected(frame) else {
            self.scene = None;
            self.directory = None;
            return None;
        };
        self.directory = Some(&config.path);
        if self.frame != frame {
            self.frame = frame;
            self.captured = 0;
            self.submission = 0;
            self.scene = config.scene.map(|kind| SceneTrace {
                kind,
                gbuffer: None,
                lighting_started: false,
                lighting_passes: 0,
                mesh: config.facade_mesh.then(FacadeMesh::default),
            });
        }
        self.submission += 1;
        Some(self)
    }

    pub(super) fn encoder_bound(&self) -> usize {
        1 + usize::from(self.scene.is_some())
    }

    pub(super) fn before_render<'a>(
        &mut self,
        backend: &MetalBackend,
        passes: &mut PassBatch<'_, '_>,
        pending: &mut Vec<CaptureReadback>,
        mut encoded: impl Iterator<Item = &'a MetalDrawCmd>,
        pass: &RenderPassDesc,
    ) {
        let Some(scene) = self.scene.as_mut() else {
            return;
        };
        if scene.lighting_started || self.captured >= MAX_PASSES {
            return;
        }
        let Some(lighting) = encoded.find(|draw| tiled_lighting(draw)) else {
            return;
        };
        scene.lighting_started = true;
        scene.lighting_passes += 1;
        let mut capture = Capture { scene: Some(scene.kind), ..Capture::default() };
        capture.describe(format_args!("pre-lighting {} depth={:?} stencil={:?}",
            lighting.pso.primary_shader.hash, pass.depth, pass.stencil));
        let load = sys::WMTLoadAction::WMTLoadActionLoad;
        if scene.kind == Scene::Intersection && let Some(depth) = lighting.depth.as_ref() {
            if pass.depth.as_ref().is_some_and(|depth| depth.load_action == load) {
                capture.scene_regions(depth, "material-depth", false);
            }
            if pass.stencil.as_ref().is_some_and(|stencil| stencil.load_action == load) {
                capture.scene_regions(depth, "material-stencil", true);
            }
        }
        if scene.kind == Scene::Intersection
            && pass.colors.first().and_then(Option::as_ref).is_some_and(|color| color.load_action == load)
            && let Some(target) = lighting.targets.first().and_then(Option::as_ref)
        {
            capture.scene_regions(target, "pre-color", false);
        }
        if let Some(mesh) = &scene.mesh {
            let depth = scene.gbuffer.as_ref().map(|gbuffer| &gbuffer[0]);
            capture.describe(format_args!(
                "facade-mesh pre-lighting eligible_passes={} probe_limit={MAX_MESH_PASSES} retained_depth={:?} last_native_clear={:?}",
                mesh.eligible_passes, depth.map(|d| d.plane(0)), depth.and_then(|d| mesh.last_clear(d)),
            ));
        }
        if let Some(gbuffer) = scene.gbuffer.take() {
            for (target, name) in gbuffer.iter().zip(["scene-depth", "rt0", "rt1", "rt2", "rt3", "rt5"]) {
                capture.scene_regions(target, name, false);
            }
        } else {
            tracing::warn!(frame = self.frame, "Metal local-light trace saw lighting without a stored G-buffer");
        }
        self.readback(backend, passes, pending, capture);
    }

    pub(super) fn compute(
        &mut self,
        backend: &MetalBackend,
        passes: &mut PassBatch<'_, '_>,
        pending: &mut Vec<CaptureReadback>,
        cmds: &[&MetalCmd],
        translated: &[Option<IndirectBatch<'_>>],
    ) {
        if self.scene.as_ref().is_some_and(|scene| scene.kind == Scene::Facade) || self.captured >= MAX_PASSES {
            return;
        }
        let mut capture = Capture::default();
        let mut bindings = Vec::new();
        for (index, cmd) in cmds.iter().enumerate() {
            let stage = match cmd.shader.hash.as_str() {
                "a7eeed0646be1ab7" => "reset-proxy-mask",
                "7c90a988167650a1" => "derive-clusters",
                "28153514665eb0ad" => "reset-material-args",
                "bad01f53f53248e5" => "build-material-list",
                "fea2b7d3f17b504f" => "finish-material-list",
                "11eeb27c2d15980d" => "prescalarize-light-mask",
                "5741294cf872ffb9" | "f11c3ddeaeb7d602" => "shadow-reveal",
                "307e048e4cdd99d4" => "prune-light-mask",
                _ => continue,
            };
            let mut args = None;
            let grid = match &cmd.grid {
                ComputeGrid::Direct(groups) => Some(*groups),
                ComputeGrid::Indirect(source) => {
                    args = Some((source, translated.get(index).and_then(Option::as_ref)));
                    None
                }
            };
            capture.describe(format_args!(
                "compute {index} {stage} {} grid={grid:?} threads={:?}",
                cmd.shader.hash, cmd.pso.threadgroup
            ));
            if let Some((source, batch)) = args {
                if batch.is_none() {
                    capture.describe(format_args!("compute {index} translation unavailable"));
                }
                capture.indirect(index, source, 12, batch, None);
            }
            bindings.push(cmd.deferred_slots.as_slice());
        }
        capture.views(backend, bindings.into_iter().flatten().copied());
        self.readback(backend, passes, pending, capture);
    }

    pub(super) fn render<'a>(
        &mut self,
        backend: &MetalBackend,
        passes: &mut PassBatch<'_, '_>,
        pending: &mut Vec<CaptureReadback>,
        mut draws: impl Iterator<Item = (usize, bool, &'a MetalDrawCmd, Option<&'a IndirectBatch<'a>>)>,
        first_encoded: Option<&MetalDrawCmd>,
        pass: &RenderPassDesc,
    ) {
        if let Some(scene) = self.scene.as_mut() {
            if !scene.lighting_started
                && let Some(gbuffer) = first_encoded.and_then(|draw| stored_gbuffer(draw, pass))
            {
                scene.gbuffer = Some(gbuffer);
            }
            if scene.kind == Scene::Facade {
                if scene.lighting_started && scene.lighting_passes < MAX_FACADE_PASSES
                    && let Some((_, _, draw, _)) = draws.find(|(_, encoded, draw, _)| *encoded && tiled_lighting(draw))
                    && pass.colors.first().and_then(Option::as_ref).is_some_and(|color| stores(color.store_action))
                    && let Some(target) = draw.targets.first().and_then(Option::as_ref)
                {
                    scene.lighting_passes += 1;
                    let mut capture = Capture { scene: Some(scene.kind), ..Capture::default() };
                    capture.describe(format_args!("post-lighting {}", draw.pso.primary_shader.hash));
                    capture.scene_regions(target, "lit-color", false);
                    self.readback(backend, passes, pending, capture);
                }
                return;
            }
        }
        if self.captured >= MAX_PASSES {
            return;
        }
        let mut capture = Capture {
            scene: self.scene.as_ref().map(|scene| scene.kind),
            ..Capture::default()
        };
        let mut bindings = Vec::new();
        for (index, encoded, draw, batch) in draws {
            let primary = draw.pso.primary_shader.hash.as_str();
            let pixel = draw.pso.pixel_shader.as_ref().map(|s| s.hash.as_str());
            let stage = if pixel == Some("5ad3a82b1c3cc63a") {
                "local-light-proxy"
            } else if tiled_lighting(draw) {
                "tiled-lighting"
            } else {
                continue;
            };
            let geometry = draw.pso.geometry;
            if capture.descriptions.len() < MAX_RECORDS {
                let args = match &draw.call {
                    MetalDrawCall::Draw {
                        vertex_start,
                        vertex_count,
                        instance_count,
                        base_instance,
                        ..
                    } => format!(
                        " vertex_start={vertex_start} vertex_count={vertex_count} instance_count={instance_count} base_instance={base_instance}"
                    ),
                    MetalDrawCall::DrawIndexed {
                        index_count,
                        index_buffer_offset,
                        instance_count,
                        base_vertex,
                        base_instance,
                        ..
                    } => format!(
                        " index_count={index_count} index_buffer_offset={index_buffer_offset} instance_count={instance_count} base_vertex={base_vertex} base_instance={base_instance}"
                    ),
                    _ => String::new(),
                };
                capture.describe(format_args!("render {index} {stage} {primary} {pixel:?} encoded={encoded} geometry={geometry:?} extent={}x{} viewport={:?} scissor={:?} stencil_ref={:?}{args}",
                    pass.width, pass.height, draw.raster.viewport, draw.raster.scissor, draw.stencil_ref));
                if capture.scene == Some(Scene::Intersection) && stage == "tiled-lighting" {
                    let roots = tiled_draw_constants(draw);
                    capture.describe(format_args!("render {index} tiled constants {roots:?}"));
                }
            }
            if !encoded {
                continue;
            }
            if stage == "tiled-lighting"
                && let Some(target) = draw.targets.first().and_then(Option::as_ref)
                && pass
                    .colors
                    .first()
                    .and_then(Option::as_ref)
                    .is_some_and(|color| stores(color.store_action))
            {
                capture.light_output(target);
            }
            if let Some(source) = draw.call.indirect_args() {
                let bytes = if matches!(draw.call, MetalDrawCall::DrawIndexedIndirect { .. }
                    | MetalDrawCall::DrawExpandedIndirect { expanded: ExpandedIndirect { indexed: true, .. }, .. })
                {
                    20
                } else {
                    16
                };
                let label = geometry.map(|_| if draw.pso.triangle_list_only { "metal-triangle-attributes" } else { "metal-rectangle" });
                capture.indirect(index, source, bytes, batch, label);
            }
            bindings.push(draw.deferred_slots.as_slice());
        }
        capture.views(backend, bindings.into_iter().flatten().copied());
        self.readback(backend, passes, pending, capture);
    }

    fn readback(
        &mut self,
        backend: &MetalBackend,
        passes: &mut PassBatch<'_, '_>,
        pending: &mut Vec<CaptureReadback>,
        capture: Capture,
    ) {
        if capture.descriptions.is_empty() {
            return;
        }
        self.captured += 1;
        let (frame, pass) = (self.frame, self.captured);
        for description in &capture.descriptions {
            tracing::info!(frame, pass, %description, "Metal local-light pass");
        }
        if capture.copies.is_empty() {
            return;
        }
        if passes.is_batching() && !passes.finish_last() {
            tracing::warn!(frame, pass, "Metal local-light pass could not encode");
            return;
        }
        let Some(order) = memory_order(&backend.device) else {
            tracing::warn!(
                frame,
                pass,
                "Metal local-light readback ordering unavailable"
            );
            return;
        };
        let Ok(readback) = ReadbackBuffer::new(&backend.device, capture.bytes) else {
            tracing::warn!(
                frame,
                pass,
                bytes = capture.bytes,
                "Metal local-light readback allocation failed"
            );
            return;
        };
        // Bindless GPU writes are invisible to Metal's resource tracker. The
        // readback joins earlier encoders and can change the timing of a race.
        order.batch_barrier(passes);
        passes.drain();
        let cb = passes.command_buffer();
        let mark = gpu_profile::mark(cb);
        let mut blit = match cb.blit_encoder() {
            Ok(blit) => blit,
            Err(error) => {
                tracing::warn!(frame, pass, %error, "Metal local-light readback could not open");
                return;
            }
        };
        for copy in &capture.copies {
            match &copy.source {
                Source::Buffer(buffer, offset) => blit.copy_buffer(
                    buffer,
                    *offset,
                    readback.buffer(),
                    copy.offset,
                    copy.bytes as u64,
                ),
                Source::Texture { texture, mip, slice, origin, size, pitch, stencil }
                    if texture.pixel.0 == MtlPixelFormat::Depth32Float_Stencil8 as u32 =>
                {
                    let [x, y, z] = *origin;
                    let [width, height, depth] = *size;
                    let Some(metal_mip) = texture.metal_mip(*mip) else { continue };
                    // SAFETY: the capture and readback retain the source and destination.
                    unsafe {
                        blit.download_plane(sys::wmtcmd_blit_copy_from_texture_to_buffer_withblitoption {
                            type_: sys::WMTBlitCommandType::WMTBlitCommandCopyFromTextureToBufferWithBlitOption,
                            reserved: [0; 3],
                            next: sys::WMTMemoryPointer { ptr: std::ptr::null_mut() },
                            src: texture.texture.handle(),
                            slice: *slice,
                            level: metal_mip as u16,
                            options: if *stencil { sys::WMTBlitOption::WMTBlitOptionStencilFromDepthStencil.0 }
                                else { sys::WMTBlitOption::WMTBlitOptionDepthFromDepthStencil.0 },
                            origin: sys::WMTOrigin { x, y, z },
                            size: sys::WMTSize { width, height, depth },
                            dst: readback.buffer().handle(),
                            offset: copy.offset,
                            bytes_per_row: *pitch,
                            bytes_per_image: 0,
                        });
                    }
                }
                Source::Texture {
                    texture,
                    mip,
                    slice,
                    origin,
                    size,
                    pitch,
                    stencil: _,
                } => {
                    let Some(metal_mip) = texture.metal_mip(*mip) else { continue };
                    blit.copy_from_texture_to_buffer(
                        &texture.texture,
                        *slice,
                        metal_mip,
                        *origin,
                        *size,
                        readback.buffer(),
                        copy.offset,
                        *pitch,
                        *pitch * size[1] as u32,
                    );
                }
            }
        }
        if let Err(error) = blit.try_finish() {
            tracing::warn!(frame, pass, %error, "Metal local-light readback could not encode");
            return;
        }
        gpu_profile::note_copy(cb, mark, EncoderClass::Copy, || capture.bytes as u64);
        pending.push(CaptureReadback::Light(Readback {
            directory: self.directory.expect("selected light trace"),
            frame,
            pass,
            buffer: readback,
            copies: capture.copies,
        }));
    }
}

struct SceneTrace {
    kind: Scene,
    gbuffer: Option<[MetalTargetRef; 6]>,
    lighting_started: bool,
    lighting_passes: u32,
    mesh: Option<FacadeMesh>,
}

#[derive(Default)]
struct FacadeMesh {
    eligible_passes: u32,
    clears: VecDeque<DepthClear>,
}

#[derive(Debug)]
struct DepthClear {
    plane: super::Plane,
    submission: u64,
    op: usize,
    value: f32,
    store: sys::WMTStoreAction,
}

impl FacadeMesh {
    fn last_clear(&self, depth: &MetalTargetRef) -> Option<&DepthClear> {
        self.clears.iter().rev().find(|clear| clear.plane == depth.plane(0))
    }
}

pub(super) struct MeshPass<'a> {
    pub(super) id: u32,
    pub(super) desc: &'a RenderPassDesc,
    pub(super) depth: &'a MetalTargetRef,
    pub(super) start: usize,
    pub(super) planned: &'a [&'a MetalOp],
    pub(super) prepared: usize,
    pub(super) mesh_commands: &'a MeshCommands,
    pub(super) translated: &'a [Option<IndirectBatch<'a>>],
    pub(super) staged: &'a [StagedDraw],
    pub(super) staging: Option<&'a Buffer>,
}

#[derive(Default)]
pub(super) struct MeshCommands {
    prepared: usize,
    sampled: Vec<(usize, usize)>,
}

impl MeshCommands {
    pub(super) fn record(&mut self, index: usize, commands: usize) {
        self.prepared += 1;
        if self.sampled.len() < MAX_MESH_DRAWS {
            self.sampled.push((index, commands));
        }
    }
}

impl LightTrace {
    pub(super) fn depth_clear(&mut self, target: &MetalTargetRef, pass: &RenderPassDesc, op: usize) {
        let Some(mesh) = self.scene.as_mut().filter(|s| !s.lighting_started).and_then(|s| s.mesh.as_mut()) else {
            return;
        };
        let Some(depth) = pass.depth.filter(|d| d.load_action == sys::WMTLoadAction::WMTLoadActionClear) else {
            return;
        };
        let plane = target.plane(0);
        if let Some(index) = mesh.clears.iter().position(|clear| clear.plane == plane) {
            mesh.clears.remove(index);
        } else if mesh.clears.len() == MAX_DEPTH_CLEARS {
            mesh.clears.pop_front();
        }
        mesh.clears.push_back(DepthClear {
            plane, submission: self.submission, op, value: depth.clear_depth, store: depth.store_action,
        });
    }

    pub(super) fn mesh_candidate(&mut self, first: &MetalDrawCmd, pass: &RenderPassDesc, ops: &[&MetalOp]) -> Option<u32> {
        let mesh = self.scene.as_mut().filter(|s| !s.lighting_started)?.mesh.as_mut()?;
        gbuffer_targets(first, pass)?;
        if !ops.iter().any(|op| matches!(op, MetalOp::Draw(draw) if draw.pso.mesh)) {
            return None;
        }
        mesh.eligible_passes += 1;
        (mesh.eligible_passes <= MAX_MESH_PASSES).then_some(mesh.eligible_passes)
    }

    pub(super) fn mesh_before(
        &mut self,
        backend: &MetalBackend,
        passes: &mut PassBatch<'_, '_>,
        pending: &mut Vec<CaptureReadback>,
        batch: MeshPass<'_>,
    ) {
        let MeshPass { id, depth, .. } = batch;
        let mesh = self.scene.as_ref().and_then(|s| s.mesh.as_ref()).expect("selected mesh pass");
        let planned_mesh = batch.planned.iter().filter(|op| matches!(op, MetalOp::Draw(draw) if draw.pso.mesh)).count();
        let mut capture = Capture { scene: Some(Scene::Facade), ..Capture::default() };
        let desc = batch.desc.depth.expect("selected G-buffer depth attachment");
        capture.describe(format_args!(
            "facade-mesh {id} before submission={} first_op={} extent={}x{} depth={:?} load={:?} store={:?} clear={:?} last_native_clear={:?} planned={} planned_mesh={planned_mesh} prepared={} prepared_mesh={} sampled_mesh={} pavement=unknown",
            self.submission, batch.start, batch.desc.width, batch.desc.height, depth.plane(0),
            desc.load_action, desc.store_action,
            (desc.load_action == sys::WMTLoadAction::WMTLoadActionClear).then_some(desc.clear_depth),
            mesh.last_clear(depth), batch.planned.len(), batch.prepared, batch.mesh_commands.prepared,
            planned_mesh.min(MAX_MESH_DRAWS),
        ));
        if desc.load_action == sys::WMTLoadAction::WMTLoadActionLoad {
            capture.scene_regions(depth, "mesh-depth-before", false);
        }
        let mut prepared = batch.mesh_commands.sampled.iter().peekable();
        let mesh_draws = batch.planned.iter().enumerate().filter_map(|(index, op)| {
            let MetalOp::Draw(draw) = op else { unreachable!() };
            draw.pso.mesh.then_some((index, draw))
        });
        let [wall, road] = facade_regions(batch.desc.width, batch.desc.height);
        for (index, draw) in mesh_draws.take(MAX_MESH_DRAWS) {
            let op = batch.start + index;
            let commands = prepared.next_if(|&&(op, _)| op == index).map(|&(_, count)| count);
            let (viewport, scissor) = super::metal_render_map::raster_bounds(
                batch.desc.width, batch.desc.height, draw.raster.viewport, draw.raster.scissor,
            );
            let target = |(_, origin, size)| raster_intersects(viewport, scissor, origin, size);
            let primary = &draw.pso.primary_shader.hash;
            let pixel = draw.pso.pixel_shader.as_ref().map(|shader| &shader.hash);
            let staged = &batch.staged[index];
            capture.describe(format_args!(
                "facade-mesh {id} op={op} prepared_commands={commands:?} mesh={primary} pixel={pixel:?} mesh_tg={:?} raster={:?} viewport={viewport:?} scissor={scissor:?} depth_compare={} depth_write={} stencil_ref={:?} road_bounds={} wall_bounds={} primary_top={:?}/{} pixel_top={:?}/{}",
                draw.pso.mesh_tg, draw.pso.raster, draw.pso.depth_compare, draw.pso.depth_write, draw.stencil_ref,
                target(road), target(wall), staged.primary_off, draw.primary_top.len(), staged.pixel_off, draw.pixel_top.len(),
            ));
            match &draw.call {
                MetalDrawCall::DrawMesh { grid } => capture.describe(format_args!("facade-mesh {id} op={op} direct_grid={grid:?}")),
                MetalDrawCall::DrawMeshIndirect { args } => {
                    capture.mesh_indirect(op, args, batch.translated.get(index).and_then(Option::as_ref));
                }
                _ => capture.describe(format_args!("facade-mesh {id} op={op} unexpected mesh call")),
            }
            for &(stage, offset, bytes) in &[
                ("mesh", staged.primary_off, draw.primary_top.len()),
                ("fragment", staged.pixel_off, draw.pixel_top.len()),
            ] {
                if commands.is_some() && let (Some(buffer), Some(offset)) = (batch.staging, offset) {
                    capture.buffer(buffer, offset, bytes.min(MAX_MESH_TOP_BYTES) as u64, format!("mesh-{op}-{stage}-top"));
                }
            }
            capture.mesh_bindings(backend, op, draw);
        }
        self.readback(backend, passes, pending, capture);
    }

    pub(super) fn mesh_after(
        &mut self,
        backend: &MetalBackend,
        passes: &mut PassBatch<'_, '_>,
        pending: &mut Vec<CaptureReadback>,
        id: u32,
        target: &MetalTargetRef,
        pass: &RenderPassDesc,
        encoded: bool,
    ) {
        let mut capture = Capture { scene: Some(Scene::Facade), ..Capture::default() };
        capture.describe(format_args!("facade-mesh {id} after submission={} encoded_pass={encoded}", self.submission));
        if encoded && pass.depth.is_some_and(|d| stores(d.store_action)) {
            capture.scene_regions(target, "mesh-depth-after", false);
        }
        self.readback(backend, passes, pending, capture);
    }
}

fn raster_intersects(viewport: [f64; 6], scissor: [u64; 4], origin: [u64; 3], size: [u64; 3]) -> bool {
    (0..2).all(|axis| {
        if !viewport[axis].is_finite() || !viewport[axis + 2].is_finite() {
            return false;
        }
        let min = viewport[axis].max(scissor[axis] as f64).max(origin[axis] as f64);
        let max = (viewport[axis] + viewport[axis + 2])
            .min((scissor[axis] + scissor[axis + 2]) as f64)
            .min((origin[axis] + size[axis]) as f64);
        min < max
    })
}

fn tiled_lighting(draw: &MetalDrawCmd) -> bool {
    matches!(
        draw.pso.primary_shader.hash.as_str(),
        "1d2c970773ce2183" | "72c739b61097456d" | "1d7b30217b395cd8" | "25ebc92075b62822"
    )
}

fn tiled_draw_constants(draw: &MetalDrawCmd) -> [Option<u32>; 2] {
    use victory_metal::ir::ResourceType;
    use victory_shader::{emit::USER_DATA_SPACE, native::RootType};
    let host = &draw.pso.primary_translation.host;
    let location = draw.pso.primary_top.layout.iter().find(|l| {
        l.kind == ResourceType::Constant && l.space == USER_DATA_SPACE && l.slot == 0
    });
    [0, 1].map(|dword| {
        let word = host.user_data.iter().find(|u| u.root == RootType::Constants && u.slot == 2 && u.dword == dword)?;
        let layout = location?;
        let offset = layout.offset as usize + word.index as usize * 4;
        Some(u32::from_le_bytes(draw.primary_top.get(offset..offset + 4)?.try_into().ok()?))
    })
}

fn stores(action: sys::WMTStoreAction) -> bool {
    use sys::WMTStoreAction as Store;
    matches!(action, Store::WMTStoreActionStore | Store::WMTStoreActionStoreAndMultisampleResolve)
}

fn gbuffer_targets<'a>(
    draw: &'a MetalDrawCmd,
    pass: &RenderPassDesc,
) -> Option<(&'a MetalTargetRef, [&'a MetalTargetRef; 6])> {
    use MtlPixelFormat::{Depth32Float_Stencil8, RG16Float, RGBA8Unorm, RGBA8Unorm_sRGB};
    let [Some(rt0), Some(rt1), Some(rt2), Some(rt3), Some(motion), Some(rt5)] =
        draw.targets.get(..6)? else { return None };
    let depth = draw.depth.as_ref()?;
    let targets = [rt0, rt1, rt2, rt3, motion, rt5];
    let formats = [RGBA8Unorm_sRGB, RGBA8Unorm, RGBA8Unorm, RGBA8Unorm, RG16Float, RGBA8Unorm];
    let extent = (pass.width, pass.height, 1);
    if pass.colors.iter().flatten().count() != formats.len()
        || depth.texture.pixel.0 != Depth32Float_Stencil8 as u32
        || depth.raster_extent() != extent
        || !targets.iter().zip(formats).all(|(target, format)| {
            target.texture.pixel.0 == format as u32 && target.raster_extent() == extent
        })
    {
        return None;
    }
    Some((depth, targets))
}

fn stored_gbuffer(draw: &MetalDrawCmd, pass: &RenderPassDesc) -> Option<[MetalTargetRef; 6]> {
    let (depth, [rt0, rt1, rt2, rt3, _, rt5]) = gbuffer_targets(draw, pass)?;
    if !stores(pass.depth.as_ref()?.store_action)
        || [0, 1, 2, 3, 5].iter().any(|&slot| {
            !pass.colors[slot].as_ref().is_some_and(|color| stores(color.store_action))
        })
    {
        return None;
    }
    Some([depth, rt0, rt1, rt2, rt3, rt5].map(Clone::clone))
}

fn facade_regions(width: u32, height: u32) -> [(&'static str, [u64; 3], [u64; 3]); 2] {
    let w = u64::from(width);
    let h = u64::from(height);
    let wall = (19 * w / 32, 3 * h / 16);
    let road = (4 * w / 32, 10 * h / 16);
    [
        ("wall", [wall.0, wall.1, 0], [(6 * w / 32).min(320), (4 * h / 16).min(240), 1]),
        ("road", [road.0, road.1, 0], [(w / 32).min(64), (h / 16).min(64), 1]),
    ]
}

fn intersection_region(width: u32, height: u32) -> ([u64; 3], [u64; 3]) {
    let (w, h) = (u64::from(width), u64::from(height));
    let (x, y) = (w / 4, 29 * h / 60);
    ([x, y, 0], [(3 * w / 8).min(640), (h / 10).min(88), 1])
}

#[derive(Default)]
struct Capture {
    descriptions: Vec<String>,
    copies: Vec<Copy>,
    scene: Option<Scene>,
    output: bool,
    records: usize,
    bytes: usize,
}

impl Capture {
    fn describe(&mut self, text: std::fmt::Arguments<'_>) {
        self.descriptions.push(text.to_string());
    }

    fn mesh_indirect(&mut self, op: usize, args: &MetalIndirectArgs, batch: Option<&IndirectBatch<'_>>) {
        let sampled = (args.max_count as usize).min(MAX_MESH_ARGS);
        let gpu = args.buffer.gpu_address + args.offset;
        let count_gpu = args.count.as_ref().map(|(buffer, offset)| buffer.gpu_address + offset);
        self.describe(format_args!(
            "facade-mesh op={op} indirect gpu={gpu:#x} stride={} max_count={} count_gpu={count_gpu:x?} translated={} sampled={sampled}",
            args.stride, args.max_count, batch.is_some(),
        ));
        if let Some((buffer, offset)) = &args.count {
            self.buffer(buffer, *offset, 4, format!("mesh-{op}-count"));
        }
        // DispatchMesh has three dwords at both the title and Metal draw addresses.
        for record in 0..sampled {
            let offset = args.offset + record as u64 * u64::from(args.stride);
            self.buffer(&args.buffer, offset, 12, format!("mesh-{op}-{record}-title"));
        }
        if let Some(batch) = batch {
            for (record, metal) in batch.records().take(sampled).enumerate() {
                let gpu = metal.buffer.gpu_address + metal.args_offset;
                self.buffer(metal.buffer, metal.args_offset, 12, format!("mesh-{op}-{record}-metal gpu={gpu:#x}"));
            }
        }
    }

    fn mesh_bindings(&mut self, backend: &MetalBackend, op: usize, draw: &MetalDrawCmd) {
        let slots = draw.heap_slots.as_ref().map(Vec::len);
        self.describe(format_args!(
            "facade-mesh op={op} bindings primary_roots={} deferred_slots={} exact_heap_slots={slots:?} title_mapping_generation={}",
            draw.primary_guest_roots.len(), draw.deferred_slots.len(),
            crate::backend::title_memory::title_memory_generation(),
        ));
        if !draw.primary_guest_roots.is_empty() {
            let chunks = backend.chunks();
            for root in draw.primary_guest_roots.iter().take(MAX_MESH_BINDINGS) {
                let (va, bytes, at, table, buffer) = root.trace_binding();
                let bound = if table {
                    draw.primary_tables.iter().find_map(|(offset, entry)| (*offset == at).then_some(entry.gpu_va))
                } else {
                    let at = at as usize;
                    draw.primary_top.get(at..at + 8)
                        .and_then(|bytes| Some(u64::from_le_bytes(bytes.try_into().ok()?)))
                };
                self.describe(format_args!(
                    "facade-mesh op={op} root va={va:#x} bytes={bytes:#x} top_offset={at} table={table} bound_gpu={bound:x?} wrapper_gpu={:#x} span_live={} wrapper_resident={}",
                    buffer.gpu_address, buffer.span_live(), chunks.is_resident(buffer),
                ));
            }
        }
        for &slot in draw.deferred_slots.iter().take(MAX_MESH_BINDINGS) {
            let entry = backend.trace_descriptor(slot)
                .map(|entry| [entry.gpu_va, entry.texture_view_id, entry.metadata]);
            self.describe(format_args!("facade-mesh op={op} deferred_slot={slot:?} entry={entry:x?}"));
        }
    }

    fn views(&mut self, backend: &MetalBackend, slots: impl Iterator<Item = DeferredSlot>) {
        let mut seen = HashSet::new();
        let mut views: Vec<_> = slots
            .filter(|slot| seen.insert(*slot))
            .take(MAX_VIEWS)
            .filter_map(|slot| Some((slot, crate::descriptor::view(slot.handle)?)))
            .collect();
        views
            .sort_by_key(|(_, view)| !matches!(view, View::Unordered(..) | View::Placed(true, ..)));
        for (slot, view) in views {
            let (access, resource) = match &view {
                View::Constant(..) => ("cbv", None),
                View::Shader(key, _) => ("srv", Some(*key)),
                View::Unordered(key, ..) => ("uav", Some(*key)),
                View::Placed(uav, _, _) => (if *uav { "uav" } else { "srv" }, None),
                _ => continue,
            };
            let Some(entry) = backend.trace_descriptor(slot) else {
                continue;
            };
            let mut window = None;
            if !matches!(&view, View::Placed(_, _, desc) if desc[1] != 1)
                && let Err(metal_heap::Missing::Typed { va, bytes, .. }) =
                    metal_heap::entry(&view, &mut |va, bytes| {
                        window = Some((va, bytes));
                        va
                    })
            {
                window = Some((va, bytes));
            }
            let index = slot.twin.unwrap_or(slot.index);
            let gpu = entry.gpu_va;
            let id = entry.texture_view_id;
            self.describe(format_args!("binding {access} slot={index} handle={:#x} resource={resource:x?} gpu={gpu:#x} id={id:#x} window={window:x?}", slot.handle));
            if let Some((va, bytes)) = window {
                let limit = if matches!(view, View::Constant(..)) {
                    MAX_CBV_BYTES
                } else {
                    MAX_VIEW_BYTES
                };
                let len = bytes.min(limit).min(entry.metadata & 0xffff_ffff) & !3;
                if len != 0
                    && let Some((buffer, offset)) = backend.title_window_now(va, len)
                    && buffer.gpu_address.checked_add(offset) == Some(gpu)
                {
                    self.push(
                        Source::Buffer(buffer, offset),
                        len as usize,
                        format!("{access}-slot{index}-va{va:x}"),
                    );
                }
            } else if id != 0 {
                self.small_texture(backend, view, id, index, access);
            }
        }
    }

    fn small_texture(
        &mut self,
        backend: &MetalBackend,
        view: View,
        id: u64,
        index: u32,
        access: &str,
    ) {
        let (key, words, uav) = match view {
            View::Shader(key, words) => (key, words, false),
            View::Unordered(key, _, words) => (key, words, true),
            View::Placed(uav, desc, words) => {
                let Some(key) = crate::resource::existing_placed_texture(
                    metal_views::placed_address(&words),
                    &desc,
                ) else {
                    return;
                };
                (key as usize, Some(words[..10].try_into().unwrap()), uav)
            }
            _ => return,
        };
        // 2D and 3D views have their mip at the same offset.
        if words.is_some_and(|w| !matches!(w[1], 4 | 8)) {
            return;
        }
        let mip = words.map_or(0, |w| if uav { w[2] } else { w[4] });
        let texture = backend
            .textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned()
            .flatten();
        let Some(texture) = texture else {
            return;
        };
        if !matches!(texture.desc.dimension, 3 | 4) || texture.slices != 1 || mip >= texture.mips {
            return;
        }
        let (w, h) = (
            (texture.desc.width >> mip).max(1),
            u64::from((texture.desc.height >> mip).max(1)),
        );
        if w > 256 || h > 128 {
            return;
        }
        if texture.texture.gpu_resource_id() != id
            && !backend
                .views
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .values(texture.texture.handle())
                .any(|(_, view_id)| *view_id == id)
        {
            return;
        }
        let depth = (texture.texture.depth() >> mip).max(1);
        let z = if uav && texture.desc.dimension == 4 {
            words.map_or(0, |w| u64::from(w[3]))
        } else {
            0
        };
        let depth = depth.saturating_sub(z).min(16);
        self.texture(
            texture,
            (mip, 0),
            [0, 0, z],
            [w, h, depth],
            format!("{access}-slot{index}-res{key:x}"),
            false,
        );
    }

    fn indirect(
        &mut self,
        index: usize,
        args: &MetalIndirectArgs,
        bytes: u64,
        batch: Option<&IndirectBatch<'_>>,
        geometry_label: Option<&str>,
    ) {
        if self.records == MAX_RECORDS {
            return;
        }
        if batch.is_none() && args.count.is_none() && args.max_count == 1 {
            self.buffer(
                &args.buffer,
                args.offset,
                bytes,
                format!(
                    "indirect-{index}-title gpu={:#x}",
                    args.buffer.gpu_address + args.offset,
                ),
            );
            self.records += 1;
            return;
        }
        let Some(batch) = batch else {
            return;
        };
        if let Some((buffer, offset)) = &args.count {
            self.buffer(buffer, *offset, 4, format!("indirect-{index}-count"));
        }
        for (record, metal) in batch.records().enumerate().take(MAX_RECORDS - self.records) {
            let offset = args.offset + record as u64 * u64::from(args.stride);
            self.buffer(
                &args.buffer,
                offset,
                bytes,
                format!(
                    "indirect-{index}-{record}-title gpu={:#x}",
                    args.buffer.gpu_address + offset,
                ),
            );
            // The rectangle draw binds the translated arguments and draw info,
            // then dispatches the object grid from the end of the same record.
            let (translated_bytes, label) = if let Some(label) = geometry_label {
                (metal.grid_offset - metal.args_offset + 12, label)
            } else {
                (bytes, "metal")
            };
            self.buffer(
                metal.buffer,
                metal.args_offset,
                translated_bytes,
                format!("indirect-{index}-{record}-{label}"),
            );
            self.records += 1;
        }
    }

    fn light_output(&mut self, target: &MetalTargetRef) {
        if self.output {
            return;
        }
        self.output = true;
        if self.scene == Some(Scene::Intersection) {
            self.scene_regions(target, "light-output", false);
            return;
        }
        let (width, height, _) = target.raster_extent();
        let (x, y) = (u64::from(width / 2), u64::from(height / 2));
        self.texture(
            target.texture.clone(),
            (target.level.into(), target.slice.into()),
            [x, y, 0],
            [x.min(512), y.min(352), 1],
            "light-output".into(),
            false,
        );
    }

    fn scene_regions(&mut self, target: &MetalTargetRef, name: &str, stencil: bool) {
        let (width, height, _) = target.raster_extent();
        let intersection = self.scene == Some(Scene::Intersection);
        let mut region = |label, origin, size| {
            self.texture(
                target.texture.clone(),
                (target.level.into(), target.slice.into()),
                origin,
                size,
                format!("{name}-{label} resource={:#x} extent={width}x{height}", target.resource),
                stencil,
            );
        };
        if intersection {
            let (origin, size) = intersection_region(width, height);
            region("road", origin, size);
        } else {
            for (label, origin, size) in facade_regions(width, height) {
                region(label, origin, size);
            }
        }
    }

    fn texture(
        &mut self,
        texture: std::sync::Arc<MetalTexture>,
        (mip, slice): (u32, u32),
        origin: [u64; 3],
        size: [u64; 3],
        name: String,
        stencil: bool,
    ) {
        use MtlPixelFormat::*;
        if texture.desc.sample_count != 1 || size.contains(&0) {
            return;
        }
        let format = texture.pixel.0;
        if stencil && format != Depth32Float_Stencil8 as u32 {
            return;
        }
        let pixel_bytes = if stencil || [R8Unorm, R8Uint].iter().any(|f| *f as u32 == format) {
            1
        } else if [R16Unorm, R16Uint, R16Float]
            .iter()
            .any(|f| *f as u32 == format)
        {
            2
        } else if (self.scene.is_some() && [RGBA8Unorm_sRGB, Depth32Float_Stencil8].iter().any(|f| *f as u32 == format))
            || [R32Uint, R32Float, RG16Float, RGBA8Unorm]
            .iter()
            .any(|f| *f as u32 == format)
        {
            4
        } else if [RG32Uint, RG32Float, RGBA16Uint, RGBA16Float]
            .iter()
            .any(|f| *f as u32 == format)
        {
            8
        } else if [RGBA32Uint, RGBA32Float]
            .iter()
            .any(|f| *f as u32 == format)
        {
            16
        } else {
            return;
        };
        let pitch = (size[0] as u32 * pixel_bytes).next_multiple_of(256);
        let bytes = pitch as usize * size[1] as usize * size[2] as usize;
        let name = format!(
            "{name} mip={mip} slice={slice} origin={origin:?} size={size:?} pitch={pitch} mtl_format={format}"
        );
        self.push(
            Source::Texture {
                texture,
                mip,
                slice,
                origin,
                size,
                pitch,
                stencil,
            },
            bytes,
            name,
        );
    }

    fn buffer(&mut self, buffer: &Buffer, offset: u64, bytes: u64, name: String) {
        if offset.is_multiple_of(4)
            && offset
                .checked_add(bytes)
                .is_some_and(|end| end <= buffer.len)
        {
            self.push(Source::Buffer(buffer.clone(), offset), bytes as usize, name);
        }
    }

    fn push(&mut self, source: Source, bytes: usize, name: String) {
        let offset = self.bytes.next_multiple_of(256);
        if offset + bytes > MAX_BYTES {
            return;
        }
        self.bytes = offset + bytes;
        self.copies.push(Copy {
            source,
            name,
            offset: offset as u64,
            bytes,
        });
    }
}

enum Source {
    Buffer(Buffer, u64),
    Texture {
        texture: std::sync::Arc<MetalTexture>,
        mip: u32,
        slice: u32,
        origin: [u64; 3],
        size: [u64; 3],
        pitch: u32,
        stencil: bool,
    },
}

struct Copy {
    source: Source,
    name: String,
    offset: u64,
    bytes: usize,
}

pub(super) struct Readback {
    directory: &'static Path,
    frame: u64,
    pass: u32,
    buffer: ReadbackBuffer,
    copies: Vec<Copy>,
}

impl Readback {
    /// # Safety
    /// The command buffer containing these copies completed successfully.
    pub(super) unsafe fn publish(&self) {
        let dir = self.directory;
        let stem = format!("frame-{:05}-pass-{:02}", self.frame, self.pass);
        // SAFETY: required by the caller and the GPU has no later writes to this buffer.
        let bytes = unsafe { self.buffer.bytes() };
        let result = write_new(&dir.join(format!("{stem}.bin")), bytes).and_then(|()| {
            let mut index = String::new();
            use std::fmt::Write;
            for copy in &self.copies {
                let _ = writeln!(index, "{} {} {}", copy.offset, copy.bytes, copy.name);
            }
            write_new(&dir.join(format!("{stem}.txt")), index.as_bytes())
        });
        match result {
            Ok(()) => {
                tracing::info!(frame = self.frame, pass = self.pass, %stem, bytes = bytes.len(), "Metal local-light readback saved")
            }
            Err(error) => {
                tracing::warn!(frame = self.frame, pass = self.pass, %error, "Metal local-light readback write failed")
            }
        }
    }
}

fn write_new(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    std::fs::File::create_new(path)?.write_all(bytes)
}

#[cfg(test)]
#[test]
fn facade_regions_include_landmarks_and_fit_all_six_readbacks() {
    let [(_, wall, wall_size), (_, road, road_size)] = facade_regions(1706, 960);
    assert_eq!((wall, wall_size), ([1012, 180, 0], [319, 240, 1]));
    assert_eq!((road, road_size), ([213, 600, 0], [53, 60, 1]));
    for (width, height) in [(1706, 960), (2560, 1440), (7680, 4320)] {
        let mut bytes = 0;
        for (_, [x, y, _], [w, h, _]) in facade_regions(width, height) {
            assert!(x + w <= u64::from(width) && y + h <= u64::from(height));
            bytes += (4 * w).next_multiple_of(256) * h;
        }
        assert!(6 * bytes <= MAX_BYTES as u64);
    }
}

#[cfg(test)]
#[test]
fn intersection_crop_contains_band_edges_and_fits_all_planes() {
    let ([x, y, _], [w, h, _]) = intersection_region(1706, 960);
    for [edge_x, edge_y] in [[448, 480], [512, 544], [1024, 512]] {
        assert!(x < edge_x && edge_x < x + w && y < edge_y && edge_y < y + h);
    }
    let bytes: u64 = [4, 1, 8, 4, 4, 4, 4, 4, 4].into_iter()
        .map(|texel_bytes| (w * texel_bytes).next_multiple_of(256) * h)
        .sum();
    assert!(bytes <= MAX_BYTES as u64);
}

#[cfg(test)]
#[test]
fn joint_light_windows_do_not_claim_the_same_present() {
    let facade = parse_frames("7-22").unwrap();
    let intersection = parse_frames("79-80").unwrap();
    assert!(disjoint(&facade, &intersection) && disjoint(&intersection, &facade));
    assert!(!disjoint(&facade, &(22..=23)));
    assert!(!disjoint(&facade, &(8..=9)));
    let windows = [("facade", facade), ("intersection", intersection)].map(|(name, frames)| Config {
        frames, relative_3d: true, scene: None, facade_mesh: false, first_selected: Default::default(), path: name.into(),
    });
    let output = |frame, ordinal| windows.iter().find(|w| w.matches(frame, ordinal)).map(|w| w.path.as_path());
    let pending_facade = output(5407, 7);
    assert_eq!(output(5423, 22), None, "bounded when the 3D ordinal stalls");
    assert_eq!(output(5479, 79), Some(Path::new("intersection")));
    assert_eq!(pending_facade, Some(Path::new("facade")));
}

#[cfg(test)]
#[test]
fn facade_raster_bounds_distinguish_road_and_wall() {
    let [(_, wall, wall_size), (_, road, road_size)] = facade_regions(1706, 960);
    let viewport = [0., 0., 1706., 960., 0., 1.];
    let road_scissor = [213, 600, 53, 60];
    assert!(raster_intersects(viewport, road_scissor, road, road_size));
    assert!(!raster_intersects(viewport, road_scissor, wall, wall_size));
    assert!(!raster_intersects(viewport, [0, 600, 213, 60], road, road_size));
    assert!(!raster_intersects([0., 0., 1706., 600., 0., 1.], road_scissor, road, road_size));
}
