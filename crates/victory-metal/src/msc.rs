//! Translated shaders (PC DXIL from victory-shader) to Metal pipelines,
//! through Apple's Metal Shader Converter on the unix side
//! (`native/victorymetal/src/msc.h`).
//!
//! The root signature is the one victory builds per pipeline
//! (`victory-gpu/src/pipeline/host.rs`): 32-bit constants for user data and
//! root CBV/SRV/UAV descriptors, both heaps directly indexed. MSC turns it
//! into the top-level argument buffer layout (bind point 2); the view heap
//! goes at bind point 0 and the sampler heap at 1 (metal_irconverter_runtime.h).

#[cfg(windows)]
use core::ffi::c_void;
#[cfg(windows)]
use std::ffi::CString;
#[cfg(windows)]
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[cfg(windows)]
use crate::{ComputePipeline, Device, Error, Object, Pool, Result, error_text, sys};

mod geometry;
mod options;

/// Identifies the converter, the bridge code that configures it and the
/// effective `VICTORY_MSC_*` options it is given ([`options`]: unset, empty,
/// `default` and the canonical spelling of a default hash alike).
pub fn converter_fingerprint() -> &'static blake3::Hash {
    static FINGERPRINT: std::sync::OnceLock<blake3::Hash> = std::sync::OnceLock::new();
    FINGERPRINT.get_or_init(|| fingerprint_with(run_options()))
}

/// The run's effective converter options, read once.
fn run_options() -> &'static options::ConverterOptions {
    static OPTIONS: std::sync::OnceLock<options::ConverterOptions> = std::sync::OnceLock::new();
    OPTIONS.get_or_init(|| options::ConverterOptions::read(|name| std::env::var(name).ok()))
}

/// Whether the converter bounds-checks buffer views (`IRCompatibilityFlagBoundsCheck`
/// in the effective `VICTORY_MSC_COMPAT_FLAGS`, [`options`]): a load past a
/// shortened view or through a null descriptor reads 0. Without it such a
/// load reads whatever memory follows the view.
pub fn bounds_checked() -> bool {
    static CHECKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CHECKED.get_or_init(|| options::ConverterOptions::read(|name| std::env::var(name).ok()).bounds_checked())
}

/// The run's effective compatibility flags (`VICTORY_MSC_COMPAT_FLAGS`, [`options`]).
pub fn run_compat_flags() -> u32 {
    run_options().compat_flags()
}

/// [`converter_fingerprint`] of a conversion whose compatibility flags are `compat`
/// ([`convert_with_compat`]): the run's own fingerprint when `compat` is `None` or the
/// flags the run's options already give.
pub fn converter_fingerprint_for(compat: Option<u32>) -> blake3::Hash {
    let options = run_options();
    match compat {
        Some(flags) if flags != options.compat_flags() => fingerprint_with(&options.with_compat_flags(flags)),
        _ => *converter_fingerprint(),
    }
}

/// A `VICTORY_MSC_COMPAT_FLAGS` value as the converter reads it (`bounds`, `none`, `0x…`
/// within the known flags); `None` for one it refuses (unset, empty and `default` too).
pub fn compat_flags_of(value: &str) -> Option<u32> {
    options::compat_flags(value)
}

fn fingerprint_with(options: &options::ConverterOptions) -> blake3::Hash {
    let mut hash = blake3::Hasher::new();
    hash.update(b"msc-4.0.3\0");
    hash.update(include_bytes!("../../../native/victorymetal/src/unix/msc_unix.c"));
    hash.update(include_bytes!("../../../native/victorymetal/src/msc.h"));
    options.hash_into(&mut hash);
    hash.finalize()
}
pub mod geometry_cache;
pub use geometry::{GeometryConfig, GeometryDraw, VERTEX_TABLE_SLOTS, VertexBufferEntry, vertex_table_bytes};

#[cfg(windows)]
static GEOMETRY_COMPILE_CALLS: AtomicU64 = AtomicU64::new(0);

#[cfg(windows)]
pub fn geometry_compile_calls() -> u64 {
    GEOMETRY_COMPILE_CALLS.load(Relaxed)
}

/// Bind points MSC's shaders read (metal_irconverter_runtime.h).
pub const DESCRIPTOR_HEAP_BIND_POINT: u8 = 0;
pub const SAMPLER_HEAP_BIND_POINT: u8 = 1;
pub const ARGUMENT_BUFFER_BIND_POINT: u8 = 2;
pub const DRAW_ARGS_BIND_POINT: u8 = 4;
pub const UNIFORMS_BIND_POINT: u8 = 5;
pub const VERTEX_BUFFER_BIND_POINT: u8 = 6;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputePipelineHints {
    pub tgsize_is_multiple_of_sgwidth: bool,
    pub immutable_buffers: u32,
    /// `maxTotalThreadsPerThreadgroup`, `0` for Metal's default (the device
    /// limit, 1024 on Apple silicon). See [`threadgroup_cap`].
    pub max_total_threads: u32,
}

impl ComputePipelineHints {
    pub fn for_title(threadgroup: [u32; 3], enabled: bool) -> Self {
        if !enabled {
            return Self::default();
        }
        Self {
            tgsize_is_multiple_of_sgwidth: threadgroup_is_multiple_of_sgwidth(threadgroup),
            // The top-level arguments are CPU-staged in the submission ring
            // or copied with setBytes. Guest shaders cannot address that
            // storage for writes. The descriptor heaps are left mutable.
            immutable_buffers: 1 << ARGUMENT_BUFFER_BIND_POINT,
            max_total_threads: 0,
        }
    }

    /// These hints with `maxTotalThreadsPerThreadgroup` set to
    /// [`threadgroup_cap`] of `threadgroup` when `cap` is on
    /// (`VICTORY_METAL_PSO_TG_CAP`); off, `self` unchanged.
    pub fn with_threadgroup_cap(self, threadgroup: [u32; 3], cap: bool) -> Self {
        Self { max_total_threads: if cap { threadgroup_cap(threadgroup) } else { 0 }, ..self }
    }
}

/// The largest threadgroup a compute pipeline that every dispatch runs with
/// `threadgroup` threads per group may be told it gets, or `0` (no hint).
///
/// Metal compiles a compute function for the descriptor's
/// `maxTotalThreadsPerThreadgroup` (default: the device limit, 1024) and
/// fits its registers to that many threads at once; telling it the real
/// size lets it keep more of a big program's values in registers instead of
/// spilling them. The hint is the exact product of the dimensions, so a
/// dispatch with `threadgroup` never exceeds it (the backend binds each
/// pipeline with the threadgroup it was made for). Only whole SIMD groups up
/// to 1024 threads get one: a zero, overflowing or ragged size is left to
/// Metal's default (`scripts/formal/pso_tg_cap/check.py`).
pub fn threadgroup_cap(threadgroup: [u32; 3]) -> u32 {
    match threadgroup.into_iter().map(u64::from).try_fold(1u64, u64::checked_mul) {
        Some(total) if total > 0 && total <= 1024 && total.is_multiple_of(32) => total as u32,
        _ => 0,
    }
}

/// Whether a pipeline made with `maxTotalThreadsPerThreadgroup` = `cap` may be
/// used when Metal says the made pipeline holds `made` threads per group (its own
/// `maxTotalThreadsPerThreadgroup`). Metal may make one for fewer threads than
/// asked (a function's own limit); every dispatch of the pipeline runs `cap`
/// threads per group ([`threadgroup_cap`]), so such a pipeline is never used: it is
/// made again without the cap (`crate::new_capped_compute_pipeline`,
/// `VM_NewComputePipelineTgCap2`).
pub fn capped_pipeline_fits(cap: u32, made: u32) -> bool {
    made >= cap
}

/// `maxTotalThreadsPerMeshThreadgroup` and `maxTotalThreadsPerObjectThreadgroup` of a
/// mesh pipeline (`VICTORY_METAL_MESH_TG_CAP`), `0` each for Metal's default (the
/// device limit, 1024 on Apple silicon). [`MeshThreadgroupCaps::for_pipeline`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshThreadgroupCaps {
    pub mesh: u32,
    pub object: u32,
}

impl MeshThreadgroupCaps {
    /// The caps of a mesh pipeline every draw of which dispatches `mesh` threads per
    /// mesh threadgroup and, with an object stage, `object` threads per object
    /// threadgroup: MSC's reflection of each stage's `numthreads`, the host groups
    /// `drawMeshThreadgroups` is given, never the console's. Each is
    /// [`threadgroup_cap`] of its group (a zero, overflowing, ragged or larger than
    /// 1024 group gets none); no object stage, no object cap. Off (`cap` false), none.
    pub fn for_pipeline(mesh: [u32; 3], object: Option<[u32; 3]>, cap: bool) -> Self {
        if !cap {
            return Self::default();
        }
        Self { mesh: threadgroup_cap(mesh), object: object.map_or(0, threadgroup_cap) }
    }

    /// Whether the descriptor carries either cap.
    pub fn any(self) -> bool {
        self.mesh != 0 || self.object != 0
    }

    /// Whether a pipeline made with these caps may be used when Metal says it holds
    /// `made_mesh` threads per mesh threadgroup and `made_object` per object
    /// threadgroup (its own two `maxTotalThreads...` values). Every draw dispatches the
    /// full groups, so one made for fewer threads than a cap asked is never used: it is
    /// made again without the caps (`crate::new_capped_mesh_pipeline`), and that one is
    /// held to the same bound (`crate::new_checked_mesh_pipeline`).
    pub fn fit(self, made_mesh: u32, made_object: u32) -> bool {
        capped_pipeline_fits(self.mesh, made_mesh) && capped_pipeline_fits(self.object, made_object)
    }

    /// The failure of the uncapped retry (`VM_MESH_TG_CAP_UNCAPPED`,
    /// `crate::new_checked_mesh_pipeline`) of a pipeline with these caps, `None` when
    /// the bridge's answer stands: a pipeline whose limits ([`Self::fit`]) hold every
    /// draw, or Metal's own error with no pipeline. Anything else (a short pipeline the
    /// bridge released, or no pipeline and no error, its reported limits `(0, 0)`
    /// included) fails with an `NSError`-like description in the
    /// `victorymetal.mesh_tg_cap` domain, so `pso-failed.txt` records it as it records
    /// Metal's own.
    pub fn uncapped_retry_failure(
        self, made: bool, error: bool, made_mesh: u32, made_object: u32,
    ) -> Option<String> {
        if made && self.fit(made_mesh, made_object) || !made && error {
            return None;
        }
        Some(format!(
            "newMeshRenderPipelineState: Error Domain=victorymetal.mesh_tg_cap Code=1 \"Metal made the mesh pipeline \
             for {made_mesh} mesh / {made_object} object threads per threadgroup, its draws dispatch {} / {}\"",
            self.mesh, self.object
        ))
    }
}

/// What `VICTORY_METAL_MESH_TG_CAP` did to the mesh pipelines of this process, for
/// the present line: `[capped, uncapped_fallback, refused]`. `capped` counts the
/// pipelines made (built or found in an archive) with a cap, `uncapped_fallback`
/// those Metal made for fewer threads than a cap and that were made again without
/// it, and those whose capped descriptor Metal rejected and that were built without
/// it (`archive::Uncapped::Rejected`), `refused` the times the bridge could not carry the caps (then 1 at most: the
/// lever is off after it).
#[derive(Debug, Default)]
pub struct MeshTgCapCounts([std::sync::atomic::AtomicU64; 3]);

impl MeshTgCapCounts {
    pub const fn new() -> Self {
        Self([const { std::sync::atomic::AtomicU64::new(0) }; 3])
    }

    pub fn capped(&self) {
        self.0[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn fallback(&self) {
        self.0[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn refused(&self) {
        self.0[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// `[capped, uncapped_fallback, refused]`.
    pub fn get(&self) -> [u64; 3] {
        self.0.each_ref().map(|count| count.load(std::sync::atomic::Ordering::Relaxed))
    }
}

/// The process counts of [`MeshTgCapCounts`].
pub static MESH_TG_CAP_COUNTS: MeshTgCapCounts = MeshTgCapCounts::new();

/// Whether `threadgroup` holds a whole number of SIMD groups. The Apple
/// Silicon execution width is 32. MSC reflects the actual host threadgroup
/// dimensions, including split-wave lowering; a zero dimension means MSC
/// reflected nothing, which proves nothing.
pub fn threadgroup_is_multiple_of_sgwidth(threadgroup: [u32; 3]) -> bool {
    !threadgroup.contains(&0)
        && threadgroup.into_iter().map(u64::from).try_fold(1u64, u64::checked_mul)
            .is_some_and(|count| count.is_multiple_of(32))
}

/// Descriptor hints for render and mesh pipelines
/// (`VICTORY_METAL_MESH_PSO_HINTS`). The default sets nothing, so the
/// descriptor matches the one built before the hints existed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RenderPipelineHints {
    /// `meshThreadgroupSizeIsMultipleOfThreadExecutionWidth`.
    pub mesh_tgsize_is_multiple_of_sgwidth: bool,
    /// `objectThreadgroupSizeIsMultipleOfThreadExecutionWidth`.
    pub object_tgsize_is_multiple_of_sgwidth: bool,
    /// Buffer indices marked `MTLMutabilityImmutable` in every stage of the
    /// pipeline (vertex/fragment or object/mesh/fragment).
    pub immutable_buffers: u32,
}

impl RenderPipelineHints {
    /// The hints for a title pipeline. `mesh` and `object` are the
    /// threadgroups every draw with the pipeline dispatches; `None` when the
    /// stage is absent or its size varies per draw (geometry emulation),
    /// which leaves that hint off.
    pub fn for_title(mesh: Option<[u32; 3]>, object: Option<[u32; 3]>, enabled: bool) -> Self {
        if !enabled {
            return Self::default();
        }
        Self {
            mesh_tgsize_is_multiple_of_sgwidth: mesh.is_some_and(threadgroup_is_multiple_of_sgwidth),
            object_tgsize_is_multiple_of_sgwidth: object.is_some_and(threadgroup_is_multiple_of_sgwidth),
            // As for compute: the top-level argument buffer is CPU-staged in
            // the submission ring or set with setBytes, and no guest shader
            // can address it for writes. The descriptor heaps stay mutable.
            immutable_buffers: 1 << ARGUMENT_BUFFER_BIND_POINT,
        }
    }
}

/// `VICTORY_MSC_ARCHIVE_FLAGS`: on by default; `0` (or any value other than
/// empty, `1` or `on`) turns it off.
pub fn archive_flags_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| archive_flags_from(std::env::var("VICTORY_MSC_ARCHIVE_FLAGS").ok().as_deref()))
}

fn archive_flags_from(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), None | Some("" | "1" | "on"))
}

/// `VICTORY_AB` keys each side's conversion by its compatibility flags: two sides
/// differ only when their flags do, and a side with the run's own flags keys as the run.
#[cfg(test)]
#[test]
fn fingerprint_for_differs_only_by_compat_flags() {
    let run = run_options();
    let own = run.compat_flags();
    assert_eq!(converter_fingerprint_for(None), *converter_fingerprint());
    assert_eq!(converter_fingerprint_for(Some(own)), *converter_fingerprint());
    let (a, b) = (compat_flags_of("0x20d").unwrap(), compat_flags_of("0x20c").unwrap());
    assert_ne!(converter_fingerprint_for(Some(a)), converter_fingerprint_for(Some(b)));
    assert_eq!(converter_fingerprint_for(Some(a)), converter_fingerprint_for(Some(a)));
    assert_eq!(compat_flags_of("0x20D"), Some(a));
    assert_eq!(compat_flags_of("bounds"), Some(1));
    for refused in ["", "default", "0x800", "12"] {
        assert_eq!(compat_flags_of(refused), None, "{refused}");
    }
}

/// `VICTORY_MSC_BOUNDS_SHADERS` (E3): a listed program of a `0x20c` run converts with
/// `0x20d` and keys as a `0x20d` run's program does; an unlisted one keeps the run's key.
#[cfg(test)]
#[test]
fn a_raised_conversion_keys_as_the_run_of_its_flags() {
    let read = |compat: &str| {
        options::ConverterOptions::read(|name| name.ends_with("_COMPAT_FLAGS").then(|| compat.to_owned()))
    };
    let (unchecked, checked) = (read("0x20c"), read("0x20d"));
    assert_eq!(fingerprint_with(&unchecked.with_compat_flags(0x20d)), fingerprint_with(&checked));
    assert_eq!(fingerprint_with(&unchecked.with_compat_flags(0x20c)), fingerprint_with(&unchecked));
    assert_ne!(fingerprint_with(&unchecked), fingerprint_with(&checked));
}

#[cfg(test)]
#[test]
fn archive_flags_are_on_unless_turned_off() {
    for value in [None, Some(""), Some("1"), Some("on")] {
        assert!(archive_flags_from(value), "{value:?}");
    }
    for value in [Some("0"), Some("off"), Some("2")] {
        assert!(!archive_flags_from(value), "{value:?}");
    }
}

#[cfg(test)]
#[test]
fn title_compute_pipeline_hints_require_proven_host_group_size() {
    for (group, multiple) in [
        ([32, 1, 1], true), ([8, 4, 1], true), ([8, 8, 1], true),
        ([16, 1, 1], false), ([31, 1, 1], false), ([0, 32, 1], false),
        ([u32::MAX; 3], false),
    ] {
        assert_eq!(ComputePipelineHints::for_title(group, false), ComputePipelineHints::default());
        let hints = ComputePipelineHints::for_title(group, true);
        assert_eq!(hints.tgsize_is_multiple_of_sgwidth, multiple);
        assert_eq!(hints.immutable_buffers, 1 << ARGUMENT_BUFFER_BIND_POINT);
    }
}

#[cfg(test)]
#[test]
fn threadgroup_cap_is_the_exact_size_of_whole_simd_groups_up_to_the_device_limit() {
    for (group, cap) in [
        ([32, 1, 1], 32), ([64, 1, 1], 64), ([8, 8, 1], 64), ([16, 16, 1], 256), ([4, 4, 4], 64),
        ([1024, 1, 1], 1024), ([32, 32, 1], 1024), ([8, 8, 16], 1024),
        // ragged, past the limit, empty or overflowing: no hint
        ([16, 1, 1], 0), ([1, 1, 1], 0), ([48, 1, 1], 0), ([96 + 1, 1, 1], 0),
        ([2048, 1, 1], 0), ([64, 32, 1], 0), ([0, 32, 1], 0), ([u32::MAX; 3], 0),
        ([1 << 16, 1 << 16, 1 << 16], 0),
        // 2^64 + 64: a product taken modulo 2^64 would read 64
        ([320, 107_367_629, 536_903_681], 0),
    ] {
        assert_eq!(threadgroup_cap(group), cap, "{group:?}");
        let off = ComputePipelineHints::for_title(group, true);
        assert_eq!(off.with_threadgroup_cap(group, false), off, "off keeps the hints of before");
        assert_eq!(off.max_total_threads, 0);
        assert_eq!(off.with_threadgroup_cap(group, true).max_total_threads, cap, "{group:?}");
        assert_eq!(
            ComputePipelineHints::for_title(group, false).with_threadgroup_cap(group, true).max_total_threads,
            cap,
            "independent of the archive flags"
        );
    }
}

#[cfg(test)]
#[test]
fn a_capped_pipeline_metal_made_for_fewer_threads_is_not_used() {
    for (cap, made, fits) in [(64, 64, true), (64, 1024, true), (256, 256, true), (64, 32, false), (1024, 896, false), (32, 0, false)] {
        assert_eq!(capped_pipeline_fits(cap, made), fits, "cap {cap}, made {made}");
    }
}

#[cfg(test)]
#[test]
fn mesh_caps_are_the_exact_host_groups_and_off_leaves_none() {
    for (mesh, object, caps) in [
        ([128, 1, 1], None, (128, 0)),
        ([32, 1, 1], None, (32, 0)),
        ([8, 8, 1], Some([64, 1, 1]), (64, 64)),
        ([1024, 1, 1], Some([32, 32, 1]), (1024, 1024)),
        // dynamic or unknown (0), ragged, past the device limit, overflowing: no cap
        ([0, 1, 1], None, (0, 0)),
        ([128, 0, 1], None, (0, 0)),
        ([24, 1, 1], Some([0, 0, 0]), (0, 0)),
        ([2048, 1, 1], Some([2048, 1, 1]), (0, 0)),
        ([u32::MAX; 3], Some([64, 1, 1]), (0, 64)),
        ([320, 107_367_629, 536_903_681], None, (0, 0)),
    ] {
        let made = MeshThreadgroupCaps::for_pipeline(mesh, object, true);
        assert_eq!((made.mesh, made.object), caps, "{mesh:?} {object:?}");
        assert_eq!(made.any(), caps != (0, 0));
        let off = MeshThreadgroupCaps::for_pipeline(mesh, object, false);
        assert_eq!(off, MeshThreadgroupCaps::default(), "off asks nothing");
        assert!(!off.any());
    }
}

#[cfg(test)]
#[test]
fn a_mesh_pipeline_metal_made_for_fewer_threads_is_not_used() {
    let caps = |mesh, object| MeshThreadgroupCaps { mesh, object };
    for (asked, made, fits) in [
        (caps(128, 0), (128, 0), true),
        (caps(128, 0), (1024, 0), true),
        (caps(128, 0), (96, 1024), false),
        (caps(128, 64), (128, 64), true),
        (caps(128, 64), (128, 32), false),
        (caps(0, 64), (0, 64), true),
        (caps(64, 0), (0, 0), false),
        (caps(0, 0), (0, 0), true),
    ] {
        assert_eq!(asked.fit(made.0, made.1), fits, "{asked:?} made {made:?}");
    }
}

/// The uncapped retry fails, in the domain `pso-failed.txt` records, whenever its
/// pipeline cannot hold every draw: a short one, and no pipeline with no error (the
/// bridge reporting limits `(0, 0)` for a 64-thread draw). Metal's own error, or a
/// pipeline that holds the draws, stands.
#[cfg(test)]
#[test]
fn an_uncapped_retry_short_of_its_draws_fails_in_the_recorded_domain() {
    let caps = MeshThreadgroupCaps { mesh: 64, object: 0 };
    for (made, error, limits) in [(false, false, (0, 0)), (true, false, (32, 0)), (true, true, (32, 0)),
        (false, false, (32, 0))]
    {
        let failure = caps.uncapped_retry_failure(made, error, limits.0, limits.1)
            .unwrap_or_else(|| panic!("made {made} error {error} limits {limits:?} must fail"));
        assert!(failure.starts_with("newMeshRenderPipelineState: Error Domain=victorymetal.mesh_tg_cap "), "{failure}");
        assert!(failure.contains(&format!("for {} mesh / {} object", limits.0, limits.1)), "{failure}");
        assert!(failure.contains("dispatch 64 / 0"), "{failure}");
    }
    // victory-gpu's `a_capped_mesh_failure_is_built_again_without_the_caps` records this text
    assert_eq!(
        caps.uncapped_retry_failure(false, false, 0, 0).as_deref(),
        Some(
            "newMeshRenderPipelineState: Error Domain=victorymetal.mesh_tg_cap Code=1 \"Metal made the mesh pipeline \
             for 0 mesh / 0 object threads per threadgroup, its draws dispatch 64 / 0\""
        )
    );
    assert_eq!(caps.uncapped_retry_failure(true, false, 64, 0), None, "a pipeline holding the draws is used");
    assert_eq!(caps.uncapped_retry_failure(true, false, 1024, 1024), None);
    assert_eq!(caps.uncapped_retry_failure(false, true, 0, 0), None, "Metal's own error stands");
}

#[cfg(test)]
#[test]
fn mesh_tg_cap_counts_count_each_outcome() {
    let counts = MeshTgCapCounts::new();
    counts.capped();
    counts.capped();
    counts.fallback();
    counts.refused();
    assert_eq!(counts.get(), [2, 1, 1]);
}

/// The cap is the host group MSC reflects, not the console's: a packed wave64
/// program (`emit/packed.rs`, `[group.div_ceil(64) * 32, 1, 1]`) or a paired one
/// (`bitcode/paired.rs`, `group / 2`) of 64 console lanes dispatches 32 threads.
#[cfg(test)]
#[test]
fn the_threadgroup_cap_is_the_host_group_msc_reflects() {
    let converted = |host: [u32; 3]| {
        let made = Converted {
            metallib: vec![1, 2, 3],
            entry: "main".into(),
            threadgroup: host,
            top_level: crate::ir::TopLevel::new(Vec::new(), 0),
            needs_draw_params: false,
            payload_memory_length: 0,
            vertex_inputs: Vec::new(),
        };
        // as the shader cache stores and reads it back
        Converted::from_bytes(&made.to_bytes()).unwrap()
    };
    // (console lanes, host group MSC reflects)
    for (guest, host) in [(64, [32, 1, 1]), (128, [64, 1, 1]), (256, [128, 1, 1])] {
        let shader = converted(host);
        let hints = shader.compute_hints(true, true);
        assert_eq!(hints.max_total_threads, host[0], "{guest} console lanes");
        assert_ne!(hints.max_total_threads, threadgroup_cap([guest, 1, 1]), "{guest} console lanes");
        assert!(hints.tgsize_is_multiple_of_sgwidth);
        assert_eq!(shader.compute_hints(true, false), ComputePipelineHints::for_title(host, true), "off");
        assert_eq!(shader.compute_hints(false, true).max_total_threads, host[0], "independent of the flags");
    }
}

/// The mesh caps come from the threadgroup MSC reflects for the mesh stage, kept
/// through the shader cache, the one every draw of the pipeline dispatches.
#[cfg(test)]
#[test]
fn the_mesh_caps_are_the_host_group_msc_reflects() {
    for (host, cap) in [([128, 1, 1], 128), ([32, 1, 1], 32), ([8, 4, 2], 64), ([0, 0, 0], 0), ([24, 1, 1], 0)] {
        let made = Converted {
            metallib: vec![1],
            entry: "main".into(),
            threadgroup: host,
            top_level: crate::ir::TopLevel::new(Vec::new(), 0),
            needs_draw_params: false,
            payload_memory_length: 16384,
            vertex_inputs: Vec::new(),
        };
        let shader = Converted::from_bytes(&made.to_bytes()).unwrap();
        assert_eq!(shader.mesh_caps(true), MeshThreadgroupCaps { mesh: cap, object: 0 }, "{host:?}");
        assert_eq!(shader.mesh_caps(false), MeshThreadgroupCaps::default(), "{host:?} off");
    }
}

/// `WMTComputePipelineInfo` (winemetal.h) is the 32 bytes selector 29 reads in every
/// build: the cap crosses beside it (`VM_NewComputePipelineTgCap2`), never inside.
#[cfg(test)]
#[test]
fn selector_29_compute_pipeline_info_stays_32_bytes() {
    let header = include_str!("../../../native/victorymetal/src/winemetal.h");
    let body = header.split("struct WMTComputePipelineInfo {").nth(1).and_then(|b| b.split("};").next()).unwrap();
    let mut size = 0usize;
    let mut align = 1usize;
    let mut fields = Vec::new();
    for line in body.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with("/*")) {
        let (ty, name) = line.trim_end_matches(';').rsplit_once(' ').unwrap();
        let bytes = match ty {
            "obj_handle_t" | "struct WMTConstMemoryPointer" => 8,
            "uint32_t" => 4,
            "uint8_t" | "bool" => 1,
            other => panic!("unexpected field type {other}"),
        };
        size = size.next_multiple_of(bytes) + bytes;
        align = align.max(bytes);
        fields.push(name);
    }
    assert_eq!(size.next_multiple_of(align), 32, "{fields:?}");
    assert_eq!(fields.last(), Some(&"immutable_buffers"), "{fields:?}");
}

#[cfg(test)]
#[test]
fn render_pipeline_hints_require_whole_simd_groups() {
    let x = |n| [n, 1, 1];
    for (group, multiple) in [
        (x(32), true), (x(64), true), (x(128), true), ([8, 4, 1], true), ([4, 4, 2], true),
        (x(1), false), (x(16), false), (x(48), false), (x(96 + 1), false),
        ([0, 32, 1], false), ([u32::MAX; 3], false),
    ] {
        assert_eq!(threadgroup_is_multiple_of_sgwidth(group), multiple, "{group:?}");
        let mesh = RenderPipelineHints::for_title(Some(group), None, true);
        assert_eq!(mesh.mesh_tgsize_is_multiple_of_sgwidth, multiple, "{group:?}");
        assert!(!mesh.object_tgsize_is_multiple_of_sgwidth);
        let object = RenderPipelineHints::for_title(None, Some(group), true);
        assert_eq!(object.object_tgsize_is_multiple_of_sgwidth, multiple, "{group:?}");
        assert!(!object.mesh_tgsize_is_multiple_of_sgwidth);
        assert_eq!(mesh.immutable_buffers, 1 << ARGUMENT_BUFFER_BIND_POINT);
        // Off: the descriptor is the one built before the hints existed.
        assert_eq!(RenderPipelineHints::for_title(Some(group), Some(group), false), RenderPipelineHints::default());
    }
    // Per-draw sizes (geometry emulation) never claim a multiple.
    let unknown = RenderPipelineHints::for_title(None, None, true);
    assert!(!unknown.mesh_tgsize_is_multiple_of_sgwidth && !unknown.object_tgsize_is_multiple_of_sgwidth);
    assert_eq!(unknown.immutable_buffers, 1 << ARGUMENT_BUFFER_BIND_POINT);
}

/// IRShaderStage numbering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Stage {
    Vertex = 1,
    Fragment = 2,
    Mesh = 5,
    Amplification = 6,
    Geometry = 7,
    Compute = 8,
    /// Fragment variant compiled with SV_Target1 as color(0), index(1).
    FragmentDualSource,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootParam {
    /// `num` 32-bit values at `b<register>, space<space>`.
    Constants { register: u32, space: u32, num: u32 },
    Cbv { register: u32, space: u32 },
    Srv { register: u32, space: u32 },
    Uav { register: u32, space: u32 },
    /// A descriptor table of one SRV / UAV at the register: a root view
    /// given bounds (its entry carries the size).
    TableSrv { register: u32, space: u32 },
    TableUav { register: u32, space: u32 },
}

/// msc.h `struct msc_root_param`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RawParam {
    kind: u32,
    shader_register: u32,
    space: u32,
    num_32bit_values: u32,
}

impl From<RootParam> for RawParam {
    fn from(param: RootParam) -> Self {
        let (kind, shader_register, space, num_32bit_values) = match param {
            RootParam::Constants { register, space, num } => (0, register, space, num),
            RootParam::Cbv { register, space } => (1, register, space, 0),
            RootParam::Srv { register, space } => (2, register, space, 0),
            RootParam::Uav { register, space } => (3, register, space, 0),
            RootParam::TableSrv { register, space } => (4, register, space, 0),
            RootParam::TableUav { register, space } => (5, register, space, 0),
        };
        Self { kind, shader_register, space, num_32bit_values }
    }
}

/// msc.h `struct msc_static_sampler` (D3D12_STATIC_SAMPLER_DESC's numbers).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StaticSampler {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub shader_register: u32,
    pub register_space: u32,
}

/// msc.h `struct msc_vertex_input`.
#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct RawVertexInput {
    name: [u8; 64],
    attribute_index: u8,
    pad: [u8; 3],
}

#[cfg(windows)]
impl Default for RawVertexInput {
    fn default() -> Self {
        Self { name: [0; 64], attribute_index: 0, pad: [0; 3] }
    }
}

/// One reflected vertex shader input from MSC (`IRVertexInputInfo_1_0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VertexInputInfo {
    pub name: String,
    pub attribute_index: u8,
}

/// msc.h `MSC_COMPAT_OVERRIDE`: `compat_override` carries a mask.
#[cfg(windows)]
const COMPAT_OVERRIDE: u32 = 0x8000_0000;

/// msc.h `struct msc_compile_params`.
#[cfg(windows)]
#[repr(C)]
struct CompileParams {
    dxil: *const c_void,
    dxil_len: u64,
    params: *const RawParam,
    num_params: u32,
    num_samplers: u32,
    samplers: *const StaticSampler,
    stage: u32,
    reserved: u32,
    metallib: *mut c_void,
    metallib_len: u64,
    threadgroup: [u32; 3],
    entry: [u8; 256],
    num_locations: u32,
    top_level_size: u32,
    locations: [RawLocation; 64],
    needs_draw_params: u32,
    payload_memory_length: u32,
    num_vertex_inputs: u32,
    compat_override: u32,
    vertex_inputs: [RawVertexInput; 32],
    ret: i32,
    error: [u8; 1024],
}

/// msc.h `struct msc_location`.
#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawLocation {
    kind: u32,
    space: u32,
    slot: u32,
    offset: u32,
    size: u64,
}

/// `MSC_Compile` / `MSC_Free` from victorymetal.dll (loaded on first use).
#[cfg(windows)]
#[allow(non_snake_case)]
unsafe fn MSC_Compile(params: *mut CompileParams) -> i32 {
    let f = sys::symbol(b"MSC_Compile\0");
    assert!(!f.is_null(), "victorymetal.dll has no MSC_Compile (rebuild native/victorymetal)");
    // SAFETY: msc.h's signature.
    unsafe { core::mem::transmute::<*const c_void, unsafe extern "C" fn(*mut CompileParams) -> i32>(f)(params) }
}

#[cfg(windows)]
#[allow(non_snake_case)]
unsafe fn MSC_Free(ptr: *mut c_void) {
    let f = sys::symbol(b"MSC_Free\0");
    assert!(!f.is_null(), "victorymetal.dll has no MSC_Free");
    // SAFETY: msc.h's signature.
    unsafe { core::mem::transmute::<*const c_void, unsafe extern "C" fn(*mut c_void)>(f)(ptr) }
}

#[cfg(windows)]
fn c_text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// A metallib MSC made, with what its reflection says.
pub struct Converted {
    pub metallib: Vec<u8>,
    pub entry: String,
    pub threadgroup: [u32; 3],
    /// An empty top-level argument buffer of the root signature's layout.
    pub top_level: crate::ir::TopLevel,
    /// Vertex stage: whether MSC expects `IRRuntimeDrawParams` at bind points 4/5.
    pub needs_draw_params: bool,
    /// Mesh stage: payload memory length in bytes.
    pub payload_memory_length: u32,
    /// Vertex stage: reflected stage-in attribute indices by semantic name.
    pub vertex_inputs: Vec<VertexInputInfo>,
}

impl Converted {
    /// The compute pipeline hints of this conversion ([`ComputePipelineHints::for_title`]
    /// with the archive `flags` lever, the threadgroup cap when `cap`), all from
    /// [`Self::threadgroup`]: MSC's reflection of the DXIL's `numthreads`, the host
    /// group every dispatch of the pipeline runs (a packed or paired wave64 program
    /// of 64 console lanes reflects 32). Never the console's group.
    pub fn compute_hints(&self, flags: bool, cap: bool) -> ComputePipelineHints {
        ComputePipelineHints::for_title(self.threadgroup, flags).with_threadgroup_cap(self.threadgroup, cap)
    }

    /// The threadgroup caps of this mesh conversion's pipeline (`VICTORY_METAL_MESH_TG_CAP`
    /// when `cap`), from [`Self::threadgroup`]: MSC's reflection of the mesh stage's
    /// `numthreads`, the host group every draw dispatches (the backend's `mesh_tg`). The
    /// title's mesh pipelines have no object stage, so no object cap.
    pub fn mesh_caps(&self, cap: bool) -> MeshThreadgroupCaps {
        MeshThreadgroupCaps::for_pipeline(self.threadgroup, None, cap)
    }

    /// For a pipeline cache: magic, threadgroup, reflection extras, entry,
    /// top-level layout, metallib.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.metallib.len() + 512);
        out.extend_from_slice(b"VMSC0002");
        for v in self.threadgroup {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&(u32::from(self.needs_draw_params)).to_le_bytes());
        out.extend_from_slice(&self.payload_memory_length.to_le_bytes());
        out.extend_from_slice(&(self.vertex_inputs.len() as u32).to_le_bytes());
        for vi in &self.vertex_inputs {
            out.extend_from_slice(&(vi.name.len() as u32).to_le_bytes());
            out.extend_from_slice(vi.name.as_bytes());
            out.push(vi.attribute_index);
        }
        out.extend_from_slice(&(self.entry.len() as u32).to_le_bytes());
        out.extend_from_slice(self.entry.as_bytes());
        out.extend_from_slice(&self.top_level.layout_bytes());
        out.extend_from_slice(&(self.metallib.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.metallib);
        out
    }

    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        if let Some(rest) = b.strip_prefix(b"VMSC0002") {
            let u32_at = |at: usize| rest.get(at..at + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap()));
            let threadgroup = [u32_at(0)?, u32_at(4)?, u32_at(8)?];
            let needs_draw_params = u32_at(12)? != 0;
            let payload_memory_length = u32_at(16)?;
            let n_vi = u32_at(20)? as usize;
            let mut at = 24;
            let mut vertex_inputs = Vec::with_capacity(n_vi.min(32));
            for _ in 0..n_vi {
                let len = u32_at(at)? as usize;
                at += 4;
                let name = String::from_utf8(rest.get(at..at + len)?.to_vec()).ok()?;
                at += len;
                let attribute_index = *rest.get(at)?;
                at += 1;
                vertex_inputs.push(VertexInputInfo { name, attribute_index });
            }
            let n = u32_at(at)? as usize;
            at += 4;
            let entry = String::from_utf8(rest.get(at..at + n)?.to_vec()).ok()?;
            at += n;
            let (top_level, used) = crate::ir::TopLevel::from_layout_bytes(rest.get(at..)?)?;
            at += used;
            let len = u64::from_le_bytes(rest.get(at..at + 8)?.try_into().ok()?) as usize;
            let metallib = rest.get(at + 8..at + 8 + len)?.to_vec();
            return (at + 8 + len == rest.len()).then_some(Self {
                metallib,
                entry,
                threadgroup,
                top_level,
                needs_draw_params,
                payload_memory_length,
                vertex_inputs,
            });
        }
        let rest = b.strip_prefix(b"VMSC0001")?;
        let u32_at = |at: usize| rest.get(at..at + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap()));
        let threadgroup = [u32_at(0)?, u32_at(4)?, u32_at(8)?];
        let n = u32_at(12)? as usize;
        let entry = String::from_utf8(rest.get(16..16 + n)?.to_vec()).ok()?;
        let at = 16 + n;
        let (top_level, used) = crate::ir::TopLevel::from_layout_bytes(rest.get(at..)?)?;
        let at = at + used;
        let len = u64::from_le_bytes(rest.get(at..at + 8)?.try_into().ok()?) as usize;
        let metallib = rest.get(at + 8..at + 8 + len)?.to_vec();
        (at + 8 + len == rest.len()).then_some(Self {
            metallib,
            entry,
            threadgroup,
            top_level,
            needs_draw_params: false,
            payload_memory_length: 0,
            vertex_inputs: Vec::new(),
        })
    }
}

/// D3D input element for a vertex shader with a separate Metal stage-in function.
#[derive(Clone, Copy, Debug)]
pub struct VertexInput<'a> {
    pub semantic: &'a str,
    pub semantic_index: u32,
    /// DXGI/IRFormat value.
    pub format: u32,
    pub slot: u32,
    /// Resolved byte offset, not D3D12_APPEND_ALIGNED_ELEMENT.
    pub offset: u32,
    /// `None` for per-vertex data or the D3D instance step rate.
    pub instance_step_rate: Option<u32>,
}

#[cfg(windows)]
#[repr(C)]
struct RawInput {
    semantic: *const core::ffi::c_char,
    semantic_index: u32,
    format: u32,
    slot: u32,
    offset: u32,
    per_instance: u32,
    step_rate: u32,
}

#[cfg(windows)]
#[repr(C)]
struct StageInParams {
    compile: *mut CompileParams,
    elements: *const RawInput,
    count: u32,
    metallib: *mut c_void,
    metallib_len: u64,
}

#[cfg(windows)]
#[repr(C)]
struct GeometryParams {
    stage_in: StageInParams,
    vertex_output_size: u32,
    max_input_primitives: u32,
    max_payload_size: u32,
    gs_instances: u32,
}

pub struct ConvertedGeometryVertex {
    pub shader: ConvertedVertex,
    pub vertex_output_size: u32,
}

pub struct ConvertedGeometry {
    pub shader: Converted,
    pub config: GeometryConfig,
}

/// The vertex shader and its matching, layout-specific stage-in metallib.
pub struct ConvertedVertex {
    pub shader: Converted,
    pub stage_in: Vec<u8>,
}

#[cfg(windows)]
pub fn convert_geometry_vertex(
    dxil: &[u8], params: &[RootParam], samplers: &[StaticSampler], inputs: &[VertexInput<'_>],
) -> Result<ConvertedGeometryVertex> {
    encode_vertex_inputs(inputs, |elements| {
        let (shader, stage_in, reflection) = convert_impl(dxil, Stage::Vertex, params, samplers, Some(elements), None)?;
        if reflection[0] == 0 || stage_in.is_empty() {
            return Err(Error("missing object-stage vertex reflection or stage-in".into()));
        }
        Ok(ConvertedGeometryVertex { shader: ConvertedVertex { shader, stage_in }, vertex_output_size: reflection[0] })
    })
}

#[cfg(windows)]
pub fn convert_geometry(
    dxil: &[u8], params: &[RootParam], samplers: &[StaticSampler], vertex_output_size: u32,
) -> Result<ConvertedGeometry> {
    let (shader, _, [_, max_input_primitives, max_payload_size, gs_instances]) =
        convert_impl(dxil, Stage::Geometry, params, samplers, Some(&[]), None)?;
    let config = GeometryConfig { vertex_output_size, max_input_primitives, max_payload_size };
    if gs_instances != 1 || config.object_vertex_stride().is_none() {
        return Err(Error(format!("unsupported triangle geometry reflection {config:?}, GS instances={gs_instances}")));
    }
    Ok(ConvertedGeometry { shader, config })
}

#[cfg(windows)]
fn encode_vertex_inputs<T>(inputs: &[VertexInput<'_>], use_elements: impl FnOnce(&[RawInput]) -> Result<T>) -> Result<T> {
    if inputs.len() > VERTEX_TABLE_SLOTS {
        return Err(Error("Metal stage-in supports up to 31 input elements".into()));
    }
    let names: Vec<_> = inputs
        .iter()
        .map(|input| CString::new(input.semantic).map_err(|_| Error("vertex semantic contains a NUL".into())))
        .collect::<Result<_>>()?;
    let elements: Vec<_> = inputs
        .iter()
        .zip(&names)
        .map(|(input, name)| {
            if input.slot as usize >= VERTEX_TABLE_SLOTS || input.offset == u32::MAX || name.as_bytes().is_empty() {
                return Err(Error("invalid Metal vertex input slot, offset or semantic".into()));
            }
            Ok(RawInput {
                semantic: name.as_ptr(),
                semantic_index: input.semantic_index,
                format: input.format,
                slot: input.slot,
                offset: input.offset,
                per_instance: u32::from(input.instance_step_rate.is_some()),
                step_rate: input.instance_step_rate.unwrap_or(0),
            })
        })
        .collect::<Result<_>>()?;
    use_elements(&elements)
}

/// Converts one DXIL container (as victory-shader emits it) for `stage`.
#[cfg(windows)]
pub fn convert(dxil: &[u8], stage: Stage, params: &[RootParam], samplers: &[StaticSampler]) -> Result<Converted> {
    convert_impl(dxil, stage, params, samplers, None, None).map(|(shader, _, _)| shader)
}

/// [`convert`] with the compatibility flags `compat` for this conversion only (`None`: the
/// run's `VICTORY_MSC_COMPAT_FLAGS`). Key its output with [`converter_fingerprint_for`].
#[cfg(windows)]
pub fn convert_with_compat(
    dxil: &[u8], stage: Stage, params: &[RootParam], samplers: &[StaticSampler], compat: Option<u32>,
) -> Result<Converted> {
    convert_impl(dxil, stage, params, samplers, None, compat).map(|(shader, _, _)| shader)
}

#[cfg(windows)]
fn convert_impl(
    dxil: &[u8], stage: Stage, params: &[RootParam], samplers: &[StaticSampler], geometry: Option<&[RawInput]>,
    compat: Option<u32>,
) -> Result<(Converted, Vec<u8>, [u32; 4])> {
    let raw: Vec<RawParam> = params.iter().copied().map(RawParam::from).collect();
    let dual_source = stage == Stage::FragmentDualSource;
    let mut p = CompileParams {
        dxil: dxil.as_ptr().cast(),
        dxil_len: dxil.len() as u64,
        params: raw.as_ptr(),
        num_params: raw.len() as u32,
        num_samplers: samplers.len() as u32,
        samplers: samplers.as_ptr(),
        stage: if dual_source { Stage::Fragment as u32 } else { stage as u32 },
        reserved: u32::from(dual_source),
        metallib: core::ptr::null_mut(),
        metallib_len: 0,
        threadgroup: [0; 3],
        entry: [0; 256],
        num_locations: 0,
        top_level_size: 0,
        locations: [RawLocation::default(); 64],
        needs_draw_params: 0,
        payload_memory_length: 0,
        num_vertex_inputs: 0,
        compat_override: compat.map_or(0, |flags| COMPAT_OVERRIDE | flags),
        vertex_inputs: [RawVertexInput::default(); 32],
        ret: -1,
        error: [0; 1024],
    };
    let mut options = GeometryParams {
        stage_in: StageInParams {
            compile: &mut p,
            elements: core::ptr::null(),
            count: 0,
            metallib: core::ptr::null_mut(),
            metallib_len: 0,
        },
        vertex_output_size: 0,
        max_input_primitives: 0,
        max_payload_size: 0,
        gs_instances: 0,
    };
    let ret = if let Some(inputs) = geometry {
        options.stage_in.elements = inputs.as_ptr();
        options.stage_in.count = inputs.len() as u32;
        let export = sys::symbol(b"MSC_CompileGeometry\0");
        if export.is_null() {
            return Err(Error("victorymetal.dll has no MSC_CompileGeometry (rebuild native/victorymetal)".into()));
        }
        GEOMETRY_COMPILE_CALLS.fetch_add(1, Relaxed);
        // SAFETY: signature from msc.h; the input pointers live through the call.
        unsafe { core::mem::transmute::<*const c_void, unsafe extern "C" fn(*mut GeometryParams) -> i32>(export)(&mut options) }
    } else {
        // SAFETY: every pointer is valid for the call; the unix side fills the outs.
        unsafe { MSC_Compile(&mut p) }
    };
    if dual_source && p.reserved != 0 && ret == 0 {
        if !p.metallib.is_null() {
            // SAFETY: MSC owns the allocation, even if this bridge ignored the flag.
            unsafe { MSC_Free(p.metallib) };
        }
        return Err(Error("Metal Shader Converter bridge needs dual-source support (rebuild native/victorymetal)".into()));
    }
    if compat.is_some() && p.compat_override != 0 && ret == 0 {
        if !p.metallib.is_null() {
            // SAFETY: MSC owns the allocation, even if this bridge ignored the override.
            unsafe { MSC_Free(p.metallib) };
        }
        return Err(Error("Metal Shader Converter bridge needs per-compile compatibility flags (rebuild native/victorymetal)".into()));
    }
    if ret != 0 || p.metallib.is_null() {
        return Err(Error(format!("Metal Shader Converter: {}", c_text(&p.error))));
    }
    // SAFETY: the unix side malloc'd metallib_len bytes there.
    let metallib = unsafe { std::slice::from_raw_parts(p.metallib.cast::<u8>(), p.metallib_len as usize) }.to_vec();
    // SAFETY: given back to the allocator that made it.
    unsafe { MSC_Free(p.metallib) };
    let mut stage_in = Vec::new();
    if !options.stage_in.metallib.is_null() {
        // SAFETY: the unix side allocated metallib_len bytes.
        stage_in = unsafe {
            std::slice::from_raw_parts(options.stage_in.metallib.cast::<u8>(), options.stage_in.metallib_len as usize)
        }.to_vec();
        // SAFETY: give it back to the allocator that made it.
        unsafe { MSC_Free(options.stage_in.metallib) };
    }
    let layout = p.locations[..p.num_locations as usize]
        .iter()
        .map(|l| crate::ir::Location {
            kind: crate::ir::ResourceType::from_raw(l.kind),
            space: l.space,
            slot: l.slot,
            offset: l.offset,
            size: l.size,
        })
        .collect();
    let vertex_inputs = p.vertex_inputs[..(p.num_vertex_inputs as usize).min(32)]
        .iter()
        .map(|v| VertexInputInfo { name: c_text(&v.name), attribute_index: v.attribute_index })
        .collect();
    Ok((Converted {
        metallib,
        entry: c_text(&p.entry),
        threadgroup: p.threadgroup,
        top_level: crate::ir::TopLevel::new(layout, p.top_level_size),
        needs_draw_params: p.needs_draw_params != 0,
        payload_memory_length: p.payload_memory_length,
        vertex_inputs,
    }, stage_in, [options.vertex_output_size, options.max_input_primitives, options.max_payload_size, options.gs_instances]))
}

#[cfg(windows)]
impl Device {
    /// A library from metallib bytes.
    pub fn library(&self, metallib: &[u8]) -> Result<Object> {
        let _pool = Pool::new();
        // SAFETY: the bytes are valid for the call (the data object copies them).
        let data = Object::adopt(unsafe { sys::DispatchData_alloc_init(metallib.as_ptr() as u64, metallib.len() as u64) })
            .ok_or(Error("dispatch data".into()))?;
        let mut err = 0;
        // SAFETY: a live device and data object.
        Object::adopt(unsafe { sys::MTLDevice_newLibrary(self.handle(), data.handle(), &mut err) })
            .ok_or_else(|| error_text(err, "newLibraryWithData"))
    }

    /// A compute pipeline from a translated compute shader, with the root
    /// signature `params` (and static samplers). Returns the pipeline and
    /// what the conversion says (threadgroup size, top-level layout).
    pub fn compute_pipeline_dxil(
        &self,
        dxil: &[u8],
        params: &[RootParam],
        samplers: &[StaticSampler],
    ) -> Result<(ComputePipeline, Converted)> {
        let converted = convert(dxil, Stage::Compute, params, samplers)?;
        let pso = self.compute_pipeline_converted(&converted)?;
        Ok((pso, converted))
    }

    /// A compute pipeline from an earlier conversion (a cached one).
    pub fn compute_pipeline_converted(&self, converted: &Converted) -> Result<ComputePipeline> {
        let library = self.library(&converted.metallib)?;
        self.compute_pipeline_from_library(&library, &converted.entry)
    }
}
