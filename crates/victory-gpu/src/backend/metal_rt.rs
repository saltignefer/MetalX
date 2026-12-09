//! What native Metal does with the title's ray tracing while its
//! structures are not there.
//!
//! The title traces its own structures: `XboxBvhBuilder.dll` builds them on
//! the GPU (programs with a spilled user-data table), `bvh_skinning` poses
//! the animated meshes for them, the trace programs walk them through title
//! memory by address (`metal_memory`), and `CS_RaytracingResolve` shades
//! what a ray hit. Native Metal runs without them by default
//! (`pipeline::metal_rays_enabled`): the ambient stand-in lights the frame
//! (`metal_ambient`).
//!
//! Before this module only `CS_ScreenProbes_ActivateRays` was left out. The
//! rest ran, ungated: the builder's stages one by one as their pipelines
//! came (they run all or none, `pipeline::Builder`), the walkers over what
//! those stages had left in title memory, and the hit shading (1,000 of the
//! 2,733 compute programs a Series X run translated). A shadow ray that
//! hits a node that is not one is a light that is not there.
//!
//! With the structures off ([`Switches::structures`]):
//!
//! - the builder's dispatches are left out (as D3D12 does without
//!   `VICTORY_BVH_BUILDER=1`);
//! - the passes that only serve rays are neither made nor run
//!   ([`RayPass`], after edsuuu/VI-BR-PORT `pipeline.rs` `for_rays` and
//!   `pipeline::make::without_structures`);
//! - every other program that walks the structures finds no page of title
//!   memory ([`Switches::misses`]): a node on a page that is not there has
//!   no child and no triangle (`victory_shader::emit::intersect`), so each
//!   ray is a miss, as with no occluder. This is what the Windows forks'
//!   `VICTORY_RT_MISS=1` translates into the node test; here the shaders
//!   and their cache keys stay as they are.
//!
//! With them on (`VICTORY_RAYS=1` or `VICTORY_BVH_BUILDER=1`) everything
//! runs, and the builder's stages wait for each other ([`BuilderGate`]).
//!
//! With native structures ([`Switches::native`]: `VICTORY_RT=native`,
//! `VICTORY_METAL_NATIVE_RT=1` and a device that builds them,
//! `metal_rt_bridge`) the builder's stages stay left out: its calls become
//! Metal acceleration structures instead. The hit shading, the posing for
//! the structures and the traces run. What a program sees of title memory
//! by address is its own ([`Switches::sight`]): a program lifted to trace
//! the native structures (it takes the host word `USER_RT_BASE`) sees it
//! all; every other one gets a directory with no page and misses, as
//! without the structures. With `native` off every formula is the one
//! above.
//!
//! Pure: no Metal, no Windows.

#![cfg(any(windows, test))]

/// What a compute program does only for rays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RayPass {
    /// Not a pass of its own for rays: it runs.
    No,
    /// `CS_ScreenProbes_ActivateRays*`: picks the screen probes that cast
    /// rays.
    Activate,
    /// `CS_RaytracingResolve*`: shades what a ray hit (one per material,
    /// about 1,000 programs).
    Resolve,
    /// `CSComputeSkinning*`, the 30 entry points of `bvh_skinning`: pose
    /// every animated mesh once more, for the structures alone. The
    /// picture's own skinning is `CS_PedStandardSkinning*`,
    /// `CS_PosOnlyLodSkinning*` and the cloth's `computeclothSkinning`.
    Skin,
    /// The screen probes' `CS_ScreenProbes_TraceRays*_BVH*` and the
    /// reflections' `CS_RaytraceVBuffer*`: the tracing against the
    /// structures. Their `Voxels` and `Fallback` forms march the title's
    /// voxels instead and light the picture: they run.
    Trace,
}

impl RayPass {
    /// Every kind that is left out, in the order of the counters.
    pub(crate) const LEFT_OUT: [Self; 4] = [Self::Activate, Self::Resolve, Self::Skin, Self::Trace];
}

/// The kind of a compute program by the names it carries (`has`: whether
/// its container, or its program's index entry, carries a name). The
/// container holds its entry point's name, not the effect's.
///
/// `CSGenerateHairVB` (`bvh_skinning_smh`) is not one of them: it also
/// feeds the hair's shadow tiles (`CS_GenerateShadowMasks_HairOnly`).
pub(crate) fn ray_pass(has: impl Fn(&[u8]) -> bool) -> RayPass {
    if has(b"CS_ScreenProbes_ActivateRays") {
        RayPass::Activate
    } else if has(b"CS_RaytracingResolve") {
        RayPass::Resolve
    } else if has(b"CSComputeSkinning") {
        RayPass::Skin
    } else if (has(b"CS_ScreenProbes_TraceRays") && has(b"_BVH")) || (has(b"CS_RaytraceVBuffer") && !has(b"Voxels")) {
        RayPass::Trace
    } else {
        RayPass::No
    }
}

/// What a program that reads title memory by address sees of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sight {
    /// The run's directory, its pages named for this dispatch (as with the
    /// console structures on).
    Live,
    /// The run's directory, nothing named: empty while nobody names pages
    /// (the structures off: every ray misses).
    Dark,
    /// A directory of its own with no page: native structures are on and
    /// others see title memory, this program may not (it is not lifted).
    /// Every ray it casts misses, as without the structures.
    Blind,
}

/// Whether a program is lifted to trace the native structures: it takes
/// the host word `USER_RT_BASE` (C4), the heap slot of RT slot 0. The word
/// lives in the program's user data, so this survives the translation cache.
pub(crate) fn lifted(roots: impl IntoIterator<Item = victory_shader::RootType>) -> bool {
    roots.into_iter().any(|r| r == victory_shader::RootType::Other(crate::rt::USER_RT_BASE))
}

/// The run's ray-tracing switches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Switches {
    /// `VICTORY_RAYS=1` (or `VICTORY_ACTIVATE_RAYS=1` without
    /// `VICTORY_RAYS`): the title's rays, in place of the ambient stand-in.
    pub(crate) rays: bool,
    /// `VICTORY_BVH_BUILDER=1`: the structure builder runs.
    pub(crate) builder: bool,
    /// `VICTORY_RT_RESOLVE=1`, `VICTORY_RT_SKIN=1`, `VICTORY_RT_TRACE=1`:
    /// that kind of pass runs without the structures too.
    pub(crate) resolve: bool,
    pub(crate) skin: bool,
    pub(crate) trace: bool,
    /// `metal_rt_bridge::tracing_now`: native structures are built and lifted
    /// programs trace them.
    pub(crate) native: bool,
}

impl Switches {
    /// From the environment (`get`: a variable's value); `rays` as
    /// `pipeline::metal_rays_enabled` reads it, `native` as
    /// `metal_rt_bridge::tracing_now` says.
    pub(crate) fn read(rays: bool, native: bool, get: impl Fn(&str) -> Option<String>) -> Self {
        let on = |name: &str| get(name).is_some_and(|v| v.trim() == "1");
        Self {
            rays,
            builder: on("VICTORY_BVH_BUILDER"),
            resolve: on("VICTORY_RT_RESOLVE"),
            skin: on("VICTORY_RT_SKIN"),
            trace: on("VICTORY_RT_TRACE"),
            native,
        }
    }

    /// Whether the console's ray-tracing structures are built (their
    /// builder runs) and walked: never beside native ones.
    pub(crate) fn structures(self) -> bool {
        (self.rays || self.builder) && !self.native
    }

    /// Whether a pipeline of this kind is neither made nor run.
    pub(crate) fn leaves_out(self, pass: RayPass) -> bool {
        match pass {
            RayPass::No => false,
            // Its own switch, as before: the screen probes cast rays with
            // `rays` alone.
            RayPass::Activate => !self.rays,
            // Native structures: their hits are shaded, the meshes posed for
            // them, the traces made (one that is not lifted runs blind and
            // misses: [`Self::sight`]).
            RayPass::Resolve | RayPass::Skin | RayPass::Trace if self.native => false,
            RayPass::Resolve => !self.structures() && !self.resolve,
            RayPass::Skin => !self.structures() && !self.skin,
            RayPass::Trace => !self.structures() && !self.trace,
        }
    }

    /// Whether the programs that walk the structures find no page of title
    /// memory, so every ray misses: the structures are not built, and what
    /// lies where they would be is not a structure.
    pub(crate) fn misses(self) -> bool {
        !self.structures()
    }

    /// What a program that reads title memory by address sees of it
    /// (`lifted`: it traces the native structures, [`lifted`]).
    pub(crate) fn sight(self, lifted: bool) -> Sight {
        match (self.native, self.misses()) {
            (true, _) if lifted => Sight::Live,
            (true, _) => Sight::Blind,
            (false, true) => Sight::Dark,
            (false, false) => Sight::Live,
        }
    }
}

/// The builder's stages on Metal run all or none (`pipeline::Builder` says
/// why): a stage feeds the next through title memory, and one that runs on
/// what a dropped stage never wrote stores at offsets made of garbage.
/// Metal makes pipelines on workers, so a stage can be "still being made":
/// then none runs in that frame nor the next (what the dropped stage fed is
/// not there; after edsuuu/VI-BR-PORT `builder_rests`).
#[derive(Debug)]
pub(crate) struct BuilderGate {
    /// Every stage known had a pipeline when last looked at.
    whole: bool,
    /// No stage runs before this frame.
    rests_until: u64,
}

impl BuilderGate {
    pub(crate) const fn new() -> Self {
        Self { whole: false, rests_until: 0 }
    }

    /// The title made another stage: the group is looked at again.
    pub(crate) fn added(&mut self) {
        self.whole = false;
    }

    /// A stage that was let through was dropped after all in `frame`.
    pub(crate) fn dropped(&mut self, frame: u64) {
        self.whole = false;
        self.rests_until = frame.saturating_add(2);
    }

    /// At a builder dispatch in `frame`: whether it runs. `missing` counts
    /// the stages without a pipeline (asked only when the group changed).
    pub(crate) fn runs(&mut self, frame: u64, missing: impl FnOnce() -> usize) -> bool {
        if frame < self.rests_until {
            return false;
        }
        if self.whole {
            return true;
        }
        if missing() > 0 {
            self.dropped(frame);
            return false;
        }
        self.whole = true;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pass_of(name: &str) -> RayPass {
        let container = format!("..\0{name}\0..").into_bytes();
        ray_pass(|n| container.windows(n.len()).any(|w| w == n))
    }

    /// The entry points of a Series X run (frames 12860 on of
    /// `overnight-hc-wave1d-5cbaf4f5`), by what their containers carry.
    #[test]
    fn ray_programs_are_known_by_name() {
        for (name, pass) in [
            ("CS_ScreenProbes_ActivateRays_39f0e9ae_Wrapped", RayPass::Activate),
            ("CS_RaytracingResolve_Opaque_12345678_Wrapped", RayPass::Resolve),
            ("CSComputeSkinningRigidVelocity_1c34db0a_Wrapped", RayPass::Skin),
            ("CSComputeSkinningPedBlendShapesSecMotionVelocity_82a2ad6d_Wrapped", RayPass::Skin),
            ("CSComputeSkinningSlodPed_e06a21f3_Wrapped", RayPass::Skin),
            ("CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar_f22a76fc_Wrapped", RayPass::Trace),
            ("CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar_aa11bb22_Wrapped", RayPass::Trace),
        ] {
            assert_eq!(pass_of(name), pass, "{name}");
        }
    }

    /// The picture's own skinning, the voxel traces, the hair's geometry and
    /// the passes that follow the traces run.
    #[test]
    fn the_picture_s_own_passes_are_not_ray_passes() {
        for name in [
            "CS_PedStandardSkinning_3_00aa11bb_Wrapped",
            "CS_PosOnlyLodSkinningSecmo_c0105b97_Wrapped",
            "computeclothSkinning",
            "CSGenerateHairVB_c88a8f19_Wrapped",
            "CSGenerateHairIB_48426bae_Wrapped",
            "CSComputeCrossCardTree_ced45910_Wrapped",
            "CS_ScreenProbes_TraceRays_Voxels_11223344_Wrapped",
            "CS_ScreenProbes_TraceRays_Fallback_11223344_Wrapped",
            "CS_RaytraceVBuffer_Voxels_RayBinning_11223344_Wrapped",
            "CS_ScreenProbes_TemporalResolve_ReflectiveCaustics_a911b49c_Wrapped",
            "CS_ScreenProbe_RayMiss_80a88544_Wrapped",
            "CS_RayMiss_de6b91a6_Wrapped",
            // Walk the structures, and write what the picture reads: they
            // run, and miss ([`Switches::misses`]).
            "CS_TraceShadowRays_Checkerboard_559d9f01_Wrapped",
            "CS_RTDistantShadowTrace32_Tiled_a1b20bc4_Wrapped",
            "CS_RaytraceShadows_Mixed_11223344_Wrapped",
            "CS_LaserLightShadowRaytracing_32ed072b_Wrapped",
            "CS_IrradianceCache_ShadowTrace_WithFar_f607780a_Wrapped",
            "CS_Primary_GatherVBuffer_WithFar_3592426e_Wrapped",
            "CS_CollisionRaytraced_caf96a32_Wrapped",
        ] {
            assert_eq!(pass_of(name), RayPass::No, "{name}");
        }
    }

    fn switches(set: &[&str], rays: bool) -> Switches {
        Switches::read(rays, false, |name| set.contains(&name).then(|| "1".to_owned()))
    }

    /// By default nothing of the ray path is made, and the walkers miss.
    #[test]
    fn without_structures_ray_passes_are_left_out_and_rays_miss() {
        let s = switches(&[], false);
        assert!(!s.structures());
        assert!(s.misses());
        for pass in RayPass::LEFT_OUT {
            assert!(s.leaves_out(pass), "{pass:?}");
        }
        assert!(!s.leaves_out(RayPass::No));
    }

    /// Each kind runs with its own switch, without the structures (the
    /// walkers still miss); `0` and other values are not `1`.
    #[test]
    fn each_kind_has_its_switch() {
        for (name, pass) in [
            ("VICTORY_RT_RESOLVE", RayPass::Resolve),
            ("VICTORY_RT_SKIN", RayPass::Skin),
            ("VICTORY_RT_TRACE", RayPass::Trace),
        ] {
            let s = switches(&[name], false);
            assert!(!s.leaves_out(pass), "{name}");
            assert!(s.misses(), "{name}");
            for other in RayPass::LEFT_OUT.into_iter().filter(|&other| other != pass) {
                assert!(s.leaves_out(other), "{name} {other:?}");
            }
            let zero = Switches::read(false, false, |n| (n == name).then(|| "0".to_owned()));
            assert!(zero.leaves_out(pass), "{name}=0");
        }
        let spaced = Switches::read(false, false, |n| (n == "VICTORY_BVH_BUILDER").then(|| " 1 ".to_owned()));
        assert!(spaced.builder);
    }

    /// The builder alone builds the structures and everything that reads
    /// them runs; the screen probes cast rays only with the rays on.
    #[test]
    fn with_structures_everything_but_activation_follows() {
        let builder = switches(&["VICTORY_BVH_BUILDER"], false);
        assert!(builder.structures() && !builder.misses());
        for pass in [RayPass::Resolve, RayPass::Skin, RayPass::Trace] {
            assert!(!builder.leaves_out(pass), "{pass:?}");
        }
        assert!(builder.leaves_out(RayPass::Activate));
        let rays = switches(&[], true);
        assert!(rays.structures() && !rays.misses());
        for pass in RayPass::LEFT_OUT {
            assert!(!rays.leaves_out(pass), "{pass:?}");
        }
    }

    const ENV: [&str; 3] = ["VICTORY_RT_RESOLVE", "VICTORY_RT_SKIN", "VICTORY_RT_TRACE"];

    /// Every switch combination with `native` off: Wave 1F's formulas, the
    /// same answer whether a program is lifted or not.
    #[test]
    fn without_native_structures_nothing_changes() {
        for bits in 0u32..32 {
            let rays = bits & 1 != 0;
            let mut set = vec![];
            if bits & 2 != 0 {
                set.push("VICTORY_BVH_BUILDER");
            }
            set.extend(ENV.iter().enumerate().filter(|(i, _)| bits & (4 << i) != 0).map(|(_, n)| *n));
            let s = switches(&set, rays);
            assert!(!s.native);
            let builder = set.contains(&"VICTORY_BVH_BUILDER");
            let structures = rays || builder;
            assert_eq!(s.structures(), structures, "{set:?} {rays}");
            assert_eq!(s.misses(), !structures);
            assert!(!s.leaves_out(RayPass::No));
            assert_eq!(s.leaves_out(RayPass::Activate), !rays);
            for (pass, name) in [(RayPass::Resolve, ENV[0]), (RayPass::Skin, ENV[1]), (RayPass::Trace, ENV[2])] {
                assert_eq!(s.leaves_out(pass), !structures && !set.contains(&name), "{set:?} {pass:?}");
            }
            let sight = if structures { Sight::Live } else { Sight::Dark };
            assert_eq!((s.sight(false), s.sight(true)), (sight, sight), "{set:?}");
        }
    }

    /// The table of SPEC §8.2: native structures leave the console's
    /// builder out, run every pass but activation's own switch, and let only
    /// lifted programs see title memory.
    #[test]
    fn native_structures_truth_table() {
        for rays in [false, true] {
            for builder in [false, true] {
                let set: &[&str] = if builder { &["VICTORY_BVH_BUILDER"] } else { &[] };
                let s = Switches::read(rays, true, |name| set.contains(&name).then(|| "1".to_owned()));
                assert!(!s.structures(), "the builder's stages stay left out");
                assert!(s.misses());
                assert_eq!(s.leaves_out(RayPass::Activate), !rays);
                for pass in [RayPass::Resolve, RayPass::Skin, RayPass::Trace, RayPass::No] {
                    assert!(!s.leaves_out(pass), "{pass:?}");
                }
                assert_eq!(s.sight(true), Sight::Live, "a lifted trace");
                assert_eq!(s.sight(false), Sight::Blind, "an unlifted walker");
            }
        }
    }

    /// Lifted means taking the host word `USER_RT_BASE`, nothing else.
    #[test]
    fn a_lifted_program_takes_user_rt_base() {
        use victory_shader::RootType;
        assert!(lifted([RootType::Other(0x100), RootType::Other(crate::rt::USER_RT_BASE)]));
        assert!(!lifted([RootType::Other(0x100), RootType::Other(0x121)]));
        assert!(!lifted(std::iter::empty()));
        assert_eq!(crate::rt::USER_RT_BASE, 0x122);
    }

    /// A stage without a pipeline rests the whole builder for that frame
    /// and the next; once every stage has one, the group is not asked about
    /// again until the title makes another stage.
    #[test]
    fn builder_stages_run_all_or_none() {
        let mut gate = BuilderGate::new();
        assert!(!gate.runs(10, || 3), "stages still being made");
        assert!(!gate.runs(10, || panic!("not asked while resting")));
        assert!(!gate.runs(11, || panic!("not asked while resting")));
        assert!(gate.runs(12, || 0), "all made");
        assert!(gate.runs(12, || panic!("whole: not asked")));
        assert!(gate.runs(500, || panic!("whole: not asked")));
        gate.added();
        assert!(!gate.runs(501, || 1), "the new stage is not made yet");
        assert!(!gate.runs(502, || 0), "resting");
        assert!(gate.runs(503, || 0));
        // A stage dropped after it was let through.
        gate.dropped(600);
        assert!(!gate.runs(600, || 0));
        assert!(!gate.runs(601, || 0));
        assert!(gate.runs(602, || 0));
        // The frame count does not wrap.
        gate.dropped(u64::MAX);
        assert!(!gate.runs(u64::MAX - 1, || 0));
    }
}
