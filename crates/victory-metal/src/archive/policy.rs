/// Metal may accept mesh or fragmentless descriptors during collection and
/// then reject the archive because it cannot serialize all expected stages.
pub fn render_archive_supported(color_outputs: Option<u8>, geometry: bool) -> bool {
    !geometry && color_outputs.is_some_and(|mask| mask != 0)
}

/// Linked triangle geometry always has a fragment stage, including depth-only
/// variants. Rectangles and other geometry pipelines do not use this policy.
pub fn linked_geometry_archive_supported(color_outputs: Option<u8>, live_colors: u8, depth_only: bool) -> bool {
    linked_geometry_targets_supported(color_outputs, live_colors, depth_only)
}

fn linked_geometry_targets_supported(color_outputs: Option<u8>, live_colors: u8, depth_only: bool) -> bool {
    match color_outputs {
        Some(0) => depth_only,
        Some(mask) => mask & live_colors != 0,
        None => false,
    }
}

/// The compute pipeline of an archive, `loaded` from disk or empty, asked with the
/// threadgroup cap when `cap` (`VICTORY_METAL_PSO_TG_CAP`); whether the archive held it.
///
/// `capped(lookup)` makes it through `VM_NewComputePipelineTgCap2`, `None` when it must
/// be made without the cap (Metal made it for fewer threads, or the bridge cannot carry
/// the cap); `uncapped(lookup)` through selector 29. `lookup` asks the loaded archive
/// only (a miss is an `Err`); otherwise the pipeline is built and collected into it.
///
/// A pipeline made again without the cap is collected without it, so a capped lookup
/// misses it in every later run: the uncapped lookup follows before anything is built.
/// Off, one uncapped lookup and one uncapped build, as before the cap.
pub(crate) fn compute_pipeline<P, E>(
    loaded: bool,
    cap: bool,
    mut capped: impl FnMut(bool) -> Option<Result<P, E>>,
    mut uncapped: impl FnMut(bool) -> Result<P, E>,
) -> Result<(P, bool), E> {
    let mut cap = cap;
    if loaded {
        if cap {
            match capped(true) {
                Some(Ok(pipeline)) => return Ok((pipeline, true)),
                Some(Err(_miss)) => {}
                None => cap = false,
            }
        }
        if let Ok(pipeline) = uncapped(true) {
            return Ok((pipeline, true));
        }
    }
    if cap && let Some(built) = capped(false) {
        return built.map(|pipeline| (pipeline, false));
    }
    uncapped(false).map(|pipeline| (pipeline, false))
}

/// Why [`capped_attempt`] makes a mesh pipeline without its threadgroup caps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Uncapped {
    /// No caps asked, or an earlier attempt of this pipeline turned them off.
    Off,
    /// The capped lookup missed: the same lookup without the caps.
    Miss,
    /// Metal made the capped pipeline for fewer threads, or the bridge cannot carry the caps.
    Fewer,
    /// The capped build failed: Metal rejects a descriptor whose cap differs from a
    /// mesh function's own `[[max_total_threads_per_threadgroup(N)]]`
    /// (`MTLRenderPipeline.h`), so it is built once without the caps before it fails.
    Rejected,
}

/// One attempt of [`crate::archive::RenderArchiveAttempt::compile`] for a mesh pipeline
/// asked with threadgroup caps while `cap` holds (`VICTORY_METAL_MESH_TG_CAP`).
///
/// `capped()` makes it through `VM_NewMeshPipelineTgCap2`, `None` when it must be made
/// without the caps (Metal made it for fewer threads, or the bridge cannot carry them).
/// `uncapped(why)` makes it without the caps, checked against the threads its draws
/// dispatch whenever the bridge carries the call. A `lookup` asks the archive only (a
/// miss is an `Err`).
///
/// In a lookup a capped miss is followed by the uncapped lookup: a pipeline an earlier
/// run made again without the caps was collected without them, so it is found, not
/// built again. In a build a capped error is followed by one uncapped build: its success
/// says the caps were the trouble (the pipeline is used and no failure is recorded), its
/// error is the pipeline's own and stands. Either fallback, and a capped build error,
/// turns `cap` false for every later attempt of this pipeline, so nothing is retried
/// twice. Off (`cap` false), the uncapped attempt alone, as before the caps.
pub(crate) fn capped_attempt<P, E>(
    cap: &std::cell::Cell<bool>,
    lookup: bool,
    capped: impl FnOnce() -> Option<Result<P, E>>,
    uncapped: impl FnOnce(Uncapped) -> Result<P, E>,
) -> Result<P, E> {
    if !cap.get() {
        return uncapped(Uncapped::Off);
    }
    let why = match capped() {
        Some(Ok(pipeline)) => return Ok(pipeline),
        Some(Err(_miss)) if lookup => return uncapped(Uncapped::Miss),
        Some(Err(_rejected)) => Uncapped::Rejected,
        None => Uncapped::Fewer,
    };
    cap.set(false);
    uncapped(why)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One call of [`compute_pipeline`]: (selector, lookup).
    type Call = (u32, bool);

    /// What an archive and Metal answer: the capped and the uncapped pipeline stored,
    /// and whether Metal makes a capped one for fewer threads (or the bridge refuses it).
    fn run(loaded: bool, cap: bool, stored: (bool, bool), falls_back: bool) -> (Result<(u32, bool), &'static str>, Vec<Call>) {
        let calls = std::cell::RefCell::new(Vec::new());
        let made = compute_pipeline(
            loaded,
            cap,
            |lookup| {
                calls.borrow_mut().push((178, lookup));
                if falls_back {
                    None
                } else if lookup && !stored.0 {
                    Some(Err("miss"))
                } else {
                    Some(Ok(178))
                }
            },
            |lookup| {
                calls.borrow_mut().push((29, lookup));
                if lookup && !stored.1 { Err("miss") } else { Ok(29) }
            },
        );
        (made, calls.into_inner())
    }

    #[test]
    fn a_warmed_uncapped_fallback_is_looked_up_not_built_again() {
        // A run made it again without the cap and collected it so: the capped lookup
        // misses, the uncapped one hits, nothing is compiled.
        let (made, calls) = run(true, true, (false, true), false);
        assert_eq!(made, Ok((29, true)));
        assert_eq!(calls, [(178, true), (29, true)]);
        // Metal answers the capped lookup with a pipeline for fewer threads.
        let (made, calls) = run(true, true, (false, true), true);
        assert_eq!(made, Ok((29, true)));
        assert_eq!(calls, [(178, true), (29, true)]);
    }

    #[test]
    fn capped_pipelines_are_looked_up_then_built_capped() {
        assert_eq!(run(true, true, (true, false), false), (Ok((178, true)), vec![(178, true)]));
        assert_eq!(
            run(true, true, (false, false), false),
            (Ok((178, false)), vec![(178, true), (29, true), (178, false)])
        );
        assert_eq!(run(false, true, (false, false), false), (Ok((178, false)), vec![(178, false)]));
        // made for fewer threads (or refused by the bridge): built again without the cap
        assert_eq!(
            run(true, true, (false, false), true),
            (Ok((29, false)), vec![(178, true), (29, true), (29, false)])
        );
        assert_eq!(run(false, true, (false, false), true), (Ok((29, false)), vec![(178, false), (29, false)]));
    }

    #[test]
    fn a_capped_build_error_is_not_retried_without_the_cap() {
        let made = compute_pipeline::<u32, &str>(false, true, |_| Some(Err("compile")), |_| Ok(29));
        assert_eq!(made, Err("compile"));
    }

    #[test]
    fn without_the_cap_the_order_is_as_before() {
        assert_eq!(run(true, false, (true, true), false), (Ok((29, true)), vec![(29, true)]));
        assert_eq!(run(true, false, (true, false), false), (Ok((29, false)), vec![(29, true), (29, false)]));
        assert_eq!(run(false, false, (false, false), false), (Ok((29, false)), vec![(29, false)]));
    }

    /// A mesh pipeline through `RenderArchiveAttempt::compile`'s attempts: lookups
    /// (`true`) over the archive batches, then one build (`false`). `stored` = (capped,
    /// uncapped) pipeline in the archive; `falls_back`: Metal makes the capped one for
    /// fewer threads (or the bridge refuses the caps); `build_fails` = (capped, uncapped)
    /// build errors. Calls: (selector, lookup, why the caps were left out).
    fn mesh_run(
        cap: bool, batches: usize, stored: (bool, bool), falls_back: bool, build_fails: (bool, bool),
    ) -> (Result<(u32, bool), &'static str>, Vec<(u32, bool, Option<Uncapped>)>) {
        let calls = std::cell::RefCell::new(Vec::new());
        let on = std::cell::Cell::new(cap);
        let attempt = |lookup: bool| {
            capped_attempt(
                &on,
                lookup,
                || {
                    calls.borrow_mut().push((179, lookup, None));
                    if falls_back {
                        None
                    } else if (lookup && !stored.0) || (!lookup && build_fails.0) {
                        Some(Err("capped"))
                    } else {
                        Some(Ok(179))
                    }
                },
                |why| {
                    calls.borrow_mut().push((35, lookup, Some(why)));
                    if (lookup && !stored.1) || (!lookup && build_fails.1) { Err("uncapped") } else { Ok(35) }
                },
            )
        };
        let found = (0..batches).find_map(|_| attempt(true).ok());
        let made = match found {
            Some(pipeline) => Ok((pipeline, true)),
            None => attempt(false).map(|pipeline| (pipeline, false)),
        };
        (made, calls.into_inner())
    }

    const OK: (bool, bool) = (false, false);
    use Uncapped::*;

    #[test]
    fn a_capped_mesh_pipeline_is_looked_up_then_built_capped() {
        assert_eq!(mesh_run(true, 1, (true, false), false, OK), (Ok((179, true)), vec![(179, true, None)]));
        assert_eq!(
            mesh_run(true, 1, (false, false), false, OK),
            (Ok((179, false)), vec![(179, true, None), (35, true, Some(Miss)), (179, false, None)])
        );
        assert_eq!(mesh_run(true, 0, (false, false), false, OK), (Ok((179, false)), vec![(179, false, None)]));
    }

    #[test]
    fn a_warmed_uncapped_mesh_fallback_is_looked_up_not_built_again() {
        assert_eq!(
            mesh_run(true, 1, (false, true), false, OK),
            (Ok((35, true)), vec![(179, true, None), (35, true, Some(Miss))])
        );
        // Metal answers the capped lookup with a pipeline for fewer threads: the caps are
        // off for this pipeline's later batches and its build.
        assert_eq!(
            mesh_run(true, 2, (false, false), true, OK),
            (
                Ok((35, false)),
                vec![(179, true, None), (35, true, Some(Fewer)), (35, true, Some(Off)), (35, false, Some(Off))]
            )
        );
        assert_eq!(
            mesh_run(true, 0, (false, false), true, OK),
            (Ok((35, false)), vec![(179, false, None), (35, false, Some(Fewer))])
        );
    }

    /// Metal rejects a capped descriptor whose cap differs from the mesh function's own
    /// `max_total_threads_per_threadgroup`: the build without the caps makes it.
    #[test]
    fn a_capped_mesh_build_error_is_built_once_without_the_caps() {
        assert_eq!(
            mesh_run(true, 0, (false, false), false, (true, false)),
            (Ok((35, false)), vec![(179, false, None), (35, false, Some(Rejected))])
        );
        assert_eq!(
            mesh_run(true, 2, (false, false), false, (true, false)),
            (
                Ok((35, false)),
                vec![
                    (179, true, None),
                    (35, true, Some(Miss)),
                    (179, true, None),
                    (35, true, Some(Miss)),
                    (179, false, None),
                    (35, false, Some(Rejected)),
                ]
            )
        );
    }

    /// A compile error of the shader itself fails without the caps too: that error
    /// stands, after exactly one retry.
    #[test]
    fn a_mesh_build_error_of_both_attempts_stands_after_one_retry() {
        assert_eq!(
            mesh_run(true, 0, (false, false), false, (true, true)),
            (Err("uncapped"), vec![(179, false, None), (35, false, Some(Rejected))])
        );
        assert_eq!(
            mesh_run(true, 0, (false, false), true, (false, true)),
            (Err("uncapped"), vec![(179, false, None), (35, false, Some(Fewer))])
        );
        let on = std::cell::Cell::new(true);
        let made: Result<u32, &str> = capped_attempt(&on, false, || Some(Err("capped")), |_| Err("uncapped"));
        assert_eq!(made, Err("uncapped"));
        assert!(!on.get(), "a retried pipeline never asks the caps again");
    }

    #[test]
    fn without_the_mesh_caps_the_attempts_are_as_before() {
        assert_eq!(mesh_run(false, 1, (true, true), false, OK), (Ok((35, true)), vec![(35, true, Some(Off))]));
        assert_eq!(
            mesh_run(false, 2, (true, false), false, OK),
            (Ok((35, false)), vec![(35, true, Some(Off)), (35, true, Some(Off)), (35, false, Some(Off))])
        );
        assert_eq!(mesh_run(false, 0, (false, false), false, OK), (Ok((35, false)), vec![(35, false, Some(Off))]));
        assert_eq!(
            mesh_run(false, 0, (false, false), false, (true, true)),
            (Err("uncapped"), vec![(35, false, Some(Off))])
        );
    }

    #[test]
    fn fragmentless_render_pipelines_bypass_the_archive() {
        assert!(!render_archive_supported(None, false));
        assert!(!render_archive_supported(Some(0), false));
        assert!(render_archive_supported(Some(1), false));
    }

    #[test]
    fn colorless_and_geometry_pipelines_bypass_the_archive() {
        assert!(!render_archive_supported(Some(0), false));
        assert!(!render_archive_supported(Some(1), true));
    }

    #[test]
    fn linked_geometry_archives_take_depth_only_pipelines() {
        assert!(linked_geometry_archive_supported(Some(0), 0, true));
    }

    #[test]
    fn linked_geometry_archives_allow_depth_only_or_live_color_exports() {
        assert!(linked_geometry_targets_supported(Some(0), 0, true));
        assert!(linked_geometry_targets_supported(Some(2), 2, false));
        assert!(!linked_geometry_targets_supported(None, 0, true));
        assert!(!linked_geometry_targets_supported(Some(0), 0, false));
        assert!(!linked_geometry_targets_supported(Some(1), 0, true));
        assert!(!linked_geometry_targets_supported(Some(2), 1, false));
    }
}
