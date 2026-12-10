//! The lifted node test (`VICTORY_RT_LIFT=1` or `slim`, [`crate::rays`]):
//! an `image_bvh64_intersect_ray` of the title's per-lane traversal loop, or
//! an `image_bvh_intersect_ray` of its wave-coherent one, that answers from
//! the thread's DXIL ray query when its node is one of the host's structure
//! images ([`crate::rays::abi`]), and the program's title-memory loads that
//! read the given triangle node.
//!
//! Shape of the code (inside the node test's lane guard; `state` is the
//! thread's, see [`RayQuery`] and [`abi::DONE`]):
//!
//! ```text
//! box node on 256 + 0x100, 'VRT1' and a slot at its image's stub:
//!   top level, root (kind 5):  TraceRayInline(heap[user[USER_RT_BASE] + slot], the site's flags and mask,
//!                              ray, 0..extent or 0); step
//!   top level, mark (kind 4):  a triangle given: (shown: done) commit the candidate if extent <= its distance; step
//!                              elected (wave-coherent), or waits (per-lane): (shown: done) step
//!                              waits (wave-coherent): present it again;  done: [-, -, -, -]
//!   step:                      Proceed(): the candidate, present it
//!                              | (the site's opaque path) the hit the query committed, unless the
//!                                title committed that triangle itself, shown: present it
//!                              | done, [-, -, -, -]
//!   present (per-lane):        state = waits, [instance node, mark, -, -]
//!   present (wave-coherent):   state = waits, [-, mark, -, -], the lane votes for its instance
//!   bottom level, elected (wave-coherent) or waits (per-lane):  state = the triangle node, [triangle node, -, -, -]
//!   bottom level, otherwise:   [-, -, -, -]
//! triangle node = state:  [t * den, den, u * den, v * den], den = +1 front face, -1 back face
//!                         (the committed hit's where shown, else the candidate's)
//! any other node:  the console's test (`intersect.rs`); `slim`: a miss
//! a load's dwords in the 64 bytes of the triangle node = state:  its metadata (C5), opaque where shown
//! ```
//!
//! After a wave-coherent node test, for the whole wave (outside the guard):
//!
//! ```text
//! e = WaveActiveMin(the lane's vote, or ~0)
//! a lane whose vote is e: elected, its result [instance node e, mark, -, -]
//! some vote: the scalar load of the image root's children reads [instance node e, mark, -1, -1]
//! ```
//!
//! The title's loop then visits the elected instance (its node is the most
//! popular child: `n_e * 32^3` against the mark's `(n_e + n_o) * 32^2`) with
//! the elected lanes, and keeps the mark on its stack with every lane that
//! has a candidate; at the mark the others vote again (M2 DESIGN §3).
//!
//! The query's flags are the site's ([`crate::rays::flags`]): with none
//! known, every triangle is a candidate (`RAY_FLAG_FORCE_NON_OPAQUE`) and the
//! title's code decides each. A candidate the title kept is the one whose
//! distance its extent now is; committing it makes the hardware cull
//! everything beyond. Where the site leaves opaque triangles to the hardware,
//! the hit it committed itself is shown to the title once the query is done,
//! as an opaque triangle the title accepts without its judgment. The query
//! and its state outlive a traversal; a new one starts at a top-level root.

use std::collections::BTreeSet;
use crate::fxhash::{FxHashMap, FxHashSet};

use super::super::PAIRED;
use super::{Attr, Bin, Lower, NodeAt, Ray, Term, V, flags, pred};
use crate::bvh;
use crate::emit::bitcode::{Cast, Module, Ty};
use crate::emit::shader::{RAY_QUERY_FLAGS, RayQuery, USER_RT_BASE};
use crate::emit::{RtLift, RtMode};
use crate::native::RootType;
use crate::rays::flags::{self as rt_flags, DynamicFlags, SiteFlags};
use crate::rays::{abi, census};
use crate::resource::Site;

/// A node test the census would lift in a program whose host threads each
/// carry two console lanes: a ray query is a thread's.
pub const TWO_LANES: &str = "a wave64 form with two console lanes per host thread";
/// A wave-coherent node test the census would lift where the host's wave is
/// not the console's (its lanes elect an instance for the console's wave).
pub const NOT_ONE_WAVE: &str = "a wave-coherent node test where a host wave is not the console's";

/// `annotateHandle` properties of a ray-tracing structure (resource kind 16).
const STRUCTURE: (u32, u32) = (16, 0);

/// DXR `RAY_FLAG_*` bits the lift sets itself.
pub(in crate::emit) mod ray_flag {
    pub const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x4;
    pub const SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;
}

/// `dx.op` codes of the ray query (`DxilConstants.h`, SM 6.5).
pub(in crate::emit) mod op {
    pub const ALLOCATE: u32 = 178;
    pub const TRACE_INLINE: u32 = 179;
    pub const PROCEED: u32 = 180;
    pub const COMMIT_TRIANGLE: u32 = 182;
    pub const COMMITTED_STATUS: u32 = 184;
    pub const CANDIDATE_FRONT_FACE: u32 = 191;
    pub const COMMITTED_FRONT_FACE: u32 = 192;
    pub const CANDIDATE_BARYCENTRICS: u32 = 193;
    pub const COMMITTED_BARYCENTRICS: u32 = 194;
    pub const CANDIDATE_T: u32 = 199;
    pub const COMMITTED_T: u32 = 200;
    pub const CANDIDATE_INSTANCE_INDEX: u32 = 201;
    pub const CANDIDATE_GEOMETRY_INDEX: u32 = 203;
    pub const CANDIDATE_PRIMITIVE_INDEX: u32 = 204;
    pub const COMMITTED_INSTANCE_INDEX: u32 = 207;
    pub const COMMITTED_GEOMETRY_INDEX: u32 = 209;
    pub const COMMITTED_PRIMITIVE_INDEX: u32 = 210;
    /// `CommittedStatus`: a triangle committed.
    pub const COMMITTED_TRIANGLE_HIT: u32 = 1;
}

/// `waveActiveOp` (119) kinds.
const WAVE_MIN: u8 = 2;
const WAVE_MAX: u8 = 3;

/// No vote, no election: above every instance index.
const NO_VOTE: u32 = u32::MAX;

#[cfg(test)]
thread_local! {
    /// The tests' stand-in for [`crate::rays::flags::site_flags`] (Track B's
    /// analysis): `Some(flags)` for every site.
    pub(in crate::emit) static TEST_SITE_FLAGS: std::cell::Cell<Option<Option<SiteFlags>>> =
        const { std::cell::Cell::new(None) };
    /// The tests' stand-in for [`crate::rays::flags::site_dynamic_flags`].
    pub(in crate::emit) static TEST_DYNAMIC_FLAGS: std::cell::Cell<Option<Option<DynamicFlags>>> =
        const { std::cell::Cell::new(None) };
}

/// How a lifted node test traces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::emit) struct Trace {
    /// All its `RAY_FLAG_*` bits.
    pub ray_flags: u32,
    /// The instance inclusion mask.
    pub mask: u32,
    /// The hardware commits opaque triangles itself: show the title the hit.
    pub shows: bool,
    /// Flags looked up at run time from the ray's ([`Trace::dynamic`]).
    pub dynamic: Option<Dynamic>,
    /// The instance inclusion mask is this value's low byte instead of
    /// `mask` ([`SiteFlags::mask_value`]).
    pub mask_value: Option<crate::ir::Value>,
}

/// A site's run-time flags ([`DynamicFlags`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::emit) struct Dynamic {
    /// The value the title keeps the ray's flags in.
    pub ray: crate::ir::Value,
    /// [`DynamicFlags::packed`].
    pub table: u64,
    /// [`DynamicFlags::first_hit`].
    pub first_hit: bool,
}

impl Trace {
    /// The trace of a site with these flags ([`crate::rays::flags`]; none
    /// known: M1's, every triangle a candidate, every instance).
    pub(in crate::emit) fn of(flags: Option<SiteFlags>) -> Self {
        match flags {
            None => Trace {
                ray_flags: RAY_QUERY_FLAGS,
                mask: 0xff,
                shows: false,
                dynamic: None,
                mask_value: None,
            },
            Some(f) => {
                let first = if f.first_hit {
                    ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH
                } else {
                    0
                };
                Trace {
                    ray_flags: f.ray_flags | first | ray_flag::SKIP_PROCEDURAL_PRIMITIVES,
                    mask: u32::from(f.mask),
                    shows: f.opaque_path,
                    dynamic: None,
                    mask_value: f.mask_value,
                }
            }
        }
    }

    /// The trace of a site with run-time flags
    /// (`VICTORY_SHADER_RT_DYNAMIC_FLAGS`, [`crate::rays::flags::site_dynamic_flags`]):
    /// only `SKIP_PROCEDURAL_PRIMITIVES` is constant, so a program's query is
    /// allocated with no more ([`allocated_flags`]); the node test looks the
    /// culling, opacity and first-hit flags up from the ray's
    /// ([`dynamic_trace_flags`]).
    pub(in crate::emit) fn dynamic(d: DynamicFlags) -> Self {
        Trace {
            ray_flags: ray_flag::SKIP_PROCEDURAL_PRIMITIVES,
            mask: u32::from(d.mask),
            shows: d.opaque_path,
            dynamic: Some(Dynamic {
                ray: d.ray,
                table: d.packed(),
                first_hit: d.first_hit,
            }),
            mask_value: d.mask_value,
        }
    }
}

/// The flags a program's query is allocated with: those every site traces
/// with (`AllocateRayQuery` takes a constant; `TraceRayInline` adds the rest).
pub(in crate::emit) fn allocated_flags(traces: impl IntoIterator<Item = Trace>) -> u32 {
    traces
        .into_iter()
        .fold(RAY_QUERY_FLAGS, |all, t| all & t.ray_flags)
}

/// Whether a program's query needs [`Lifted::permits`]: some site shows the
/// committed hit, and some site's trace may judge every triangle (run-time
/// flags, a row of which may be `FORCE_NON_OPAQUE`, constant flags that
/// leave no opaque triangle to the hardware, M1's among them, or a run-time
/// mask, which traces M1's query where the lowering lacks its register). The query is
/// one for every site: a showing site's step may finish another site's
/// trace, whose committed hit is then the title's own. Decided over all the
/// sites, not per site.
pub(in crate::emit) fn needs_permits(
    traces: impl IntoIterator<Item = Trace>,
    allocated: u32,
) -> bool {
    let (mut shows, mut judges_all) = (false, false);
    for t in traces {
        shows |= t.shows;
        judges_all |= t.dynamic.is_some()
            || t.mask_value.is_some()
            || !rt_flags::permits_hw_opaque(t.ray_flags | allocated);
    }
    shows && judges_all
}

/// Whether some site of a program shows the committed hit: then every site
/// of it, showing or not, checks the query its step finds finished for a
/// committed hit (`committed && permits` where [`needs_permits`]). The query
/// is one for every site: a showing site's trace may be finished by another
/// site's step, after the hardware committed an opaque triangle for it.
pub(in crate::emit) fn shows_any(traces: impl IntoIterator<Item = Trace>) -> bool {
    traces.into_iter().any(|t| t.shows)
}

/// What a site's `TraceRayInline` writes to [`Lifted::permits`]: a site
/// that does not show the committed hit 0 (its trace judges every
/// triangle); a showing site with constant flags whether they leave opaque
/// triangles to the hardware ([`rt_flags::permits_hw_opaque`] with the
/// allocated ones); `None` for a showing site with run-time flags whose
/// register the lowering has (`ray`): computed from its traced flags. Run-time
/// flags without that register trace M1's query: 0.
pub(in crate::emit) fn permits_at_trace(trace: Trace, allocated: u32, ray: bool) -> Option<bool> {
    match trace.dynamic {
        _ if !trace.shows => Some(false),
        Some(_) if ray => None,
        Some(_) => Some(false),
        None => Some(rt_flags::permits_hw_opaque(trace.ray_flags | allocated)),
    }
}

/// The wave-coherent family's election: what a node test leaves for the
/// scalar load of its image root's children (per thread, the wave's values).
#[derive(Clone, Copy)]
struct Election {
    /// The lane's vote at the node test being lowered: its candidate's
    /// instance index, or [`NO_VOTE`].
    vote: V,
    /// The last election's instance index ([`NO_VOTE`]: none yet).
    elected: V,
    /// The image root's address (low, high) the election was at.
    root: (V, V),
}

/// A program's lifted node tests and its ray query.
pub(in crate::emit) struct Lifted {
    q: RayQuery,
    sites: FxHashMap<Site, Trace>,
    /// The machine offsets of the lifted node tests lowered.
    lowered: BTreeSet<usize>,
    /// The flags the query was allocated with.
    allocated: u32,
    /// Where some site shows the committed hit: `shown`
    /// ([`abi::SHOWN`]), an i32 beside the state.
    shown: Option<V>,
    /// The presented instance's C3.1 contribution/flags dword, per lane.
    instance_flags: V,
    /// Where some node test is wave-coherent: the instance index of the hit
    /// the lane presents, and the election.
    instance: Option<V>,
    election: Option<Election>,
    /// The global loads that may read a given triangle node (none: every one).
    c5: Option<FxHashSet<Site>>,
    /// `VICTORY_RT_LIFT=slim`: a lifted node test has no console test.
    slim: bool,
    /// `VICTORY_SHADER_RT_DYNAMIC_FLAGS`: what the node tests read from
    /// title memory and keep.
    cache: Option<Cache>,
    /// Where [`needs_permits`]: whether the query's last trace may leave
    /// opaque triangles to the hardware (i32 0 or 1, set at every site's
    /// `TraceRayInline` as [`permits_at_trace`] says). A hit committed by a
    /// query that may not is the title's own, and no site shows it as
    /// opaque; one committed by a query that may is shown by whichever site
    /// finds the query finished ([`shows_any`]).
    permits: Option<V>,
    /// Where some site shows the committed hit: the instance, geometry and
    /// primitive index of the triangle the title committed itself
    /// (`CommitNonOpaqueTriangleHit`) since the query's last trace; instance
    /// [`NO_VOTE`] for none ([`shows_committed`]).
    explicit: Option<[V; 3]>,
}

/// The query state's copies of what lifted node tests read from title
/// memory (`VICTORY_SHADER_RT_DYNAMIC_FLAGS`; the title does not write its
/// structures' images while it traces them): the image roots whose stub
/// last named a host top level (with its slot) and a host bottom level, and
/// the instance (index, image root) whose flags `instance_flags` holds.
/// Cells of i32; no root yet is low dword 1 (a root is on 256 bytes), no
/// instance [`NO_VOTE`].
#[derive(Clone, Copy)]
struct Cache {
    top: (V, V, V),
    bottom: (V, V),
    instance: (V, V, V),
}

/// A ray-query state the hit reads from.
#[derive(Clone, Copy)]
enum Hit {
    T,
    Front,
    Weight(u8),
    Geometry,
    Primitive,
}

impl<'a> Lower<'a> {
    /// Takes the census of the program's node tests and, when some are
    /// lifted, makes the ray query and its state in the entry block, before
    /// any of the program's code.
    pub(in crate::emit) fn rt_setup(&mut self) {
        let sites = census::sites(self.x.p, self.x.res, self.x.native.stage);
        if sites.is_empty() {
            return;
        }
        let two_lanes = PAIRED.get() || self.packed.is_some();
        // (a wave-coherent node test elects for the console's wave)
        let one_wave = self.console_lanes && self.exchange.is_none() && !self.x.native.wave64;
        let mut lifted = FxHashSet::default();
        for (site, offset, verdict) in sites {
            match verdict {
                census::Verdict::Lift if two_lanes => self.rt_report.refused.push((offset, TWO_LANES)),
                census::Verdict::Lift if census::shared(self.x.p, site) && !one_wave => {
                    self.rt_report.refused.push((offset, NOT_ONE_WAVE))
                }
                census::Verdict::Lift => {
                    lifted.insert(site);
                }
                census::Verdict::Refuse(why) => self.rt_report.refused.push((offset, why)),
            }
        }
        self.rt_report.refused.sort_unstable();
        self.rt_report.refused.dedup();
        if lifted.is_empty() {
            return;
        }
        let (p, res) = (self.x.p, self.x.res);
        // One structure, reach and operand table for every site's analyses:
        // each would make them anew (W12-154).
        let lanes = crate::structure::structure(p).ok();
        let prep = crate::rays::taint::Prep::new(p, lanes.as_ref());
        // The analyses read the plain per-lane form; `VICTORY_SHADER_RT_FIRST_HIT`'s lane walk
        // is an execution model of it, right only where the lowering emits that form (no
        // branch taken wave-wide beyond the plain form's own).
        prep.lowered_as_lanes.set(lanes.as_ref().is_some_and(|l| {
            let st = self.x.st;
            (0..p.blocks.len()).all(|b| l.is_wave_branch(b) == st.is_wave_branch(b))
        }));
        let prep = &prep;
        // The site's flags (`None`: M1's query), and why the analysis proved none (one
        // analysis per site: it is the costliest step of a lifted translation).
        let site_flags = |site: Site| -> (Option<SiteFlags>, Vec<&'static str>, Option<&'static str>) {
            #[cfg(test)]
            if let Some(f) = TEST_SITE_FLAGS.get() {
                return (f, Vec::new(), None);
            }
            // `VICTORY_SHADER_RT_M2_FORCE=opaque`: the opaque path where none is proven.
            match rt_flags::analyze(p, res, prep, site) {
                Some(a) => (rt_flags::forced(rt_flags::flags_of(&a)), a.why, a.first_hit_why),
                None => (rt_flags::forced(None), vec!["no traversal found"], None),
            }
        };
        let site_dynamic = |site: Site| {
            #[cfg(test)]
            if let Some(f) = TEST_DYNAMIC_FLAGS.get() {
                return f;
            }
            crate::rays::flags::site_dynamic_flags(p, res, prep, site)
        };
        let dynamic_flags = crate::emit::rt_dynamic_flags();
        let mut records = Vec::with_capacity(lifted.len());
        let traces: FxHashMap<Site, Trace> = lifted
            .iter()
            .map(|&s| {
                let (flags, why, first_hit_why) = site_flags(s);
                let trace = match flags {
                    None if dynamic_flags => site_dynamic(s).map_or(Trace::of(None), Trace::dynamic),
                    f => Trace::of(f),
                };
                records.push(crate::emit::RtTrace {
                    offset: p.blocks[s.0].insts[s.1].machine.offset,
                    shared: census::shared(p, s),
                    ray_flags: trace.ray_flags,
                    mask: trace.mask,
                    mask_dynamic: trace.mask_value.is_some(),
                    shows: trace.shows,
                    dynamic: trace.dynamic.is_some(),
                    why: if flags.is_none() { why } else { Vec::new() },
                    first_hit_why: flags.and(first_hit_why),
                });
                (s, trace)
            })
            .collect();
        records.sort_unstable_by_key(|r| r.offset);
        self.rt_report.traces = records;
        let allocated = allocated_flags(traces.values().copied());
        let shared = lifted.iter().any(|&s| census::shared(p, s));
        let shows = shows_any(traces.values().copied());
        let c5 = crate::rays::taint::c5_loads(p, res, prep, &lifted);

        let e = self.s.entry;
        let i32t = self.s.t.i32;
        let ray_flags = self.s.m.i32(allocated);
        let query = self.s.op(
            e,
            "allocateRayQuery",
            Attr::NoUnwind,
            i32t,
            op::ALLOCATE,
            &[ray_flags],
        );
        let (state, state_high) = (self.s.m.alloca(e, i32t), self.s.m.alloca(e, i32t));
        let zero = self.s.m.i32(0);
        self.s.m.store(e, state, zero);
        self.s.m.store(e, state_high, zero);
        let instance_flags = self.s.m.alloca(e, i32t);
        self.s.m.store(e, instance_flags, zero);
        let cache = dynamic_flags.then(|| {
            let mut cell = |init: u32| {
                let v = self.s.m.i32(init);
                let a = self.s.m.alloca(e, i32t);
                self.s.m.store(e, a, v);
                a
            };
            Cache {
                top: (cell(1), cell(0), cell(0)),
                bottom: (cell(1), cell(0)),
                instance: (cell(NO_VOTE), cell(1), cell(0)),
            }
        });
        let shown = shows.then(|| {
            let shown = self.s.m.alloca(e, i32t);
            self.s.m.store(e, shown, zero);
            shown
        });
        let permits = needs_permits(traces.values().copied(), allocated).then(|| {
            let permits = self.s.m.alloca(e, i32t);
            self.s.m.store(e, permits, zero);
            permits
        });
        let explicit = shows.then(|| {
            let none = self.s.m.i32(NO_VOTE);
            [none, zero, zero].map(|init| {
                let cell = self.s.m.alloca(e, i32t);
                self.s.m.store(e, cell, init);
                cell
            })
        });
        let (instance, election) = if shared {
            let none = self.s.m.i32(NO_VOTE);
            let mut cell = |init: V| {
                let a = self.s.m.alloca(e, i32t);
                self.s.m.store(e, a, init);
                a
            };
            let instance = cell(none);
            let election = Election {
                vote: cell(none),
                elected: cell(none),
                root: (cell(zero), cell(zero)),
            };
            self.s.flags |= flags::WAVE_OPS;
            (Some(instance), Some(election))
        } else {
            (None, None)
        };
        self.s.flags |= flags::RAYTRACING_1_1;
        self.rt = Some(Lifted {
            q: RayQuery {
                query,
                state,
                state_high,
            },
            sites: traces,
            lowered: BTreeSet::new(),
            allocated,
            shown,
            instance_flags,
            instance,
            election,
            c5,
            slim: crate::emit::rt_lift() == RtMode::Slim,
            cache,
            permits,
            explicit,
        });
    }

    /// Whether the node test at `site` is lifted; it is then counted.
    pub(super) fn rt_lifted(&mut self, site: Site, offset: usize) -> bool {
        match &mut self.rt {
            Some(rt) if rt.sites.contains_key(&site) => {
                rt.lowered.insert(offset);
                true
            }
            _ => false,
        }
    }

    /// Whether the global load at `site` of a lifted program may read a given
    /// triangle node ([`crate::rays::taint`]).
    pub(in crate::emit) fn rt_c5(&self, site: Site) -> bool {
        self.rt
            .as_ref()
            .is_some_and(|rt| rt.c5.as_ref().is_none_or(|c5| c5.contains(&site)))
    }

    /// The report for [`super::super::Lowered::rt`].
    pub(in crate::emit) fn rt_finish(&mut self) -> RtLift {
        let mut report = std::mem::take(&mut self.rt_report);
        if let Some(rt) = &self.rt {
            report.lifted = rt.lowered.len() as u32;
        }
        report
    }

    fn rt(&self) -> &Lifted {
        self.rt.as_ref().expect("a lifted node test")
    }

    fn rq_scalar(&mut self, block: usize, ty: &str, ret: Ty, code: u32) -> V {
        let q = self.rt().q.query;
        self.s.op(
            block,
            &format!("rayQuery_StateScalar.{ty}"),
            Attr::ReadOnly,
            ret,
            code,
            &[q],
        )
    }

    /// The given hit's `what`s: the committed hit's where `shown` is set,
    /// the candidate's otherwise (without a shown flag, the candidate's, in
    /// the current block). Leaves `self.cur` at the block it ends in.
    fn rq_hit(&mut self, what: &[Hit]) -> Vec<V> {
        let Some(shown) = self.rt().shown else {
            let c = self.cur;
            return what.iter().map(|&h| self.rq_hit_in(c, h, false)).collect();
        };
        let head = self.cur;
        let flag = self.s.m.load(head, shown);
        let zero = self.s.m.i32(0);
        let is_shown = self.s.m.cmp(head, pred::NE, flag, zero);
        let (committed, candidate, join) =
            (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s
            .m
            .terminate(head, Term::CondBr(is_shown, committed, candidate));
        let from_committed: Vec<V> = what.iter().map(|&h| self.rq_hit_in(committed, h, true)).collect();
        self.s.m.terminate(committed, Term::Br(join));
        let from_candidate: Vec<V> = what.iter().map(|&h| self.rq_hit_in(candidate, h, false)).collect();
        self.s.m.terminate(candidate, Term::Br(join));
        self.cur = join;
        from_committed
            .into_iter()
            .zip(from_candidate)
            .map(|(a, b)| {
                let ty = self.s.m.type_of(a);
                let phi = self.s.m.phi(join, ty);
                self.s.m.set_phi(phi, vec![(a, committed), (b, candidate)]);
                phi
            })
            .collect()
    }

    fn rq_hit_in(&mut self, b: usize, what: Hit, committed: bool) -> V {
        let (i32t, f32t, i1t) = (self.s.t.i32, self.s.t.f32, self.s.t.i1);
        let pick = |candidate: u32, done: u32| if committed { done } else { candidate };
        match what {
            Hit::T => self.rq_scalar(b, "f32", f32t, pick(op::CANDIDATE_T, op::COMMITTED_T)),
            Hit::Front => self.rq_scalar(
                b,
                "i1",
                i1t,
                pick(op::CANDIDATE_FRONT_FACE, op::COMMITTED_FRONT_FACE),
            ),
            Hit::Geometry => self.rq_scalar(
                b,
                "i32",
                i32t,
                pick(op::CANDIDATE_GEOMETRY_INDEX, op::COMMITTED_GEOMETRY_INDEX),
            ),
            Hit::Primitive => self.rq_scalar(
                b,
                "i32",
                i32t,
                pick(op::CANDIDATE_PRIMITIVE_INDEX, op::COMMITTED_PRIMITIVE_INDEX),
            ),
            Hit::Weight(n) => {
                let component = self.s.m.i8(n);
                let q = self.rt().q.query;
                self.s.op(
                    b,
                    "rayQuery_StateVector.f32",
                    Attr::ReadOnly,
                    f32t,
                    pick(op::CANDIDATE_BARYCENTRICS, op::COMMITTED_BARYCENTRICS),
                    &[q, component],
                )
            }
        }
    }

    /// The box branch of a lifted node test: four result dwords. Starts in
    /// the current block and leaves `self.cur` at the block it ends in.
    /// `shared`: the wave-coherent form (the 32-bit node test).
    pub(super) fn rt_box(&mut self, at: NodeAt, site: Site, kind: V, ray: &Ray, sort: bool, shared: bool) -> [V; 4] {
        let NodeAt::Memory { low, high, .. } = at else {
            return self.bvh_boxes(at, kind, ray, sort);
        };
        let rt = self.rt();
        let (q, trace, shown_cell, instance_cell, slim) =
            (rt.q, rt.sites[&site], rt.shown, rt.instance, rt.slim);
        // A run-time instance mask ([`Trace::mask_value`]); one whose register
        // the lowering does not have traces M1's query.
        let mask_reg = trace.mask_value.map(|v| self.i32_of(v).ok());
        let trace = if matches!(mask_reg, Some(None)) { Trace::of(None) } else { trace };
        let mask_reg = mask_reg.flatten();
        let rt = self.rt();
        let (instance_flags, cache, allocated) = (rt.instance_flags, rt.cache, rt.allocated);
        // Every site writes the cell at its trace (whichever site's step
        // finds the query finished reads the last trace's).
        let permits_cell = rt.permits;
        let explicit_cells = rt.explicit;
        let vote_cell = rt.election.map(|e| e.vote);
        let traced_flags = trace.ray_flags & !allocated;
        let (i32t, f32t, i1t, void) = (self.s.t.i32, self.s.t.f32, self.s.t.i1, self.s.t.void);
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (zero, one, none) = (k(self, 0), k(self, 1), k(self, bvh::NONE));
        let (waits_k, elected_k, given_k) =
            (k(self, abi::WAITS), k(self, abi::ELECTED), k(self, abi::GIVEN_ABOVE));
        let mut block = || self.s.m.new_block();
        let (stub, image, top, start, mark) = (block(), block(), block(), block(), block());
        let (given, judge, commit, step, candidate) = (block(), block(), block(), block(), block());
        let (not_given, present, nothing, bottom, give) = (block(), block(), block(), block(), block());
        let (empty, soft, join) = (block(), block(), block());

        // An image's root is 0x100 into an image on 256 bytes.
        let head = self.cur;
        // The ray's flags of a site with run-time ones (none: M1's query).
        let ray_flags = trace
            .dynamic
            .and_then(|d| self.i32_of(d.ray).ok().map(|r| (d, r)));
        let byte = k(self, 0xff);
        let low_byte = self.s.m.bin(head, Bin::And, low, byte);
        let aligned = self.s.m.cmp(head, pred::EQ, low_byte, zero);
        self.s.m.terminate(head, Term::CondBr(aligned, stub, soft));

        // The stub: 'VRT1' and the slot; with the cache, only a root other
        // than the images' the state last found reads it.
        let read = if cache.is_some() { self.s.m.new_block() } else { stub };
        let known = cache.map(|c| {
            let m = &mut self.s.m;
            let (top_low, top_high, top_slot) =
                (m.load(stub, c.top.0), m.load(stub, c.top.1), m.load(stub, c.top.2));
            let (bottom_low, bottom_high) = (m.load(stub, c.bottom.0), m.load(stub, c.bottom.1));
            let at_top = same_address(m, stub, [low, high], [top_low, top_high]);
            let at_bottom = same_address(m, stub, [low, high], [bottom_low, bottom_high]);
            let found = m.bin(stub, Bin::Or, at_top, at_bottom);
            let known_slot = m.select(stub, at_top, top_slot, zero);
            let cached = m.new_block();
            m.terminate(stub, Term::CondBr(found, cached, read));
            m.terminate(cached, Term::Br(image));
            (known_slot, cached)
        });
        self.cur = read;
        let back = -((abi::IMAGE_ROOT - abi::STUB) as i32);
        let (stub_low, stub_high) = self.address_plus(low, high, back);
        let there = self.page_there;
        let words = self.memory_load(stub_low, stub_high, 2, None);
        self.page_there = there;
        let (magic, slot) = (words[0], words[1]);
        let stub_end = self.cur;
        let ours = names_image(&mut self.s.m, stub_end, magic, slot);
        self.s
            .m
            .terminate(stub_end, Term::CondBr(ours, image, soft));
        let slot = match known {
            Some((known_slot, cached)) => {
                let phi = self.s.m.phi(image, i32t);
                self.s
                    .m
                    .set_phi(phi, vec![(slot, stub_end), (known_slot, cached)]);
                phi
            }
            None => slot,
        };
        if let Some(c) = cache {
            for (cell, v) in [(c.top.0, low), (c.top.1, high), (c.top.2, slot)] {
                self.s.m.store(top, cell, v);
            }
            for (cell, v) in [(c.bottom.0, low), (c.bottom.1, high)] {
                self.s.m.store(bottom, cell, v);
            }
        }
        let is_top = self.s.m.cmp(image, pred::NE, slot, zero);
        self.s.m.terminate(image, Term::CondBr(is_top, top, bottom));

        // A top level: its root starts a ray, the mark under the 16-bit box
        // kind brings back the hit the title has judged.
        let k5 = k(self, 5);
        let root = self.s.m.cmp(top, pred::EQ, kind, k5);
        self.s.m.terminate(top, Term::CondBr(root, start, mark));
        let base = self.host_word(RootType::Other(USER_RT_BASE), 0, 0);
        let index = self.s.m.bin(start, Bin::Add, base, slot);
        let structure = self.s.heap_handle(start, index, false, true, STRUCTURE);
        let (traced, mask) = match (trace.dynamic, ray_flags) {
            (_, Some((d, r))) => (
                dynamic_trace_flags(&mut self.s.m, start, r, d.table, d.first_hit, traced_flags),
                trace.mask,
            ),
            // Run-time flags whose register the lowering does not have: M1's query.
            (Some(_), None) => (k(self, RAY_QUERY_FLAGS & !allocated), 0xff),
            (None, None) => (k(self, traced_flags), trace.mask),
        };
        // (not where run-time flags without their register trace M1's query)
        let mask = match mask_reg.filter(|_| trace.dynamic.is_none() || ray_flags.is_some()) {
            Some(r) => {
                let byte = k(self, 0xff);
                self.s.m.bin(start, Bin::And, r, byte)
            }
            None => k(self, mask),
        };
        let fzero = self.s.m.f32(0);
        if let Some(cell) = permits_cell {
            let permits = match permits_at_trace(trace, allocated, ray_flags.is_some()) {
                Some(p) => k(self, u32::from(p)),
                // The query's flags are `traced` and the allocated ones.
                None if rt_flags::permits_hw_opaque(allocated) => {
                    let non_opaque = k(self, rt_flags::ray::FORCE_NON_OPAQUE);
                    let bits = self.s.m.bin(start, Bin::And, traced, non_opaque);
                    let permits = self.s.m.cmp(start, pred::EQ, bits, zero);
                    self.s.m.cast(start, Cast::ZExt, permits, i32t)
                }
                None => zero,
            };
            self.s.m.store(start, cell, permits);
        }
        // A new trace: no triangle the title committed yet.
        if let Some([instance, _, _]) = explicit_cells {
            let no_vote = k(self, NO_VOTE);
            self.s.m.store(start, instance, no_vote);
        }
        let tmax = trace_extent(&mut self.s.m, start, ray.extent);
        let [ox, oy, oz] = ray.origin;
        let [dx, dy, dz] = ray.direction;
        self.s.op(
            start,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void,
            op::TRACE_INLINE,
            &[
                q.query, structure, traced, mask, ox, oy, oz, fzero, dx, dy, dz, tmax,
            ],
        );
        self.s.m.terminate(start, Term::Br(step));

        // The mark. Where the hit was shown (the query is done), it ends
        // the traversal: `go`'s block, else `done`.
        let state = self.s.m.load(mark, q.state);
        let shown_now = shown_cell.map(|c| {
            let flag = self.s.m.load(mark, c);
            self.s.m.cmp(mark, pred::NE, flag, zero)
        });
        let unless_shown = |l: &mut Self, b: usize, go: usize| match shown_now {
            Some(s) => l.s.m.terminate(b, Term::CondBr(s, nothing, go)),
            None => l.s.m.terminate(b, Term::Br(go)),
        };
        let is_given = self.s.m.cmp(mark, pred::IUGT, state, given_k);
        self.s
            .m
            .terminate(mark, Term::CondBr(is_given, given, not_given));
        unless_shown(self, given, judge);
        // The title kept the candidate: its extent is the candidate's distance.
        let far = self.rq_scalar(judge, "f32", f32t, op::CANDIDATE_T);
        let kept = self.s.m.cmp(judge, pred::OLE, ray.extent, far);
        self.s.m.terminate(judge, Term::CondBr(kept, commit, step));
        self.s.op(
            commit,
            "rayQuery_CommitNonOpaqueTriangleHit",
            Attr::NoUnwind,
            void,
            op::COMMIT_TRIANGLE,
            &[q.query],
        );
        // The triangle the title committed itself: never shown as opaque.
        if let Some(cells) = explicit_cells {
            let codes = [
                op::CANDIDATE_INSTANCE_INDEX,
                op::CANDIDATE_GEOMETRY_INDEX,
                op::CANDIDATE_PRIMITIVE_INDEX,
            ];
            for (cell, code) in cells.into_iter().zip(codes) {
                let v = self.rq_scalar(commit, "i32", i32t, code);
                self.s.m.store(commit, cell, v);
            }
        }
        self.s.m.terminate(commit, Term::Br(step));
        // No triangle given: an instance the title's mask left (elected, or
        // waiting in the per-lane form) steps on; a wave-coherent lane still
        // waiting presents its hit again; nothing traced or done, nothing.
        let mut presents = Vec::new();
        let left = self.s.m.new_block();
        let left_state = if shared { elected_k } else { waits_k };
        let is_left = self.s.m.cmp(not_given, pred::EQ, state, left_state);
        if shared {
            let (other, waiting) = (self.s.m.new_block(), self.s.m.new_block());
            self.s
                .m
                .terminate(not_given, Term::CondBr(is_left, left, other));
            let waits = self.s.m.cmp(other, pred::EQ, state, waits_k);
            self.s.m.terminate(other, Term::CondBr(waits, waiting, nothing));
            let cell = instance_cell.expect("a wave-coherent program's instance");
            let again = self.s.m.load(waiting, cell);
            self.s.m.terminate(waiting, Term::Br(present));
            presents.push((again, waiting));
        } else {
            self.s
                .m
                .terminate(not_given, Term::CondBr(is_left, left, nothing));
        }
        unless_shown(self, left, step);

        // The step: the next candidate, or the hit the query committed.
        let more = self.s.op(
            step,
            "rayQuery_Proceed.i1",
            Attr::NoUnwind,
            i1t,
            op::PROCEED,
            &[q.query],
        );
        // Every site of a program that shows a committed hit checks for one
        // ([`shows_any`]): its step may finish another site's trace.
        let finishes = shown_cell.is_some();
        let finished = if finishes { self.s.m.new_block() } else { nothing };
        self.s
            .m
            .terminate(step, Term::CondBr(more, candidate, finished));
        // `committed`: the committed hit's instance index (read where the
        // query finished), else the candidate's is read.
        let mut presented = |l: &mut Self, b: usize, committed: Option<V>| {
            l.s.m.store(b, q.state, waits_k);
            if let Some(c) = shown_cell {
                let flag = if committed.is_some() { one } else { zero };
                l.s.m.store(b, c, flag);
            }
            let index = match committed {
                Some(index) => index,
                None => l.rq_scalar(b, "i32", i32t, op::CANDIDATE_INSTANCE_INDEX),
            };
            if let Some(c) = instance_cell {
                l.s.m.store(b, c, index);
            }
            l.s.m.terminate(b, Term::Br(present));
            presents.push((index, b));
        };
        presented(self, candidate, None);
        if finishes {
            let (check, show) = (self.s.m.new_block(), self.s.m.new_block());
            let status = self.rq_scalar(finished, "i32", i32t, op::COMMITTED_STATUS);
            // A row that judges every triangle (FORCE_NON_OPAQUE, or M1's
            // query) committed the title's own hit: never shown as opaque.
            let permits = permits_cell.map(|cell| self.s.m.load(finished, cell));
            let hit = committed_triangle(&mut self.s.m, finished, status, permits);
            self.s
                .m
                .terminate(finished, Term::CondBr(hit, check, nothing));
            // The committed hit's indices exist only where the query
            // committed a triangle: read past the status test alone.
            let index = self.rq_scalar(check, "i32", i32t, op::COMMITTED_INSTANCE_INDEX);
            let geometry = self.rq_scalar(check, "i32", i32t, op::COMMITTED_GEOMETRY_INDEX);
            let primitive = self.rq_scalar(check, "i32", i32t, op::COMMITTED_PRIMITIVE_INDEX);
            let cells = explicit_cells.expect("a showing program's explicit commit");
            let explicit = cells.map(|cell| self.s.m.load(check, cell));
            let other = not_explicit(&mut self.s.m, check, explicit, [index, geometry, primitive]);
            self.s.m.terminate(check, Term::CondBr(other, show, nothing));
            presented(self, show, Some(index));
        }
        let index = self.s.m.phi(present, i32t);
        self.s.m.set_phi(index, presents);
        // The top-level root and mark share an address. The query's instance
        // ordinal selects its C3.1 node, including across a 4 GiB boundary.
        // With the cache, only an instance other than the one whose flags
        // the state holds reads them.
        let fetch = cache.map(|c| {
            let m = &mut self.s.m;
            let (held, held_low, held_high) = (
                m.load(present, c.instance.0),
                m.load(present, c.instance.1),
                m.load(present, c.instance.2),
            );
            let same = m.cmp(present, pred::EQ, index, held);
            let here = same_address(m, present, [low, high], [held_low, held_high]);
            let same = m.bin(present, Bin::And, same, here);
            let (fetch, kept) = (m.new_block(), m.new_block());
            m.terminate(present, Term::CondBr(same, kept, fetch));
            (c, fetch, kept)
        });
        let fetch_block = fetch.map_or(present, |f| f.1);
        self.cur = fetch_block;
        let stride = k(self, abi::INSTANCE_STRIDE);
        let flags_offset = k(self, abi::INSTANCE_BASE - abi::IMAGE_ROOT + abi::INSTANCE_FLAGS_OFFSET);
        let instance_offset = self.s.m.bin(fetch_block, Bin::Mul, index, stride);
        let offset = self.s.m.bin(fetch_block, Bin::Add, instance_offset, flags_offset);
        let (flags_low, carry) = self.add_sub_carry(fetch_block, true, low, offset, None);
        let carry = self.s.m.cast(fetch_block, Cast::ZExt, carry, i32t);
        let flags_high = self.s.m.bin(fetch_block, Bin::Add, high, carry);
        let there = self.page_there;
        let flags = self.memory_load(flags_low, flags_high, 1, None)[0];
        self.page_there = there;
        let flags_end = self.cur;
        self.s.m.store(flags_end, instance_flags, flags);
        let present_end = match fetch {
            Some((c, _, kept)) => {
                for (cell, v) in [(c.instance.0, index), (c.instance.1, low), (c.instance.2, high)] {
                    self.s.m.store(flags_end, cell, v);
                }
                self.s.m.terminate(flags_end, Term::Br(kept));
                self.cur = kept;
                kept
            }
            None => flags_end,
        };
        // Per lane: the instance's node; wave-coherent: the lane's vote (the
        // elected lanes get the node after the node test).
        let first = match vote_cell {
            Some(vote) if shared => {
                self.s.m.store(present_end, vote, index);
                none
            }
            _ => instance_node(&mut self.s.m, present_end, index),
        };
        self.s.m.terminate(present_end, Term::Br(join));
        self.s.m.store(nothing, q.state, zero);
        self.s.m.terminate(nothing, Term::Br(join));

        // A bottom level: the hit's triangle node, 64 bytes into the root box.
        let state = self.s.m.load(bottom, q.state);
        let waits = self.s.m.cmp(bottom, pred::EQ, state, left_state);
        self.s.m.terminate(bottom, Term::CondBr(waits, give, empty));
        let offset = k(self, abi::TRIANGLE - abi::IMAGE_ROOT);
        let triangle = self.s.m.bin(give, Bin::Add, low, offset);
        self.s.m.store(give, q.state, triangle);
        self.s.m.store(give, q.state_high, high);
        self.s.m.terminate(give, Term::Br(join));
        self.s.m.terminate(empty, Term::Br(join));

        // Any other box: the console's test (`slim`: none, a miss).
        self.cur = soft;
        let boxes = if slim {
            [none; 4]
        } else {
            self.bvh_boxes(at, kind, ray, sort)
        };
        let soft_end = self.cur;
        self.s.m.terminate(soft_end, Term::Br(join));

        self.cur = join;
        let (mark_pointer, triangle_pointer) =
            (k(self, abi::MARK_POINTER), k(self, abi::TRIANGLE_POINTER));
        let rows: [[V; 4]; 4] = [
            [first, mark_pointer, none, none],
            [none; 4],
            [triangle_pointer, none, none, none],
            [none; 4],
        ];
        std::array::from_fn(|n| {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                vec![
                    (rows[0][n], present_end),
                    (rows[1][n], nothing),
                    (rows[2][n], give),
                    (rows[3][n], empty),
                    (boxes[n], soft_end),
                ],
            );
            phi
        })
    }

    /// Before a lifted wave-coherent node test, for every lane: no vote.
    pub(super) fn rt_vote_open(&mut self) {
        let vote = self.rt().election.expect("a wave-coherent program").vote;
        let none = self.s.m.i32(NO_VOTE);
        self.s.m.store(self.cur, vote, none);
    }

    /// After a lifted wave-coherent node test (outside its guard, where the
    /// whole wave runs): the election. `results` are the node test's; the
    /// elected lanes' first dword becomes the instance node, their state
    /// [`abi::ELECTED`]; with some vote, the election and the image root
    /// (`node`, which every voting lane tested) are kept for the scalar load
    /// of the root's children ([`Self::rt_children`]).
    pub(super) fn rt_elect(&mut self, results: &mut [V], node: (V, V)) {
        let rt = self.rt();
        let (q, el) = (rt.q, rt.election.expect("a wave-coherent program"));
        let c = self.cur;
        let (i32t, k) = (self.s.t.i32, |l: &mut Self, v: u32| l.s.m.i32(v));
        let (none, zero, elected_k) = (k(self, NO_VOTE), k(self, 0), k(self, abi::ELECTED));
        let vote = self.s.m.load(c, el.vote);
        let wave = |l: &mut Self, v: V, kind: u8| {
            let (kind, unsigned) = (l.s.m.i8(kind), l.s.m.i8(1));
            l.s.op(c, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[v, kind, unsigned])
        };
        let e = wave(self, vote, WAVE_MIN);
        let voted = self.s.m.cmp(c, pred::NE, vote, none);
        let won = self.s.m.cmp(c, pred::EQ, vote, e);
        let won = self.s.m.bin(c, Bin::And, voted, won);
        let node_e = instance_node(&mut self.s.m, c, e);
        results[0] = self.s.m.select(c, won, node_e, results[0]);
        let state = self.s.m.load(c, q.state);
        let state = self.s.m.select(c, won, elected_k, state);
        self.s.m.store(c, q.state, state);
        // The root every voting lane tested: the same for each (the wave's).
        let some = self.s.m.cmp(c, pred::NE, e, none);
        let low = self.s.m.select(c, voted, node.0, zero);
        let high = self.s.m.select(c, voted, node.1, zero);
        let (low, high) = (wave(self, low, WAVE_MAX), wave(self, high, WAVE_MAX));
        for (cell, new) in [(el.elected, e), (el.root.0, low), (el.root.1, high)] {
            let old = self.s.m.load(c, cell);
            let v = self.s.m.select(c, some, new, old);
            self.s.m.store(c, cell, v);
        }
    }

    /// The dwords a scalar load of a wave-coherent lifted program read at
    /// `lo`, `hi`: where they are the children of the image root the last
    /// election was at, `[instance node e, mark, -1, -1]` (the dwords past
    /// the four children are the load's).
    pub(in crate::emit) fn rt_children(&mut self, lo: V, hi: V, mut words: Vec<V>) -> Vec<V> {
        let Some(el) = self.rt.as_ref().and_then(|rt| rt.election) else {
            return words;
        };
        let c = self.cur;
        let e = self.s.m.load(c, el.elected);
        let (root_low, root_high) = (self.s.m.load(c, el.root.0), self.s.m.load(c, el.root.1));
        let ours = children_of_election(&mut self.s.m, c, [lo, hi], [root_low, root_high], e);
        let node_e = instance_node(&mut self.s.m, c, e);
        let (mark, none) = (self.s.m.i32(abi::MARK_POINTER), self.s.m.i32(bvh::NONE));
        for (w, given) in words.iter_mut().zip([node_e, mark, none, none]) {
            *w = self.s.m.select(c, ours, given, *w);
        }
        words
    }

    /// The triangle branch of a lifted node test: the hit's four dwords for
    /// its triangle node, the console's test for any other (`slim`: a miss).
    /// Starts in the current block and leaves `self.cur` at the block it
    /// ends in.
    pub(super) fn rt_triangle(&mut self, at: NodeAt, kind: V, ray: &Ray) -> [V; 4] {
        let NodeAt::Memory { low, high, .. } = at else {
            return self.bvh_triangle(at, kind, ray);
        };
        let (q, slim) = (self.rt().q, self.rt().slim);
        let i32t = self.s.t.i32;
        let head = self.cur;
        let state = self.s.m.load(head, q.state);
        let state_high = self.s.m.load(head, q.state_high);
        let ours = gives_triangle(&mut self.s.m, head, [state, state_high], [low, high], kind);
        let (candidate, soft, join) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s
            .m
            .terminate(head, Term::CondBr(ours, candidate, soft));

        self.cur = candidate;
        let hit = self.rq_hit(&[Hit::T, Hit::Front, Hit::Weight(0), Hit::Weight(1)]);
        let c = self.cur;
        let flags = self.s.m.load(c, self.rt().instance_flags);
        let (t, query_front, weights) = (hit[0], hit[1], [hit[2], hit[3]]);
        let den = triangle_denominator(&mut self.s.m, c, query_front, flags);
        let num = self.s.m.bin(c, Bin::Mul, t, den);
        let i = self.s.m.bin(c, Bin::Mul, weights[0], den);
        let j = self.s.m.bin(c, Bin::Mul, weights[1], den);
        let given_dwords = [num, den, i, j].map(|f| self.as_int(f));
        self.s.m.terminate(c, Term::Br(join));

        self.cur = soft;
        let console = if slim {
            bvh::MISS.map(|f| self.s.m.i32(f.to_bits()))
        } else {
            self.bvh_triangle(at, kind, ray)
        };
        let soft_end = self.cur;
        self.s.m.terminate(soft_end, Term::Br(join));
        self.cur = join;
        std::array::from_fn(|n| {
            let phi = self.s.m.phi(join, i32t);
            self.s
                .m
                .set_phi(phi, vec![(given_dwords[n], c), (console[n], soft_end)]);
            phi
        })
    }

    /// `words`, the dwords a global load read at `lo`, `hi` on, with those
    /// in the 64 bytes of the triangle node the lifted node test gave the
    /// title's loop replaced by the hit's ([`triangle_node_dword`]); a load
    /// that reads no byte of that node, or none is given, keeps its own
    /// dwords.
    pub(in crate::emit) fn rt_triangle_loads(
        &mut self,
        lo: V,
        hi: V,
        words: Vec<V>,
        guard: Option<V>,
    ) -> Vec<V> {
        let q = self.rt().q;
        let (i32t, head) = (self.s.t.i32, self.cur);
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let state = self.s.m.load(head, q.state);
        let state_high = self.s.m.load(head, q.state_high);
        let (mut ours, at) = reads_triangle_node(
            &mut self.s.m,
            head,
            [lo, hi],
            words.len() as u32,
            [state, state_high],
        );
        if let Some(g) = guard {
            ours = self.s.m.bin(head, Bin::And, ours, g);
        }
        let (candidate, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s
            .m
            .terminate(head, Term::CondBr(ours, candidate, join));

        self.cur = candidate;
        let hit = self.rq_hit(&[Hit::Geometry, Hit::Primitive]);
        let c = self.cur;
        let (geometry, primitive) = (hit[0], hit[1]);
        // Opaque where the hit is the one the query committed (shown).
        let opaque = match self.rt().shown {
            Some(cell) => self.s.m.load(c, cell),
            None => k(self, 0),
        };
        let geometry = geometry_dword(&mut self.s.m, c, geometry, opaque);
        let [_, _, pair, selector] = abi::triangle_dwords(0, 0, false).map(|w| k(self, w));
        let metadata = [geometry, primitive, pair, selector];
        let replaced: Vec<V> = words
            .iter()
            .enumerate()
            .map(|(n, &loaded)| {
                triangle_node_dword(&mut self.s.m, c, at, n as u32, loaded, metadata)
            })
            .collect();
        self.s.m.terminate(c, Term::Br(join));
        self.cur = join;
        words
            .iter()
            .zip(replaced)
            .map(|(&loaded, given)| {
                let phi = self.s.m.phi(join, i32t);
                self.s.m.set_phi(phi, vec![(given, c), (loaded, head)]);
                phi
            })
            .collect()
    }
}

/// The RDNA2 node test's facing, before the title applies the instance flags.
/// Metal has already applied the CCW bit to both query front-face results.
pub(in crate::emit) fn triangle_denominator(m: &mut Module, b: usize, query_front: V, flags: V) -> V {
    let (ccw_bit, zero) = (m.i32(abi::INSTANCE_FRONT_CCW), m.i32(0));
    let ccw_bits = m.bin(b, Bin::And, flags, ccw_bit);
    let ccw = m.cmp(b, pred::NE, ccw_bits, zero);
    let raw_front = m.bin(b, Bin::Xor, query_front, ccw);
    let (plus, minus) = (m.f32(1f32.to_bits()), m.f32((-1f32).to_bits()));
    m.select(b, raw_front, plus, minus)
}

/// The child pointer of top-level instance node `index` (relative to the
/// image): [`abi::instance_pointer`].
pub(in crate::emit) fn instance_node(m: &mut Module, b: usize, index: V) -> V {
    let (k4, first) = (m.i32(4), m.i32(abi::instance_pointer(0)));
    let shifted = m.bin(b, Bin::Shl, index, k4);
    m.bin(b, Bin::Add, shifted, first)
}

/// C5's dword 12 of a given triangle node: the geometry index over the
/// opaque bit (`opaque`, an i32 0 or 1: [`abi::triangle_dwords`]).
pub(in crate::emit) fn geometry_dword(m: &mut Module, b: usize, geometry: V, opaque: V) -> V {
    let k8 = m.i32(8);
    let shifted = m.bin(b, Bin::Shl, geometry, k8);
    m.bin(b, Bin::Or, shifted, opaque)
}

/// Whether a scalar load at `at` (low, high) reads the children of the
/// image root `root` (low, high) an election `elected` was at: a load from
/// the root's first byte, after some election.
/// Whether a finished query's committed hit is shown to the title as an
/// opaque triangle the hardware committed (i1): `status` (i32
/// `CommittedStatus`) a triangle hit; `permits` (i32 [`Lifted::permits`],
/// where kept) not 0; and the hit not the triangle the title committed
/// itself since the trace (`explicit`: its instance, geometry and primitive
/// index, instance [`NO_VOTE`] for none), which it has already taken. The
/// hardware commits an opaque triangle over it only where that is closer,
/// and an opaque triangle is never a non-opaque one: one of the three
/// indices (`committed`, the committed hit's) differs.
#[cfg(test)]
pub(in crate::emit) fn shows_committed(
    m: &mut Module,
    b: usize,
    status: V,
    permits: Option<V>,
    explicit: [V; 3],
    committed: [V; 3],
) -> V {
    let hit = committed_triangle(m, b, status, permits);
    let other = not_explicit(m, b, explicit, committed);
    m.bin(b, Bin::And, hit, other)
}

/// [`shows_committed`]'s test of the query alone (i1): `status` a triangle
/// hit and `permits` not 0. The lowering branches on it before it reads the
/// committed hit's indices, which a query that committed nothing lacks.
pub(in crate::emit) fn committed_triangle(m: &mut Module, b: usize, status: V, permits: Option<V>) -> V {
    let (hit, zero) = (m.i32(op::COMMITTED_TRIANGLE_HIT), m.i32(0));
    let mut shows = m.cmp(b, pred::EQ, status, hit);
    if let Some(p) = permits {
        let permits = m.cmp(b, pred::NE, p, zero);
        shows = m.bin(b, Bin::And, shows, permits);
    }
    shows
}

/// [`shows_committed`]'s test of the hit (i1): one of its indices
/// `committed` differs from the title's own commit `explicit`.
pub(in crate::emit) fn not_explicit(m: &mut Module, b: usize, explicit: [V; 3], committed: [V; 3]) -> V {
    let mut same = m.bool(true);
    for (e, c) in explicit.into_iter().zip(committed) {
        let eq = m.cmp(b, pred::EQ, e, c);
        same = m.bin(b, Bin::And, same, eq);
    }
    let yes = m.bool(true);
    m.bin(b, Bin::Xor, same, yes)
}

pub(in crate::emit) fn children_of_election(
    m: &mut Module,
    b: usize,
    at: [V; 2],
    root: [V; 2],
    elected: V,
) -> V {
    let none = m.i32(NO_VOTE);
    let some = m.cmp(b, pred::NE, elected, none);
    let same_low = m.cmp(b, pred::EQ, at[0], root[0]);
    let same_high = m.cmp(b, pred::EQ, at[1], root[1]);
    let ours = m.bin(b, Bin::And, some, same_low);
    m.bin(b, Bin::And, ours, same_high)
}

/// Whether address `a` (low, high) is `b`.
pub(in crate::emit) fn same_address(m: &mut Module, block: usize, a: [V; 2], b: [V; 2]) -> V {
    let low = m.cmp(block, pred::EQ, a[0], b[0]);
    let high = m.cmp(block, pred::EQ, a[1], b[1]);
    m.bin(block, Bin::And, low, high)
}

/// The run-time ray flags of a site with dynamic ones ([`Dynamic`]): the
/// nibble of `table` at the combo of the ray's flags `ray` as flags, the
/// ray's `ACCEPT_FIRST_HIT_AND_END_SEARCH` where `first_hit`, and `fixed`.
/// The operations of [`crate::rays::flags::dynamic_ray_flags`], one for one.
pub(in crate::emit) fn dynamic_trace_flags(
    m: &mut Module,
    b: usize,
    ray: V,
    table: u64,
    first_hit: bool,
    fixed: u32,
) -> V {
    let (k2, k3, k7, k12, k15) = (m.i32(2), m.i32(3), m.i32(7), m.i32(12), m.i32(15));
    // combo = (ray & 3) | ((ray >> 2) & 12)
    let opacity = m.bin(b, Bin::And, ray, k3);
    let shifted = m.bin(b, Bin::LShr, ray, k2);
    let cull = m.bin(b, Bin::And, shifted, k12);
    let combo = m.bin(b, Bin::Or, opacity, cull);
    // nibble = (table's word of the combo >> ((combo & 7) * 4)) & 15
    let upper = m.cmp(b, pred::IUGT, combo, k7);
    let (low_word, high_word) = (m.i32(table as u32), m.i32((table >> 32) as u32));
    let word = m.select(b, upper, high_word, low_word);
    let within = m.bin(b, Bin::And, combo, k7);
    let shift = m.bin(b, Bin::Shl, within, k2);
    let nibble = m.bin(b, Bin::LShr, word, shift);
    let nibble = m.bin(b, Bin::And, nibble, k15);
    // flags = (nibble & 3) | ((nibble & 12) << 2)
    let low = m.bin(b, Bin::And, nibble, k3);
    let high = m.bin(b, Bin::And, nibble, k12);
    let high = m.bin(b, Bin::Shl, high, k2);
    let mut flags = m.bin(b, Bin::Or, low, high);
    if first_hit {
        let end_bit = m.i32(ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH);
        let end = m.bin(b, Bin::And, ray, end_bit);
        flags = m.bin(b, Bin::Or, flags, end);
    }
    if fixed != 0 {
        let fixed = m.i32(fixed);
        flags = m.bin(b, Bin::Or, flags, fixed);
    }
    flags
}

/// Whether a stub's two words name one of the host's images: 'VRT1', then
/// a slot the host keeps (a bottom level 0, a top level 1..=8). Anything
/// else is no image of the host's, and the console's node test takes it.
pub(in crate::emit) fn names_image(m: &mut Module, b: usize, magic: V, slot: V) -> V {
    let (vrt1, slots) = (m.i32(abi::STUB_MAGIC), m.i32(abi::TOP_SLOTS));
    let named = m.cmp(b, pred::EQ, magic, vrt1);
    let in_range = m.cmp(b, pred::IULE, slot, slots);
    m.bin(b, Bin::And, named, in_range)
}

/// A ray's extent as `TraceRayInline`'s TMax: the extent where it is above
/// zero (an infinity too), else zero. DXR leaves a TMax below the TMin (0)
/// or a NaN one undefined. Tested on the bits (`1..=0x7f800000`), so a
/// converter that takes a NaN for impossible keeps the test.
pub(in crate::emit) fn trace_extent(m: &mut Module, b: usize, extent: V) -> V {
    let i32t = m.int(32);
    let bits = m.cast(b, Cast::Bitcast, extent, i32t);
    let (one, infinity, zero) = (m.i32(1), m.i32(0x7f80_0000), m.f32(0));
    let less = m.bin(b, Bin::Sub, bits, one);
    let above_zero = m.cmp(b, pred::IULT, less, infinity);
    m.select(b, above_zero, extent, zero)
}

/// Whether the lifted node test's state (low, high) gives the triangle
/// node at `node` (low, high) and the test is of its first triangle (kind
/// 0). A state of [`abi::GIVEN_ABOVE`] or below (nothing traced, the query
/// done, a hit waiting, elected) gives none, whatever the node.
pub(in crate::emit) fn gives_triangle(
    m: &mut Module,
    b: usize,
    state: [V; 2],
    node: [V; 2],
    kind: V,
) -> V {
    let (zero, given_above) = (m.i32(0), m.i32(abi::GIVEN_ABOVE));
    let given = m.cmp(b, pred::IUGT, state[0], given_above);
    let same_low = m.cmp(b, pred::EQ, state[0], node[0]);
    let same_high = m.cmp(b, pred::EQ, state[1], node[1]);
    let first = m.cmp(b, pred::EQ, kind, zero);
    let ours = m.bin(b, Bin::And, given, same_low);
    let ours = m.bin(b, Bin::And, ours, same_high);
    m.bin(b, Bin::And, ours, first)
}

/// Whether a global load of `count` dwords at `at` (low, high) reads any of
/// the 64 bytes of the triangle node the state (low, high) gives, and the
/// byte of that node the load starts at (`at - state`, wrapping: a load
/// that starts before the node starts at its last bytes' wrapped values).
pub(in crate::emit) fn reads_triangle_node(
    m: &mut Module,
    b: usize,
    at: [V; 2],
    count: u32,
    state: [V; 2],
) -> (V, V) {
    let span = 4 * count;
    let (given_above, last, reach) = (m.i32(abi::GIVEN_ABOVE), m.i32(span - 1), m.i32(64 + span - 1));
    let given = m.cmp(b, pred::IUGT, state[0], given_above);
    let start = m.bin(b, Bin::Sub, at[0], state[0]);
    // [at, at + span) and [state, state + 64) meet.
    let end = m.bin(b, Bin::Add, start, last);
    let meets = m.cmp(b, pred::IULT, end, reach);
    let same_high = m.cmp(b, pred::EQ, at[1], state[1]);
    let ours = m.bin(b, Bin::And, given, meets);
    (m.bin(b, Bin::And, ours, same_high), start)
}

/// Dword `n` of a load that starts `start` bytes into the candidate's
/// triangle node ([`reads_triangle_node`]): the hit's `metadata` at
/// the node's bytes 48..64 (C5), zero for its other bytes (the vertices,
/// which the title's code does not read), what it `loaded` outside the node.
pub(in crate::emit) fn triangle_node_dword(
    m: &mut Module,
    b: usize,
    start: V,
    n: u32,
    loaded: V,
    metadata: [V; 4],
) -> V {
    let (offset, size, k2, zero) = (m.i32(4 * n), m.i32(64), m.i32(2), m.i32(0));
    let byte = m.bin(b, Bin::Add, start, offset);
    let inside = m.cmp(b, pred::IULT, byte, size);
    let dword = m.bin(b, Bin::LShr, byte, k2);
    let mut v = zero;
    for (k, &value) in metadata.iter().enumerate() {
        let at = m.i32(12 + k as u32);
        let here = m.cmp(b, pred::EQ, dword, at);
        v = m.select(b, here, value, v);
    }
    m.select(b, inside, v, loaded)
}

#[cfg(test)]
mod dynamic_tests {
    use super::*;
    use crate::rays::flags::{self, ray};

    fn dynamic(opaque_path: bool, table: [u32; 16]) -> DynamicFlags {
        DynamicFlags {
            ray: crate::ir::Value(7),
            table,
            mask: 0xd5,
            first_hit: true,
            opaque_path,
            mask_value: None,
        }
    }

    #[test]
    fn a_dynamic_site_narrows_the_allocated_flags_to_skip_procedural() {
        let mut table = [ray::FORCE_NON_OPAQUE; 16];
        table[0] = ray::CULL_BACK_FACING_TRIANGLES;
        let d = dynamic(true, table);
        let t = Trace::dynamic(d);
        assert_eq!(t.ray_flags, ray_flag::SKIP_PROCEDURAL_PRIMITIVES);
        assert_eq!((t.mask, t.shows), (0xd5, true));
        let lookup = t.dynamic.unwrap();
        assert_eq!((lookup.ray, lookup.table, lookup.first_hit), (d.ray, d.packed(), true));
        // M1's sites beside it trace FORCE_NON_OPAQUE at TraceRayInline.
        let m1 = Trace::of(None);
        assert_eq!(m1.dynamic, None);
        let allocated = allocated_flags([m1, t]);
        assert_eq!(allocated, ray_flag::SKIP_PROCEDURAL_PRIMITIVES);
        assert_eq!(m1.ray_flags & !allocated, ray::FORCE_NON_OPAQUE);
        // Without dynamic sites, the allocation is as before.
        assert_eq!(allocated_flags([m1]), RAY_QUERY_FLAGS);
        assert_eq!(RAY_QUERY_FLAGS, flags::M1_RAY_FLAGS);
        // M1's query (a site's fallback) never leaves opaque triangles to
        // the hardware: its committed hit is never shown as opaque.
        assert!(!flags::permits_hw_opaque(RAY_QUERY_FLAGS));
        assert!(!flags::permits_hw_opaque(m1.ray_flags | allocated));
        assert!(flags::permits_hw_opaque(t.ray_flags | allocated));
    }

    #[test]
    fn a_dynamic_site_shows_the_hit_only_where_some_ray_leaves_opaque_triangles_to_the_hardware() {
        let t = Trace::dynamic(dynamic(false, [ray::FORCE_NON_OPAQUE; 16]));
        assert!(!t.shows);
        let static_trace = Trace::of(Some(SiteFlags {
            ray_flags: ray::FORCE_OPAQUE | ray::SKIP_PROCEDURAL_PRIMITIVES,
            mask: 0xd5,
            first_hit: false,
            opaque_path: true,
            mask_value: None,
        }));
        assert_eq!(static_trace.dynamic, None);
        assert!(static_trace.shows);
    }

    #[test]
    fn a_static_showing_site_beside_a_never_opaque_dynamic_one_checks_permits() {
        let never = Trace::dynamic(dynamic(false, [ray::FORCE_NON_OPAQUE; 16]));
        let shows = Trace::of(Some(SiteFlags {
            ray_flags: ray::FORCE_OPAQUE | ray::SKIP_PROCEDURAL_PRIMITIVES,
            mask: 0xd5,
            first_hit: false,
            opaque_path: true,
            mask_value: None,
        }));
        assert!(!never.shows && never.dynamic.is_some());
        assert!(shows.shows && shows.dynamic.is_none());
        // Neither site alone is a showing site with run-time flags; the
        // static site may still finish the dynamic site's query.
        let mixed = [never, shows];
        assert!(needs_permits(mixed, allocated_flags(mixed)));
        // The static site writes 1 at its trace, the dynamic one its row's
        // (here FORCE_NON_OPAQUE on every ray: 0).
        let allocated = allocated_flags(mixed);
        assert!(flags::permits_hw_opaque(shows.ray_flags | allocated));
        assert!(!flags::permits_hw_opaque(ray::FORCE_NON_OPAQUE | allocated));
        // M1's site beside a showing static one: its committed hit is the
        // title's own too.
        let m1 = Trace::of(None);
        assert!(needs_permits([m1, shows], allocated_flags([m1, shows])));
        // A showing dynamic site alone, as before.
        let d = Trace::dynamic(dynamic(true, [ray::CULL_BACK_FACING_TRIANGLES; 16]));
        assert!(needs_permits([d], allocated_flags([d])));
        // Only sites that leave opaque triangles to the hardware, or none
        // that shows: no cell.
        assert!(!needs_permits([shows], allocated_flags([shows])));
        assert!(!needs_permits([never, m1], allocated_flags([never, m1])));
    }

    #[test]
    fn mixed_sites_finish_each_others_queries_in_both_directions() {
        let showing = Trace::of(Some(SiteFlags {
            ray_flags: ray::CULL_BACK_FACING_TRIANGLES | ray::SKIP_PROCEDURAL_PRIMITIVES,
            mask: 0xd5,
            first_hit: true,
            opaque_path: true,
            mask_value: None,
        }));
        let hidden = Trace::of(Some(SiteFlags {
            ray_flags: ray::FORCE_NON_OPAQUE | ray::SKIP_PROCEDURAL_PRIMITIVES,
            mask: 0xff,
            first_hit: false,
            opaque_path: false,
            mask_value: None,
        }));
        let never = Trace::dynamic(dynamic(false, [ray::FORCE_NON_OPAQUE; 16]));
        let mut rows = [ray::FORCE_NON_OPAQUE; 16];
        rows[0] = ray::CULL_BACK_FACING_TRIANGLES;
        let sometimes = Trace::dynamic(dynamic(true, rows));
        let m1 = Trace::of(None);
        assert!(!hidden.shows && !never.shows && sometimes.shows);
        // A never-opaque dynamic site beside a showing static one, a showing
        // site beside a site that does not show, and a showing dynamic site
        // beside M1's: either order.
        for pair in [
            [never, showing],
            [showing, never],
            [showing, hidden],
            [hidden, showing],
            [sometimes, m1],
            [m1, sometimes],
        ] {
            let allocated = allocated_flags(pair);
            // Every site of the program checks the query it finds finished,
            // whichever site traced it.
            assert!(shows_any(pair));
            assert!(needs_permits(pair, allocated));
            for t in pair {
                let at = permits_at_trace(t, allocated, true);
                match (t.shows, t.dynamic) {
                    // A site that does not show writes 0 at its trace: a
                    // hit its trace committed is the title's own.
                    (false, _) => assert_eq!(at, Some(false)),
                    (true, None) => assert_eq!(at, Some(true)),
                    // A showing dynamic site: its row, at run time.
                    (true, Some(_)) => assert_eq!(at, None),
                }
            }
        }
        // Run-time flags without their register: M1's query, 0.
        assert_eq!(permits_at_trace(sometimes, allocated_flags([sometimes]), false), Some(false));
        assert_eq!(permits_at_trace(m1, allocated_flags([m1, showing]), true), Some(false));
        // No site shows: nothing to check.
        assert!(!shows_any([never, hidden, m1]));
    }
}
