//! Direct MSL ray queries (`VICTORY_SHADER_RT_OPT=1`, [`super::Options::rays`]): the
//! DXIL ray query a lifted traversal is written with (`emit/rayquery.rs`) printed as a
//! Metal `intersection_query`, so a lifted program no longer needs Metal Shader Converter.
//!
//! Each `TraceRayInline` traces with constant flags (the query's allocated flags and the
//! trace's own, both literals in the module); its `intersection_params` are set from them
//! here, once, as the statements [`Params::statements`] prints. Run-time ray flags are
//! refused (the program keeps MSC). The flags the printer takes, and what each sets:
//!
//! ```text
//! SKIP_PROCEDURAL_PRIMITIVES  0x200  assume_geometry_type(triangle)   (required: triangles only)
//! FORCE_OPAQUE                0x001  force_opacity(opaque)
//! FORCE_NON_OPAQUE            0x002  force_opacity(non_opaque)
//! ACCEPT_FIRST_HIT_AND_END    0x004  accept_any_intersection(true)
//! CULL_BACK_FACING_TRIANGLES  0x010  set_triangle_cull_mode(back)
//! CULL_FRONT_FACING_TRIANGLES 0x020  set_triangle_cull_mode(front)
//! CULL_OPAQUE                 0x040  set_opacity_cull_mode(opaque)
//! CULL_NON_OPAQUE             0x080  set_opacity_cull_mode(non_opaque)
//! ```
//!
//! Refused: `SKIP_TRIANGLES` (0x100), no `SKIP_PROCEDURAL_PRIMITIVES` (a procedural
//! candidate needs a box intersection the query does not print), any bit past 0x200, and
//! what DXR forbids: `SKIP_CLOSEST_HIT_SHADER` (0x008) in a ray query, more than one of
//! `FORCE_OPAQUE`, `FORCE_NON_OPAQUE`, `CULL_OPAQUE`, `CULL_NON_OPAQUE`, and both faces
//! culled. The table is checked against DXR's semantics by
//! a Z3 check (W12-152, `rt_params_z3.py`) over the table [`dump`] writes.

/// DXR `RAY_FLAG_*`.
pub(super) mod flag {
    pub const FORCE_OPAQUE: u32 = 0x1;
    pub const FORCE_NON_OPAQUE: u32 = 0x2;
    pub const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x4;
    pub const SKIP_CLOSEST_HIT_SHADER: u32 = 0x8;
    pub const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
    pub const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
    pub const CULL_OPAQUE: u32 = 0x40;
    pub const CULL_NON_OPAQUE: u32 = 0x80;
    pub const SKIP_TRIANGLES: u32 = 0x100;
    pub const SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;
}

/// `dx.op` codes of the ray query the printer takes (`DxilConstants.h`, SM 6.5).
pub(super) mod op {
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
}

/// The MSL type of a query: instances, and the triangle state its candidates are read by.
pub const QUERY_TYPE: &str =
    "raytracing::intersection_query<raytracing::instancing, raytracing::triangle_data>";

/// Whether a trace's direction `vm_rdir` is zero (`-0.0` too; a NaN component is not, and
/// misses as it would). Such a ray is traced along +z with mask 0: valid, and it misses
/// every instance. The test reads the sign-masked bits, not a float compare, so fast math
/// cannot fold a NaN component into zero.
pub(crate) const ZERO_DIR: &str = "bool vm_rzero = ((as_type<uint>(vm_rdir.x) | as_type<uint>(vm_rdir.y) | as_type<uint>(vm_rdir.z)) & 0x7fffffffu) == 0u;";

/// What a program with a query adds before its kernel: the raytracing header and the read
/// of a top-level structure from its heap entry. The entry's address is the slot header the
/// host writes (`IRRaytracingAccelerationStructureGPUHeader`: the structure's resource ID,
/// then the instance contributions), the structure read as the handle type it is, as
/// MSC's code reads it. Every ray-tracing heap slot names such a header from creation
/// (the permanent empty TLAS until one is uploaded, `metal_rt_bridge::slot_upload`), so
/// the address is never 0.
pub(super) const PRELUDE: &str = "#include <metal_raytracing>
struct VAsRef { raytracing::instance_acceleration_structure a; };
static inline raytracing::instance_acceleration_structure vm_heap_as(constant uchar* res, uint i) {
    constant VEntry* e = (constant VEntry*)(res + ulong(i) * 24ul);
    return ((device VAsRef*)e->va)->a;
}
";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Forced {
    None,
    Opaque,
    NonOpaque,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Cull {
    None,
    Back,
    Front,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OpacityCull {
    None,
    Opaque,
    NonOpaque,
}

/// The `intersection_params` of a trace with constant ray flags ([module](self)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Params {
    pub forced: Forced,
    pub cull: Cull,
    pub opacity_cull: OpacityCull,
    pub accept_any: bool,
}

/// The ray flag bits the printer takes.
const TAKEN: u32 = flag::FORCE_OPAQUE
    | flag::FORCE_NON_OPAQUE
    | flag::ACCEPT_FIRST_HIT_AND_END_SEARCH
    | flag::CULL_BACK_FACING_TRIANGLES
    | flag::CULL_FRONT_FACING_TRIANGLES
    | flag::CULL_OPAQUE
    | flag::CULL_NON_OPAQUE
    | flag::SKIP_PROCEDURAL_PRIMITIVES;

/// The parameters of a trace with ray flags `flags` (the query's and the trace's), or why
/// they are not printed ([module](self)).
pub(super) fn params(flags: u32) -> Result<Params, &'static str> {
    let has = |f: u32| flags & f != 0;
    if has(flag::SKIP_TRIANGLES) {
        return Err("SKIP_TRIANGLES: a query of boxes alone");
    }
    if has(flag::SKIP_CLOSEST_HIT_SHADER) {
        return Err("SKIP_CLOSEST_HIT_SHADER in a ray query");
    }
    if flags & !TAKEN != 0 {
        return Err("ray flags past the printed set");
    }
    if !has(flag::SKIP_PROCEDURAL_PRIMITIVES) {
        return Err("a ray query that may meet procedural primitives");
    }
    let opacity =
        flag::FORCE_OPAQUE | flag::FORCE_NON_OPAQUE | flag::CULL_OPAQUE | flag::CULL_NON_OPAQUE;
    let faces = flag::CULL_BACK_FACING_TRIANGLES | flag::CULL_FRONT_FACING_TRIANGLES;
    if (flags & opacity).count_ones() > 1 || flags & faces == faces {
        return Err("ray flags DXR forbids together");
    }
    Ok(Params {
        forced: if has(flag::FORCE_OPAQUE) {
            Forced::Opaque
        } else if has(flag::FORCE_NON_OPAQUE) {
            Forced::NonOpaque
        } else {
            Forced::None
        },
        cull: if has(flag::CULL_BACK_FACING_TRIANGLES) {
            Cull::Back
        } else if has(flag::CULL_FRONT_FACING_TRIANGLES) {
            Cull::Front
        } else {
            Cull::None
        },
        opacity_cull: if has(flag::CULL_OPAQUE) {
            OpacityCull::Opaque
        } else if has(flag::CULL_NON_OPAQUE) {
            OpacityCull::NonOpaque
        } else {
            OpacityCull::None
        },
        accept_any: has(flag::ACCEPT_FIRST_HIT_AND_END_SEARCH),
    })
}

impl Params {
    /// The statements that set `p` (an `intersection_params`) to these parameters.
    pub(super) fn statements(&self, p: &str) -> String {
        let mut s = format!("{p}.assume_geometry_type(raytracing::geometry_type::triangle);");
        match self.forced {
            Forced::None => {}
            Forced::Opaque => {
                s += &format!(" {p}.force_opacity(raytracing::forced_opacity::opaque);")
            }
            Forced::NonOpaque => {
                s += &format!(" {p}.force_opacity(raytracing::forced_opacity::non_opaque);")
            }
        }
        match self.cull {
            Cull::None => {}
            Cull::Back => {
                s += &format!(" {p}.set_triangle_cull_mode(raytracing::triangle_cull_mode::back);")
            }
            Cull::Front => {
                s += &format!(" {p}.set_triangle_cull_mode(raytracing::triangle_cull_mode::front);")
            }
        }
        match self.opacity_cull {
            OpacityCull::None => {}
            OpacityCull::Opaque => {
                s += &format!(" {p}.set_opacity_cull_mode(raytracing::opacity_cull_mode::opaque);")
            }
            OpacityCull::NonOpaque => {
                s += &format!(
                    " {p}.set_opacity_cull_mode(raytracing::opacity_cull_mode::non_opaque);"
                )
            }
        }
        if self.accept_any {
            s += &format!(" {p}.accept_any_intersection(true);");
        }
        s
    }
}

/// The table [`params`] makes, one line per ray flag value below 0x400, as the formal check
/// reads it: `flags refused`, or `flags ` and the MSL [`Params::statements`] prints for an
/// `intersection_params` named `p` (the check parses the statements, not the fields).
pub fn dump() -> String {
    let mut out = String::new();
    for flags in 0..0x400u32 {
        let line = match params(flags) {
            Err(_) => format!("{flags} refused\n"),
            Ok(p) => format!("{flags} {}\n", p.statements("p")),
        };
        out.push_str(&line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lift's own queries: M1's (every triangle the title's), and the opaque paths.
    #[test]
    fn the_lifts_flags_print() {
        let m1 = params(flag::FORCE_NON_OPAQUE | flag::SKIP_PROCEDURAL_PRIMITIVES).unwrap();
        assert_eq!(
            m1,
            Params {
                forced: Forced::NonOpaque,
                cull: Cull::None,
                opacity_cull: OpacityCull::None,
                accept_any: false
            }
        );
        assert_eq!(
            m1.statements("p"),
            "p.assume_geometry_type(raytracing::geometry_type::triangle); \
             p.force_opacity(raytracing::forced_opacity::non_opaque);"
        );
        let shadow = params(
            flag::SKIP_PROCEDURAL_PRIMITIVES
                | flag::ACCEPT_FIRST_HIT_AND_END_SEARCH
                | flag::CULL_BACK_FACING_TRIANGLES,
        )
        .unwrap();
        assert_eq!(
            shadow.statements("p"),
            "p.assume_geometry_type(raytracing::geometry_type::triangle); \
             p.set_triangle_cull_mode(raytracing::triangle_cull_mode::back); \
             p.accept_any_intersection(true);"
        );
        let front = params(
            flag::SKIP_PROCEDURAL_PRIMITIVES
                | flag::CULL_FRONT_FACING_TRIANGLES
                | flag::FORCE_OPAQUE,
        )
        .unwrap();
        assert_eq!((front.cull, front.forced), (Cull::Front, Forced::Opaque));
    }

    #[test]
    fn what_is_not_printed_is_refused() {
        let skip = flag::SKIP_PROCEDURAL_PRIMITIVES;
        for flags in [
            0,
            flag::FORCE_NON_OPAQUE,
            skip | flag::SKIP_TRIANGLES,
            skip | 0x400,
            skip | flag::FORCE_OPAQUE | flag::FORCE_NON_OPAQUE,
            skip | flag::CULL_BACK_FACING_TRIANGLES | flag::CULL_FRONT_FACING_TRIANGLES,
            skip | flag::CULL_OPAQUE | flag::CULL_NON_OPAQUE,
            skip | flag::FORCE_OPAQUE | flag::CULL_OPAQUE,
            skip | flag::FORCE_OPAQUE | flag::CULL_NON_OPAQUE,
            skip | flag::FORCE_NON_OPAQUE | flag::CULL_OPAQUE,
            skip | flag::FORCE_NON_OPAQUE | flag::CULL_NON_OPAQUE,
            skip | flag::SKIP_CLOSEST_HIT_SHADER,
            skip | flag::FORCE_NON_OPAQUE | flag::SKIP_CLOSEST_HIT_SHADER,
        ] {
            assert!(params(flags).is_err(), "{flags:#x}");
        }
    }

    /// `VICTORY_RT_PARAMS_DUMP=<file>`: writes [`dump`] for the formal check (with each
    /// accepted line's [`Params::statements`], which the check parses).
    #[test]
    fn dump_for_the_formal_check() {
        let table = dump();
        assert_eq!(table.lines().count(), 0x400);
        assert_eq!(
            table.lines().filter(|l| !l.ends_with("refused")).count(),
            // (no opacity flag or one of four) x (no face culled or one of two) x first hit
            5 * 3 * 2
        );
        if let Some(path) = std::env::var_os("VICTORY_RT_PARAMS_DUMP") {
            std::fs::write(path, table).expect("write the table");
        }
    }
}
