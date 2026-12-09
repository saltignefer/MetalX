//! `[vm-rt-ray-flags]` (under `VICTORY_RT_GPU_PROBE=1`): what the lifted
//! ray queries ask of opacity, against what the top levels' instances say.
//!
//! - Once a lifted shader, at its first dispatch: each lifted node test's
//!   constant `RAY_FLAG_*` bits and mask, from the lift's own report
//!   (`emit::RtLift::traces`). A disk-cached shader was never translated in
//!   this run, so the host translates its container once more for the
//!   report ([`crate::pipeline::Shader::rt_lift_report`]).
//! - At every probe turn, per occupied top-level slot: its instances by
//!   `FORCE_OPAQUE` / `FORCE_NON_OPAQUE`, by the Metal instance options
//!   `rt::metal_instance` writes (`Opaque` / `NonOpaque`), by their bottom
//!   level's geometry `OPAQUE` flags, and by the opacity a ray with no
//!   opacity flag of its own sees (a `RAY_FLAG_CULL_NON_OPAQUE` ray skips the
//!   non-opaque ones).
//!
//! At most [`SHADER_LINES`] and [`SLOT_LINES`] lines a run.

#![cfg_attr(not(windows), allow(dead_code))]

use crate::rt::{INSTANCE_STRIDE, InstanceDesc, geometry_flags, instance_flags};
use victory_shader::emit::RtLift;

/// Shader lines a run logs at most.
pub(crate) const SHADER_LINES: u64 = 64;
/// Slot lines a run logs at most.
pub(crate) const SLOT_LINES: u64 = 64;
/// Node tests a shader line lists one by one (the rest only count).
const LISTED_TRACES: usize = 8;

/// `D3D12_RAY_FLAGS` bits by name.
const RAY_FLAGS: [(u32, &str); 10] = [
    (0x1, "FORCE_OPAQUE"),
    (0x2, "FORCE_NON_OPAQUE"),
    (0x4, "ACCEPT_FIRST_HIT_AND_END_SEARCH"),
    (0x8, "SKIP_CLOSEST_HIT_SHADER"),
    (0x10, "CULL_BACK_FACING_TRIANGLES"),
    (0x20, "CULL_FRONT_FACING_TRIANGLES"),
    (0x40, "CULL_OPAQUE"),
    (0x80, "CULL_NON_OPAQUE"),
    (0x100, "SKIP_TRIANGLES"),
    (0x200, "SKIP_PROCEDURAL_PRIMITIVES"),
];
const CULL_NON_OPAQUE: u32 = 0x80;
const RAY_FORCE_OPAQUE: u32 = 0x1;
const RAY_FORCE_NON_OPAQUE: u32 = 0x2;

/// `flags` as `NAME|NAME` (`NONE` for 0; unknown bits as hex).
pub(crate) fn flag_names(flags: u32) -> String {
    if flags == 0 {
        return "NONE".to_owned();
    }
    let mut names: Vec<String> = RAY_FLAGS.iter().filter(|(bit, _)| flags & bit != 0).map(|(_, name)| (*name).to_owned()).collect();
    let known = RAY_FLAGS.iter().fold(0, |all, (bit, _)| all | bit);
    if flags & !known != 0 {
        names.push(format!("{:#x}", flags & !known));
    }
    names.join("|")
}

/// The shader line (after the tag) of `hash`'s lift report.
pub(crate) fn shader_line(hash: &str, lift: &Result<RtLift, String>) -> String {
    let lift = match lift {
        Ok(lift) => lift,
        Err(error) => return format!("shader={hash} lift=error({error})"),
    };
    let traces = &lift.traces;
    let n = traces.len();
    let count = |f: &dyn Fn(&victory_shader::emit::RtTrace) -> bool| traces.iter().filter(|t| f(t)).count();
    let flags_or = traces.iter().fold(0, |all, t| all | t.ray_flags);
    let masks_or = traces.iter().fold(0, |all, t| all | t.mask);
    let mut sites: Vec<String> = traces
        .iter()
        .take(LISTED_TRACES)
        .map(|t| {
            let mut site = format!("{:#x}:{:#x}:{:#x}", t.offset, t.ray_flags, t.mask);
            for (on, what) in [(t.dynamic, "dyn"), (t.shows, "shows"), (t.shared, "shared")] {
                if on {
                    site.push(':');
                    site.push_str(what);
                }
            }
            // Flags the fold did not prove trace as M1's `0x202`: `why` tells them apart
            // from a title's own FORCE_NON_OPAQUE.
            if !t.dynamic && let Some(why) = t.why.first() {
                site.push_str(&format!(":why={why}"));
            }
            site
        })
        .collect();
    if n > LISTED_TRACES {
        sites.push(format!("+{}", n - LISTED_TRACES));
    }
    format!(
        "shader={hash} lifted={} refused={} traces={n} flags_or={flags_or:#x}({}) cull_non_opaque={}/{n} force_opaque={}/{n} force_non_opaque={}/{n} dynamic={}/{n} unproven={}/{n} masks_or={masks_or:#x} sites=[{}]",
        lift.lifted,
        lift.refused.len(),
        flag_names(flags_or),
        count(&|t| t.ray_flags & CULL_NON_OPAQUE != 0),
        count(&|t| t.ray_flags & RAY_FORCE_OPAQUE != 0),
        count(&|t| t.ray_flags & RAY_FORCE_NON_OPAQUE != 0),
        count(&|t| t.dynamic),
        count(&|t| !t.dynamic && !t.why.is_empty()),
        sites.join(","),
    )
}

/// What a bottom level's geometries say of opacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Geometry {
    /// Every geometry `OPAQUE`.
    Opaque,
    /// Some but not all.
    Mixed,
    /// None.
    NonOpaque,
}

/// `flags`: the D3D12 geometry flags of each geometry (`None` when unknown).
pub(crate) fn geometry_of(flags: &[u8]) -> Option<Geometry> {
    if flags.is_empty() {
        return None;
    }
    let opaque = flags.iter().filter(|&&f| u32::from(f) & geometry_flags::OPAQUE != 0).count();
    Some(match opaque {
        0 => Geometry::NonOpaque,
        n if n == flags.len() => Geometry::Opaque,
        _ => Geometry::Mixed,
    })
}

/// A top level's instances by opacity.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Opacity {
    pub(crate) instances: u32,
    pub(crate) force_opaque: u32,
    pub(crate) force_non_opaque: u32,
    /// `MTLAccelerationStructureInstanceOptionOpaque` / `NonOpaque` in the
    /// options `rt::metal_instance` writes.
    pub(crate) mtl_opaque: u32,
    pub(crate) mtl_non_opaque: u32,
    /// The bottom level's geometries.
    pub(crate) geo_opaque: u32,
    pub(crate) geo_mixed: u32,
    pub(crate) geo_non_opaque: u32,
    pub(crate) geo_unknown: u32,
    /// What a ray with no opacity flag sees (the instance's force flags
    /// first, then the geometries); mixed: some of its geometries each way.
    pub(crate) eff_opaque: u32,
    pub(crate) eff_mixed: u32,
    pub(crate) eff_non_opaque: u32,
    pub(crate) eff_unknown: u32,
    pub(crate) mask0: u32,
    pub(crate) masks_or: u8,
}

/// The [`Opacity`] of instance `nodes` (`rt::instance_node` layout):
/// `geometry` tells the geometries of the bottom level at an address.
pub(crate) fn opacity(nodes: &[u8], geometry: impl Fn(u64) -> Option<Geometry>) -> Opacity {
    let mut o = Opacity::default();
    for node in nodes.chunks_exact(INSTANCE_STRIDE) {
        let word = |at: usize| u32::from_le_bytes(node[at..at + 4].try_into().expect("4 bytes"));
        let (id, contribution) = (word(48), word(52));
        let blas = u64::from(word(60)) << 8;
        let desc = InstanceDesc { mask: (id >> 24) as u8, flags: (contribution >> 24) as u8, ..InstanceDesc::default() };
        let flags = u32::from(desc.flags);
        // The options Metal is given, as the bridge writes them.
        let metal = crate::rt::metal_instance(&desc, Some(1));
        let options = u32::from_le_bytes(metal[48..52].try_into().expect("4 bytes"));
        o.instances += 1;
        o.mask0 += u32::from(desc.mask == 0);
        o.masks_or |= desc.mask;
        o.force_opaque += u32::from(flags & instance_flags::FORCE_OPAQUE != 0);
        o.force_non_opaque += u32::from(flags & instance_flags::FORCE_NON_OPAQUE != 0);
        o.mtl_opaque += u32::from(options & instance_flags::FORCE_OPAQUE != 0);
        o.mtl_non_opaque += u32::from(options & instance_flags::FORCE_NON_OPAQUE != 0);
        let geo = geometry(blas);
        match geo {
            Some(Geometry::Opaque) => o.geo_opaque += 1,
            Some(Geometry::Mixed) => o.geo_mixed += 1,
            Some(Geometry::NonOpaque) => o.geo_non_opaque += 1,
            None => o.geo_unknown += 1,
        }
        let effective = if flags & instance_flags::FORCE_OPAQUE != 0 {
            Some(Geometry::Opaque)
        } else if flags & instance_flags::FORCE_NON_OPAQUE != 0 {
            Some(Geometry::NonOpaque)
        } else {
            geo
        };
        match effective {
            Some(Geometry::Opaque) => o.eff_opaque += 1,
            Some(Geometry::Mixed) => o.eff_mixed += 1,
            Some(Geometry::NonOpaque) => o.eff_non_opaque += 1,
            None => o.eff_unknown += 1,
        }
    }
    o
}

impl Opacity {
    /// The slot line (after the tag).
    pub(crate) fn line(&self, frame: u64, slot: u8, dest: u64) -> String {
        format!(
            "frame={frame} slot={slot} dest={dest:#x} instances={} force_opaque={} force_non_opaque={} mtl_opaque={} mtl_non_opaque={} geo_opaque={} geo_mixed={} geo_non_opaque={} geo_unknown={} eff_opaque={} eff_mixed={} eff_non_opaque={} eff_unknown={} mask0={} masks_or={:#x}",
            self.instances, self.force_opaque, self.force_non_opaque, self.mtl_opaque, self.mtl_non_opaque,
            self.geo_opaque, self.geo_mixed, self.geo_non_opaque, self.geo_unknown,
            self.eff_opaque, self.eff_mixed, self.eff_non_opaque, self.eff_unknown, self.mask0, self.masks_or
        )
    }
}

#[cfg(windows)]
mod host {
    use super::*;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{Mutex, PoisonError};

    static SHADERS: AtomicU64 = AtomicU64::new(0);
    static SLOTS: AtomicU64 = AtomicU64::new(0);

    /// A lifted shader's first dispatch: its line, once (a translation of
    /// its container on this thread, the first time only).
    pub(crate) fn note_shader(shader: &crate::pipeline::Shader) {
        static SEEN: Mutex<Option<HashSet<String>>> = Mutex::new(None);
        if SHADERS.load(Relaxed) >= SHADER_LINES {
            return;
        }
        {
            let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
            let seen = seen.get_or_insert_with(HashSet::new);
            if seen.contains(&shader.hash) {
                return;
            }
            seen.insert(shader.hash.clone());
        }
        if SHADERS.fetch_add(1, Relaxed) < SHADER_LINES {
            tracing::info!("[vm-rt-ray-flags] {}", shader_line(&shader.hash, &shader.rt_lift_report()));
        }
    }

    /// At a probe turn: a slot's line.
    pub(crate) fn note_slot(frame: u64, slot: u8, dest: u64, opacity: &Opacity) {
        if SLOTS.fetch_add(1, Relaxed) < SLOT_LINES {
            tracing::info!("[vm-rt-ray-flags] {}", opacity.line(frame, slot, dest));
        }
    }
}

#[cfg(windows)]
pub(crate) use host::{note_shader, note_slot};

#[cfg(test)]
mod tests {
    use super::*;
    use victory_shader::emit::RtTrace;

    #[test]
    fn flag_names_decode_bits() {
        assert_eq!(flag_names(0), "NONE");
        assert_eq!(flag_names(0x80), "CULL_NON_OPAQUE");
        assert_eq!(flag_names(0x85), "FORCE_OPAQUE|ACCEPT_FIRST_HIT_AND_END_SEARCH|CULL_NON_OPAQUE");
        assert_eq!(flag_names(0x400 | 0x2), "FORCE_NON_OPAQUE|0x400");
    }

    #[test]
    fn shader_line_format() {
        let lift = RtLift {
            lifted: 2,
            refused: vec![(0x40, "first")],
            traces: vec![
                RtTrace { offset: 0x1a0, ray_flags: 0x84, mask: 0xff, shows: true, ..RtTrace::default() },
                RtTrace { offset: 0x2c0, ray_flags: 0, mask: 0x1, dynamic: true, shared: true, ..RtTrace::default() },
            ],
        };
        assert_eq!(
            shader_line("abcd1234", &Ok(lift)),
            "shader=abcd1234 lifted=2 refused=1 traces=2 flags_or=0x84(ACCEPT_FIRST_HIT_AND_END_SEARCH|CULL_NON_OPAQUE) \
             cull_non_opaque=1/2 force_opaque=0/2 force_non_opaque=0/2 dynamic=1/2 unproven=0/2 masks_or=0xff \
             sites=[0x1a0:0x84:0xff:shows,0x2c0:0x0:0x1:dyn:shared]"
        );
        let why = RtLift {
            lifted: 1,
            refused: Vec::new(),
            // As the emitter traces an unproven site: M1's flags, FORCE_NON_OPAQUE among them.
            traces: vec![RtTrace { offset: 8, ray_flags: 0x202, mask: 0xff, why: vec!["loop"], ..RtTrace::default() }],
        };
        let line = shader_line("h", &Ok(why));
        assert!(line.contains(" force_non_opaque=1/1 dynamic=0/1 unproven=1/1 "), "{line}");
        assert!(line.ends_with("sites=[0x8:0x202:0xff:why=loop]"), "{line}");
        assert_eq!(shader_line("h", &Err("bad".into())), "shader=h lift=error(bad)");
    }

    #[test]
    fn shader_line_lists_eight_sites() {
        let lift = RtLift {
            lifted: 10,
            refused: Vec::new(),
            traces: (0..10).map(|k| RtTrace { offset: k, ray_flags: 0x80, mask: 0xff, ..RtTrace::default() }).collect(),
        };
        let line = shader_line("h", &Ok(lift));
        assert!(line.contains("cull_non_opaque=10/10"));
        assert!(line.ends_with(",+2]"), "{line}");
        assert_eq!(line.matches(":0x80:").count(), 8);
    }

    #[test]
    fn geometry_kinds() {
        assert_eq!(geometry_of(&[]), None);
        assert_eq!(geometry_of(&[1, 1]), Some(Geometry::Opaque));
        assert_eq!(geometry_of(&[1, 0]), Some(Geometry::Mixed));
        assert_eq!(geometry_of(&[2, 0]), Some(Geometry::NonOpaque));
    }

    fn node(mask: u8, flags: u8, blas: u64) -> [u8; INSTANCE_STRIDE] {
        let desc = InstanceDesc { mask, flags, transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], ..InstanceDesc::default() };
        crate::rt::instance_node(&desc, blas)
    }

    #[test]
    fn opacity_counts_force_flags_metal_options_and_geometry() {
        let f = instance_flags::FORCE_OPAQUE as u8;
        let nf = instance_flags::FORCE_NON_OPAQUE as u8;
        let nodes: Vec<u8> = [
            node(0xff, 0, 0x1000),  // opaque geometry
            node(0xff, 0, 0x2000),  // non-opaque geometry
            node(0x01, f, 0x2000),  // forced opaque over non-opaque geometry
            node(0x00, nf, 0x1000), // forced non-opaque over opaque geometry
            node(0x02, 0, 0x3000),  // unknown bottom level
            node(0x04, 0, 0x4000),  // mixed
        ]
        .concat();
        let o = opacity(&nodes, |va| match va {
            0x1000 => Some(Geometry::Opaque),
            0x2000 => Some(Geometry::NonOpaque),
            0x4000 => Some(Geometry::Mixed),
            _ => None,
        });
        assert_eq!(
            o,
            Opacity {
                instances: 6,
                force_opaque: 1,
                force_non_opaque: 1,
                mtl_opaque: 1,
                mtl_non_opaque: 1,
                geo_opaque: 2,
                geo_mixed: 1,
                geo_non_opaque: 2,
                geo_unknown: 1,
                eff_opaque: 2,
                eff_mixed: 1,
                eff_non_opaque: 2,
                eff_unknown: 1,
                mask0: 1,
                masks_or: 0xff,
            }
        );
        assert_eq!(
            o.line(120, 3, 0xabc00),
            "frame=120 slot=3 dest=0xabc00 instances=6 force_opaque=1 force_non_opaque=1 mtl_opaque=1 mtl_non_opaque=1 \
             geo_opaque=2 geo_mixed=1 geo_non_opaque=2 geo_unknown=1 eff_opaque=2 eff_mixed=1 eff_non_opaque=2 eff_unknown=1 mask0=1 masks_or=0xff"
        );
    }
}
