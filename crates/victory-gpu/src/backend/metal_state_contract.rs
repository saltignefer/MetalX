//! `VICTORY_METAL_STATE_CONTRACT=1` (off by default; `1`, `on` or `true`):
//! does the title keep the D3D12 resource-state contract where the backend
//! knows an access exactly? Observation only: no plan, barrier or encoder
//! reads it. Off, nothing records an event or takes a lock here.
//!
//! **Where an access counts as known exactly** (recorded with the list, in
//! recording order, next to the title's transition barriers):
//! - a draw: its color attachments (`rt`), its depth attachment (`ds`, or
//!   `dsr` for a view that leaves depth read-only), every texture view in
//!   its exact view-heap slots (`heap_slots`, both stages exact) and in its
//!   explicit image slots (`depth_images.reads`/`writes`);
//! - a compute dispatch with an exact slot list (`heap_slots`): every
//!   texture view in it and in its explicit image slots. A dispatch without
//!   one is not checked (`compute_unexact`).
//!
//! A shader-resource view is an `srv` access, an unordered-access view a
//! `uav` access (read or write), whatever the shader does through it. The
//! slot's view is read from the title heap when the list records the op.
//!
//! **The state** of a texture at an access, in this order:
//! 1. the state the last whole-resource transition before it in the same
//!    list left it in (exact);
//! 2. else the "before" state of the list's first transition of it after
//!    the access: what the title declares it in until then (exact);
//! 3. else what the lists executed before left it in (`carried_*`: lists
//!    are applied in `ExecuteCommandLists` / Metal submission order);
//! 4. else `unknown_state`.
//!
//! A texture any transition named by one subresource, or by a split
//! barrier's half (`BEGIN_ONLY` or `END_ONLY`), is mixed for the process
//! (no subresource or in-flight state is kept) and never checked: `mixed`
//! counts the accesses skipped, `excluded_mixed` the textures. One whose
//! last transition was an enhanced (layout) barrier is `layout`.
//!
//! **A violation** (`*_bad`): an `srv` access to a texture in a state out of
//! shader reach ([`super::metal_submit_plan::out_of_reach`]) or with the UAV
//! bit; a `uav` access without the UAV bit; a color attachment without
//! `RENDER_TARGET`; a depth attachment without `DEPTH_WRITE` (`dsr`:
//! without `DEPTH_WRITE` or `DEPTH_READ`). `COMMON` (0) is no violation of
//! an `srv` access (promotion); for the others it is counted as `common`,
//! not bad. `rt_to_sample`, `depth_to_sample` and `uav_to_sample` split the
//! exact `srv` violations by the state met (render target, depth write or
//! read without a shader-resource bit, unordered access).
//!
//! One line every [`WINDOW_FRAMES`] recording frames, window totals:
//!
//! ```text
//! [vm-state-contract] frame= frames= lists= reads_checked= reads_bad= writes_checked= writes_bad= att_checked= att_bad=
//!   rt_to_sample= depth_to_sample= uav_to_sample= unknown_state= mixed= excluded_mixed= tex_uav= tex_rt= tex_ds= tex_readable= heap_uav_tex_views= log_overflow=
//!   common= carried_checked= carried_bad= layout= slot_miss= compute_unexact= tex_common= tracked= heap_slots=
//!   first_bad=<resource>:<state>:<access>:<hash16>|-
//! ```
//!
//! `tex_*`: textures the process table holds in each state when the line
//! is logged (the state the lists closed so far left them in); a texture
//! can count in more than one. `heap_uav_tex_views`: unordered-access views
//! of textures in the view heap bound by the list that logs the line, out
//! of `heap_slots` slots. `log_overflow`: lists that hit the
//! [`ListEvents::CAPACITY`] events (the rest of each is not checked).

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock, PoisonError};

/// Recording frames per line.
pub(crate) const WINDOW_FRAMES: u64 = 120;

pub(crate) const RENDER_TARGET: u32 = 0x4;
pub(crate) const UNORDERED_ACCESS: u32 = 0x8;
pub(crate) const DEPTH_WRITE: u32 = 0x10;
pub(crate) const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;
/// The D3D12 states a texture can be in (`VERTEX_AND_CONSTANT_BUFFER` to `RESOLVE_SOURCE`). A
/// state with any other bit is a console extension: it proves nothing (`ext_state`).
const KNOWN_STATES: u32 = 0x3fff;
/// Read-only states out of shader reach (`DEPTH_READ`, `COPY_SOURCE`, `RESOLVE_SOURCE`): a
/// sampled read of a texture in only these breaks the letter of the contract, but nothing
/// writes the texture meanwhile (`ro_to_sample`, not bad).
const READ_ONLY_OUT_OF_REACH: u32 = DEPTH_READ | 0x800 | 0x2000;
/// The legacy barrier subresource that names every subresource.
pub(crate) const ALL_SUBRESOURCES: u32 = u32::MAX;

/// D3D12 Enhanced Barrier layouts (`D3D12_BARRIER_LAYOUT`).
pub(crate) const LAYOUT_UNDEFINED: u32 = u32::MAX;
pub(crate) const LAYOUT_COMMON: u32 = 0;
pub(crate) const LAYOUT_GENERIC_READ: u32 = 1;
pub(crate) const LAYOUT_RENDER_TARGET: u32 = 2;
pub(crate) const LAYOUT_UNORDERED_ACCESS: u32 = 3;
pub(crate) const LAYOUT_DEPTH_STENCIL_WRITE: u32 = 4;
pub(crate) const LAYOUT_DEPTH_STENCIL_READ: u32 = 5;
pub(crate) const LAYOUT_SHADER_RESOURCE: u32 = 6;
pub(crate) const LAYOUT_COPY_SOURCE: u32 = 7;
#[cfg(test)]
pub(crate) const LAYOUT_COPY_DEST: u32 = 8;
pub(crate) const LAYOUT_RESOLVE_SOURCE: u32 = 9;
pub(crate) const LAYOUT_SHADING_RATE_SOURCE: u32 = 11;
pub(crate) const LAYOUT_DIRECT_QUEUE_COMMON: u32 = 18;
pub(crate) const LAYOUT_DIRECT_QUEUE_GENERIC_READ: u32 = 19;
pub(crate) const LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS: u32 = 20;
pub(crate) const LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE: u32 = 21;
pub(crate) const LAYOUT_DIRECT_QUEUE_COPY_SOURCE: u32 = 22;
pub(crate) const LAYOUT_COMPUTE_QUEUE_COMMON: u32 = 24;
pub(crate) const LAYOUT_COMPUTE_QUEUE_GENERIC_READ: u32 = 25;
pub(crate) const LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS: u32 = 26;
pub(crate) const LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE: u32 = 27;
pub(crate) const LAYOUT_COMPUTE_QUEUE_COPY_SOURCE: u32 = 28;
const LAYOUT_MAX_KNOWN: u32 = 30;

/// D3D12 Enhanced Barrier access bits (`D3D12_BARRIER_ACCESS`).
pub(crate) const ACCESS_COMMON: u32 = 0;
pub(crate) const ACCESS_RENDER_TARGET: u32 = 1 << 3;
pub(crate) const ACCESS_UNORDERED_ACCESS: u32 = 1 << 4;
pub(crate) const ACCESS_DEPTH_STENCIL_WRITE: u32 = 1 << 5;
pub(crate) const ACCESS_DEPTH_STENCIL_READ: u32 = 1 << 6;
pub(crate) const ACCESS_SHADER_RESOURCE: u32 = 1 << 7;
pub(crate) const ACCESS_COPY_DEST: u32 = 1 << 10;
pub(crate) const ACCESS_COPY_SOURCE: u32 = 1 << 11;
pub(crate) const ACCESS_RESOLVE_DEST: u32 = 1 << 12;
pub(crate) const ACCESS_RESOLVE_SOURCE: u32 = 1 << 13;
pub(crate) const ACCESS_SHADING_RATE_SOURCE: u32 = 1 << 16;
pub(crate) const ACCESS_NO_ACCESS: u32 = 0x8000_0000;
const KNOWN_ENHANCED_ACCESS: u32 = ((1u32 << 23) - 1) | ACCESS_NO_ACCESS;
const READ_ONLY_ENHANCED_ACCESS: u32 =
    ACCESS_DEPTH_STENCIL_READ | ACCESS_COPY_SOURCE | ACCESS_RESOLVE_SOURCE | ACCESS_SHADING_RATE_SOURCE;

/// D3D12 Enhanced Barrier split-barrier sync bit (`D3D12_BARRIER_SYNC_SPLIT`).
pub(crate) const SYNC_SPLIT: u32 = 0x8000_0000;
/// `D3D12_BARRIER_SYNC_NONE`.
pub(crate) const SYNC_NONE: u32 = 0;

/// `1`, `on` or `true`: on; anything else (unset included) off.
pub(crate) fn parse(value: Option<&str>) -> bool {
    value.is_some_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
}

/// `VICTORY_METAL_STATE_CONTRACT`, read once.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(victory_flags::flag_var!("VICTORY_METAL_STATE_CONTRACT").as_deref());
        if on {
            tracing::info!("Metal backend checks the title's resource-state contract (VICTORY_METAL_STATE_CONTRACT=1)");
        }
        on
    })
}

/// How a recorded op reaches a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Access {
    Srv,
    Uav,
    Color,
    Depth,
    DepthReadOnly,
}

impl Access {
    fn key(self) -> &'static str {
        match self {
            Self::Srv => "srv",
            Self::Uav => "uav",
            Self::Color => "rt",
            Self::Depth => "ds",
            Self::DepthReadOnly => "dsr",
        }
    }
}

/// What a texture's state says about an access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Ok,
    Bad,
    /// `COMMON` for an access that needs a write state: not counted bad.
    Common,
    /// A sampled read of a texture in a read-only state out of shader reach: not counted bad.
    ReadOnly,
    /// A state with a bit outside [`KNOWN_STATES`]: not judged.
    Extension,
}

/// The rules of the module docs for `access` to a texture in `state`.
pub(crate) fn verdict(access: Access, state: u32) -> Verdict {
    if state & !KNOWN_STATES != 0 {
        return Verdict::Extension;
    }
    let needs = |bits: u32| if state == 0 { Verdict::Common } else if state & bits != 0 { Verdict::Ok } else { Verdict::Bad };
    match access {
        Access::Srv if state != 0 && state & !READ_ONLY_OUT_OF_REACH == 0 => Verdict::ReadOnly,
        Access::Srv if super::metal_submit_plan::out_of_reach(state) || state & UNORDERED_ACCESS != 0 => Verdict::Bad,
        Access::Srv => Verdict::Ok,
        Access::Uav => needs(UNORDERED_ACCESS),
        Access::Color => needs(RENDER_TARGET),
        Access::Depth => needs(DEPTH_WRITE),
        Access::DepthReadOnly => needs(DEPTH_WRITE | DEPTH_READ),
    }
}

/// The kind of a violating `srv` access by the state it met.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sample {
    Rt,
    Depth,
    Uav,
}

/// Which of `rt_to_sample`, `depth_to_sample`, `uav_to_sample` a sampled
/// read of a texture in `state` is (`None`: no violation, or another one).
pub(crate) fn sample_violation(state: u32) -> Option<Sample> {
    if verdict(Access::Srv, state) != Verdict::Bad {
        None
    } else if state & UNORDERED_ACCESS != 0 {
        Some(Sample::Uav)
    } else if state & RENDER_TARGET != 0 {
        Some(Sample::Rt)
    } else if state & DEPTH_WRITE != 0 {
        Some(Sample::Depth)
    } else {
        None
    }
}

fn is_known_layout(layout: u32) -> bool {
    layout == LAYOUT_UNDEFINED || layout <= LAYOUT_MAX_KNOWN
}

fn is_common_layout(layout: u32) -> bool {
    matches!(layout, LAYOUT_COMMON | LAYOUT_DIRECT_QUEUE_COMMON | LAYOUT_COMPUTE_QUEUE_COMMON)
}

fn is_uav_layout(layout: u32) -> bool {
    matches!(layout, LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS | LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS)
}

fn is_readable_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_SHADER_RESOURCE
            | LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE
            | LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE
            | LAYOUT_GENERIC_READ
            | LAYOUT_DIRECT_QUEUE_GENERIC_READ
            | LAYOUT_COMPUTE_QUEUE_GENERIC_READ
            | LAYOUT_COMMON
            | LAYOUT_DIRECT_QUEUE_COMMON
            | LAYOUT_COMPUTE_QUEUE_COMMON
            | LAYOUT_DEPTH_STENCIL_READ
    )
}

fn is_ro_non_srv_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_COPY_SOURCE
            | LAYOUT_DIRECT_QUEUE_COPY_SOURCE
            | LAYOUT_COMPUTE_QUEUE_COPY_SOURCE
            | LAYOUT_RESOLVE_SOURCE
            | LAYOUT_SHADING_RATE_SOURCE
    )
}

fn has_write_enhanced_access(access_bits: u32) -> bool {
    const WRITE_MASK: u32 = ACCESS_RENDER_TARGET
        | ACCESS_UNORDERED_ACCESS
        | ACCESS_DEPTH_STENCIL_WRITE
        | ACCESS_COPY_DEST
        | ACCESS_RESOLVE_DEST
        | (1 << 8)  // STREAM_OUTPUT
        | (1 << 15) // RAYTRACING_ACCELERATION_STRUCTURE_WRITE
        | (1 << 18) // VIDEO_DECODE_WRITE
        | (1 << 20) // VIDEO_PROCESS_WRITE
        | (1 << 22); // VIDEO_ENCODE_WRITE
    access_bits & WRITE_MASK != 0
}

/// D3D12 Enhanced Barrier contract check for `access` to a subresource in `(layout, access_bits)`.
pub(crate) fn enhanced_verdict(access: Access, layout: u32, access_bits: u32) -> Verdict {
    if !is_known_layout(layout) || access_bits & !KNOWN_ENHANCED_ACCESS != 0 {
        return Verdict::Extension;
    }
    if layout == LAYOUT_UNDEFINED || access_bits & ACCESS_NO_ACCESS != 0 {
        return Verdict::Bad;
    }
    match access {
        Access::Srv => {
            if is_readable_layout(layout) {
                if access_bits == ACCESS_COMMON
                    || (access_bits & ACCESS_SHADER_RESOURCE != 0 && !has_write_enhanced_access(access_bits))
                {
                    Verdict::Ok
                } else if access_bits != 0 && access_bits & !READ_ONLY_ENHANCED_ACCESS == 0 {
                    Verdict::ReadOnly
                } else {
                    Verdict::Bad
                }
            } else if is_ro_non_srv_layout(layout)
                && (access_bits == ACCESS_COMMON || access_bits & !READ_ONLY_ENHANCED_ACCESS == 0)
            {
                Verdict::ReadOnly
            } else {
                Verdict::Bad
            }
        }
        Access::Uav => {
            if (is_uav_layout(layout) || is_common_layout(layout))
                && (access_bits == ACCESS_COMMON || access_bits & ACCESS_UNORDERED_ACCESS != 0)
            {
                if is_common_layout(layout) && access_bits == ACCESS_COMMON {
                    Verdict::Common
                } else {
                    Verdict::Ok
                }
            } else {
                Verdict::Bad
            }
        }
        Access::Color => {
            if (layout == LAYOUT_RENDER_TARGET || matches!(layout, LAYOUT_COMMON | LAYOUT_DIRECT_QUEUE_COMMON))
                && (access_bits == ACCESS_COMMON || access_bits & ACCESS_RENDER_TARGET != 0)
            {
                if is_common_layout(layout) && access_bits == ACCESS_COMMON {
                    Verdict::Common
                } else {
                    Verdict::Ok
                }
            } else {
                Verdict::Bad
            }
        }
        Access::Depth => {
            if layout == LAYOUT_DEPTH_STENCIL_WRITE
                && (access_bits == ACCESS_COMMON || access_bits & ACCESS_DEPTH_STENCIL_WRITE != 0)
            {
                Verdict::Ok
            } else {
                Verdict::Bad
            }
        }
        Access::DepthReadOnly => {
            let compatible = match layout {
                LAYOUT_DEPTH_STENCIL_WRITE => {
                    access_bits == ACCESS_COMMON
                        || access_bits & (ACCESS_DEPTH_STENCIL_READ | ACCESS_DEPTH_STENCIL_WRITE) != 0
                }
                // `GENERIC_READ` (1) allows only SRV and copy-source access: read-only depth is
                // added by the direct-queue variant alone (enhanced barriers spec, layout table).
                LAYOUT_DEPTH_STENCIL_READ | LAYOUT_DIRECT_QUEUE_GENERIC_READ => {
                    access_bits == ACCESS_COMMON
                        || (access_bits & ACCESS_DEPTH_STENCIL_READ != 0 && !has_write_enhanced_access(access_bits))
                }
                _ => false,
            };
            if compatible { Verdict::Ok } else { Verdict::Bad }
        }
    }
}

/// Which of `rt_to_sample`, `depth_to_sample`, `uav_to_sample` an enhanced-barrier
/// sampled read violation is (`None`: no violation, or another one).
pub(crate) fn enhanced_sample_violation(layout: u32, access_bits: u32) -> Option<Sample> {
    if enhanced_verdict(Access::Srv, layout, access_bits) != Verdict::Bad {
        None
    } else if is_uav_layout(layout) || access_bits & ACCESS_UNORDERED_ACCESS != 0 {
        Some(Sample::Uav)
    } else if layout == LAYOUT_RENDER_TARGET || access_bits & ACCESS_RENDER_TARGET != 0 {
        Some(Sample::Rt)
    } else if layout == LAYOUT_DEPTH_STENCIL_WRITE || access_bits & ACCESS_DEPTH_STENCIL_WRITE != 0 {
        Some(Sample::Depth)
    } else {
        None
    }
}

/// A subresource range of a texture (mip, array slice, and plane spans).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SubresourceRange {
    All,
    Region {
        first_mip: u16,
        mip_count: u16,
        first_slice: u16,
        slice_count: u16,
        first_plane: u8,
        plane_count: u8,
    },
}

impl SubresourceRange {
    pub(crate) const fn single(mip: u16, slice: u16, plane: u8) -> Self {
        Self::Region {
            first_mip: mip,
            mip_count: 1,
            first_slice: slice,
            slice_count: 1,
            first_plane: plane,
            plane_count: 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Box3D {
    m0: u16,
    m1: u16,
    s0: u16,
    s1: u16,
    p0: u8,
    p1: u8,
}

impl Box3D {
    fn from_range(range: SubresourceRange) -> Self {
        match range {
            SubresourceRange::All => Self { m0: 0, m1: u16::MAX, s0: 0, s1: u16::MAX, p0: 0, p1: u8::MAX },
            SubresourceRange::Region { first_mip, mip_count, first_slice, slice_count, first_plane, plane_count } => {
                let m0 = first_mip.min(u16::MAX - 1);
                let m1 = m0.saturating_add(mip_count.max(1)).max(m0 + 1);
                let s0 = first_slice.min(u16::MAX - 1);
                let s1 = s0.saturating_add(slice_count.max(1)).max(s0 + 1);
                let p0 = first_plane.min(u8::MAX - 1);
                let p1 = p0.saturating_add(plane_count.max(1)).max(p0 + 1);
                Self { m0, m1, s0, s1, p0, p1 }
            }
        }
    }

    fn contains(self, other: Self) -> bool {
        self.m0 <= other.m0
            && other.m1 <= self.m1
            && self.s0 <= other.s0
            && other.s1 <= self.s1
            && self.p0 <= other.p0
            && other.p1 <= self.p1
    }

    fn intersects(self, other: Self) -> bool {
        self.m0 < other.m1
            && other.m0 < self.m1
            && self.s0 < other.s1
            && other.s0 < self.s1
            && self.p0 < other.p1
            && other.p0 < self.p1
    }

    /// Appends the disjoint parts of `self` not covered by `cut` (requires `self.intersects(cut)`).
    fn subtract(self, cut: Self, out: &mut Vec<Self>) {
        let cm0 = cut.m0.max(self.m0);
        let cm1 = cut.m1.min(self.m1);
        let cs0 = cut.s0.max(self.s0);
        let cs1 = cut.s1.min(self.s1);
        let cp0 = cut.p0.max(self.p0);
        let cp1 = cut.p1.min(self.p1);
        if self.m0 < cm0 {
            out.push(Self { m0: self.m0, m1: cm0, ..self });
        }
        if cm1 < self.m1 {
            out.push(Self { m0: cm1, m1: self.m1, ..self });
        }
        if self.s0 < cs0 {
            out.push(Self { m0: cm0, m1: cm1, s0: self.s0, s1: cs0, p0: self.p0, p1: self.p1 });
        }
        if cs1 < self.s1 {
            out.push(Self { m0: cm0, m1: cm1, s0: cs1, s1: self.s1, p0: self.p0, p1: self.p1 });
        }
        if self.p0 < cp0 {
            out.push(Self { m0: cm0, m1: cm1, s0: cs0, s1: cs1, p0: self.p0, p1: cp0 });
        }
        if cp1 < self.p1 {
            out.push(Self { m0: cm0, m1: cm1, s0: cs0, s1: cs1, p0: cp1, p1: self.p1 });
        }
    }
}

/// State of a subresource under D3D12 Enhanced Barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EnhancedSubState {
    Known { layout: u32, access: u32 },
    /// Not judged: a split barrier in flight (`SyncAfter` had `SYNC_SPLIT`, awaiting the
    /// matching `SyncBefore`), a "before" the title left undefined, or a state dropped at
    /// [`EnhancedMap::MAX_ENTRIES`].
    Pending,
}

/// Per-subresource enhanced-barrier state for one texture.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct EnhancedMap {
    base: Option<EnhancedSubState>,
    entries: Vec<(Box3D, EnhancedSubState)>,
}

impl EnhancedMap {
    const MAX_ENTRIES: usize = 128;

    fn apply(&mut self, range: SubresourceRange, state: EnhancedSubState) {
        if range == SubresourceRange::All {
            self.base = Some(state);
            self.entries.clear();
            return;
        }
        self.apply_box(Box3D::from_range(range), state);
    }

    fn apply_box(&mut self, b: Box3D, state: EnhancedSubState) {
        self.entries.retain(|&(eb, _)| !b.contains(eb));
        if self.entries.is_empty() && self.base == Some(state) {
            return;
        }
        // Dropping one entry would expose an older state beneath it: forget them all.
        if self.entries.len() >= Self::MAX_ENTRIES {
            self.base = Some(EnhancedSubState::Pending);
            self.entries.clear();
        }
        self.entries.push((b, state));
    }

    fn overlay_into(&self, dst: &mut Self) {
        if let Some(base) = self.base {
            dst.base = Some(base);
            dst.entries.clear();
        }
        for &(b, state) in &self.entries {
            dst.apply_box(b, state);
        }
    }

    /// `access` on `range` where the layout stays (an access-only barrier): the layout the map
    /// holds for all of `range`, else not judged.
    fn keep_layout(&self, range: SubresourceRange, access: u32) -> EnhancedSubState {
        match self.uniform_layout(range) {
            Some(layout) => EnhancedSubState::Known { layout, access },
            None => EnhancedSubState::Pending,
        }
    }

    /// Visits every `EnhancedSubState` visible on `uncovered`, removing covered boxes from `uncovered`.
    fn query_uncovered(&self, uncovered: &mut Vec<Box3D>, mut visit: impl FnMut(EnhancedSubState)) {
        if uncovered.is_empty() {
            return;
        }
        if self.entries.is_empty() {
            if let Some(base) = self.base {
                visit(base);
                uncovered.clear();
            }
            return;
        }
        let mut next = Vec::new();
        for &(eb, state) in self.entries.iter().rev() {
            if uncovered.is_empty() {
                break;
            }
            next.clear();
            let mut hit = false;
            for &u in uncovered.iter() {
                if eb.intersects(u) {
                    hit = true;
                    u.subtract(eb, &mut next);
                } else {
                    next.push(u);
                }
            }
            if hit {
                visit(state);
                std::mem::swap(uncovered, &mut next);
            }
        }
        if !uncovered.is_empty()
            && let Some(base) = self.base
        {
            visit(base);
            uncovered.clear();
        }
    }

    fn uniform_layout(&self, range: SubresourceRange) -> Option<u32> {
        let mut uncovered = vec![Box3D::from_range(range)];
        let mut layout: Option<u32> = None;
        let mut same = true;
        self.query_uncovered(&mut uncovered, |s| match s {
            EnhancedSubState::Known { layout: l, .. } => match layout {
                None => layout = Some(l),
                Some(prev) if prev != l => same = false,
                Some(_) => {}
            },
            EnhancedSubState::Pending => same = false,
        });
        if same && uncovered.is_empty() { layout } else { None }
    }

    fn census_flags(&self) -> [bool; 5] {
        let mut flags = [false; 5];
        let mut note = |s: EnhancedSubState| {
            let EnhancedSubState::Known { layout, access } = s else { return };
            flags[0] |= is_uav_layout(layout) || (is_common_layout(layout) && access & ACCESS_UNORDERED_ACCESS != 0);
            flags[1] |= layout == LAYOUT_RENDER_TARGET;
            flags[2] |= matches!(layout, LAYOUT_DEPTH_STENCIL_WRITE | LAYOUT_DEPTH_STENCIL_READ);
            flags[3] |= matches!(
                layout,
                LAYOUT_SHADER_RESOURCE
                    | LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE
                    | LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE
                    | LAYOUT_GENERIC_READ
                    | LAYOUT_DIRECT_QUEUE_GENERIC_READ
                    | LAYOUT_COMPUTE_QUEUE_GENERIC_READ
            );
            flags[4] |= is_common_layout(layout) && access == ACCESS_COMMON;
        };
        if let Some(base) = self.base {
            note(base);
        }
        for &(_, state) in &self.entries {
            note(state);
        }
        flags
    }
}

/// One event of a list's recording. `texture`: the texture's observation
/// identity (never reused, never 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Event {
    /// A legacy transition: of every subresource in one complete barrier (`whole`),
    /// else of one subresource or a split half (`BEGIN_ONLY`/`END_ONLY`),
    /// which makes the texture mixed; `states` from and to, `None` for an
    /// unchecked layout barrier.
    Barrier { texture: u64, whole: bool, states: Option<(u32, u32)> },
    /// A D3D12 Enhanced texture barrier with layout, access, sync, and subresource range.
    EnhancedBarrier {
        texture: u64,
        layout_before: u32,
        layout_after: u32,
        access_before: u32,
        access_after: u32,
        sync_before: u32,
        sync_after: u32,
        range: SubresourceRange,
    },
    Access { texture: u64, resource: usize, access: Access, shader: u64, range: SubresourceRange },
}

/// The events of one list's recording, in order.
#[derive(Debug, Default)]
pub(crate) struct ListEvents {
    events: Vec<Event>,
    overflow: bool,
    /// Slots of an exact list whose view could not be read.
    slot_miss: u64,
    /// Compute dispatches without an exact slot list.
    compute_unexact: u64,
    /// Draws whose pipeline neither tests nor writes the bound depth-stencil attachment.
    ds_untouched: u64,
}

impl ListEvents {
    pub(crate) const CAPACITY: usize = 1 << 16;

    pub(crate) fn push(&mut self, event: Event) {
        if self.events.len() >= Self::CAPACITY {
            self.overflow = true;
        } else {
            self.events.push(event);
        }
    }

    pub(crate) fn slot_miss(&mut self) {
        self.slot_miss += 1;
    }

    pub(crate) fn compute_unexact(&mut self) {
        self.compute_unexact += 1;
    }

    pub(crate) fn ds_untouched(&mut self) {
        self.ds_untouched += 1;
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.events.is_empty() && !self.overflow && self.slot_miss == 0 && self.compute_unexact == 0 && self.ds_untouched == 0
    }
}

/// A texture's state as the process knows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Known {
    State(u32),
    Layout,
    Mixed,
    Enhanced(EnhancedMap),
}

impl Known {
    fn after(whole: bool, states: Option<(u32, u32)>) -> Self {
        match (whole, states) {
            (false, _) => Self::Mixed,
            (true, Some((_, after))) => Self::State(after),
            (true, None) => Self::Layout,
        }
    }

    fn before(whole: bool, states: Option<(u32, u32)>) -> Self {
        match (whole, states) {
            (false, _) => Self::Mixed,
            (true, Some((before, _))) => Self::State(before),
            (true, None) => Self::Layout,
        }
    }
}

#[derive(Clone, Copy)]
enum BadDetail {
    Legacy(u32),
    Enhanced { layout: u32, access: u32 },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LayerSource {
    Local,
    Declared,
    Carried,
}

#[derive(Default)]
struct EvalSummary {
    saw_local: bool,
    saw_declared: bool,
    saw_carried: bool,
    saw_mixed: bool,
    saw_layout: bool,
    saw_pending: bool,
    saw_ext: bool,
    saw_ro: bool,
    saw_common: bool,
    exact_bad: Option<BadDetail>,
    carried_bad: bool,
}

impl EvalSummary {
    fn note_source(&mut self, source: LayerSource) {
        match source {
            LayerSource::Local => self.saw_local = true,
            LayerSource::Declared => self.saw_declared = true,
            LayerSource::Carried => self.saw_carried = true,
        }
    }

    fn note_verdict(&mut self, source: LayerSource, v: Verdict, detail: BadDetail) {
        match v {
            Verdict::Ok => {}
            Verdict::Common => self.saw_common = true,
            Verdict::ReadOnly => self.saw_ro = true,
            Verdict::Extension => self.saw_ext = true,
            Verdict::Bad => match source {
                LayerSource::Local | LayerSource::Declared => {
                    self.exact_bad.get_or_insert(detail);
                }
                LayerSource::Carried => self.carried_bad = true,
            },
        }
    }

    fn apply_layer(&mut self, access: Access, source: LayerSource, known: &Known, uncovered: &mut Vec<Box3D>) {
        if uncovered.is_empty() {
            return;
        }
        match known {
            Known::Enhanced(map) => {
                let mut any = false;
                map.query_uncovered(uncovered, |sub| {
                    any = true;
                    match sub {
                        EnhancedSubState::Pending => self.saw_pending = true,
                        EnhancedSubState::Known { layout, access: acc } => {
                            let v = enhanced_verdict(access, layout, acc);
                            self.note_verdict(source, v, BadDetail::Enhanced { layout, access: acc });
                        }
                    }
                });
                if any {
                    self.note_source(source);
                }
            }
            Known::State(state) => {
                self.note_source(source);
                let v = verdict(access, *state);
                self.note_verdict(source, v, BadDetail::Legacy(*state));
                uncovered.clear();
            }
            Known::Layout => {
                self.note_source(source);
                self.saw_layout = true;
                uncovered.clear();
            }
            Known::Mixed => {
                self.note_source(source);
                self.saw_mixed = true;
                uncovered.clear();
            }
        }
    }
}

/// Window totals.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub(crate) lists: u64,
    pub(crate) reads_checked: u64,
    pub(crate) reads_bad: u64,
    pub(crate) writes_checked: u64,
    pub(crate) writes_bad: u64,
    pub(crate) att_checked: u64,
    pub(crate) att_bad: u64,
    pub(crate) unknown_state: u64,
    pub(crate) mixed: u64,
    pub(crate) layout: u64,
    pub(crate) common: u64,
    pub(crate) carried_checked: u64,
    pub(crate) carried_bad: u64,
    pub(crate) log_overflow: u64,
    pub(crate) slot_miss: u64,
    pub(crate) compute_unexact: u64,
    pub(crate) ds_untouched: u64,
    /// Sampled reads of a texture in a read-only state out of shader reach.
    pub(crate) ro_to_sample: u64,
    /// Accesses to a texture in a state with a console extension bit (not judged).
    pub(crate) ext_state: u64,
    /// Of the exact checks and violations, those judged by the "before" of the list's first
    /// transition of the texture (rule 2 of the module docs), not by a transition before them.
    pub(crate) declared_checked: u64,
    pub(crate) declared_bad: u64,
    /// Whole transitions whose "before" is not the state the list's last one left.
    pub(crate) before_mismatch: u64,
    /// `<resource>:<state>:<access>:<hash16>` of the window's first violation.
    pub(crate) first_bad: Option<String>,
    /// Exact `srv` violations by the state the texture was in: a render
    /// target, depth, an unordered-access view (`reads_bad` is their sum and
    /// any other out-of-reach state).
    pub(crate) rt_to_sample: u64,
    pub(crate) depth_to_sample: u64,
    pub(crate) uav_to_sample: u64,
}

/// What the process knows of each texture's state ([`Table::close_list`]).
#[derive(Debug, Default)]
pub(crate) struct Table {
    states: HashMap<u64, Known>,
}

impl Table {
    /// Textures past this are not tracked.
    const MAX: usize = 1 << 20;

    /// Checks `list`'s accesses into `counts` and keeps the states it
    /// leaves its textures in.
    pub(crate) fn close_list(&mut self, list: &ListEvents, counts: &mut Counts) {
        counts.lists += 1;
        counts.log_overflow += u64::from(list.overflow);
        counts.slot_miss += list.slot_miss;
        counts.compute_unexact += list.compute_unexact;
        counts.ds_untouched += list.ds_untouched;
        // The state each texture is declared in before the list's first transition of it,
        // and the textures any legacy transition of the list names by subresource.
        // Walking in reverse lets the earliest barrier win for each subresource range.
        let mut declared: HashMap<u64, Known> = HashMap::new();
        let mut mixed: HashSet<u64> = HashSet::new();
        for event in list.events.iter().rev() {
            match *event {
                Event::Barrier { texture, whole, states } => {
                    declared.insert(texture, Known::before(whole, states));
                    if !whole {
                        mixed.insert(texture);
                    }
                }
                Event::EnhancedBarrier { texture, layout_before, access_before, sync_before, range, .. } => {
                    // An undefined "before" declares nothing: `LAYOUT_UNDEFINED` (a discard or an
                    // access-only barrier) says the previous layout is irrelevant, and
                    // `ACCESS_NO_ACCESS` that the data is no longer needed. Only with `SYNC_NONE`
                    // does the title also promise no access before it in the list.
                    let undeclared = sync_before != SYNC_NONE
                        && (layout_before == LAYOUT_UNDEFINED || access_before == ACCESS_NO_ACCESS);
                    let before = if sync_before & SYNC_SPLIT != 0 || undeclared {
                        EnhancedSubState::Pending
                    } else {
                        EnhancedSubState::Known { layout: layout_before, access: access_before }
                    };
                    match declared.get_mut(&texture) {
                        Some(Known::Enhanced(map)) => map.apply(range, before),
                        _ => {
                            let mut map = EnhancedMap::default();
                            map.apply(range, before);
                            declared.insert(texture, Known::Enhanced(map));
                        }
                    }
                }
                Event::Access { .. } => {}
            }
        }
        let mut local: HashMap<u64, Known> = HashMap::new();
        for event in &list.events {
            match *event {
                Event::Barrier { texture, whole, states } => {
                    // The title's own word against itself: COMMON may have been promoted since.
                    if let (true, Some((before, _)), Some(Known::State(left))) = (whole, states, local.get(&texture))
                        && *left != 0
                        && before != *left
                    {
                        counts.before_mismatch += 1;
                    }
                    local.insert(texture, Known::after(whole, states));
                }
                Event::EnhancedBarrier {
                    texture,
                    layout_before,
                    layout_after,
                    access_after,
                    sync_before,
                    sync_after,
                    range,
                    ..
                } => {
                    if sync_before & SYNC_SPLIT == 0
                        && layout_before != LAYOUT_UNDEFINED
                        && let Some(Known::Enhanced(map)) = local.get(&texture)
                        && let Some(left) = map.uniform_layout(range)
                        && !is_common_layout(left)
                        && left != LAYOUT_UNDEFINED
                        && left != layout_before
                    {
                        counts.before_mismatch += 1;
                    }
                    let after = if sync_after & SYNC_SPLIT != 0 {
                        EnhancedSubState::Pending
                    } else if layout_before == LAYOUT_UNDEFINED && layout_after == LAYOUT_UNDEFINED {
                        // A memory-access-only barrier: the layout stays.
                        match local.get(&texture) {
                            Some(Known::Enhanced(map)) => map.keep_layout(range, access_after),
                            _ => EnhancedSubState::Pending,
                        }
                    } else {
                        EnhancedSubState::Known { layout: layout_after, access: access_after }
                    };
                    match local.get_mut(&texture) {
                        Some(Known::Enhanced(map)) => map.apply(range, after),
                        _ => {
                            let mut map = EnhancedMap::default();
                            map.apply(range, after);
                            local.insert(texture, Known::Enhanced(map));
                        }
                    }
                }
                Event::Access { texture, resource, access, shader, range } => {
                    if mixed.contains(&texture) || self.states.get(&texture) == Some(&Known::Mixed) {
                        counts.mixed += 1;
                        continue;
                    }
                    let local_entry = local.get(&texture);
                    let declared_entry = declared.get(&texture);
                    let carried_entry = self.states.get(&texture);
                    let any_enhanced = matches!(local_entry, Some(Known::Enhanced(_)))
                        || matches!(declared_entry, Some(Known::Enhanced(_)))
                        || matches!(carried_entry, Some(Known::Enhanced(_)));
                    if !any_enhanced {
                        let by_declared = local_entry.is_none();
                        let (known, carried) = match local_entry.or(declared_entry) {
                            Some(known) => (known, false),
                            None => match carried_entry {
                                Some(known) => (known, true),
                                None => {
                                    counts.unknown_state += 1;
                                    continue;
                                }
                            },
                        };
                        let state = match *known {
                            Known::State(state) => state,
                            Known::Layout => {
                                counts.layout += 1;
                                continue;
                            }
                            Known::Mixed => {
                                counts.mixed += 1;
                                continue;
                            }
                            Known::Enhanced(_) => unreachable!(),
                        };
                        let verdict = verdict(access, state);
                        match verdict {
                            Verdict::Extension => {
                                counts.ext_state += 1;
                                continue;
                            }
                            Verdict::Common => counts.common += 1,
                            Verdict::ReadOnly => counts.ro_to_sample += 1,
                            Verdict::Ok | Verdict::Bad => {}
                        }
                        let bad = verdict == Verdict::Bad;
                        if !carried && by_declared {
                            counts.declared_checked += 1;
                            counts.declared_bad += u64::from(bad);
                        }
                        let (checked, bad_count) = if carried {
                            (&mut counts.carried_checked, &mut counts.carried_bad)
                        } else {
                            match access {
                                Access::Srv => (&mut counts.reads_checked, &mut counts.reads_bad),
                                Access::Uav => (&mut counts.writes_checked, &mut counts.writes_bad),
                                Access::Color | Access::Depth | Access::DepthReadOnly => {
                                    (&mut counts.att_checked, &mut counts.att_bad)
                                }
                            }
                        };
                        *checked += 1;
                        if bad {
                            *bad_count += 1;
                            if !carried && access == Access::Srv {
                                match sample_violation(state) {
                                    Some(Sample::Rt) => counts.rt_to_sample += 1,
                                    Some(Sample::Depth) => counts.depth_to_sample += 1,
                                    Some(Sample::Uav) => counts.uav_to_sample += 1,
                                    None => {}
                                }
                            }
                            if !carried && counts.first_bad.is_none() {
                                counts.first_bad =
                                    Some(format!("{resource:#x}:{state:#x}:{}:{shader:016x}", access.key()));
                            }
                        }
                        continue;
                    }

                    // Enhanced (or mixed enhanced/legacy) per-subresource-range evaluation.
                    let mut uncovered = vec![Box3D::from_range(range)];
                    let mut summary = EvalSummary::default();
                    if let Some(entry) = local_entry {
                        summary.apply_layer(access, LayerSource::Local, entry, &mut uncovered);
                    }
                    if let Some(entry) = declared_entry {
                        summary.apply_layer(access, LayerSource::Declared, entry, &mut uncovered);
                    }
                    if let Some(entry) = carried_entry {
                        summary.apply_layer(access, LayerSource::Carried, entry, &mut uncovered);
                    }
                    let saw_unknown = !uncovered.is_empty();
                    if let Some(detail) = summary.exact_bad {
                        let by_declared = !summary.saw_local && summary.saw_declared;
                        if by_declared {
                            counts.declared_checked += 1;
                            counts.declared_bad += 1;
                        }
                        let (checked, bad_count) = match access {
                            Access::Srv => (&mut counts.reads_checked, &mut counts.reads_bad),
                            Access::Uav => (&mut counts.writes_checked, &mut counts.writes_bad),
                            Access::Color | Access::Depth | Access::DepthReadOnly => {
                                (&mut counts.att_checked, &mut counts.att_bad)
                            }
                        };
                        *checked += 1;
                        *bad_count += 1;
                        if access == Access::Srv {
                            let sample = match detail {
                                BadDetail::Legacy(s) => sample_violation(s),
                                BadDetail::Enhanced { layout, access: acc } => enhanced_sample_violation(layout, acc),
                            };
                            match sample {
                                Some(Sample::Rt) => counts.rt_to_sample += 1,
                                Some(Sample::Depth) => counts.depth_to_sample += 1,
                                Some(Sample::Uav) => counts.uav_to_sample += 1,
                                None => {}
                            }
                        }
                        if counts.first_bad.is_none() {
                            counts.first_bad = Some(match detail {
                                BadDetail::Legacy(s) => {
                                    format!("{resource:#x}:{s:#x}:{}:{shader:016x}", access.key())
                                }
                                BadDetail::Enhanced { layout, access: acc } => {
                                    format!("{resource:#x}:L{layout:#x}/A{acc:#x}:{}:{shader:016x}", access.key())
                                }
                            });
                        }
                    } else if summary.carried_bad {
                        counts.carried_checked += 1;
                        counts.carried_bad += 1;
                    } else if summary.saw_mixed {
                        counts.mixed += 1;
                    } else if summary.saw_layout {
                        counts.layout += 1;
                    } else if summary.saw_pending || saw_unknown {
                        counts.unknown_state += 1;
                    } else if summary.saw_ext {
                        counts.ext_state += 1;
                    } else {
                        if summary.saw_common {
                            counts.common += 1;
                        }
                        if summary.saw_ro {
                            counts.ro_to_sample += 1;
                        }
                        if summary.saw_carried {
                            counts.carried_checked += 1;
                        } else {
                            if !summary.saw_local && summary.saw_declared {
                                counts.declared_checked += 1;
                            }
                            match access {
                                Access::Srv => counts.reads_checked += 1,
                                Access::Uav => counts.writes_checked += 1,
                                Access::Color | Access::Depth | Access::DepthReadOnly => counts.att_checked += 1,
                            }
                        }
                    }
                }
            }
        }
        for texture in mixed {
            local.insert(texture, Known::Mixed);
        }
        for (texture, known) in local {
            let full = self.states.len() >= Self::MAX;
            match (self.states.get_mut(&texture), known) {
                // Legacy mixed stays mixed for the process.
                (Some(Known::Mixed), _) => {}
                (Some(Known::Enhanced(dst)), Known::Enhanced(src)) => src.overlay_into(dst),
                (Some(state), known) => *state = known,
                (None, known) if !full => {
                    self.states.insert(texture, known);
                }
                (None, _) => {}
            }
        }
    }

    /// A released texture: its identity is never named again.
    pub(crate) fn forget(&mut self, texture: u64) {
        self.states.remove(&texture);
    }

    /// `(tex_uav, tex_rt, tex_ds, tex_readable, tex_common, tracked, excluded_mixed)`.
    pub(crate) fn census(&self) -> [u64; 7] {
        let mut c = [0u64; 7];
        for known in self.states.values() {
            c[5] += 1;
            c[6] += u64::from(*known == Known::Mixed);
            match known {
                Known::State(s) => {
                    let s = *s;
                    c[0] += u64::from(s & UNORDERED_ACCESS != 0);
                    c[1] += u64::from(s & RENDER_TARGET != 0);
                    c[2] += u64::from(s & (DEPTH_WRITE | DEPTH_READ) != 0);
                    c[3] += u64::from(s & SHADER_RESOURCE != 0);
                    c[4] += u64::from(s == 0);
                }
                Known::Enhanced(map) => {
                    let flags = map.census_flags();
                    for i in 0..5 {
                        c[i] += u64::from(flags[i]);
                    }
                }
                Known::Layout | Known::Mixed => {}
            }
        }
        c
    }
}

/// The line of a window of `frames` recording frames closed at `frame`:
/// `census` is [`Table::census`], `heap` the unordered-access texture
/// views in the bound view heap and its slots.
pub(crate) fn line(frame: u64, frames: u64, counts: &Counts, census: [u64; 7], heap: (u64, u64)) -> String {
    let [uav, rt, ds, readable, common, tracked, excluded_mixed] = census;
    let c = counts;
    format!(
        "[vm-state-contract] frame={frame} frames={frames} lists={} reads_checked={} reads_bad={} writes_checked={} writes_bad={} \
         att_checked={} att_bad={} rt_to_sample={} depth_to_sample={} uav_to_sample={} unknown_state={} mixed={} \
         excluded_mixed={excluded_mixed} tex_uav={uav} tex_rt={rt} tex_ds={ds} tex_readable={readable} \
         heap_uav_tex_views={} log_overflow={} common={} carried_checked={} carried_bad={} layout={} slot_miss={} \
         compute_unexact={} tex_common={common} tracked={tracked} heap_slots={} ro_to_sample={} ext_state={} \
         declared_checked={} declared_bad={} before_mismatch={} ds_untouched={} first_bad={}",
        c.lists, c.reads_checked, c.reads_bad, c.writes_checked, c.writes_bad, c.att_checked, c.att_bad,
        c.rt_to_sample, c.depth_to_sample, c.uav_to_sample, c.unknown_state, c.mixed,
        heap.0, c.log_overflow, c.common, c.carried_checked, c.carried_bad, c.layout, c.slot_miss, c.compute_unexact, heap.1,
        c.ro_to_sample, c.ext_state, c.declared_checked, c.declared_bad, c.before_mismatch, c.ds_untouched,
        c.first_bad.as_deref().unwrap_or("-"),
    )
}

/// A closed window: what its line says but the heap.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Closed {
    pub(crate) frame: u64,
    pub(crate) frames: u64,
    pub(crate) counts: Counts,
    pub(crate) census: [u64; 7],
}

/// The process's table and the open window.
#[derive(Debug, Default)]
pub(crate) struct Contract {
    table: Table,
    counts: Counts,
    start: Option<u64>,
    last_frame: u64,
}

impl Contract {
    /// Applies one list executed in frame `frame`; returns the window when
    /// this closes it.
    pub(crate) fn close_list(&mut self, list: &ListEvents, frame: u64) -> Option<Closed> {
        let start = *self.start.get_or_insert(frame);
        self.last_frame = self.last_frame.max(frame);
        self.table.close_list(list, &mut self.counts);
        if frame < start + WINDOW_FRAMES {
            return None;
        }
        self.start = Some(frame);
        Some(Closed { frame, frames: frame - start, counts: std::mem::take(&mut self.counts), census: self.table.census() })
    }

    /// Flushes any accumulated incomplete window if lists were observed since the last emit.
    pub(crate) fn flush(&mut self) -> Option<Closed> {
        if self.counts.lists == 0 {
            return None;
        }
        let start = self.start.unwrap_or(self.last_frame);
        let frame = self.last_frame;
        self.start = Some(frame);
        Some(Closed {
            frame,
            frames: frame.saturating_sub(start),
            counts: std::mem::take(&mut self.counts),
            census: self.table.census(),
        })
    }

    pub(crate) fn forget(&mut self, texture: u64) {
        self.table.forget(texture);
    }
}

static CONTRACT: Mutex<Option<Contract>> = Mutex::new(None);

/// [`Contract::close_list`] on the process's contract; logs the line of a
/// window it closes. `heap` is asked only then, without the contract's lock.
pub(crate) fn close_list(list: &ListEvents, frame: u64, heap: impl FnOnce() -> (u64, u64)) {
    if list.is_empty() {
        return;
    }
    let closed = CONTRACT.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert_with(Contract::default).close_list(list, frame);
    if let Some(c) = closed {
        tracing::info!("{}", line(c.frame, c.frames, &c.counts, c.census, heap()));
    }
}

/// Flushes any accumulated incomplete `[vm-state-contract]` window on shutdown.
pub(crate) fn flush() {
    if !enabled() {
        return;
    }
    let closed = CONTRACT
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_mut()
        .and_then(Contract::flush);
    if let Some(c) = closed {
        tracing::info!("{}", line(c.frame, c.frames, &c.counts, c.census, (0, 0)));
    }
}

/// A released texture (`texture`: its observation identity). The caller
/// checks [`enabled`].
pub(crate) fn forget(texture: u64) {
    if texture == 0 {
        return;
    }
    if let Some(contract) = CONTRACT.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
        contract.forget(texture);
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn format_planes(format: u32) -> u8 {
    match format {
        // D32_FLOAT_S8X24_UINT / R32G8X24_TYPELESS / D24_UNORM_S8_UINT / R24G8_TYPELESS / NV12 / P010 / P016
        19..=22 | 44..=47 | 103..=105 => 2,
        _ => 1,
    }
}

/// Decodes a `D3D12_BARRIER_SUBRESOURCE_RANGE` into a normalized [`SubresourceRange`].
pub(crate) fn subresource_range_from_d3d12(
    dims: Option<(u16, u16, u8)>,
    index_or_first_mip: u32,
    num_mips: u32,
    first_slice: u32,
    num_slices: u32,
    first_plane: u32,
    num_planes: u32,
) -> SubresourceRange {
    if num_mips == 0 {
        if index_or_first_mip == ALL_SUBRESOURCES {
            return SubresourceRange::All;
        }
        let Some((tex_mips, tex_slices, tex_planes)) = dims else {
            return SubresourceRange::single(index_or_first_mip.min(u32::from(u16::MAX - 1)) as u16, 0, 0);
        };
        let mips = u32::from(tex_mips.max(1));
        let slices = u32::from(tex_slices.max(1));
        if index_or_first_mip == 0 && mips == 1 && slices == 1 && tex_planes <= 1 {
            return SubresourceRange::All;
        }
        let mip = (index_or_first_mip % mips) as u16;
        let rem = index_or_first_mip / mips;
        let slice = (rem % slices) as u16;
        let plane = (rem / slices).min(u32::from(u8::MAX - 1)) as u8;
        return SubresourceRange::single(mip, slice, plane);
    }
    if let Some((tex_mips, tex_slices, tex_planes)) = dims {
        let tex_mips = tex_mips.max(1);
        let tex_slices = tex_slices.max(1);
        let tex_planes = tex_planes.max(1);
        let fm = index_or_first_mip.min(u32::from(tex_mips.saturating_sub(1))) as u16;
        let mc = num_mips.min(u32::from(tex_mips - fm)).max(1) as u16;
        let fs = first_slice.min(u32::from(tex_slices.saturating_sub(1))) as u16;
        let sc = num_slices.max(1).min(u32::from(tex_slices - fs)).max(1) as u16;
        let fp = first_plane.min(u32::from(tex_planes.saturating_sub(1))) as u8;
        let pc = num_planes.max(1).min(u32::from(tex_planes - fp)).max(1) as u8;
        if fm == 0 && mc >= tex_mips && fs == 0 && sc >= tex_slices && fp == 0 && pc >= tex_planes {
            return SubresourceRange::All;
        }
        SubresourceRange::Region {
            first_mip: fm,
            mip_count: mc,
            first_slice: fs,
            slice_count: sc,
            first_plane: fp,
            plane_count: pc,
        }
    } else {
        let fm = index_or_first_mip.min(u32::from(u16::MAX - 1)) as u16;
        let mc = num_mips.min(u32::from(u16::MAX - fm)).max(1) as u16;
        let fs = first_slice.min(u32::from(u16::MAX - 1)) as u16;
        let sc = num_slices.max(1).min(u32::from(u16::MAX - fs)).max(1) as u16;
        let fp = first_plane.min(u32::from(u8::MAX - 1)) as u8;
        let pc = num_planes.max(1).min(u32::from(u8::MAX - fp)).max(1) as u8;
        SubresourceRange::Region {
            first_mip: fm,
            mip_count: mc,
            first_slice: fs,
            slice_count: sc,
            first_plane: fp,
            plane_count: pc,
        }
    }
}

fn clamp_access_region(
    dims: Option<(u16, u16, u8)>,
    first_mip: u32,
    mip_count: u32,
    first_slice: u32,
    slice_count: u32,
    plane: u32,
) -> SubresourceRange {
    if let Some((tex_mips, tex_slices, tex_planes)) = dims {
        let tex_mips = tex_mips.max(1);
        let tex_slices = tex_slices.max(1);
        let tex_planes = tex_planes.max(1);
        let fm = first_mip.min(u32::from(tex_mips.saturating_sub(1))) as u16;
        let mc = if mip_count == 0 || mip_count == u32::MAX {
            tex_mips - fm
        } else {
            mip_count.min(u32::from(tex_mips - fm)).max(1) as u16
        };
        let fs = first_slice.min(u32::from(tex_slices.saturating_sub(1))) as u16;
        let sc = if slice_count == 0 || slice_count == u32::MAX {
            tex_slices - fs
        } else {
            slice_count.min(u32::from(tex_slices - fs)).max(1) as u16
        };
        let fp = plane.min(u32::from(tex_planes.saturating_sub(1))) as u8;
        SubresourceRange::Region {
            first_mip: fm,
            mip_count: mc,
            first_slice: fs,
            slice_count: sc,
            first_plane: fp,
            plane_count: 1,
        }
    } else {
        let fm = first_mip.min(u32::from(u16::MAX - 1)) as u16;
        let mc = if mip_count == 0 || mip_count == u32::MAX {
            u16::MAX - fm
        } else {
            mip_count.min(u32::from(u16::MAX - fm)).max(1) as u16
        };
        let fs = first_slice.min(u32::from(u16::MAX - 1)) as u16;
        let sc = if slice_count == 0 || slice_count == u32::MAX {
            u16::MAX - fs
        } else {
            slice_count.min(u32::from(u16::MAX - fs)).max(1) as u16
        };
        let fp = plane.min(u32::from(u8::MAX - 1)) as u8;
        SubresourceRange::Region {
            first_mip: fm,
            mip_count: mc,
            first_slice: fs,
            slice_count: sc,
            first_plane: fp,
            plane_count: 1,
        }
    }
}

/// Decodes the subresource range accessed by an SRV (`D3D12_SHADER_RESOURCE_VIEW_DESC` words).
pub(crate) fn srv_subresource_range(dims: Option<(u16, u16, u8)>, desc: Option<&[u32; 10]>) -> SubresourceRange {
    let Some(w) = desc else {
        return match dims {
            Some((mips, slices, _)) => SubresourceRange::Region {
                first_mip: 0,
                mip_count: mips.max(1),
                first_slice: 0,
                slice_count: slices.max(1),
                first_plane: 0,
                plane_count: 1,
            },
            None => SubresourceRange::All,
        };
    };
    match w[1] {
        // TEXTURE1D / TEXTURE3D
        2 | 8 => clamp_access_region(dims, w[4], w[5], 0, 1, 0),
        // TEXTURE1DARRAY
        3 => clamp_access_region(dims, w[4], w[5], w[6], w[7], 0),
        // TEXTURE2D (plane in w[6])
        4 => clamp_access_region(dims, w[4], w[5], 0, 1, w[6]),
        // TEXTURE2DARRAY (plane in w[8])
        5 => clamp_access_region(dims, w[4], w[5], w[6], w[7], w[8]),
        // TEXTURE2DMS
        6 => clamp_access_region(dims, 0, 1, 0, 1, 0),
        // TEXTURE2DMSARRAY
        7 => clamp_access_region(dims, 0, 1, w[4], w[5], 0),
        // TEXTURECUBE
        9 => clamp_access_region(dims, w[4], w[5], 0, 6, 0),
        // TEXTURECUBEARRAY
        10 => clamp_access_region(dims, w[4], w[5], w[6], w[7].saturating_mul(6), 0),
        _ => SubresourceRange::All,
    }
}

/// Decodes the subresource range accessed by a UAV (`D3D12_UNORDERED_ACCESS_VIEW_DESC` words).
pub(crate) fn uav_subresource_range(dims: Option<(u16, u16, u8)>, desc: Option<&[u32; 10]>) -> SubresourceRange {
    let Some(w) = desc else {
        return match dims {
            Some((_, slices, _)) => SubresourceRange::Region {
                first_mip: 0,
                mip_count: 1,
                first_slice: 0,
                slice_count: slices.max(1),
                first_plane: 0,
                plane_count: 1,
            },
            None => SubresourceRange::All,
        };
    };
    match w[1] {
        // TEXTURE1D / TEXTURE3D
        2 | 8 => clamp_access_region(dims, w[2], 1, 0, 1, 0),
        // TEXTURE1DARRAY
        3 => clamp_access_region(dims, w[2], 1, w[3], w[4], 0),
        // TEXTURE2D (plane in w[3])
        4 => clamp_access_region(dims, w[2], 1, 0, 1, w[3]),
        // TEXTURE2DARRAY (plane in w[5])
        5 => clamp_access_region(dims, w[2], 1, w[3], w[4], w[5]),
        _ => SubresourceRange::All,
    }
}

/// A texture's observation identity; 0 for a buffer or no resource.
#[cfg(windows)]
pub(crate) fn texture_identity(resource: usize) -> u64 {
    if resource == 0 { 0 } else { crate::resource::texture_observation_id(resource as crate::object::This) }
}

/// `(mip_levels, array_size, planes)` of a texture resource, if known.
#[cfg(windows)]
pub(crate) fn texture_dims(resource: usize) -> Option<(u16, u16, u8)> {
    if resource == 0 {
        return None;
    }
    let (_, desc) = crate::resource::texture_memory(resource as crate::object::This)?;
    let mips = desc.mip_levels.max(1);
    let slices = if desc.dimension == 4 { 1 } else { desc.depth_or_array_size.max(1) };
    Some((mips, slices, format_planes(desc.format)))
}

/// Normalized subresource range for an enhanced texture barrier on `resource`.
#[cfg(windows)]
pub(crate) fn enhanced_subresource_range(
    resource: usize,
    index_or_first_mip: u32,
    num_mips: u32,
    first_slice: u32,
    num_slices: u32,
    first_plane: u32,
    num_planes: u32,
) -> SubresourceRange {
    subresource_range_from_d3d12(
        texture_dims(resource),
        index_or_first_mip,
        num_mips,
        first_slice,
        num_slices,
        first_plane,
        num_planes,
    )
}

/// The subresource range of an RTV or DSV attachment at `(level, slice)` (plane 0).
#[cfg(windows)]
pub(crate) fn target_subresource_range(level: u16, slice: u16) -> SubresourceRange {
    SubresourceRange::single(level, slice, 0)
}

/// The texture view at slot `index` of view heap `heap` (a title heap
/// object): its resource, identity, whether it is an unordered-access view,
/// and its accessed subresource range. `Ok(None)`: no texture view of a
/// resource there; `Err(())`: the slot's record could not be read.
#[cfg(windows)]
pub(crate) fn slot_texture(heap: usize, index: u32) -> Result<Option<(usize, u64, bool, SubresourceRange)>, ()> {
    use crate::descriptor::View;
    if heap == 0 {
        return Err(());
    }
    let heap = crate::descriptor::heap(heap as crate::object::This);
    if heap.samplers() {
        return Err(());
    }
    let handle = heap.handle(index).ok_or(())?;
    let Some(key @ [i, generation]) = crate::descriptor::record_key(handle) else { return Err(()) };
    // A constant buffer view names no resource: no views lock for it.
    if crate::descriptor::record_is_constant(key) {
        return Ok(None);
    }
    // Under the views lock: a resource's release forgets its views first.
    crate::descriptor::read_view_at_with(false, i, generation, |view| match *view {
        View::Shader(resource, ref desc) if resource != 0 => {
            let texture = texture_identity(resource);
            (texture != 0).then(|| (resource, texture, false, srv_subresource_range(texture_dims(resource), desc.as_ref())))
        }
        View::Unordered(resource, _, ref desc) if resource != 0 => {
            let texture = texture_identity(resource);
            (texture != 0).then(|| (resource, texture, true, uav_subresource_range(texture_dims(resource), desc.as_ref())))
        }
        _ => None,
    })
    .ok_or(())
}

/// Unordered-access views of textures (resources or placed memory) in view
/// heap `heap`, and its slots.
#[cfg(windows)]
pub(crate) fn heap_uav_texture_views(heap: usize) -> (u64, u64) {
    use crate::descriptor::View;
    if heap == 0 {
        return (0, 0);
    }
    let title = crate::descriptor::heap(heap as crate::object::This);
    if title.samplers() {
        return (0, 0);
    }
    // The title may have placed the heap in memory of its own (`create_heap`): only the slots a
    // shader reaches are known to be there, so the walk asks first.
    let (Some(first), Some(last)) = (title.handle(0), title.handle(title.count().saturating_sub(1))) else { return (0, 0) };
    if !crate::texture::committed(first as *const u8, (last - first) as usize + size_of::<[u32; 3]>()) {
        return (0, 0);
    }
    let mut views = 0;
    for index in 0..title.count() {
        let Some(key @ [i, generation]) = title.handle(index).and_then(crate::descriptor::record_key) else { continue };
        if crate::descriptor::record_is_constant(key) {
            continue;
        }
        let uav_texture = crate::descriptor::read_view_at_with(false, i, generation, |view| match view {
            View::Unordered(resource, _, _) => texture_identity(*resource) != 0,
            View::Placed(true, _, desc) => super::metal_views::placed_texture(desc),
            _ => false,
        });
        views += u64::from(uav_texture == Some(true));
    }
    (views, u64::from(title.count()))
}

#[cfg(test)]
mod tests;
