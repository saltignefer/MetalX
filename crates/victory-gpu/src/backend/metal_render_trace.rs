//! Frame selection and resource labels shared with the host-only tests.

use super::metal_depth_sync::DepthSubresource;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Selection {
    Frames(u64, u64),
    FirstMesh(Option<u64>),
}

impl Selection {
    pub(super) fn parse(value: Option<&str>) -> Option<Self> {
        let value = value?;
        if value == "first-mesh" {
            return Some(Self::FirstMesh(None));
        }
        let (start, end) = value.split_once('-').unwrap_or((value, value));
        let (start, end): (u64, u64) = (start.parse().ok()?, end.parse().ok()?);
        (start != 0 && start <= end).then_some(Self::Frames(start, end))
    }

    pub(super) fn wants(&self, frame: u64) -> bool {
        match *self {
            Self::Frames(start, end) => (start..=end).contains(&frame),
            Self::FirstMesh(None) => true,
            Self::FirstMesh(Some(first)) => (first..=first.saturating_add(1)).contains(&frame),
        }
    }

    pub(super) fn should_trace(&mut self, frame: u64, has_mesh_draw: bool) -> bool {
        if let Self::FirstMesh(first @ None) = self {
            *first = has_mesh_draw.then_some(frame);
            return has_mesh_draw;
        }
        self.wants(frame)
    }
}

#[cfg(windows)]
pub(super) fn depth_trace_frame(frame: u64) -> Option<u64> {
    static WINDOW: std::sync::OnceLock<Option<(Selection, bool)>> = std::sync::OnceLock::new();
    static FIRST_SELECTED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let (selection, relative) = WINDOW.get_or_init(|| {
        let value = std::env::var("VICTORY_METAL_DEPTH_TRACE").ok()?;
        let relative = value.strip_prefix("3d:");
        let selection = Selection::parse(Some(relative.unwrap_or(&value)))?;
        matches!(selection, Selection::Frames(..)).then_some((selection, relative.is_some()))
    }).as_ref()?;
    let Selection::Frames(start, end) = *selection else { return None };
    let ordinal = if *relative { super::metal_render::three_d_frame_count() + 1 } else { frame };
    // A light frame does not advance the 3D counter. Keep a relative capture
    // bounded by the requested number of native frames in that case too.
    (selection.wants(ordinal)
        && (!relative || frame.saturating_sub(*FIRST_SELECTED.get_or_init(|| frame)) <= end - start))
        .then_some(frame)
}

#[derive(Default)]
pub(super) struct DrawDepthReads([Option<(DepthSubresource, bool)>; 2]);

impl DrawDepthReads {
    pub(super) fn load(&mut self, key: DepthSubresource, shader_reads: bool) {
        self.0[key.plane] = Some((key, shader_reads));
    }

    pub(super) fn reason(&self, key: DepthSubresource) -> &'static str {
        match self.0[key.plane] {
            Some((loaded, true)) if loaded == key => "draw_attachment_and_shader",
            Some((loaded, false)) if loaded == key => "draw_attachment",
            _ => "draw_shader",
        }
    }
}

pub(super) fn copy_depth_reason(source: bool, destination: bool) -> &'static str {
    match (source, destination) {
        (true, true) => "copy_source_and_destination",
        (true, false) => "copy_source",
        (false, true) => "copy_destination_preserve",
        (false, false) => unreachable!("a texture copy requested this subresource"),
    }
}

pub(super) fn shadow_mark_reason(explicit: bool, fallback: bool) -> &'static str {
    match (explicit, fallback) {
        (true, true) => "resolved_and_heap_fallback",
        (true, false) => "resolved",
        (false, true) => "heap_fallback",
        (false, false) => "no_encoded_writer",
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum WriteKey {
    Resource(usize),
    Address(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ImageKey {
    pub(super) backing: u64,
    pub(super) address: usize,
    pub(super) mip: u16,
    pub(super) slice: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ImageMatch {
    Exact,
    GuestAlias,
    Different,
}

impl ImageKey {
    pub(super) fn matches(self, other: Self) -> ImageMatch {
        if (self.mip, self.slice) != (other.mip, other.slice) {
            ImageMatch::Different
        } else if self.backing == other.backing && self.backing != 0 {
            ImageMatch::Exact
        } else if self.address == other.address && self.address != 0 {
            ImageMatch::GuestAlias
        } else {
            ImageMatch::Different
        }
    }
}

pub(super) fn plane_written(
    writes: &std::collections::BTreeSet<WriteKey>,
    key: usize,
    address: usize,
    unresolved_writes: bool,
) -> Option<bool> {
    let found = writes.contains(&WriteKey::Resource(key))
        || address != 0 && writes.contains(&WriteKey::Address(address));
    (found || !unresolved_writes).then_some(found)
}

pub(super) fn image_label(key: usize, width: u64, height: u32, format: u32) -> String {
    format!("{key:#x}:{width}x{height}:dxgi{format}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_views_and_copies_match_only_the_same_backing_subresource() {
        let srv = ImageKey { backing: 11, address: 0x4000, mip: 0, slice: 0 };
        let packed_uav = ImageKey { address: 0x5000, ..srv };
        assert_eq!(packed_uav.matches(srv), ImageMatch::Exact);
        let companion = ImageKey { backing: 12, ..srv };
        assert_eq!(companion.matches(srv), ImageMatch::GuestAlias);
        assert_eq!(ImageKey { mip: 1, ..packed_uav }.matches(srv), ImageMatch::Different);
        assert_eq!(ImageKey { slice: 1, ..companion }.matches(srv), ImageMatch::Different);
        assert_eq!(ImageKey { address: 0, ..companion }.matches(srv), ImageMatch::Different);
    }

    #[test]
    fn draw_copy_reason_keeps_mip_slice_and_aspect_distinct() {
        let key = DepthSubresource { texture: 42, level: 2, slice: 3, plane: 0 };
        let stencil = DepthSubresource { plane: 1, ..key };
        let mut reads = DrawDepthReads::default();
        reads.load(stencil, false);
        assert_eq!(reads.reason(key), "draw_shader");
        assert_eq!(reads.reason(stencil), "draw_attachment");
        reads.load(key, true);
        assert_eq!(reads.reason(key), "draw_attachment_and_shader");
        for other in [
            DepthSubresource { texture: 43, ..key },
            DepthSubresource { level: 3, ..key },
            DepthSubresource { slice: 4, ..key },
        ] {
            assert_eq!(reads.reason(other), "draw_shader");
        }
    }

    #[test]
    fn copy_reason_distinguishes_preservation_from_source_reads() {
        assert_eq!(copy_depth_reason(false, true), "copy_destination_preserve");
        assert_eq!(copy_depth_reason(true, true), "copy_source_and_destination");
        assert_eq!(copy_depth_reason(true, false), "copy_source");
    }

    #[test]
    fn shadow_marks_distinguish_heap_wide_writes_and_dropped_writers() {
        assert_eq!(shadow_mark_reason(true, false), "resolved");
        assert_eq!(shadow_mark_reason(false, true), "heap_fallback");
        assert_eq!(shadow_mark_reason(true, true), "resolved_and_heap_fallback");
        assert_eq!(shadow_mark_reason(false, false), "no_encoded_writer");
    }

    #[test]
    fn parses_trace_setting() {
        for value in [
            None,
            Some(""),
            Some("0"),
            Some("mesh"),
            Some("1855-1850"),
            Some("0-2"),
            Some("1-2-3"),
        ] {
            assert_eq!(Selection::parse(value), None, "{value:?}");
        }
        assert_eq!(
            Selection::parse(Some("first-mesh")),
            Some(Selection::FirstMesh(None))
        );
        let mut single = Selection::parse(Some("1850")).unwrap();
        assert_eq!(
            [1849, 1850, 1851].map(|f| single.should_trace(f, true)),
            [false, true, false]
        );
        let mut range = Selection::parse(Some("1850-1855")).unwrap();
        assert_eq!(
            [1849, 1850, 1855, 1856].map(|f| range.should_trace(f, false)),
            [false, true, true, false]
        );
    }

    #[test]
    fn first_mesh_includes_the_following_frame_then_stops() {
        let mut selection = Selection::parse(Some("first-mesh")).unwrap();
        assert!(selection.wants(1));
        assert!(!selection.should_trace(1, false));
        assert!(selection.should_trace(2, true));
        assert!(selection.should_trace(3, false));
        assert!(!selection.wants(4));
        assert!(!selection.should_trace(7, true));
    }

    #[test]
    fn formats_attachments_and_matches_the_presented_plane() {
        assert_eq!(image_label(0x10, 1920, 1080, 28), "0x10:1920x1080:dxgi28");
        assert_eq!(image_label(0x20, 960, 540, 45), "0x20:960x540:dxgi45");
        let writes = [WriteKey::Resource(0x10), WriteKey::Address(0x40)]
            .into_iter()
            .collect();
        assert_eq!(plane_written(&writes, 0x10, 0, true), Some(true));
        assert_eq!(plane_written(&writes, 0x30, 0x40, false), Some(true));
        assert_eq!(plane_written(&writes, 0x20, 0, false), Some(false));
        assert_eq!(plane_written(&writes, 0x20, 0, true), None);
        assert_eq!(plane_written(&writes, 0x40, 0, false), Some(false));
    }
}
