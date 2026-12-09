const MESH_HISTORY: usize = 3;
const CUT_FRAMES: u64 = 8;
const MAX_CUTS: u8 = 6;

#[derive(Default)]
pub(super) struct SkyCuts {
    meshes: [u64; MESH_HISTORY],
    start: Option<u64>,
    captures: u8,
}

impl SkyCuts {
    pub(super) fn reference(&self) -> u64 {
        let mut meshes = self.meshes;
        meshes.sort_unstable();
        meshes[1]
    }

    pub(super) fn active(&self, frame: u64) -> bool {
        self.start.is_some_and(|start| (start..start.saturating_add(CUT_FRAMES)).contains(&frame))
    }

    pub(super) fn starts_cut(&self, frame: u64, meshes: u64) -> bool {
        let reference = self.reference();
        self.captures < MAX_CUTS
            && !self.active(frame)
            && self.meshes.iter().all(|&value| value != 0)
            && reference >= 500
            && meshes <= reference.saturating_mul(3) / 5
    }

    pub(super) fn start(&mut self, frame: u64) {
        self.start = Some(frame);
        self.captures += 1;
    }

    pub(super) fn finish_frame(&mut self, meshes: u64) {
        if meshes != 0 {
            self.meshes.rotate_left(1);
            self.meshes[MESH_HISTORY - 1] = meshes;
        }
    }
}

#[cfg(test)]
#[test]
fn capture_cut_and_neighbors_without_consuming_budget_on_present_only_frames() {
    let mut cuts = SkyCuts::default();
    for meshes in [1800, 2000, 0, 1000] {
        assert!(!cuts.starts_cut(10, 0));
        cuts.finish_frame(meshes);
    }
    cuts.finish_frame(0);
    for event in 0..MAX_CUTS {
        let frame = 10 + u64::from(event) * CUT_FRAMES;
        assert!(!cuts.starts_cut(frame, 1081));
        assert!(cuts.starts_cut(frame, 1080));
        cuts.start(frame);
        assert!(cuts.active(frame + CUT_FRAMES - 1));
        assert!(!cuts.starts_cut(frame + CUT_FRAMES - 1, 0));
        assert!(!cuts.active(frame + CUT_FRAMES));
    }
    assert!(!cuts.starts_cut(100, 0));
}
