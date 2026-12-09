//! Which presents the native presenter snapshots into `VICTORY_METAL_SNAP_DIR`.
//!
//! The absolute schedule (`VICTORY_METAL_SNAP_EVERY`, default 150, plus
//! present 160) counts every present since boot, so where its pictures land
//! depends on how long the splash and the loading bar took: the first 3D
//! frame moves between presents ~5900 and ~6440 from run to run.
//!
//! The 3D schedule counts 3D frames instead (`frames_3d`, the counter
//! `VICTORY_EXIT_AFTER_3D_FRAMES` reads), so the same picture of the route has
//! the same `frames_3d` in every run:
//! - `VICTORY_METAL_SNAP_3D_EVERY=N`: every 3D frame with `frames_3d % N == 0`;
//! - `VICTORY_METAL_SNAP_3D_BURSTS=a:len,b:len,…`: `len` consecutive 3D
//!   frames from `frames_3d = a` (flicker needs neighbouring frames).
//!
//! Either one turns the 3D schedule on. Then the absolute schedule runs only
//! from an explicit `VICTORY_METAL_SNAP_EVERY`, without the extra present
//! 160, so no splash picture mixes into a 3D set. Without them the absolute
//! schedule is the one it always was.

/// A snapshot the presenter takes at one present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Snap {
    /// Absolute schedule or a local-light trace frame: `frame_<present>.ppm`.
    Present(u64),
    /// 3D schedule: `frame3d_<frames_3d>_p<present>.ppm`.
    Frame3d { frames_3d: u64, present: u64 },
}

impl Snap {
    pub(crate) fn name(self) -> String {
        match self {
            Self::Present(present) => format!("frame_{present:05}.ppm"),
            Self::Frame3d { frames_3d, present } => {
                format!("frame3d_{frames_3d:05}_p{present:05}.ppm")
            }
        }
    }

    /// Plane 0 alone (`VICTORY_METAL_SNAP_PLANE0=1`).
    pub(crate) fn plane0_name(self) -> String {
        format!("plane0_{}", self.name().trim_start_matches("frame_"))
    }

    /// The last draw target, when the composited planes are all black.
    pub(crate) fn rt_name(self) -> String {
        format!("rt_{}", self.name())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SnapPlan {
    /// `VICTORY_METAL_SNAP_EVERY`, at least 1.
    every: u64,
    /// `VICTORY_METAL_SNAP_EVERY` was set to a number.
    every_set: bool,
    /// `VICTORY_METAL_SNAP_3D_EVERY`; 0 is off.
    every_3d: u64,
    /// `VICTORY_METAL_SNAP_3D_BURSTS` as (first `frames_3d`, length).
    bursts: Vec<(u64, u64)>,
}

impl SnapPlan {
    /// The plan `get` (an environment lookup) names, and why
    /// `VICTORY_METAL_SNAP_3D_BURSTS` was dropped, if it was.
    pub(crate) fn from_env(get: impl Fn(&str) -> Option<String>) -> (Self, Option<String>) {
        let every = get("VICTORY_METAL_SNAP_EVERY").and_then(|v| v.parse::<u64>().ok());
        let every_3d = get("VICTORY_METAL_SNAP_3D_EVERY")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let (bursts, issue) = match get("VICTORY_METAL_SNAP_3D_BURSTS").map(|v| parse_bursts(&v)) {
            None => (Vec::new(), None),
            Some(Ok(bursts)) => (bursts, None),
            Some(Err(issue)) => (Vec::new(), Some(issue)),
        };
        let plan = Self {
            every: every.unwrap_or(150).max(1),
            every_set: every.is_some(),
            every_3d,
            bursts,
        };
        (plan, issue)
    }

    fn by_3d(&self) -> bool {
        self.every_3d != 0 || !self.bursts.is_empty()
    }

    /// The snapshot of present `present`. `frames_3d` is the 3D frame count
    /// this present makes, if it is a 3D present; `traced` is a local-light
    /// trace asking for the frame.
    pub(crate) fn snap(&self, present: u64, frames_3d: Option<u64>, traced: bool) -> Option<Snap> {
        if present == 0 {
            return None;
        }
        if !self.by_3d() {
            return (present == 160 || present.is_multiple_of(self.every) || traced)
                .then_some(Snap::Present(present));
        }
        if let Some(n) = frames_3d.filter(|&n| n >= 1)
            && ((self.every_3d != 0 && n.is_multiple_of(self.every_3d))
                || self
                    .bursts
                    .iter()
                    .any(|&(first, len)| n >= first && n - first < len))
        {
            return Some(Snap::Frame3d {
                frames_3d: n,
                present,
            });
        }
        (traced || (self.every_set && present.is_multiple_of(self.every)))
            .then_some(Snap::Present(present))
    }
}

/// `a:len,b:len,…`; spaces around the numbers are allowed.
pub(crate) fn parse_bursts(value: &str) -> Result<Vec<(u64, u64)>, String> {
    value
        .split(',')
        .filter(|item| !item.trim().is_empty())
        .map(|item| {
            let (first, len) = item
                .split_once(':')
                .ok_or_else(|| format!("burst {item:?} is not first:len"))?;
            let number = |text: &str| {
                text.trim()
                    .parse::<u64>()
                    .map_err(|_| format!("burst {item:?} is not first:len"))
            };
            Ok((number(first)?, number(len)?))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(vars: &[(&str, &str)]) -> SnapPlan {
        let (plan, issue) = SnapPlan::from_env(|name| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        });
        assert_eq!(issue, None);
        plan
    }

    /// Presents of a run whose first 3D frame is present `first_3d`, every
    /// present after it 3D, up to `frames_3d = last_3d`: the snapshot names.
    fn run(plan: &SnapPlan, first_3d: u64, last_3d: u64) -> Vec<(Option<u64>, String)> {
        (0..first_3d + last_3d)
            .filter_map(|present| {
                let frames_3d = (present >= first_3d).then(|| present - first_3d + 1);
                plan.snap(present, frames_3d, false)
                    .map(|snap| (frames_3d, snap.name()))
            })
            .collect()
    }

    #[test]
    fn absolute_schedule_without_3d_variables_is_unchanged() {
        // the condition the presenter used before the 3D schedule
        let old = |present: u64, every: u64, traced: bool| {
            !(present == 0 || (present != 160 && present % every != 0 && !traced))
        };
        for vars in [
            &[][..],
            &[("VICTORY_METAL_SNAP_EVERY", "30")],
            &[("VICTORY_METAL_SNAP_EVERY", "0")],
            &[("VICTORY_METAL_SNAP_EVERY", "18446744073709551615")],
            &[("VICTORY_METAL_SNAP_EVERY", "x")],
            &[("VICTORY_METAL_SNAP_3D_EVERY", "0")],
            &[("VICTORY_METAL_SNAP_3D_BURSTS", "")],
        ] {
            let plan = plan(vars);
            let every = vars
                .iter()
                .find(|(key, _)| *key == "VICTORY_METAL_SNAP_EVERY")
                .and_then(|(_, value)| value.parse::<u64>().ok())
                .unwrap_or(150)
                .max(1);
            for present in 0..7000 {
                for (frames_3d, traced) in [
                    (None, false),
                    (Some(present / 2), false),
                    (None, present % 7 == 0),
                ] {
                    let snap = plan.snap(present, frames_3d, traced);
                    assert_eq!(
                        snap.is_some(),
                        old(present, every, traced),
                        "{vars:?} {present}"
                    );
                    if let Some(snap) = snap {
                        assert_eq!(snap.name(), format!("frame_{present:05}.ppm"));
                        assert_eq!(snap.plane0_name(), format!("plane0_{present:05}.ppm"));
                        assert_eq!(snap.rt_name(), format!("rt_frame_{present:05}.ppm"));
                    }
                }
            }
        }
    }

    #[test]
    fn first_3d_at_6371_takes_no_snapshot_before_3d() {
        let plan = plan(&[("VICTORY_METAL_SNAP_3D_EVERY", "30")]);
        let snaps = run(&plan, 6371, 1800);
        assert_eq!(snaps.len(), 60);
        for (frames_3d, name) in &snaps {
            let n = frames_3d.expect("a snapshot before the first 3D frame");
            assert!(n >= 1 && n % 30 == 0, "{name}");
            assert_eq!(*name, format!("frame3d_{n:05}_p{:05}.ppm", 6371 + n - 1));
        }
        assert_eq!(snaps[0].1, "frame3d_00030_p06400.ppm");
    }

    #[test]
    fn same_frames_3d_names_the_same_picture_whatever_the_boot_took() {
        let plan = plan(&[
            ("VICTORY_METAL_SNAP_3D_EVERY", "60"),
            ("VICTORY_METAL_SNAP_3D_BURSTS", "300:16, 900:16,1500:16"),
        ]);
        let key = |name: &str| name.split_once("_p").unwrap().0.to_owned();
        let reference: Vec<_> = run(&plan, 6371, 1800)
            .into_iter()
            .map(|(n, name)| (n, key(&name)))
            .collect();
        assert_eq!(
            reference.len(),
            30 + 3 * 16 - 3,
            "60-multiples inside the bursts count once"
        );
        for first_3d in [1, 161, 5867, 6008, 6330, 6340, 6380, 6436, 9000] {
            let shifted = run(&plan, first_3d, 1800);
            let keys: Vec<_> = shifted.iter().map(|(n, name)| (*n, key(name))).collect();
            assert_eq!(keys, reference, "first 3D at present {first_3d}");
            for (n, name) in shifted {
                let n = n.unwrap();
                assert_eq!(name, format!("frame3d_{n:05}_p{:05}.ppm", first_3d + n - 1));
            }
        }
    }

    #[test]
    fn bursts_take_consecutive_3d_frames() {
        let plan = plan(&[("VICTORY_METAL_SNAP_3D_BURSTS", "10:3,0:2,20:0")]);
        let taken: Vec<_> = run(&plan, 100, 40)
            .into_iter()
            .map(|(n, _)| n.unwrap())
            .collect();
        assert_eq!(taken, [1, 10, 11, 12]);
    }

    #[test]
    fn with_the_3d_schedule_absolute_snapshots_need_an_explicit_every() {
        let only_3d = plan(&[("VICTORY_METAL_SNAP_3D_EVERY", "30")]);
        // the default 150 and present 160 would land on the splash
        assert_eq!(only_3d.snap(150, None, false), None);
        assert_eq!(only_3d.snap(160, None, false), None);
        assert_eq!(only_3d.snap(6000, Some(0), false), None);
        // a non-3D present after the first 3D frame (a loading screen) is not a 3D frame
        assert_eq!(only_3d.snap(6600, None, false), None);
        // the Play session's "never" stays never
        let play = plan(&[
            ("VICTORY_METAL_SNAP_3D_EVERY", "30"),
            ("VICTORY_METAL_SNAP_EVERY", "18446744073709551615"),
        ]);
        assert_eq!(
            run(&play, 6371, 1800)
                .iter()
                .filter(|(n, _)| n.is_none())
                .count(),
            0
        );
        let both = plan(&[
            ("VICTORY_METAL_SNAP_3D_EVERY", "30"),
            ("VICTORY_METAL_SNAP_EVERY", "100"),
        ]);
        assert_eq!(both.snap(200, None, false), Some(Snap::Present(200)));
        assert_eq!(both.snap(160, None, false), None);
        assert_eq!(
            both.snap(6400, Some(30), false),
            Some(Snap::Frame3d {
                frames_3d: 30,
                present: 6400
            })
        );
        // a light trace keeps its frames
        assert_eq!(only_3d.snap(77, None, true), Some(Snap::Present(77)));
        assert_eq!(only_3d.snap(0, Some(1), true), None);
    }

    #[test]
    fn bad_bursts_are_reported_and_dropped() {
        for bad in ["10", "a:3", "10:3,x", "10:-1", "1:2:3"] {
            let (plan, issue) = SnapPlan::from_env(|name| {
                (name == "VICTORY_METAL_SNAP_3D_BURSTS").then(|| bad.to_owned())
            });
            assert!(issue.is_some(), "{bad}");
            assert!(!plan.by_3d(), "{bad}");
        }
        assert_eq!(parse_bursts(" 5:2 ,9:1,"), Ok(vec![(5, 2), (9, 1)]));
    }
}
