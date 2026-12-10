//! `VICTORY_METAL_CCS_MEMBERS=1` (off by default; `1`, `on` or `true`):
//! which programs run inside the compute encoders the hazard planner sees,
//! by head. `[vm-ccs-hazards]` names an encoder by its first program and
//! `VICTORY_METAL_CCS_UNKNOWN_SHADERS` names only the unknown dispatches;
//! this names every dispatch of the encoder by its own program, known or
//! not, so the census of heap indices can weigh a head's time by what
//! really runs in it.
//!
//! Every [`WINDOW_FRAMES`] recording frames, for the [`TOP`] most expensive
//! heads of the window, one line each:
//!
//! ```text
//! [vm-ccs-members] frame=F head=H encoders=E dispatches=D unknown=U rank=R by=gpu_ms|dispatches ms=X frames=N
//!   members=<hash16>:<dispatches>:<unknown>:<reason+reason|->,...[+other:<dispatches>:<unknown>]
//! ```
//!
//! - Counts are window totals (`frames=N` recording frames), not per frame.
//! - "Most expensive": by the exclusive GPU time per frame the last
//!   `VICTORY_METAL_GPU_PROFILE` window gave the head's compute encoders
//!   (`by=gpu_ms`, `ms=` that time) when the profile runs; else by the
//!   window's planned dispatches (`by=dispatches`, `ms=-`).
//! - `members` is sorted by dispatches, at most [`MEMBERS`] programs; the
//!   rest are summed into `+other`. A program whose hash is not 16 hex
//!   digits is listed as `0000000000000000`. Reasons are the [`super::Unknown`]
//!   keys of its unknown dispatches.
//!
//! Diagnostic only: no plan reads it. Off, the planner calls nothing here
//! but [`enabled`].

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock, PoisonError};

/// Recording frames per window.
pub(in crate::backend) const WINDOW_FRAMES: u64 = 120;
/// Heads logged per window.
pub(in crate::backend) const TOP: usize = 20;
/// Programs named per head line.
const MEMBERS: usize = 48;

/// `VICTORY_METAL_CCS_MEMBERS`, read once.
pub(in crate::backend) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::parse_opt_in(victory_flags::flag_var!("VICTORY_METAL_CCS_MEMBERS").as_deref());
        if on {
            tracing::info!("Metal hazard planner names every program of its compute encoders by head (VICTORY_METAL_CCS_MEMBERS=1)");
        }
        on
    })
}

/// One program's dispatches in an encoder or a head's window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::backend) struct Member {
    shader: u64,
    dispatches: u64,
    unknown: u64,
    why: u32,
}

/// The programs of the encoder being planned on this thread, in first-seen
/// order. One encoder is planned at a time per thread: [`note`] adds to it,
/// [`close`] takes it.
#[derive(Default)]
pub(in crate::backend) struct Encoder {
    members: Vec<Member>,
}

impl Encoder {
    pub(in crate::backend) fn note(&mut self, shader: &str, unknown: bool, why: u32) {
        let shader = super::shader_digest(shader).unwrap_or(0);
        let (unknown, why) = (u64::from(unknown), if unknown { why } else { 0 });
        if let Some(m) = self.members.iter_mut().find(|m| m.shader == shader) {
            m.dispatches += 1;
            m.unknown += unknown;
            m.why |= why;
        } else {
            self.members.push(Member { shader, dispatches: 1, unknown, why });
        }
    }
}

/// One head's encoders in the window.
#[derive(Debug, Default)]
struct Head {
    encoders: u64,
    members: HashMap<u64, Member>,
}

impl Head {
    fn dispatches(&self) -> u64 {
        self.members.values().map(|m| m.dispatches).sum()
    }

    fn unknown(&self) -> u64 {
        self.members.values().map(|m| m.unknown).sum()
    }
}

/// The open window: since recording frame `start`.
#[derive(Debug, Default)]
pub(in crate::backend) struct Window {
    start: Option<u64>,
    heads: HashMap<u64, Head>,
}

impl Window {
    /// Adds one encoder headed by `head` planned in recording frame
    /// `frame`; returns the lines of the window it closes, the encoder
    /// counted in the next one. `costs`: the GPU ms per frame by head.
    pub(in crate::backend) fn add(&mut self, head: u64, encoder: Encoder, frame: u64, costs: Option<&HashMap<u64, f64>>) -> Vec<String> {
        let start = *self.start.get_or_insert(frame);
        let lines = if frame >= start + WINDOW_FRAMES { self.take_lines(frame, costs) } else { Vec::new() };
        self.start.get_or_insert(frame);
        let total = self.heads.entry(head).or_default();
        total.encoders += 1;
        for m in encoder.members {
            let into = total.members.entry(m.shader).or_insert(Member { shader: m.shader, ..Member::default() });
            into.dispatches += m.dispatches;
            into.unknown += m.unknown;
            into.why |= m.why;
        }
        lines
    }

    /// The window's lines at recording frame `frame`, and an empty window.
    pub(in crate::backend) fn take_lines(&mut self, frame: u64, costs: Option<&HashMap<u64, f64>>) -> Vec<String> {
        let window = std::mem::take(self);
        let frames = window.start.map_or(0, |start| frame.saturating_sub(start));
        // A head the profile did not time (a pass a shadow plan cut out of a merged encoder,
        // which the profile names by the merged encoder's head) has no ms: `ms=-`.
        let mut heads: Vec<(u64, Head, Option<f64>)> = window.heads.into_iter()
            .map(|(h, t)| { let ms = costs.and_then(|c| c.get(&h).copied()); (h, t, ms) })
            .collect();
        let by = if costs.is_some() { "gpu_ms" } else { "dispatches" };
        heads.sort_by(|(a, x, xm), (b, y, ym)| {
            ym.unwrap_or(0.0).total_cmp(&xm.unwrap_or(0.0))
                .then_with(|| y.dispatches().cmp(&x.dispatches()))
                .then_with(|| a.cmp(b))
        });
        // The top by time and the top by dispatches: an untimed head is not ranked out by its `-`.
        let mut busiest: Vec<(u64, u64)> = heads.iter().map(|(h, t, _)| (t.dispatches(), *h)).collect();
        busiest.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let busiest: std::collections::HashSet<u64> = busiest.into_iter().take(TOP).map(|(_, h)| h).collect();
        let total = heads.len();
        heads.into_iter().enumerate().filter(|(rank, (head, ..))| *rank < TOP || busiest.contains(head)).map(|(rank, (head, t, ms))| {
            let ms = ms.map_or_else(|| "-".to_string(), |ms| format!("{ms:.3}"));
            format!(
                "[vm-ccs-members] frame={frame} head={head:016x} encoders={} dispatches={} unknown={} rank={} by={by} ms={ms} frames={frames} heads={total} members={}",
                t.encoders, t.dispatches(), t.unknown(), rank + 1, members_list(&t),
            )
        }).collect()
    }
}

/// `h:d:u:why,..` by dispatches (then hash), at most [`MEMBERS`], then `+other:d:u`.
fn members_list(head: &Head) -> String {
    let mut members: Vec<&Member> = head.members.values().collect();
    members.sort_by(|a, b| b.dispatches.cmp(&a.dispatches).then_with(|| a.shader.cmp(&b.shader)));
    let mut line = members.iter().take(MEMBERS).map(|m| {
        let why = if m.why == 0 { "-".to_string() } else { super::why_keys(m.why) };
        format!("{:016x}:{}:{}:{why}", m.shader, m.dispatches, m.unknown)
    }).collect::<Vec<_>>().join(",");
    let rest = &members[members.len().min(MEMBERS)..];
    if !rest.is_empty() {
        let d: u64 = rest.iter().map(|m| m.dispatches).sum();
        let u: u64 = rest.iter().map(|m| m.unknown).sum();
        line.push_str(&format!("+other:{d}:{u}"));
    }
    line
}

thread_local! {
    static OPEN: RefCell<Encoder> = RefCell::new(Encoder::default());
}

static WINDOW: std::sync::LazyLock<Mutex<Window>> = std::sync::LazyLock::new(Default::default);
/// The last GPU profile window's compute ms per frame by head ([`note_costs`]).
static COSTS: Mutex<Option<HashMap<u64, f64>>> = Mutex::new(None);

/// One planned dispatch of the encoder open on this thread. The caller
/// checks [`enabled`].
pub(in crate::backend) fn note(shader: &str, unknown: bool, why: u32) {
    OPEN.with(|open| open.borrow_mut().note(shader, unknown, why));
}

/// Closes the encoder open on this thread, headed by `head` (its first
/// program's hash), planned in recording frame `frame`; logs a window's
/// lines when this closes it. The caller checks [`enabled`].
pub(in crate::backend) fn close(head: &str, frame: u64) {
    let encoder = OPEN.with(|open| std::mem::take(&mut *open.borrow_mut()));
    if encoder.members.is_empty() {
        return;
    }
    let head = super::shader_digest(head).unwrap_or(0);
    let costs = COSTS.lock().unwrap_or_else(PoisonError::into_inner).clone();
    let lines = WINDOW.lock().unwrap_or_else(PoisonError::into_inner).add(head, encoder, frame, costs.as_ref());
    for line in lines {
        tracing::info!("{line}");
    }
}

/// A finished `VICTORY_METAL_GPU_PROFILE` window's compute encoders:
/// exclusive ms per frame by head. Nothing to do with the switch off.
pub(in crate::backend) fn note_costs(costs: impl Iterator<Item = (u64, f64)>) {
    if !enabled() {
        return;
    }
    let mut by_head: HashMap<u64, f64> = HashMap::new();
    for (head, ms) in costs {
        *by_head.entry(head).or_default() += ms;
    }
    *COSTS.lock().unwrap_or_else(PoisonError::into_inner) = Some(by_head);
}

#[cfg(test)]
mod tests {
    use super::super::Unknown;
    use super::*;

    const A: &str = "4e7bba07ffbe5625";
    const B: &str = "914e86141fa3b37f";
    const C: &str = "0a5ecfee6b79e13b";

    fn encoder(dispatches: &[(&str, bool, u32)]) -> Encoder {
        let mut e = Encoder::default();
        for &(shader, unknown, why) in dispatches {
            e.note(shader, unknown, why);
        }
        e
    }

    fn bit(w: Unknown) -> u32 {
        1 << w as u8
    }

    #[test]
    fn a_window_names_every_program_of_a_head_by_dispatches() {
        let mut w = Window::default();
        let heap = bit(Unknown::HeapUnresolved);
        let window = bit(Unknown::ConstWindow);
        assert!(w.add(0x914e_8614_1fa3_b37f, encoder(&[(B, false, 0), (A, true, heap), (A, true, window), (A, false, heap)]), 10, None).is_empty());
        assert!(w.add(0x914e_8614_1fa3_b37f, encoder(&[(B, false, 0), (C, true, heap)]), 60, None).is_empty());
        // A known dispatch keeps no reason; the encoder of frame 130 opens the next window.
        let lines = w.add(0x0a5e_cfee_6b79_e13b, encoder(&[(C, false, 0)]), 130, None);
        assert_eq!(lines, [
            "[vm-ccs-members] frame=130 head=914e86141fa3b37f encoders=2 dispatches=6 unknown=3 rank=1 by=dispatches ms=- frames=120 heads=1 \
             members=4e7bba07ffbe5625:3:2:heap_unresolved+const_window,914e86141fa3b37f:2:0:-,0a5ecfee6b79e13b:1:1:heap_unresolved",
        ]);
        let next = w.take_lines(250, None);
        assert_eq!(next.len(), 1);
        assert!(next[0].starts_with("[vm-ccs-members] frame=250 head=0a5ecfee6b79e13b encoders=1 dispatches=1 unknown=0 rank=1 "), "{next:?}");
    }

    #[test]
    fn gpu_time_ranks_the_heads_when_the_profile_gave_it() {
        let mut w = Window::default();
        w.add(1, encoder(&[(A, false, 0); 50]), 0, None);
        w.add(2, encoder(&[(B, false, 0)]), 0, None);
        let costs: HashMap<u64, f64> = [(2, 1.6), (1, 0.4)].into_iter().collect();
        let lines = w.take_lines(120, Some(&costs));
        assert!(lines[0].contains(" head=0000000000000002 ") && lines[0].contains(" rank=1 by=gpu_ms ms=1.600 "), "{lines:?}");
        assert!(lines[1].contains(" head=0000000000000001 ") && lines[1].contains(" rank=2 by=gpu_ms ms=0.400 "), "{lines:?}");
        // A head the profile did not time keeps its line: 25 timed heads of one dispatch
        // each do not rank out the untimed head with the most dispatches.
        let mut w = Window::default();
        let mut costs: HashMap<u64, f64> = HashMap::new();
        for head in 0..(TOP as u64 + 5) {
            w.add(head, encoder(&[(A, false, 0)]), 0, None);
            costs.insert(head, 1.0);
        }
        w.add(999, encoder(&[(B, false, 0); 50]), 0, None);
        let lines = w.take_lines(120, Some(&costs));
        assert_eq!(lines.len(), TOP + 1);
        assert!(lines[TOP].contains(" head=00000000000003e7 ") && lines[TOP].contains(" rank=26 by=gpu_ms ms=- ") && lines[TOP].contains(" heads=26 "), "{lines:?}");
        // Without the profile the dispatches rank them.
        let mut w = Window::default();
        w.add(1, encoder(&[(A, false, 0); 50]), 0, None);
        w.add(2, encoder(&[(B, false, 0)]), 0, None);
        let lines = w.take_lines(120, None);
        assert!(lines[0].contains(" head=0000000000000001 ") && lines[0].contains(" rank=1 by=dispatches ms=- "), "{lines:?}");
    }

    #[test]
    fn at_most_top_heads_and_members_are_named() {
        let mut w = Window::default();
        for head in 0..(TOP as u64 + 5) {
            w.add(head, encoder(&[(A, false, 0)]), 0, None);
        }
        let hashes: Vec<String> = (0..MEMBERS + 3).map(|i| format!("{i:016x}")).collect();
        let many: Vec<(&str, bool, u32)> = hashes.iter().map(|h| (h.as_str(), true, bit(Unknown::RootMemory))).collect();
        w.add(1000, encoder(&many), 0, None);
        // A hash that is no 16-hex-digit digest is listed under zero.
        w.add(1000, encoder(&[("not-a-digest", false, 0)]), 0, None);
        let lines = w.take_lines(120, None);
        assert_eq!(lines.len(), TOP);
        let big = &lines[0];
        assert!(big.contains(" head=00000000000003e8 encoders=2 dispatches=52 unknown=51 "), "{big}");
        assert!(big.contains("0000000000000000:2:1:root_memory,"), "{big}");
        assert!(big.ends_with("+other:3:3"), "{big}");
        assert_eq!(big.split("members=").nth(1).unwrap().split(',').count(), MEMBERS);
    }

    #[test]
    fn the_switch_is_off_unless_set() {
        assert!(!super::super::parse_opt_in(None));
        assert!(!super::super::parse_opt_in(Some("0")));
        assert!(super::super::parse_opt_in(Some("1")));
        assert!(super::super::parse_opt_in(Some(" On ")));
    }
}
