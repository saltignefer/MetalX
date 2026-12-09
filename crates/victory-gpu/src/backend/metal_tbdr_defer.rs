//! `VICTORY_METAL_TBDR_HOIST_OTHER` (on by default; `0` off, `1` on,
//! `shadow` counts only): a bottom-of-pipe value write (`MetalOp::WriteBuffer`)
//! between two draws of identical attachments moves behind the following
//! run of such draws, so they stay in one render pass with the draws before
//! the write.
//!
//! Why: the write is a blit, so it ends the render pass, and the next pass
//! translates its indirect arguments first (`TranslateBatch`), then loads
//! every attachment again. On the Series X RT route that is ~0.85 G-buffer
//! splits per heavy frame (~56 MB/f modelled load+store); the Series S route
//! has none (`[vm-gpuprof-enc]` census, W12-121 `formal/tbdr-hoist-other-op`).
//!
//! The write moves later, never earlier: the title and other queues read it
//! as "everything before it ran" ([`super::metal_submit_plan::PassBlit`]),
//! so a write ahead of the draws before it would signal them done early. A
//! later write signals later, which stays true. What it crosses must not see
//! the write's bytes ([`defer_value_writes`]):
//! - a draw that may store to buffers is refused;
//! - a guest barrier between the write and a draw is not crossed: it may be
//!   the transition (`COPY_DEST` to a read state) that lets the draw read
//!   the bytes. Without one, the title's draw does not read them: on the
//!   console the write lands at the bottom of the pipe, unordered with the
//!   later draw's reads, and D3D12 asks for that transition;
//! - indirect argument and count bytes are proven instead (a
//!   `COMMON -> INDIRECT_ARGUMENT` transition is dropped at record time):
//!   their title bytes must be known and miss the write's, and one of the
//!   two ranges must be private title memory (its sole title name), so no
//!   other mapping of the same bytes hides an overlap ([`args_disjoint`]).
//!
//! Formal model (Z3, devbox): `K/ergo-wave/d-veha12-wave12/formal/
//! tbdr-hoist-other-op/` (`MAP.md`, `out/summary.txt`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// `VICTORY_METAL_TBDR_HOIST_OTHER`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    /// Plans and counts the moves on a copy of the order, keeps the order.
    Shadow,
    On,
}

impl Mode {
    pub(super) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            None | Some("" | "1") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Off => "0",
            Self::Shadow => "shadow",
            Self::On => "1",
        }
    }
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = Mode::parse(std::env::var("VICTORY_METAL_TBDR_HOIST_OTHER").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(mode = mode.key(),
                "Metal value writes move behind draws of the same attachments (VICTORY_METAL_TBDR_HOIST_OTHER)");
        }
        mode
    })
}

/// One planned op, as [`defer_value_writes`] sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DeferOp {
    Draw,
    /// `MetalOp::WriteBuffer`.
    ValueWrite,
    /// `MetalOp::UavBarrier`: a guest barrier.
    Barrier,
    Other,
}

/// Why a value write block stays in front of a draw (or ends the scan).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Refusal {
    /// A guest barrier follows the writes.
    Barrier,
    /// Neither a draw nor a barrier follows the writes.
    OtherOp,
    /// A draw of other attachments follows the writes (no pass to keep).
    DiffTargets,
    /// The draw may store to buffers.
    Writes,
    /// Its indirect argument or count bytes are unknown, meet a write's, or
    /// may name the same memory under another address.
    Args,
    /// The writes end the submission.
    End,
}

const REFUSALS: usize = 6;
const REFUSAL_KEYS: [&str; REFUSALS] = ["barrier", "other_op", "diff_targets", "writes", "args", "end"];

/// One submission's moves, or the totals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct DeferStats {
    /// Write blocks moved behind at least one draw: render passes kept.
    pub(super) sites: u64,
    /// Value writes moved (a write moved twice counts twice).
    pub(super) writes: u64,
    /// Draws crossed.
    pub(super) draws: u64,
    /// Sites where a crossed draw reads indirect arguments: its translation
    /// joins the kept pass's batch, no `TranslateBatch` encoder of its own.
    pub(super) translated: u64,
    /// Modelled attachment load plus store bytes the kept passes save.
    pub(super) bytes: u64,
    pub(super) refused: [u64; REFUSALS],
}

impl DeferStats {
    fn refuse(&mut self, why: Refusal) {
        self.refused[why as usize] += 1;
    }
}

/// [draw P, value writes W.., draws B.. of P's attachments] -> [P, B..,
/// W..]: each block of value writes right after a draw moves behind the
/// draws after it that `same(P, B)` and that `member(B, block)` takes
/// (`Ok(true)` when `B` reads indirect arguments). The order of the writes
/// is kept, and the scan goes on from the last draw crossed, so a later
/// block joins the moved one and both move on together. A barrier or any
/// other op ends a run of draws. `pass_bytes(P)`: P's modelled attachment
/// load plus store bytes, saved once per site.
pub(super) fn defer_value_writes(
    order: &mut [usize],
    kind: impl Fn(usize) -> DeferOp,
    same: impl Fn(usize, usize) -> bool,
    member: impl Fn(usize, &[usize]) -> Result<bool, Refusal>,
    pass_bytes: impl Fn(usize) -> u64,
) -> DeferStats {
    let mut stats = DeferStats::default();
    let mut i = 0;
    while i + 1 < order.len() {
        if kind(order[i]) != DeferOp::Draw || kind(order[i + 1]) != DeferOp::ValueWrite {
            i += 1;
            continue;
        }
        let head = order[i];
        let writes_end = i + 1 + order[i + 1..].iter().take_while(|&&op| kind(op) == DeferOp::ValueWrite).count();
        let mut end = writes_end;
        let mut translated = false;
        // `chain`: the next write block follows the crossed draws.
        let (stop, chain) = loop {
            let Some(&next) = order.get(end) else { break (Refusal::End, false) };
            match kind(next) {
                DeferOp::Draw if same(head, next) => match member(next, &order[i + 1..writes_end]) {
                    Ok(indirect) => {
                        translated |= indirect;
                        end += 1;
                    }
                    Err(why) => break (why, false),
                },
                DeferOp::Draw => break (Refusal::DiffTargets, false),
                DeferOp::Barrier => break (Refusal::Barrier, false),
                DeferOp::ValueWrite => break (Refusal::OtherOp, true),
                DeferOp::Other => break (Refusal::OtherOp, false),
            }
        };
        let crossed = end - writes_end;
        // A draw of the same attachments refused after a move still splits
        // the pass; other stops only matter when nothing moved.
        if crossed == 0 || matches!(stop, Refusal::Writes | Refusal::Args) {
            stats.refuse(stop);
        }
        if crossed == 0 {
            i = writes_end;
            continue;
        }
        let moved = writes_end - i - 1;
        order[i + 1..end].rotate_left(moved);
        stats.sites += 1;
        stats.writes += moved as u64;
        stats.draws += crossed as u64;
        stats.translated += u64::from(translated);
        stats.bytes += pass_bytes(head);
        // Chained: the moved block and the next one go on from the last
        // draw crossed. Else the stop op is next.
        i = if chain { i + crossed } else { end };
    }
    stats
}

/// A title byte range `[start, end)` and whether it is private title memory
/// (`title_memory_private`: no other title address maps its bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TitleBytes {
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) private: bool,
}

/// Whether a value write's bytes `write` provably miss indirect argument
/// or count bytes `read`: disjoint title addresses, and one of the two the
/// sole title name of its bytes (else another mapping of one section may
/// alias them under a disjoint address).
pub(super) fn args_disjoint(write: TitleBytes, read: TitleBytes) -> bool {
    (write.end <= read.start || read.end <= write.start) && (write.private || read.private)
}

static SITES: AtomicU64 = AtomicU64::new(0);
static WRITES: AtomicU64 = AtomicU64::new(0);
static DRAWS: AtomicU64 = AtomicU64::new(0);
static TRANSLATED: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static REFUSED: [AtomicU64; REFUSALS] = [const { AtomicU64::new(0) }; REFUSALS];

/// The `[vm-tbdr-hoist-other]` line of the totals. Fields only append.
pub(super) fn line(mode: Mode, totals: &DeferStats) -> String {
    let refused = REFUSAL_KEYS.iter().zip(totals.refused).map(|(key, count)| format!("{key}:{count}")).collect::<Vec<_>>().join(",");
    format!(
        "mode={} hoist_other_sites={} hoist_other_writes={} hoist_other_draws={} hoist_other_translate_joined={} \
         hoist_other_saved_load_store_mb={} hoist_other_refused={}",
        mode.key(), totals.sites, totals.writes, totals.draws, totals.translated, totals.bytes >> 20, refused,
    )
}

/// Adds one submission's moves; logs the totals at INFO when the sites or
/// the refusals cross a power of two.
pub(super) fn note(mode: Mode, stats: DeferStats) {
    let refused = stats.refused.iter().sum::<u64>();
    if stats.sites == 0 && refused == 0 {
        return;
    }
    let add = |total: &AtomicU64, count: u64| count + total.fetch_add(count, Ordering::Relaxed);
    let totals = DeferStats {
        sites: add(&SITES, stats.sites),
        writes: add(&WRITES, stats.writes),
        draws: add(&DRAWS, stats.draws),
        translated: add(&TRANSLATED, stats.translated),
        bytes: add(&BYTES, stats.bytes),
        refused: std::array::from_fn(|k| add(&REFUSED[k], stats.refused[k])),
    };
    let refused_after = totals.refused.iter().sum::<u64>();
    let crossed = |before: u64, after: u64| after > before && (before + 1).next_power_of_two() <= after;
    if crossed(totals.sites - stats.sites, totals.sites) || crossed(refused_after - refused, refused_after) {
        tracing::info!("[vm-tbdr-hoist-other] {}", line(mode, &totals));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const D: u8 = b'D';
    const W: u8 = b'W';
    const G: u8 = b'G';
    const O: u8 = b'O';

    /// `ops`: one byte per op (`D` draw, `W` value write, `G` barrier, `O`
    /// other); draws of `targets` 0 share attachments.
    fn plan(ops: &[u8], targets: &[u8], member: impl Fn(usize, &[usize]) -> Result<bool, Refusal>) -> (Vec<usize>, DeferStats) {
        let mut order: Vec<usize> = (0..ops.len()).collect();
        let kind = |i: usize| match ops[i] {
            D => DeferOp::Draw,
            W => DeferOp::ValueWrite,
            G => DeferOp::Barrier,
            _ => DeferOp::Other,
        };
        let stats = defer_value_writes(&mut order, kind, |a, b| targets[a] == targets[b], member, |_| 1 << 20);
        (order, stats)
    }

    fn any(_: usize, _: &[usize]) -> Result<bool, Refusal> {
        Ok(false)
    }

    #[test]
    fn parse_mode() {
        assert_eq!(Mode::parse(None), Mode::On, "unset is on");
        assert_eq!(Mode::parse(Some("")), Mode::On, "empty is on");
        assert_eq!(Mode::parse(Some("0")), Mode::Off);
        assert_eq!(Mode::parse(Some("off")), Mode::Off);
        assert_eq!(Mode::parse(Some("1")), Mode::On);
        assert_eq!(Mode::parse(Some(" shadow ")), Mode::Shadow);
        assert_eq!(Mode::parse(Some("2")), Mode::Off);
    }

    #[test]
    fn write_moves_behind_same_target_run() {
        let (order, stats) = plan(&[D, W, D, D, O], &[0, 9, 0, 0, 9], any);
        assert_eq!(order, [0, 2, 3, 1, 4]);
        assert_eq!((stats.sites, stats.writes, stats.draws, stats.bytes), (1, 1, 2, 1 << 20));
        assert_eq!(stats.refused, [0; REFUSALS], "a non-draw after a move is no refusal");
    }

    /// Z3 `ReachChainBoth` / `MutReverseBlock` / `MutHoistBefore`: both
    /// blocks end behind B2, W1 before W2, both after A.
    #[test]
    fn z3_chain_keeps_write_order_and_never_hoists() {
        let (order, stats) = plan(&[D, W, D, W, D], &[0, 9, 0, 9, 0], any);
        assert_eq!(order, [0, 2, 4, 1, 3]);
        assert_eq!((stats.sites, stats.writes, stats.draws), (2, 3, 2), "W1 moves twice");
    }

    /// Z3 `MutIgnoreBarrier` / `ReachBarrierLegalRead`: a barrier after the
    /// writes may be the transition that lets the draw read them.
    #[test]
    fn z3_barrier_after_writes_refuses() {
        let (order, stats) = plan(&[D, W, G, D], &[0, 9, 9, 0], any);
        assert_eq!(order, [0, 1, 2, 3]);
        assert_eq!(stats.refused[Refusal::Barrier as usize], 1);
        assert_eq!(stats.sites, 0);
    }

    /// Z3 `MutIgnoreChainBarrier`: W1 crossed B1, a barrier before B2 stops
    /// the chained block.
    #[test]
    fn z3_chain_stops_at_barrier() {
        let (order, stats) = plan(&[D, W, D, W, G, D], &[0, 9, 0, 9, 9, 0], any);
        assert_eq!(order, [0, 2, 1, 3, 4, 5]);
        assert_eq!(stats.sites, 1);
        assert_eq!(stats.refused[Refusal::Barrier as usize], 1);
    }

    /// Z3 `MutCheckFirstWriteOnly`: the chained block is checked whole.
    #[test]
    fn z3_member_sees_every_write_of_the_block() {
        let (order, stats) = plan(&[D, W, D, W, D], &[0, 9, 0, 9, 0], |_, block| {
            if block.contains(&3) { Err(Refusal::Args) } else { Ok(true) }
        });
        assert_eq!(order, [0, 2, 1, 3, 4]);
        assert_eq!((stats.sites, stats.translated), (1, 1));
        assert_eq!(stats.refused[Refusal::Args as usize], 1);
    }

    /// Z3 `MutAllowWriters`: a storing draw stays behind the writes, and a
    /// run already crossed keeps its move.
    #[test]
    fn z3_writer_member_refuses() {
        let (order, stats) = plan(&[D, W, D, D], &[0, 9, 0, 0], |b, _| if b == 3 { Err(Refusal::Writes) } else { Ok(false) });
        assert_eq!(order, [0, 2, 1, 3]);
        assert_eq!(stats.sites, 1);
        assert_eq!(stats.refused[Refusal::Writes as usize], 1);
    }

    #[test]
    fn other_stops_count_only_without_a_move() {
        let (order, stats) = plan(&[D, W, D, D, W], &[0, 9, 1, 1, 9], any);
        assert_eq!(order, [0, 1, 2, 3, 4]);
        assert_eq!(stats.refused[Refusal::DiffTargets as usize], 1);
        assert_eq!(stats.refused[Refusal::End as usize], 1);
        let (_, stats) = plan(&[D, W, O, D], &[0, 9, 9, 0], any);
        assert_eq!(stats.refused[Refusal::OtherOp as usize], 1);
        let (order, _) = plan(&[W, D, D], &[9, 0, 0], any);
        assert_eq!(order, [0, 1, 2], "a write with no draw before it stays");
    }

    /// Z3 `MutVaOnlyNoPrivacy` / `ReachAliasRefused`, `MutIgnoreArgs`,
    /// `MutSkipCountBuffer` (the caller tests the count range too).
    #[test]
    fn z3_args_disjoint_needs_a_sole_name() {
        let write = |private| TitleBytes { start: 0x1000, end: 0x1008, private };
        let read = |start, private| TitleBytes { start, end: start + 0x40, private };
        assert!(!args_disjoint(write(false), read(0x2000, false)), "two shared ranges may alias");
        assert!(args_disjoint(write(true), read(0x2000, false)));
        assert!(args_disjoint(write(false), read(0x2000, true)));
        assert!(!args_disjoint(write(true), read(0x0fc8 + 4, true)), "overlap by title");
        assert!(args_disjoint(write(true), read(0x0fc0, true)), "touching ranges are disjoint");
    }

    #[test]
    fn totals_line_keys() {
        let mut stats = DeferStats { sites: 3, writes: 4, draws: 9, translated: 2, bytes: 5 << 20, ..DeferStats::default() };
        stats.refuse(Refusal::Args);
        assert_eq!(line(Mode::On, &stats),
            "mode=1 hoist_other_sites=3 hoist_other_writes=4 hoist_other_draws=9 hoist_other_translate_joined=2 \
             hoist_other_saved_load_store_mb=5 hoist_other_refused=barrier:0,other_op:0,diff_targets:0,writes:0,args:1,end:0");
    }
}
