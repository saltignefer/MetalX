//! `VICTORY_METAL_TBDR_TRIM_COLOR` (#5969 L7-A, off by default): a draw pass
//! binds no attachment for a color slot no draw of the pass writes and no
//! clear is folded into ([`trim_color_mask`]). Its tile memory is neither
//! loaded nor stored, so the texture keeps the bytes the pass would have
//! loaded and stored back.
//!
//! - `1`: the pass drops those slots once every draw of it has a trimmed
//!   twin: its pipeline built for the pass's formats with the dropped slots
//!   cleared ([`TrimTwins`]). Until then the pass keeps them and asks for the
//!   twins.
//! - `shadow`: passes encode as with the switch off; the twins are asked for
//!   and built all the same, and the bytes a trim would save are counted.
//! - anything else: off.
//!
//! Counted in the `[vm-tbdr-trim]` line ([`line`]), logged with the plane
//! census at every present while the switch is on.
//! Loopy's TLC model is `scripts/formal/tbdr_store_elide/check.py`
//! (`TrimColor`).
//!
//! [`trim_color_mask`]: super::metal_submit_plan::trim_color_mask

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::metal_submit_plan::{DrawAbi, TrimKey, trim_color_mask, trimmed_twin_fits};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    #[default]
    Off,
    Shadow,
    On,
}

pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("1") => Mode::On,
        Some("shadow") => Mode::Shadow,
        _ => Mode::Off,
    }
}

/// The switch, read once.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(victory_flags::flag_var!("VICTORY_METAL_TBDR_TRIM_COLOR").as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, "[vm-tbdr-trim] draw passes drop color attachments no draw writes (VICTORY_METAL_TBDR_TRIM_COLOR)");
        }
        mode
    })
}

/// Trimmed twins one pipeline keeps; more keys are refused.
pub(crate) const TWINS: usize = 4;

/// Where the twin of one key stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ask {
    /// Asked for by a pass, not built yet.
    Wanted,
    /// Built and set.
    Built,
    /// Never to be built: rejected (`trimmed_twin_fits`), refused by the
    /// compiler, of a masked pipeline, or over [`TWINS`].
    Refused,
}

/// The keys [`TrimTwins::to_build`] hands out, without allocating.
pub(crate) type Keys = ([Option<TrimKey>; TWINS], usize);

/// The trimmed twins of one pipeline, by [`TrimKey`]. A built twin is set
/// once and never replaced, so a pass may borrow it as long as the
/// pipeline lives. Asks are bounded by [`TWINS`].
pub(crate) struct TrimTwins<T> {
    built: [OnceLock<(TrimKey, T)>; TWINS],
    /// Some key is [`Ask::Wanted`]: the recording thread has work.
    wanted: AtomicBool,
    asks: Mutex<Vec<(TrimKey, Ask)>>,
}

impl<T> Default for TrimTwins<T> {
    fn default() -> Self {
        Self { built: std::array::from_fn(|_| OnceLock::new()), wanted: AtomicBool::new(false), asks: Mutex::new(Vec::new()) }
    }
}

impl<T> TrimTwins<T> {
    /// The twin built for exactly `key`.
    pub(crate) fn get(&self, key: &TrimKey) -> Option<&T> {
        self.built.iter().filter_map(OnceLock::get).find(|(built, _)| built == key).map(|(_, twin)| twin)
    }

    /// Every twin built.
    pub(crate) fn all(&self) -> impl Iterator<Item = &T> {
        self.built.iter().filter_map(OnceLock::get).map(|(_, twin)| twin)
    }

    /// Where the twin of `key` stands, `None` if never asked for.
    pub(crate) fn status(&self, key: &TrimKey) -> Option<Ask> {
        if self.get(key).is_some() {
            return Some(Ask::Built);
        }
        let asks = self.asks.lock().unwrap_or_else(|e| e.into_inner());
        asks.iter().find(|(asked, _)| asked == key).map(|&(_, ask)| ask)
    }

    /// A pass needs the twin of `key`.
    pub(crate) fn want(&self, key: TrimKey) {
        if self.get(&key).is_some() {
            return;
        }
        let mut asks = self.asks.lock().unwrap_or_else(|e| e.into_inner());
        if asks.iter().any(|(asked, _)| *asked == key) {
            return;
        }
        let ask = if asks.len() < TWINS { Ask::Wanted } else { Ask::Refused };
        asks.push((key, ask));
        if ask == Ask::Wanted {
            self.wanted.store(true, Ordering::Release);
        }
    }

    /// Whether a key is waiting for its twin (one atomic load).
    pub(crate) fn pending(&self) -> bool {
        self.wanted.load(Ordering::Acquire)
    }

    /// The keys to build now. A masked pipeline (under the title's sample
    /// mask) keeps its attachments: its asks are refused instead.
    pub(crate) fn to_build(&self, masked: bool) -> Keys {
        let mut keys: Keys = ([None; TWINS], 0);
        let mut asks = self.asks.lock().unwrap_or_else(|e| e.into_inner());
        for (key, ask) in asks.iter_mut().filter(|(_, ask)| *ask == Ask::Wanted) {
            if masked {
                *ask = Ask::Refused;
            } else if keys.1 < TWINS {
                keys.0[keys.1] = Some(*key);
                keys.1 += 1;
            }
        }
        if masked {
            self.wanted.store(false, Ordering::Release);
        }
        keys
    }

    /// The outcome of building the twin of `key`: `Some(Some(twin))` built and
    /// fits, `Some(None)` final without a twin (rejected or refused), `None`
    /// ask again later.
    pub(crate) fn settle(&self, key: TrimKey, outcome: Option<Option<T>>) {
        let Some(twin) = outcome else { return };
        let mut asks = self.asks.lock().unwrap_or_else(|e| e.into_inner());
        let mut built = false;
        if let Some(twin) = twin {
            built = self.get(&key).is_some();
            let mut twin = Some((key, twin));
            for slot in self.built.iter().filter(|_| !built) {
                match slot.set(twin.take().expect("one twin")) {
                    Ok(()) => {
                        built = true;
                        break;
                    }
                    Err(back) => twin = Some(back),
                }
            }
        }
        for (asked, ask) in asks.iter_mut() {
            if *asked == key {
                *ask = if built { Ask::Built } else { Ask::Refused };
            }
        }
        if !asks.iter().any(|(_, ask)| *ask == Ask::Wanted) {
            self.wanted.store(false, Ordering::Release);
        }
    }

    /// A twin built for `want`: set if it fits (`trimmed_twin_fits`: its own
    /// formats `twin_draw`'s, encoded as `original`), else refused for good.
    pub(super) fn offer(&self, want: TrimKey, original: DrawAbi, twin_abi: DrawAbi, same_bindings: bool, twin_draw: &Draw<'_, T>, twin: T) -> bool {
        let fits = trimmed_twin_fits(original, twin_abi, same_bindings, want, twin_draw.built_key());
        self.settle(want, Some(fits.then_some(twin)));
        fits
    }
}

/// The color slots a pipeline's draws write for the trim: its written
/// colors (`color_writes`), and slot 0 under alpha-to-coverage, whose
/// coverage Metal reads from the alpha of color attachment 0.
pub(crate) fn trim_writes(color_writes: u8, alpha_to_coverage: bool) -> u8 {
    color_writes | u8::from(alpha_to_coverage)
}

/// One draw of a pass as the trim sees it: the color slots it writes
/// ([`trim_writes`]), the attachment formats its pipeline was built for and
/// that pipeline's twins.
pub(crate) struct Draw<'a, T> {
    pub(crate) writes: u8,
    pub(crate) colors: [u32; 8],
    pub(crate) depth: u32,
    pub(crate) stencil: u32,
    pub(crate) twins: &'a TrimTwins<T>,
}

impl<'a, T> Draw<'a, T> {
    /// The key of its twin without the `mask` slots, in a pass that keeps
    /// its depth-stencil attachment or omits it.
    pub(crate) fn key(&self, mask: u8, omit_depth: bool) -> TrimKey {
        trim_key(self.colors, self.depth, self.stencil, mask, omit_depth)
    }

    /// The formats its own pipeline was built for, as a twin's key.
    pub(crate) fn built_key(&self) -> TrimKey {
        TrimKey { colors: self.colors, depth: self.depth, stencil: self.stencil }
    }

    /// The pipeline a draw encodes with in a pass that drops its
    /// depth-stencil attachment (`omit_depth`: its depthless twin, if
    /// `has_depthless`) and the color slots `trim` (its trimmed twin, which a
    /// trimmed pass always has).
    pub(crate) fn pick(&self, has_depthless: bool, omit_depth: bool, trim: u8) -> Pick<'a, T> {
        if trim != 0 {
            let twin = self.twins.get(&self.key(trim, omit_depth));
            debug_assert!(twin.is_some(), "a pass trims only with every draw's twin");
            if let Some(twin) = twin {
                return Pick::Trimmed(twin);
            }
        }
        if omit_depth && has_depthless { Pick::Depthless } else { Pick::Own }
    }
}

/// The pipeline [`Draw::pick`] chose.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Pick<'a, T> {
    Own,
    Depthless,
    Trimmed(&'a T),
}

pub(crate) fn trim_key(colors: [u32; 8], depth: u32, stencil: u32, mask: u8, omit_depth: bool) -> TrimKey {
    let (depth, stencil) = if omit_depth { (0, 0) } else { (depth, stencil) };
    TrimKey::of(colors, mask, depth, stencil)
}

/// Why a pass a trim would drop slots of keeps them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Missing {
    /// Nothing: the pass trims, or there is nothing to trim.
    #[default]
    No,
    /// A draw's twin is asked for and not built yet.
    Pending,
    /// A draw's twin will never be built (refused, a masked pipeline, over
    /// [`TWINS`]), or a draw's pipeline was built for other formats.
    Refused,
}

/// What [`plan`] decided for one pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Plan {
    /// The slots a trim would drop with every twin ready.
    pub(crate) would: u8,
    /// The slots the pass drops (`1` only).
    pub(crate) mask: u8,
    /// `would` is not 0 and a draw has no twin for it.
    pub(crate) missing: Missing,
}

/// The color slots of a pass's attachments (`colors`, by slot): those it
/// binds, and those it loads with `Clear` (`is_clear`): a folded clear or
/// one `TBDR_LOAD_ELIDE` forwards, whose memory may not hold the clear yet.
pub(crate) fn pass_slots<C>(colors: &[Option<C>], is_clear: impl Fn(&C) -> bool) -> (u8, u8) {
    colors.iter().take(8).enumerate().fold((0, 0), |(bound, cleared), (slot, color)| match color {
        Some(color) => (bound | 1 << slot, cleared | u8::from(is_clear(color)) << slot),
        None => (bound, cleared),
    })
}

/// Binds nothing for the `mask` slots: `None`, never a `DontCare` descriptor.
pub(crate) fn trim_slots<C>(colors: &mut [Option<C>], mask: u8) {
    for (slot, color) in colors.iter_mut().enumerate().take(8) {
        if mask & 1 << slot != 0 {
            *color = None;
        }
    }
}

/// The trim of one pass under `mode`: `bound` its color slots, `folded` those
/// with a folded clear, `depth` whether its first draw binds a depth-stencil
/// target and `omit_depth` whether the pass drops it
/// ([`omit_depth_attachment`], decided before the trim). `draws` are its ops
/// in order, `None` for an op that is not a draw (it may write any slot). A
/// pass whose draws lack a twin asks for it, once per pipeline.
///
/// [`omit_depth_attachment`]: super::metal_submit_plan::omit_depth_attachment
pub(crate) fn plan<T>(mode: Mode, bound: u8, folded: u8, depth: bool, omit_depth: bool, draws: &[Option<Draw<'_, T>>]) -> Plan {
    // The attachment the pass keeps, not the one its draws bind.
    let has_depth = depth && !omit_depth;
    let Some(Some(first)) = draws.first().filter(|_| mode != Mode::Off) else { return Plan::default() };
    let written = draws.iter().fold(0, |all, draw| all | draw.as_ref().map_or(u8::MAX, |draw| draw.writes));
    let would = trim_color_mask(true, bound, written, folded, has_depth, |_| true);
    if would == 0 {
        return Plan::default();
    }
    // Every draw of the pass, each by its own pipeline's formats, which must be the pass's.
    let ready = |mask| draws.iter().all(|draw| {
        draw.as_ref().is_some_and(|draw| draw.colors == first.colors && draw.twins.get(&draw.key(mask, omit_depth)).is_some())
    });
    let mask = trim_color_mask(mode == Mode::On, bound, written, folded, has_depth, ready);
    let lacking = if mode == Mode::On { mask == 0 } else { !ready(would) };
    if !lacking {
        return Plan { would, mask, missing: Missing::No };
    }
    let mut missing = Missing::Pending;
    let mut asked: Option<*const TrimTwins<T>> = None;
    for draw in draws.iter().flatten() {
        if draw.colors != first.colors {
            missing = Missing::Refused;
            continue;
        }
        // Consecutive draws of one pipeline ask once.
        if asked == Some(draw.twins as *const _) {
            continue;
        }
        asked = Some(draw.twins as *const _);
        let key = draw.key(would, omit_depth);
        draw.twins.want(key);
        if draw.twins.status(&key) == Some(Ask::Refused) {
            missing = Missing::Refused;
        }
    }
    Plan { would, mask, missing }
}

/// The color attachment an inline resolve stores into (`inline_resolve`):
/// none for a slot the pass binds nothing for, a trimmed one included, so
/// the resolve stays its own op and reads the slot's memory.
pub(crate) fn resolve_store<C>(colors: &mut [Option<C>], slot: usize) -> Option<&mut C> {
    colors.get_mut(slot)?.as_mut()
}

/// `[vm-tbdr-trim]` counters since the last present.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Trim {
    /// Passes the trim looked at.
    pub(crate) seen: u64,
    /// Load and store bytes of the slots a trim would drop with every twin ready.
    pub(crate) would: u64,
    /// Passes kept whole while a twin is being built ([`Missing::Pending`]).
    pub(crate) twin_missing: u64,
    /// Passes kept whole for good ([`Missing::Refused`]).
    pub(crate) twin_refused: u64,
    /// Load and store bytes of the slots dropped (`1`).
    pub(crate) trimmed: u64,
    /// Passes that dropped a slot (`1`).
    pub(crate) passes: u64,
}

/// The running sums of [`Trim`].
#[derive(Default)]
pub(crate) struct Counters([AtomicU64; 6]);

impl Counters {
    /// Counts one encoded pass: its plan and the bytes of `would` and `mask`.
    pub(crate) fn note(&self, plan: &Plan, would: u64, trimmed: u64) {
        let fields = [
            1,
            would,
            u64::from(plan.missing == Missing::Pending),
            u64::from(plan.missing == Missing::Refused),
            trimmed,
            u64::from(plan.mask != 0),
        ];
        for (sum, value) in self.0.iter().zip(fields) {
            if value != 0 {
                sum.fetch_add(value, Ordering::Relaxed);
            }
        }
    }

    /// The sums since the last take.
    pub(crate) fn take(&self) -> Trim {
        let [seen, would, twin_missing, twin_refused, trimmed, passes] = self.0.each_ref().map(|sum| sum.swap(0, Ordering::Relaxed));
        Trim { seen, would, twin_missing, twin_refused, trimmed, passes }
    }
}

/// The process's counters.
pub(crate) static COUNTERS: Counters = Counters([const { AtomicU64::new(0) }; 6]);

fn mb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// The `[vm-tbdr-trim]` line. Fields only append.
pub(crate) fn line(frame: u64, trim: &Trim) -> String {
    format!(
        "[vm-tbdr-trim] frame={frame} trim_would_mb={:.1} trim_twin_missing={} trim_mb={:.1} trim_passes={} trim_seen={} trim_twin_refused={}",
        mb(trim.would), trim.twin_missing, mb(trim.trimmed), trim.passes, trim.seen, trim.twin_refused,
    )
}

/// After a present, with the switch on: the line of the passes since the last one, zeros included.
pub(crate) fn log_present(frame: u64) {
    if mode() != Mode::Off {
        tracing::info!("{}", line(frame, &COUNTERS.take()));
    }
}

#[cfg(test)]
#[path = "metal_tbdr_trim_color_tests.rs"]
mod tests;
