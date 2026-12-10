/// The most encoders one Metal command buffer may hold, in any mode and
/// with any setting.
pub(crate) const MAX_ENCODERS_PER_BUFFER: usize = 1024;
/// The default cap of a synchronous submission (Metal does not render):
/// every split waits for the GPU, so a frame of ~760 encoders fits whole.
const SYNC_ENCODERS_PER_BUFFER: usize = MAX_ENCODERS_PER_BUFFER;
/// The default cap of an open (coalesced) command buffer: it grows across
/// submissions, and long AGX command buffers risk the GPU watchdog.
pub(crate) const OPEN_ENCODERS_PER_BUFFER: usize = 512;
/// The least a configured cap may be: below it every pass would split.
const MIN_ENCODERS_PER_BUFFER: usize = 16;
/// Where an open (coalesced) command buffer is committed by default; the
/// difference from its cap is headroom for the pass that crosses it.
const OPEN_FLUSH_ENCODERS: usize = 448;
const _: () = assert!(OPEN_FLUSH_ENCODERS < OPEN_ENCODERS_PER_BUFFER && OPEN_ENCODERS_PER_BUFFER <= MAX_ENCODERS_PER_BUFFER);

/// A configured encoder count, clamped to `[MIN_ENCODERS_PER_BUFFER, ceiling]`.
/// Unset or unparsable values give `default` (also clamped).
pub(crate) fn encoder_limit(value: Option<&str>, default: usize, ceiling: usize) -> usize {
    let ceiling = ceiling.clamp(MIN_ENCODERS_PER_BUFFER, MAX_ENCODERS_PER_BUFFER);
    value.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(default).clamp(MIN_ENCODERS_PER_BUFFER, ceiling)
}

/// The per-command-buffer cap for a mode: `open` coalesces submissions.
/// `value` (`VICTORY_METAL_CB_ENCODER_CAP`) overrides it in either mode.
pub(crate) fn buffer_cap(open: bool, value: Option<&str>) -> usize {
    let default = if open { OPEN_ENCODERS_PER_BUFFER } else { SYNC_ENCODERS_PER_BUFFER };
    encoder_limit(value, default, MAX_ENCODERS_PER_BUFFER)
}

/// The hard per-command-buffer cap (`VICTORY_METAL_CB_ENCODER_CAP`, ≤ 1024).
pub(crate) fn encoders_per_buffer() -> usize {
    static CAP: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let value = CAP.get_or_init(|| std::env::var("VICTORY_METAL_CB_ENCODER_CAP").ok());
    #[cfg(windows)]
    let open = super::metal_render::open_cb_enabled();
    #[cfg(not(windows))]
    let open = false;
    buffer_cap(open, value.as_deref())
}

/// Where an open command buffer is committed
/// (`VICTORY_METAL_OPEN_CB_FLUSH_ENCODERS`, never above the open cap).
pub(crate) fn open_flush_encoders() -> usize {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AT.get_or_init(|| {
        let value = std::env::var("VICTORY_METAL_OPEN_CB_FLUSH_ENCODERS").ok();
        let cap = std::env::var("VICTORY_METAL_CB_ENCODER_CAP").ok();
        encoder_limit(value.as_deref(), OPEN_FLUSH_ENCODERS, buffer_cap(true, cap.as_deref()))
    })
}

/// What a submission does with its frame's slot of a staging ring (table
/// entries or argument bytes; each ring holds a slot per frame in flight).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Staging {
    Fits,
    /// Replace the ring with slots of this size: the frame outgrew its
    /// slot, so it would otherwise wait for its own earlier submissions
    /// on every further overflow.
    Grow(usize),
    /// The ring is as large as it gets: wait for the slot's last
    /// submission and start it over.
    Wait,
}

/// A slot of `capacity` units, `used` of them by the frame so far; this
/// submission takes `need`. A grown slot fits twice what the frame has used
/// with this submission, at least `min`, at most `max` unless one
/// submission needs more.
pub(super) fn staging(capacity: usize, used: usize, need: usize, min: usize, max: usize) -> Staging {
    let frame = used.saturating_add(need);
    if frame <= capacity {
        return Staging::Fits;
    }
    let grown = frame.saturating_mul(2).next_power_of_two().clamp(min, max.max(min)).max(need);
    if grown > capacity {
        Staging::Grow(grown)
    } else {
        Staging::Wait
    }
}

pub(super) fn split_before_next_pass(encoders: usize, next_encoders: usize) -> bool {
    split_at(encoders, next_encoders, encoders_per_buffer())
}

/// An empty buffer gains nothing from a split: the pass starts it.
pub(crate) fn split_at(encoders: usize, next_encoders: usize, cap: usize) -> bool {
    encoders != 0 && encoders + next_encoders > cap
}

/// How a submission's command buffer ends once its ops are encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BufferEnd {
    /// Leave it open for the next submission to append to.
    Keep,
    Commit,
    /// Nothing was recorded in it, and it carries nothing from before.
    Discard,
}

/// `resumed`: the buffer was an open buffer of an earlier submission, whose
/// work and reserved serial must never be thrown away, even with no encoder.
/// `recorded`: this submission added an encoder, a depth barrier or a write.
pub(crate) fn buffer_end(coalesce: bool, resumed: bool, recorded: bool, flush: bool) -> BufferEnd {
    if !resumed && !recorded {
        BufferEnd::Discard
    } else if coalesce && !flush {
        BufferEnd::Keep
    } else {
        BufferEnd::Commit
    }
}

/// What a pass's estimate counts for a depth UAV synchronization: one
/// scratch round of two blits and a conversion.
pub(super) const DEPTH_SYNC_ENCODERS: usize = 3;

/// Whether a depth synchronization recorded more encoders than its pass was
/// counted for (a batch past the scratch cap runs in rounds). The command
/// buffer counts every encoder, so the next pass boundary still splits.
pub(super) fn depth_sync_overruns(encoders: usize) -> bool {
    encoders > DEPTH_SYNC_ENCODERS
}

pub(super) enum ClearFoldOp<K> {
    Color(K, [f64; 4]),
    Depth(K, Option<f32>, Option<u8>),
    Draw { colors: Vec<Option<K>>, depth: Option<K> },
    Other,
}

#[derive(Default, Debug, PartialEq)]
pub(super) struct FoldedClears {
    pub(super) count: usize,
    pub(super) colors: Vec<Option<[f64; 4]>>,
    pub(super) depth: Option<f32>,
    pub(super) stencil: Option<u8>,
}

/// Only a contiguous prefix of full clears may move to the immediately
/// following draw. Every cleared subresource must be a matching attachment.
pub(super) fn fold_clear_prefix<K: Eq>(ops: impl Iterator<Item = ClearFoldOp<K>>) -> FoldedClears {
    let mut clears = Vec::new();
    for op in ops {
        match op {
            ClearFoldOp::Color(..) | ClearFoldOp::Depth(..) => clears.push(op),
            ClearFoldOp::Draw { colors, depth } => {
                let mut plan = FoldedClears { count: clears.len(), colors: vec![None; colors.len()], ..Default::default() };
                for clear in clears {
                    match clear {
                        ClearFoldOp::Color(key, value) => {
                            let Some(slot) = colors.iter().position(|target| target.as_ref() == Some(&key)) else {
                                return FoldedClears::default();
                            };
                            plan.colors[slot] = Some(value);
                        }
                        ClearFoldOp::Depth(key, d, s) if depth.as_ref() == Some(&key) => {
                            plan.depth = d.or(plan.depth);
                            plan.stencil = s.or(plan.stencil);
                        }
                        _ => return FoldedClears::default(),
                    }
                }
                return plan;
            }
            ClearFoldOp::Other => break,
        }
    }
    FoldedClears::default()
}

#[derive(Clone, Copy)]
pub(super) struct MergeOptions { pub level: u8 }

pub(super) fn merge_options() -> MergeOptions {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let level = *LEVEL.get_or_init(|| {
        std::env::var("VICTORY_METAL_MERGE_RP").ok().and_then(|v| v.parse::<u8>().ok()).unwrap_or(2)
    });
    MergeOptions { level: level.min(2) }
}

/// `VICTORY_METAL_OP_PLAN_FAST=1` (default off): the op plan returns a
/// submission with no draw and no RTV/DSV clear as it is, without running
/// the planners, which would keep it as it is; in-memory plan and pipeline
/// maps hash with [`PlanHash`]'s word hash instead of SipHash; and compute
/// pipeline keys are remembered per shader hash. Plans, pipelines and every
/// persistent key stay the same.
pub(crate) fn op_plan_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_METAL_OP_PLAN_FAST").is_some_and(|v| v == "1");
        if on {
            tracing::info!("Metal op plan and pipeline lookups take their fast paths (VICTORY_METAL_OP_PLAN_FAST)");
        }
        on
    })
}

pub(crate) use plan_hash::PlanHash;

mod plan_hash {
    use std::collections::hash_map::{DefaultHasher, RandomState};
    use std::hash::{BuildHasher, Hasher};

    /// The hasher of in-memory maps on the submit path whose keys are never
    /// persisted nor iterated in an order that matters: SipHash with a
    /// random key (the std default), or with [`super::op_plan_fast`] a
    /// multiply-rotate hash over whole words. Fixed per map when it is made.
    #[derive(Clone)]
    pub(crate) struct PlanHash(Option<RandomState>);

    impl PlanHash {
        pub(crate) fn with(fast: bool) -> Self {
            Self((!fast).then(RandomState::new))
        }
    }

    impl Default for PlanHash {
        fn default() -> Self {
            Self::with(super::op_plan_fast())
        }
    }

    impl BuildHasher for PlanHash {
        type Hasher = PlanHasher;

        fn build_hasher(&self) -> PlanHasher {
            match &self.0 {
                Some(sip) => PlanHasher::Sip(sip.build_hasher()),
                // Not zero, which zero words would leave as it is.
                None => PlanHasher::Word(0x243f_6a88_85a3_08d3),
            }
        }
    }

    pub(crate) enum PlanHasher {
        Sip(DefaultHasher),
        Word(u64),
    }

    impl PlanHasher {
        #[inline]
        fn mix(state: &mut u64, word: u64) {
            *state = (state.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
        }

        #[inline]
        fn word(&mut self, word: u64, sip: impl FnOnce(&mut DefaultHasher)) {
            match self {
                Self::Sip(hasher) => sip(hasher),
                Self::Word(state) => Self::mix(state, word),
            }
        }
    }

    impl Hasher for PlanHasher {
        #[inline]
        fn finish(&self) -> u64 {
            match self {
                Self::Sip(hasher) => hasher.finish(),
                // Bring the well-mixed high bits to the bucket index.
                Self::Word(state) => state.rotate_left(26),
            }
        }

        #[inline]
        fn write(&mut self, bytes: &[u8]) {
            let state = match self {
                Self::Sip(hasher) => return hasher.write(bytes),
                Self::Word(state) => state,
            };
            // The length first: with it, the zero-padded words name the bytes.
            Self::mix(state, bytes.len() as u64);
            let mut words = bytes.chunks_exact(8);
            for word in &mut words {
                Self::mix(state, u64::from_le_bytes(word.try_into().unwrap()));
            }
            let rest = words.remainder();
            if !rest.is_empty() {
                let mut word = [0; 8];
                word[..rest.len()].copy_from_slice(rest);
                Self::mix(state, u64::from_le_bytes(word));
            }
        }

        #[inline]
        fn write_u8(&mut self, value: u8) {
            self.word(value.into(), |h| h.write_u8(value));
        }

        #[inline]
        fn write_u16(&mut self, value: u16) {
            self.word(value.into(), |h| h.write_u16(value));
        }

        #[inline]
        fn write_u32(&mut self, value: u32) {
            self.word(value.into(), |h| h.write_u32(value));
        }

        #[inline]
        fn write_u64(&mut self, value: u64) {
            self.word(value, |h| h.write_u64(value));
        }

        #[inline]
        fn write_usize(&mut self, value: usize) {
            self.word(value as u64, |h| h.write_usize(value));
        }
    }
}

pub(super) fn attachment_slots<T>(slots: &[Option<T>]) -> &[Option<T>] {
    &slots[..slots.iter().rposition(Option::is_some).map_or(0, |i| i + 1)]
}

#[derive(Clone, Copy)]
pub(super) enum ScheduleOp {
    Clear(Plane, u8),
    Discard(DiscardScope),
    Draw,
    Boundary,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum ClearUse { Attach, MayRead, Unrelated }

/// Order full clears before their first consumer. Only disjoint planes can
/// pass one another. Partial DSV clears keep the other aspect's value.
/// The plan uses [`clear_order_into`].
#[cfg(test)]
pub(super) fn clear_order(ops: impl Iterator<Item = ScheduleOp>, lazy: bool,
    relation: impl FnMut(usize, Plane) -> ClearUse) -> Vec<usize> {
    let mut out = Vec::with_capacity(ops.size_hint().0);
    clear_order_into(ops, lazy, relation, &mut out, &mut Vec::new(), &mut Vec::new());
    out
}

/// Order full clears before their first consumer, into `out`. Only
/// disjoint planes can pass one another. Partial DSV clears keep the other
/// aspect's value. `pending` and `fold` are its scratch, kept across
/// submissions with `VICTORY_METAL_PLAN_SCRATCH_FAST`: all three must come
/// empty, and `pending` and `fold` are left empty.
pub(super) fn clear_order_into(ops: impl Iterator<Item = ScheduleOp>, lazy: bool,
    mut relation: impl FnMut(usize, Plane) -> ClearUse, out: &mut Vec<usize>,
    pending: &mut Vec<(usize, Plane, u8)>, fold: &mut Vec<usize>) {
    debug_assert!(out.is_empty() && pending.is_empty() && fold.is_empty());
    out.reserve(ops.size_hint().0);
    let flush = |out: &mut Vec<_>, pending: &mut Vec<(_, _, _)>| out.extend(pending.drain(..).map(|(i, _, _)| i));
    for (i, op) in ops.enumerate() {
        match op {
            ScheduleOp::Clear(key, mask) => {
                if pending.iter().any(|&(_, p, _)| key != p && key.touches(&p)) {
                    flush(out, pending);
                }
                if lazy { pending.retain(|&(_, p, prior)| p != key || prior & !mask != 0); }
                pending.push((i, key, mask));
            }
            ScheduleOp::Draw if !pending.is_empty() => {
                // Place standalone clears first, so the existing load-action
                // planner sees a contiguous suffix of matching clears.
                pending.retain(|&(index, plane, _)| match relation(i, plane) {
                    ClearUse::Attach => { fold.push(index); false }
                    ClearUse::Unrelated if lazy => true,
                    _ => { out.push(index); false }
                });
                out.append(fold);
                out.push(i);
            }
            ScheduleOp::Draw => out.push(i),
            ScheduleOp::Discard(scope) => {
                if lazy { pending.retain(|&(_, p, _)| !scope.covers(&p)); }
                flush(out, pending);
                out.push(i);
            }
            ScheduleOp::Boundary => {
                flush(out, pending);
                out.push(i);
            }
        }
    }
    flush(out, pending);
}

/// [pass, independent work, same pass] -> [work, merged pass]. Test
/// every moved pair, preserving order within both the work and the pass.
pub(super) fn hoist_windows(order: &mut [usize], pass: impl Fn(usize) -> bool,
    same: impl Fn(usize, usize) -> bool, crosses: impl Fn(usize, usize) -> bool) {
    const WINDOW: usize = 32;
    let mut start = 0;
    while start < order.len() {
        if !pass(order[start]) { start += 1; continue; }
        let mut mid = start + 1;
        while mid < order.len() && same(order[start], order[mid]) { mid += 1; }
        let mut end = mid;
        while end < order.len() && end - start < WINDOW && !same(order[start], order[end])
            && order[start..mid].iter().all(|&p| crosses(p, order[end])) { end += 1; }
        if end > mid && end < order.len() && same(order[start], order[end]) {
            order[start..end].rotate_right(end - mid);
            start += end - mid;
        } else { start = mid; }
    }
}

/// When a barrier divides read-only shaders writing identical attachments,
/// raster order covers the shared attachment. Fence both ends of the combined
/// pass to preserve dependencies on shaders outside it. `same_readonly(head,
/// member, state)`: `member` may join the run of `head`, `state` the running
/// summary of draws already accepted into the run (`S::default()` when
/// `member` is `head`, asked whether it may head a run). `accept(&mut state,
/// member)` records each draw once accepted into the run (after `crosses`
/// succeeds across any intervening barriers). `crosses(head, barrier)`: the
/// run of `head` may pass that barrier. `on_run(head, barriers, draws, run)`
/// hears of each enclosed run (`run`: its draws and barriers in their old
/// order); `on_unfollowed(head)` of a head that reached the end of `order`
/// (past trailing barriers, if any) without a run, which no `same_readonly` or
/// `crosses` call stopped. The plan itself also hears of refused crossings
/// ([`enclose_readonly_draws_refusing`]); tests mostly need not.
#[cfg(test)]
pub(super) fn enclose_readonly_draws<S: Default>(order: &[usize], is_barrier: impl Fn(usize) -> bool,
    same_readonly: impl Fn(usize, usize, &S) -> bool, accept: impl FnMut(&mut S, usize),
    crosses: impl Fn(usize, usize) -> bool,
    on_run: impl FnMut(usize, usize, usize, &[usize]), on_unfollowed: impl FnMut(usize)) -> Option<Vec<usize>> {
    enclose_readonly_draws_refusing(order, is_barrier, same_readonly, accept, crosses, on_run, on_unfollowed, |_, _, _| {})
}

/// `enclose_readonly_draws`, also telling `on_refused(head, member, state)`
/// of each rejected barrier crossing: the draw `member` after barriers that
/// did not join the run of `head`, either `same_readonly` refused it or
/// `crosses` refused one of the barriers before it (`state` the summary of
/// the run before it). A draw refused with no barrier before it is never
/// reported: the encoder keeps it in the same pass anyway. The plan uses
/// [`enclose_readonly_draws_refusing_into`].
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn enclose_readonly_draws_refusing<S: Default>(order: &[usize], is_barrier: impl Fn(usize) -> bool,
    same_readonly: impl Fn(usize, usize, &S) -> bool, accept: impl FnMut(&mut S, usize),
    crosses: impl Fn(usize, usize) -> bool,
    on_run: impl FnMut(usize, usize, usize, &[usize]), on_unfollowed: impl FnMut(usize),
    on_refused: impl FnMut(usize, usize, &S)) -> Option<Vec<usize>> {
    let mut planned = Vec::new();
    enclose_readonly_draws_refusing_into(order, is_barrier, same_readonly, accept, crosses, on_run, on_unfollowed, on_refused, &mut planned)
        .then_some(planned)
}

/// `enclose_readonly_draws_refusing` into `planned`, which must come
/// empty (kept across submissions with `VICTORY_METAL_PLAN_SCRATCH_FAST`):
/// whether it planned a run; `planned` holds the new order then, and is
/// left empty otherwise.
#[allow(clippy::too_many_arguments)]
pub(super) fn enclose_readonly_draws_refusing_into<S: Default>(order: &[usize], is_barrier: impl Fn(usize) -> bool,
    same_readonly: impl Fn(usize, usize, &S) -> bool, mut accept: impl FnMut(&mut S, usize),
    crosses: impl Fn(usize, usize) -> bool,
    mut on_run: impl FnMut(usize, usize, usize, &[usize]), mut on_unfollowed: impl FnMut(usize),
    mut on_refused: impl FnMut(usize, usize, &S), planned: &mut Vec<usize>) -> bool {
    debug_assert!(planned.is_empty());
    let mut from = 0;
    let mut i = 0;
    while i < order.len() {
        let head = order[i];
        let mut state = S::default();
        if !same_readonly(head, head, &state) { i += 1; continue; }
        accept(&mut state, head);
        let start = i;
        let mut marker = None;
        let mut at_end = true;
        i += 1;
        while i < order.len() {
            if same_readonly(head, order[i], &state) {
                accept(&mut state, order[i]);
                i += 1;
                continue;
            }
            let draw = i + order[i..].iter().take_while(|&&op| is_barrier(op)).count();
            if draw == i || draw == order.len() || !same_readonly(head, order[draw], &state)
                || !order[i..draw].iter().all(|&barrier| crosses(head, barrier)) {
                if draw != i && draw != order.len() {
                    on_refused(head, order[draw], &state);
                }
                at_end = draw == order.len();
                break;
            }
            accept(&mut state, order[draw]);
            marker = Some(order[i]);
            i = draw + 1;
        }
        if marker.is_none() && at_end {
            on_unfollowed(head);
        }
        if let Some(barrier) = marker {
            let barriers = order[start..i].iter().filter(|&&j| is_barrier(j)).count();
            on_run(head, barriers, i - start - barriers, &order[start..i]);
            planned.extend_from_slice(&order[from..start]);
            planned.push(barrier);
            planned.extend(order[start..i].iter().copied().filter(|&j| !is_barrier(j)));
            planned.push(barrier);
            from = i;
        }
    }
    if from == 0 { return false; }
    planned.extend_from_slice(&order[from..]);
    true
}

/// The resources one recorded barrier marker (a guest barrier batch, or
/// several in a row) orders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BarrierScope {
    /// It may stand for any resource in any role: an aliasing barrier, a
    /// console sync, a list join, or a list too long to keep.
    any: bool,
    /// It holds a UAV barrier without a resource: it orders every UAV
    /// access, so a batch naming resources too is not named-only.
    any_uav: bool,
    /// The named resources, sorted. (A UAV barrier without a resource,
    /// on every UAV access, names none.)
    resources: Box<[usize]>,
    /// Dedicated, non-remappable allocation spans of a batch of named
    /// barriers, when captured for clear folding. Global UAV, aliasing,
    /// synthetic fences and unknown scopes have none.
    clear_fold_ranges: Option<Box<[(usize, usize)]>>,
}

/// One barrier of a guest batch, for [`BarrierScope::of`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BarrierTarget {
    Resource(usize),
    AnyUav,
    Any,
}

impl BarrierScope {
    /// The most resources a scope names; past it, it is [`Self::all`].
    const MAX_RESOURCES: usize = 64;

    pub(crate) fn all() -> Self {
        Self { any: true, any_uav: false, resources: Box::default(), clear_fold_ranges: None }
    }

    pub(crate) fn of(targets: impl IntoIterator<Item = BarrierTarget>) -> Self {
        Self::of_with_ranges(targets, |_| None)
    }

    pub(crate) fn of_with_ranges(targets: impl IntoIterator<Item = BarrierTarget>, mut range: impl FnMut(usize) -> Option<(usize, usize)>) -> Self {
        let mut scope = Self { any: false, any_uav: false, resources: Box::default(), clear_fold_ranges: None };
        let mut resources = Vec::new();
        let mut named_only = true;
        for target in targets {
            match target {
                BarrierTarget::Resource(resource) => resources.push(resource),
                BarrierTarget::AnyUav => { scope.any_uav = true; named_only = false; }
                BarrierTarget::Any => { scope.any = true; named_only = false; }
            }
        }
        scope.set_resources(resources);
        if named_only && !scope.any && !scope.resources.is_empty() {
            scope.clear_fold_ranges = scope.resources.iter().map(|&resource| range(resource)).collect();
        }
        scope
    }

    fn set_resources(&mut self, mut resources: Vec<usize>) {
        resources.sort_unstable();
        resources.dedup();
        if resources.len() > Self::MAX_RESOURCES {
            self.any = true;
            resources.clear();
        }
        self.resources = resources.into_boxed_slice();
    }

    /// A barrier marker right after another: one marker for both.
    pub(crate) fn join(&mut self, other: &Self) {
        self.any |= other.any;
        self.any_uav |= other.any_uav;
        if !self.any && !other.resources.is_empty() {
            let resources = self.resources.iter().chain(other.resources.iter()).copied().collect();
            self.set_resources(resources);
        }
        self.clear_fold_ranges = match (self.clear_fold_ranges.take(), &other.clear_fold_ranges) {
            (Some(a), Some(b)) if !self.any && a.len() + b.len() <= Self::MAX_RESOURCES =>
                Some(a.iter().chain(b.iter()).copied().collect()),
            _ => None,
        };
    }

    pub(super) fn clear_fold_ranges(&self) -> Option<&[(usize, usize)]> {
        self.clear_fold_ranges.as_deref()
    }

    pub(super) fn block_clear_folding(&mut self) {
        self.clear_fold_ranges = None;
    }

    /// Whether it may order an access to `resource` bound as a render target
    /// or depth-stencil attachment. A UAV barrier without a resource does
    /// not: an attachment of draws that write no memory is no UAV access.
    pub(super) fn names_attachment(&self, resource: usize) -> bool {
        self.any || self.resources.binary_search(&resource).is_ok()
    }

    /// Whether it names its resources and nothing else: no aliasing
    /// barrier, console sync, list join or list too long to keep
    /// (`BarrierTarget::Any`), and no UAV barrier without a resource
    /// (`BarrierTarget::AnyUav`), alone or batched with named ones.
    pub(super) fn named_only(&self) -> bool {
        !self.any && !self.any_uav
    }
}

/// What one draw brings to a pass merged across guest barriers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct MergeDraw {
    /// Reads no indirect arguments, so it needs no translation encoder.
    pub(super) direct: bool,
    /// Writes no shader memory and no image: only its attachments.
    pub(super) read_only: bool,
    /// Its shaders may read or write a depth image (or that is unknown).
    pub(super) depth_images: bool,
    /// An attachmentless UAV raster, which keeps a pass per barrier.
    pub(super) uav_boundary: bool,
    /// It writes the depth or stencil of its bound depth-stencil attachment.
    pub(super) writes_depth: bool,
    /// Its shaders may read (natively or through the shadow copy) or write
    /// any subresource of its own depth-stencil attachment's texture, or of
    /// another wrapper over the attachment's guest resource
    /// ([`AttachmentDepth::named_by`]); conservatively also a draw that binds
    /// no view heap but may name image slots (it reads the heap left bound)
    /// and a draw whose attachment the depth views do not track. Computed
    /// for read-only draws under
    /// `ReadOnlyRuns::DepthChecked` only, the one rule that reads it: other
    /// modes and draws that write leave it `false` (but
    /// `VICTORY_METAL_SAME_ATTACH_MERGE=1`, which computes it for every draw).
    pub(super) samples_attachment: bool,
    /// Its shaders may sample or write an active color attachment (color-as-SRV
    /// feedback or color-as-UAV alias detected by `VICTORY_METAL_TBDR_EXACT_DRAW_SLOTS`).
    pub(super) samples_color: bool,
    /// Its shaders store to no image: whatever they write is buffers and
    /// its attachments (`VICTORY_METAL_SAME_ATTACH_MERGE`).
    pub(super) image_free: bool,
    /// Its shaders store to memory (`writes_shader_memory`): the encoder
    /// puts a render memory barrier after it.
    pub(super) stores: bool,
}

/// A draw's depth-stencil attachment, as the depth views its shaders may
/// name could reach it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct AttachmentDepth {
    /// The attachment texture's Metal handle.
    pub(super) texture: u64,
    /// Its guest resource.
    pub(super) resource: usize,
}

impl AttachmentDepth {
    /// Whether a depth view of `texture` (Metal handle) over guest
    /// `resource` may name the attachment: any mip, slice or plane of its
    /// texture (stricter than the exact subresource the pass binds), or
    /// another wrapper over its guest resource.
    pub(super) fn named_by(self, texture: u64, resource: usize) -> bool {
        texture == self.texture || resource == self.resource
    }
}

/// The planes a guest depth-stencil view leaves read-only
/// (`D3D12_DSV_FLAG_READ_ONLY_DEPTH` / `_STENCIL`), taken at
/// `OMSetRenderTargets`: the view's record can be reused before the draw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct DsvReadOnly {
    pub(crate) depth: bool,
    pub(crate) stencil: bool,
}

impl DsvReadOnly {
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn from_flags(flags: u32) -> Self {
        const READ_ONLY_DEPTH: u32 = 1;
        const READ_ONLY_STENCIL: u32 = 2;
        Self { depth: flags & READ_ONLY_DEPTH != 0, stencil: flags & READ_ONLY_STENCIL != 0 }
    }
}

/// The planes of its bound depth-stencil subresource a draw writes
/// (`ReadOnlyRuns::AttachmentLegal`): the subresource its depth-stencil
/// view binds (`texture` handle, `level`, `slice`) and the planes its
/// pipeline writes there (`depth`: plane 0, `stencil`: plane 1, each only if
/// the format has it).
///
/// The guest's resource-state contract: a plane a draw writes through its
/// depth-stencil view is in `DEPTH_WRITE` (or, with enhanced barriers,
/// `DEPTH_STENCIL_WRITE`), a state that admits no shader-resource or
/// unordered-access read. So that draw's shaders cannot legally read those
/// planes of that subresource through any view, native or shadow, however
/// dynamic their heap indexing. Nothing else is excused: other levels,
/// slices or planes of the texture, and other wrappers over its guest
/// resource (their levels need not be the attachment's), stay samples of
/// the attachment ([`AttachmentDepth::named_by`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct WrittenAttachment {
    pub(super) texture: u64,
    pub(super) level: u16,
    pub(super) slice: u16,
    pub(super) depth: bool,
    pub(super) stencil: bool,
}

impl WrittenAttachment {
    /// The draw's writes, if it writes a plane of its attachment.
    pub(super) fn of(texture: u64, level: u16, slice: u16, depth: bool, stencil: bool) -> Option<Self> {
        (depth || stencil).then_some(Self { texture, level, slice, depth, stencil })
    }

    /// The planes a pipeline writing `depth` / `stencil` writes through a
    /// view with `read_only` planes: a read-only plane is in a read state
    /// (`DEPTH_READ`), which admits shader reads, so it is never excused
    /// whatever the pipeline's write flags.
    pub(super) fn through_view(texture: u64, level: u16, slice: u16, read_only: DsvReadOnly,
        depth: bool, stencil: bool) -> Option<Self> {
        Self::of(texture, level, slice, depth && !read_only.depth, stencil && !read_only.stencil)
    }

    /// Whether a view naming subresource (`texture`, `level`, `slice`,
    /// `plane`) of the attachment cannot be read by the writing draw.
    pub(super) fn excuses(self, texture: u64, level: u16, slice: u16, plane: usize) -> bool {
        texture == self.texture && level == self.level && slice == self.slice
            && match plane {
                0 => self.depth,
                1 => self.stencil,
                _ => false,
            }
    }
}

/// Whether a translated stage writes nothing but its attachments: no buffer
/// store or atomic and no image store in its guest code (`stores`,
/// `image_stores`), and no root UAV, which counts as written whether the
/// guest code wrote it or not: the translator's own `SLOT_FAULTS` takes the
/// missing pages of every read of title memory by address (`image_bvh`
/// included), a store the guest code does not show.
pub(super) fn stage_read_only(stores: bool, image_stores: bool, root_uavs: &[u8]) -> bool {
    !stores && !image_stores && root_uavs.is_empty()
}

/// Why a draw may share the pass of the run `head` starts across guest
/// barriers (both bind identical attachments).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BarrierMerge {
    /// Both are direct: buffer accesses are ordered inside the pass.
    Direct,
    /// Both write nothing but their attachments
    /// (`VICTORY_METAL_TBDR_MERGE_INDIRECT`). Indirect and mesh draws join:
    /// no draw of the run can write arguments its translation reads, and the
    /// barrier before the run orders every producer outside it.
    ReadOnly,
    /// Both write no image, and one of the run writes buffers
    /// (`VICTORY_METAL_SAME_ATTACH_MERGE`, `metal_render_merge`): ordered by
    /// the in-pass render barrier; no indirect draw after a store.
    BufferWrites,
}

/// Why a draw ends a run merged across barriers (`tbdr_blocked_reason`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MergeBlock {
    /// It or the head may read or write a depth image.
    DepthImages,
    /// It or the head is an attachmentless UAV raster.
    UavBoundary,
    /// A read-only run meets a draw that writes memory.
    Writes,
    /// The old rule's run meets an indirect draw.
    Indirect,
    /// A read-only run mixes a draw that writes the run's depth-stencil
    /// attachment with a draw that may sample it, in either order
    /// ([`barrier_merge_in_run`]).
    DepthWriteRead,
}

/// Which read-only runs merge across guest barriers
/// (`VICTORY_METAL_TBDR_MERGE_INDIRECT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReadOnlyRuns {
    /// `0`, `off` or `false` (any case): the direct rule alone.
    Off,
    /// `1`: read-only indirect and mesh heads whose draws name no depth
    /// image.
    Strict,
    /// `2`: any read-only head, direct or indirect, depth images or not.
    /// No draw of the run writes a depth image or memory, so every depth
    /// subresource but the shared attachment keeps one state through the
    /// run, and the one depth sync before the pass serves every draw. The
    /// shared attachment is the exception: Apple Silicon forbids sampling a
    /// depth texture in any render pass that updates it, regardless of draw
    /// order, and a guest transition naming it (`ResourceBarrierX`) may not
    /// be recorded, so a run never mixes a draw that writes the attachment
    /// with one that may sample it in either order
    /// ([`barrier_merge_in_run`], [`MergeDraw::samples_attachment`]). A conservative shadow write still splits
    /// the pass (`join_draw_depth`).
    DepthChecked,
    /// `3`, unset or anything else (the default since the Wave 8 Series S
    /// ABBA `wave8-1b-ss-clean-pack-abba`): `DepthChecked`, but a draw that
    /// writes planes of its attachment
    /// does not sample them through views of the subresource it binds
    /// ([`WrittenAttachment`]): a bindless writer whose heap holds only such
    /// views of the attachment no longer counts as its sampler.
    AttachmentLegal,
}

impl ReadOnlyRuns {
    pub(super) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("0") => Self::Off,
            Some(word) if word.eq_ignore_ascii_case("off") || word.eq_ignore_ascii_case("false") => Self::Off,
            Some("1") => Self::Strict,
            Some("2") => Self::DepthChecked,
            _ => Self::AttachmentLegal,
        }
    }

    pub(super) fn key(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Strict => "strict",
            Self::DepthChecked => "depth_checked",
            Self::AttachmentLegal => "attachment_legal",
        }
    }

    /// `2` or `3`: any read-only head, its runs kept from mixing a writer
    /// of the attachment with a draw that may sample it.
    pub(super) fn checks_depth(self) -> bool {
        matches!(self, Self::DepthChecked | Self::AttachmentLegal)
    }
}

/// The rule that lets `member` join the run `head` starts across barriers,
/// or what stops it. A read-only head ([`ReadOnlyRuns`]) takes read-only
/// members of any kind; any other head keeps the direct rule, so a run never
/// mixes indirect draws with draws that write memory.
pub(super) fn barrier_merge(head: MergeDraw, member: MergeDraw, runs: ReadOnlyRuns) -> Result<BarrierMerge, MergeBlock> {
    let read_only = |member: MergeDraw| if member.read_only { Ok(BarrierMerge::ReadOnly) } else { Err(MergeBlock::Writes) };
    if runs.checks_depth() && head.read_only {
        if head.uav_boundary || member.uav_boundary {
            return Err(MergeBlock::UavBoundary);
        }
        return read_only(member);
    }
    if head.depth_images || member.depth_images {
        return Err(MergeBlock::DepthImages);
    }
    if head.uav_boundary || member.uav_boundary {
        return Err(MergeBlock::UavBoundary);
    }
    if runs == ReadOnlyRuns::Strict && head.read_only && !head.direct {
        return read_only(member);
    }
    if head.direct && member.direct { Ok(BarrierMerge::Direct) } else { Err(MergeBlock::Indirect) }
}

/// Running O(1) depth-use summary of the draws already accepted into a
/// read-only run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RunDepth {
    /// An accepted draw in the run writes the depth-stencil attachment.
    pub(super) wrote: bool,
    /// An accepted draw in the run may sample the depth-stencil attachment
    /// ([`MergeDraw::samples_attachment`]).
    pub(super) sampled_attachment: bool,
    /// An accepted draw in the run stores to memory ([`MergeDraw::stores`]).
    pub(super) stored: bool,
}

impl RunDepth {
    pub(super) fn record(&mut self, draw: MergeDraw) {
        self.wrote |= draw.writes_depth;
        self.sampled_attachment |= draw.samples_attachment;
        self.stored |= draw.stores;
    }
}

/// [`barrier_merge`] for a `member` that follows draws of the run `head`
/// starts, `prior` summarizing whether any earlier draw in the run writes the
/// depth-stencil attachment or may sample it. Apple Silicon prohibits
/// sampling a depth texture in any render pass that updates it, in either
/// draw order, so under `ReadOnlyRuns::DepthChecked` a member that may sample
/// the attachment cannot follow a depth writer, and a depth writer cannot
/// follow a draw that may sample the attachment, whatever barrier lies
/// between. Other depth images (a G-buffer draw's textures, a shadow map)
/// keep one state through a read-only run and do not block. Modes `Off` and
/// `Strict` (and non-read-only heads) keep [`barrier_merge`] unchanged.
pub(super) fn barrier_merge_in_run(head: MergeDraw, member: MergeDraw, prior: RunDepth,
    runs: ReadOnlyRuns) -> Result<BarrierMerge, MergeBlock> {
    let merge = barrier_merge(head, member, runs)?;
    if head.samples_color || member.samples_color {
        return Err(MergeBlock::DepthWriteRead);
    }
    if merge == BarrierMerge::ReadOnly && runs.checks_depth()
        && ((member.samples_attachment && prior.wrote) || (member.writes_depth && prior.sampled_attachment))
    {
        return Err(MergeBlock::DepthWriteRead);
    }
    Ok(merge)
}

/// A default-on render-pass lever's switch: anything but `0` keeps it on.
pub(super) fn lever_on(value: Option<&str>) -> bool {
    value.is_none_or(|value| value.trim() != "0")
}

/// Independent work between two passes of identical attachments, for
/// [`hoist_windows`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PassBlit {
    /// A clear or a texture copy; `touches`: of a plane that may share
    /// memory with an attachment of the pass.
    Texture { touches: bool },
    /// A guest buffer write or copy (`WriteBuffer`, `CopyBuffer`): the CPU
    /// may read either as the completion of every op before it (a
    /// bottom-of-pipe value write, a `CopyMemory` the title polls), so it
    /// never moves ahead.
    GuestBuffer,
    /// Anything else (dispatches, barriers, resolves, waits, ...).
    Other,
}

/// Whether `blit` may move ahead of a pass: only a texture blit that touches
/// no attachment. A guest buffer write or copy ahead of the pass would
/// signal it done early.
pub(super) fn blit_crosses_pass(blit: PassBlit) -> bool {
    blit == PassBlit::Texture { touches: false }
}

/// How one draw uses the depth-stencil attachment its pass binds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct DepthUse {
    /// Its depth compare is not `Always`.
    pub(super) test: bool,
    /// It writes depth, or its depth write was turned off by a switch.
    pub(super) write: bool,
    /// A stencil face compares (not `Always`) or writes.
    pub(super) stencil: bool,
    /// Its pipeline built without depth and stencil formats is ready.
    pub(super) twin: bool,
}

impl DepthUse {
    /// Neither aspect is read or written: a pass without the attachment
    /// leaves the same memory and the same colors.
    pub(super) fn untouched(self) -> bool {
        !self.test && !self.write && !self.stencil
    }
}

/// Whether a pass may drop its depth-stencil attachment
/// (`VICTORY_METAL_OMIT_UNUSED_DS`): no clear folds into it, it keeps a
/// color attachment (without any it would be an attachmentless UAV raster),
/// and every draw leaves depth and stencil untouched and has its depthless
/// pipeline. Its memory is then neither loaded nor stored, nor changed.
pub(super) fn omit_depth_attachment(enabled: bool, colors: bool, clears: bool, draws: impl IntoIterator<Item = DepthUse>) -> bool {
    if !enabled || !colors || clears {
        return false;
    }
    let mut any = false;
    for draw in draws {
        if !draw.untouched() || !draw.twin {
            return false;
        }
        any = true;
    }
    any
}

/// What encoding a draw depends on besides its attachment formats: the
/// stage kind, the compiled geometry emulation (rectangles or triangle
/// attributes: vertex output, input primitives, payload), draw parameters,
/// mesh threadgroup and vertex slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DrawAbi {
    pub(super) mesh: bool,
    pub(super) geometry: Option<[u32; 3]>,
    pub(super) triangle_list_only: bool,
    pub(super) needs_draw_params: bool,
    pub(super) mesh_tg: [u64; 3],
    pub(super) vertex_slots: u32,
}

/// Whether a depthless twin may stand in for its pipeline: built without
/// depth and stencil formats (`twin_formats`), of the same shaders and
/// bindings (`same_bindings`), and encoded alike. A draw is encoded by the
/// original's ABI, so a rectangle twin that fell back to triangles (or the
/// other way) is refused.
pub(super) fn depthless_twin_fits(original: DrawAbi, twin: DrawAbi, same_bindings: bool, twin_formats: (u32, u32)) -> bool {
    same_bindings && twin_formats == (0, 0) && original == twin
}

/// `VICTORY_METAL_TBDR_TRIM_COLOR`: the color slots (bits) a draw pass
/// binds no attachment for, or 0. A slot is dropped when the pass binds it
/// (`bound`), no draw of the pass writes it (`written`, the union of every
/// draw's `color_writes`) and no clear is folded into it (`folded_clears`).
/// All of them go or none: none when that would leave no attachment
/// (`has_depth` is the depth-stencil attachment after
/// [`omit_depth_attachment`], which is decided first), or when a draw of
/// the pass has no trimmed twin for them (`twins_ready`). A dropped slot is
/// neither loaded nor stored: its memory keeps the bytes the pass would
/// have loaded and stored back.
pub(super) fn trim_color_mask(enabled: bool, bound: u8, written: u8, folded_clears: u8, has_depth: bool, twins_ready: impl FnOnce(u8) -> bool) -> u8 {
    if !enabled {
        return 0;
    }
    let trim = bound & !written & !folded_clears;
    if trim == 0 || (bound & !trim == 0 && !has_depth) || !twins_ready(trim) {
        return 0;
    }
    trim
}

/// The attachment formats of a trimmed twin ([`trim_color_mask`]): the
/// colors its pipeline was built for with the dropped slots cleared, and
/// its depth and stencil formats (0 in a pass that omits them). A twin is
/// found by all of it, so one built for other formats of the same pipeline
/// and mask never stands in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TrimKey {
    pub(crate) colors: [u32; 8],
    pub(crate) depth: u32,
    pub(crate) stencil: u32,
}

impl TrimKey {
    pub(crate) fn of(colors: [u32; 8], mask: u8, depth: u32, stencil: u32) -> Self {
        let colors = std::array::from_fn(|slot| if mask & (1 << slot) != 0 { 0 } else { colors[slot] });
        Self { colors, depth, stencil }
    }
}

/// Whether a trimmed twin may stand in for its pipeline: built for exactly
/// the formats asked (`want`, `got` its own), of the same shaders and
/// bindings, and encoded alike ([`depthless_twin_fits`]).
pub(super) fn trimmed_twin_fits(original: DrawAbi, twin: DrawAbi, same_bindings: bool, want: TrimKey, got: TrimKey) -> bool {
    same_bindings && want == got && original == twin
}

/// One plane of one subresource as the passes of a submission bind it: the
/// Metal texture, the guest resource, mip, slice, and plane (0 color or
/// depth, 1 stencil).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Plane {
    pub(super) texture: u64,
    pub(super) resource: usize,
    pub(super) level: u16,
    pub(super) slice: u16,
    pub(super) plane: u8,
}

impl Plane {
    /// The same subresource, or one that may share its memory: the same
    /// texture for another resource, or another texture (a view) of the
    /// same resource, whose mips and slices need not line up.
    pub(super) fn touches(&self, other: &Plane) -> bool {
        self == other || (self.texture == other.texture) != (self.resource == other.resource)
    }
}

/// The subresources a guest `DiscardResource` leaves undefined: every one
/// of a resource, or every plane of one mip and slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DiscardScope {
    pub(super) texture: u64,
    pub(super) resource: usize,
    pub(super) sub: Option<(u16, u16)>,
}

impl DiscardScope {
    pub(super) fn covers(&self, plane: &Plane) -> bool {
        self.texture == plane.texture
            && self.resource == plane.resource
            && self.sub.is_none_or(|sub| sub == (plane.level, plane.slice))
    }
}

/// What one op of a submission does to attachment contents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum TileOp {
    /// The covered contents become undefined.
    Discard(DiscardScope),
    /// A pass without shaders: `cleared` planes are overwritten in full,
    /// `kept` planes are loaded (a partial clear keeps all it touches).
    Clear { cleared: Vec<Plane>, kept: Vec<Plane> },
    /// A draw into `attachments`. Its shaders may read any texture, and
    /// any memory if `writes`.
    Draw { attachments: Vec<Plane>, writes: bool },
    /// A draw into `attachments` whose shaders bind no resource at all: no
    /// view heap, table, root resource or vertex buffer (`attachment_only`).
    /// It reads and writes only its attachments. Planned only with
    /// `VICTORY_METAL_DONTCARE_SKIP_DRAW=1` ([`dontcare_skip_draw`]).
    AttachmentDraw { attachments: Vec<Plane> },
    /// Encodes nothing and touches nothing.
    Inert,
    /// Orders memory or retags a depth resource and reads and writes no
    /// texture contents (`UavBarrier`, `DepthToNative`). Only
    /// `VICTORY_METAL_TBDR_STORE_ELIDE` looks past it
    /// ([`super::metal_tbdr_store_elide`]); the plans here stop at it as at
    /// [`TileOp::Other`].
    Order,
    /// May read or write any texture (dispatches, copies, resolves, ...).
    Other,
}

/// How far back a load looks for the discard that reaches it; past that it
/// loads. Bounds the search in a submission of thousands of draws.
pub(super) const TILE_LOOKBACK: usize = 256;

/// Whether the contents of `plane` are undefined when a pass after the ops
/// `earlier` loads it: a discard covers it, and no op since may have
/// written it. Only the last [`TILE_LOOKBACK`] ops are looked at.
pub(super) fn discarded_before(earlier: &[TileOp], plane: &Plane) -> bool {
    for op in earlier.iter().rev().take(TILE_LOOKBACK) {
        match op {
            TileOp::Discard(scope) if scope.covers(plane) => return true,
            TileOp::Discard(_) | TileOp::Inert => {}
            TileOp::Clear { cleared, kept } => {
                if cleared.iter().chain(kept).any(|other| other.touches(plane)) {
                    return false;
                }
            }
            // Reading leaves the contents undefined; writing defines them.
            TileOp::Draw { attachments, writes } => {
                if *writes || attachments.iter().any(|other| other.touches(plane)) {
                    return false;
                }
            }
            TileOp::AttachmentDraw { attachments } => {
                if attachments.iter().any(|other| other.touches(plane)) {
                    return false;
                }
            }
            TileOp::Order | TileOp::Other => return false,
        }
    }
    false
}

fn parse_dontcare_skip_draw(value: Option<&str>) -> bool {
    value == Some("1")
}

/// `VICTORY_METAL_DONTCARE_SKIP_DRAW=1` (off by default): the store plan
/// looks past draws that bind no resource and no attachment touching the
/// stored plane ([`TileOp::AttachmentDraw`], [`overwritten_after`]).
pub(super) fn dontcare_skip_draw() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_dontcare_skip_draw(std::env::var("VICTORY_METAL_DONTCARE_SKIP_DRAW").ok().as_deref());
        if on {
            tracing::info!("Metal stores skip resourceless draws before overwrites (VICTORY_METAL_DONTCARE_SKIP_DRAW)");
            super::metal_lever_telemetry::activate(super::metal_lever_telemetry::Lever::DontcareSkipDraw);
        }
        on
    })
}

/// Whether what a pass followed by the ops `later` stores to `plane` is
/// never read: a full clear or a discard of `plane` comes before any op
/// that might read it. Every draw might sample it, but one that binds no
/// resource ([`TileOp::AttachmentDraw`]) and no attachment touching it, and
/// the end of the submission might be followed by anything.
pub(super) fn overwritten_after(later: &[TileOp], plane: &Plane) -> bool {
    overwritten_from::<true>(later, plane)
}

/// [`overwritten_after`]; `COUNT`: a store found don't-care past a
/// resourceless draw is counted for the lever line, once.
fn overwritten_from<const COUNT: bool>(later: &[TileOp], plane: &Plane) -> bool {
    for (at, op) in later.iter().enumerate() {
        match op {
            TileOp::Discard(scope) if scope.covers(plane) => return true,
            TileOp::Discard(_) | TileOp::Inert => {}
            TileOp::Clear { cleared, kept } => {
                if cleared.contains(plane) {
                    return true;
                }
                if cleared.iter().chain(kept).any(|other| other.touches(plane)) {
                    return false;
                }
            }
            TileOp::AttachmentDraw { attachments } => {
                if attachments.iter().any(|other| other.touches(plane)) {
                    return false;
                }
                // Planned only with VICTORY_METAL_DONTCARE_SKIP_DRAW on: the rest decides.
                if COUNT {
                    return overwritten_from::<false>(&later[at + 1..], plane)
                        && super::metal_lever_telemetry::counted(super::metal_lever_telemetry::Count::DontcareStores);
                }
            }
            TileOp::Draw { .. } | TileOp::Order | TileOp::Other => return false,
        }
    }
    false
}

/// A `ResolveSubresource` right after a draw pass, as the pass would run
/// it in its store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ResolveFit {
    /// The multisampled source's texture and slice (its only mip).
    pub(super) src: (u64, u16),
    pub(super) dst: u64,
    /// The resolve covers the whole source and destination in hardware, in
    /// the formats of both textures, at the pass's size and sample count.
    pub(super) whole: bool,
    /// The guest's barriers keep the destination out of shader reach for
    /// all the pass's draws ([`out_of_shader_reach`]).
    pub(super) unread: bool,
}

/// The color slot whose store can resolve `fit`: the only one bound to its
/// source subresource, in a pass whose draws write no memory and that does
/// not bind the destination. Tiles resolve as they finish, while other
/// tiles still shade, so the pass must not access the destination at all.
pub(super) fn inline_resolve_slot(colors: &[Option<Plane>], depth: Option<u64>, fit: &ResolveFit, writes: bool) -> Option<usize> {
    if !fit.whole || !fit.unread || writes || fit.dst == fit.src.0 || depth == Some(fit.dst) {
        return None;
    }
    if colors.iter().flatten().any(|color| color.texture == fit.dst) {
        return None;
    }
    let mut bound = colors.iter().enumerate().filter_map(|(slot, color)| {
        color.filter(|color| color.texture == fit.src.0).map(|color| (slot, color))
    });
    let (slot, color) = bound.next()?;
    if bound.next().is_some() || color.level != 0 || color.slice != fit.src.1 {
        return None;
    }
    Some(slot)
}

/// A barrier a guest list recorded before its op `at`: on `resource`,
/// from and to a D3D12 resource state, or `None` for any access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LoggedBarrier {
    pub(crate) at: usize,
    pub(crate) resource: usize,
    pub(crate) states: Option<(u32, u32)>,
}

/// D3D12 resource states in which no shader may access a texture: render
/// target, depth write and read, copy and resolve source and destination.
/// `COMMON` (0) is promoted to a shader resource on first use.
const OUT_OF_SHADER_REACH: u32 = 0x4 | 0x10 | 0x20 | 0x400 | 0x800 | 0x1000 | 0x2000;

pub(crate) fn out_of_reach(state: u32) -> bool {
    state != 0 && state & !OUT_OF_SHADER_REACH == 0
}

/// The draws that end `recorded` before the barrier markers recorded after
/// them (`is_barrier`), and the window of positions whose logged barriers
/// can reach those draws: from the first draw to the end of the recording,
/// so a barrier logged after the markers still counts.
pub(crate) fn trailing_draws<T>(
    recorded: &[T],
    is_draw: impl Fn(&T) -> bool,
    is_barrier: impl Fn(&T) -> bool,
) -> (usize, std::ops::Range<usize>) {
    let tail = recorded.iter().rev().take_while(|op| is_barrier(op)).count();
    let body = &recorded[..recorded.len() - tail];
    let draws = body.iter().rev().take_while(|op| is_draw(op)).count();
    (draws, body.len() - draws..recorded.len())
}

/// Whether no shader of ops `window` of a list may access `resource` by
/// its barriers: every barrier on it among them leaves it in a state out
/// of shader reach on both sides that an op of the window runs. With no
/// barrier there it keeps the state the op after the window needs (a
/// resolve destination's).
pub(crate) fn out_of_shader_reach(log: &[LoggedBarrier], window: std::ops::Range<usize>, resource: usize) -> bool {
    log.iter().filter(|b| b.resource == resource && (window.start..=window.end).contains(&b.at)).all(|b| {
        let Some((before, after)) = b.states else { return false };
        (b.at == window.start || out_of_reach(before)) && (b.at == window.end || out_of_reach(after))
    })
}

/// `VICTORY_METAL_INDIRECT_WRITER_EXACT`:
/// - `Shadow` (`shadow`): keeps legacy cuts/hoists unchanged, runs the same-pass
///   buffer-UAV overlap guard and counts cuts/hoist splits the sync rule would save.
/// - `On` (any other value or unset): omits same-pass
///   `RenderWriterTranslate` cuts and writer-ended hoist splits unless the overlap
///   guard detects an overlapping buffer UAV or an in-pass barrier was crossed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndirectWriterExact {
    Shadow,
    On,
}

impl IndirectWriterExact {
    pub(super) fn parse(value: Option<&str>) -> Self {
        // Always on but for the shadow check (VICTORY_AB run neon-render-cuts-ab 2026-12-01:
        // interval -3.4 +-2.0 ms, GPU -3.4 +-0.7 ms, overlap 0; picture: wall
        // not tied to the rule, REVIEW-rcabv; culling the same).
        match value.map(str::trim) {
            Some("shadow") => Self::Shadow,
            _ => Self::On,
        }
    }

    pub(super) fn active(self) -> bool {
        self == Self::On
    }
}

/// Half-open GPU byte range `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GpuRange {
    pub(super) start: u64,
    pub(super) end: u64,
}

impl GpuRange {
    pub(super) fn new(start: u64, len: u64) -> Option<Self> {
        (start != 0 && len != 0).then(|| Self { start, end: start.saturating_add(len) })
    }

    pub(super) fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

/// The device and title address of a buffer access. Title windows can wrap
/// the same bytes in different Metal buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IndirectMemoryRange {
    pub(super) gpu: GpuRange,
    pub(super) title: Option<GpuRange>,
}

impl IndirectMemoryRange {
    fn overlaps(self, other: Self) -> bool {
        self.gpu.overlaps(other.gpu)
            || self.title.zip(other.title).is_some_and(|(a, b)| a.overlaps(b))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndirectWriteBinding {
    Table { slot: u8, offset: u32 },
    Root(u8),
}

/// Only inspect store operands. An arbitrary heap read does not make a
/// shader's statically bound stores unknown.
pub(crate) fn indirect_write_bindings(
    layout: &[victory_shader::RootParam],
    ir: &victory_shader::ir::Program,
    resources: &victory_shader::resource::Resources,
) -> Option<Vec<IndirectWriteBinding>> {
    use victory_shader::RootType;
    use victory_shader::gfx10::Encoding;
    use victory_shader::resource::{Role, Source};

    let mut writes = Vec::new();
    for (block, code) in ir.blocks.iter().enumerate() {
        for (index, inst) in code.insts.iter().enumerate() {
            let encoding = inst.machine.encoding;
            if !matches!(encoding, Encoding::Mubuf | Encoding::Mtbuf | Encoding::Smem | Encoding::Flat | Encoding::Global) {
                continue;
            }
            let name = inst.machine.name()?;
            if name.contains("scratch") || !(name.contains("store") || name.contains("atomic")) {
                continue;
            }
            // Raw/global address stores are not bounded by a declared view.
            if !matches!(encoding, Encoding::Mubuf | Encoding::Mtbuf) {
                return None;
            }
            let descriptor = resources.descriptors.iter()
                .find(|d| d.site == (block, index) && d.role == Role::Resource)?;
            let leaves = descriptor.source.leaves();
            if leaves.is_empty() {
                return None;
            }
            for leaf in leaves {
                let binding = match leaf {
                    Source::Built { address, .. } => {
                        let root = layout.get(address.param)?;
                        if root.root != RootType::Descriptor || address.dynamic.is_some() || address.offset != 0 {
                            return None;
                        }
                        IndirectWriteBinding::Root(root.slot)
                    }
                    Source::Loaded { load, first } => {
                        let address = resources.scalar.iter().find(|(site, _)| site == load)?.1;
                        let root = layout.get(address.param)?;
                        let offset = address.offset.wrapping_add(u32::from(*first) * 4);
                        if root.root != RootType::Table || address.dynamic.is_some() || !offset.is_multiple_of(32) {
                            return None;
                        }
                        IndirectWriteBinding::Table { slot: root.slot, offset }
                    }
                    _ => return None,
                };
                if !writes.contains(&binding) {
                    writes.push(binding);
                }
            }
        }
    }
    Some(writes)
}

/// Resolved write locations for a recorded compute command. The pointers in
/// root tables and the contents of heap slots are read at submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ComputeWriteBinding {
    Heap(u32),
    RootTable(u32),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum IndirectXlateBatch {
    #[default]
    Off,
    Shadow,
    On,
}

impl IndirectXlateBatch {
    pub(super) fn parse(value: Option<&str>) -> Self {
        match value {
            Some("shadow") => Self::Shadow,
            Some("1") => Self::On,
            _ => Self::Off,
        }
    }
}

/// Recording needs write bindings on both sides of an in-run A/B, and for
/// `VICTORY_METAL_RT_XLATE_BATCH` ([`compute_xlate_batch_rule`]).
pub(crate) fn indirect_xlate_bindings_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let mode = |name| IndirectXlateBatch::parse(std::env::var(name).ok().as_deref());
        mode("VICTORY_METAL_INDIRECT_XLATE_BATCH") != IndirectXlateBatch::Off
            || mode("VICTORY_METAL_RT_XLATE_BATCH") != IndirectXlateBatch::Off
            || super::metal_indirect_batch_v2::mode() != IndirectXlateBatch::Off
            || super::metal_indirect_classes::SkipEmptyIndirect::parse(std::env::var("VICTORY_METAL_SKIP_EMPTY_INDIRECT").ok().as_deref())
                == super::metal_indirect_classes::SkipEmptyIndirect::On
            || std::env::var("VICTORY_AB").is_ok_and(|s| s.starts_with("VICTORY_METAL_INDIRECT_XLATE_BATCH:"))
    })
}

/// Which batching rule plans one title compute encoder's indirect
/// translations ([`compute_indirect_batches`]), and whether it is the
/// ray-resolve one; `None`: each translation stays right before its
/// dispatch.
///
/// - `VICTORY_METAL_INDIRECT_XLATE_BATCH` (`general`): concurrent encoders
///   ordered by the title's markers only, as before.
/// - `VICTORY_METAL_RT_XLATE_BATCH` (`rt`, `1` or `shadow`, default off):
///   serial encoders that hold a `CS_RaytracingResolve` dispatch
///   (`RayPass::Resolve`, ~600 near-empty indirect dispatches a Series X
///   frame after `GenerateShaderBins`). A serial encoder runs every
///   dispatch after the one before it, so a translation moved to the head
///   of a batch still follows every title dispatch before the head; what it
///   skips over are the batch's own earlier dispatches, which
///   [`compute_indirect_batches`] proves store nowhere in its argument or
///   count bytes (an unknown writer, a title barrier or a helper ends the
///   batch). A translation writes only its own arena records and the clamp
///   counter, which no title dispatch reads. Encoders whose translations
///   `VICTORY_METAL_INDIRECT_INTERVAL` already moved are left to it.
/// - `classes` (`VICTORY_METAL_SKIP_EMPTY_INDIRECT=1` on a serial encoder
///   headed by a classified indirect chain,
///   [`super::metal_indirect_classes::SkipEmptyIndirect`]): the same serial
///   rule for the chain's class dispatches, mostly empty grids, so each class
///   stops paying its own translation hop. A ray-resolve encoder with `rt`
///   on keeps the ray-resolve rule.
///
/// An encoder with a rolling site (`rolling_site`,
/// [`DispatchGrid::IndirectSite`]) takes no rule, the general one either:
/// its translations already go to their sites (W12-157 Astra P1).
///
/// `ray_resolve` is asked only for a serial encoder with `rt` on.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_xlate_batch_rule(
    markers: bool,
    concurrent: bool,
    general: IndirectXlateBatch,
    rt: IndirectXlateBatch,
    interval_early: bool,
    rolling_site: bool,
    classes: bool,
    ray_resolve: impl FnOnce() -> bool,
) -> Option<(IndirectXlateBatch, bool)> {
    if rolling_site {
        return None;
    }
    if markers {
        return (general != IndirectXlateBatch::Off).then_some((general, false));
    }
    if concurrent || interval_early {
        return None;
    }
    if rt != IndirectXlateBatch::Off && ray_resolve() {
        return Some((rt, true));
    }
    classes.then_some((IndirectXlateBatch::On, false))
}

/// `VICTORY_METAL_RT_RESOLVE_EXACT` (`1`, `shadow`; default off), on top of
/// `VICTORY_METAL_RT_XLATE_BATCH`: the write set of a `CS_RaytracingResolve`
/// dispatch whose store operands do not name their buffers
/// (`compute_indirect_writes`) comes from the exact hazard collector
/// (`metal_ccs_hazards::collect`), which lists every buffer range the
/// dispatch reaches by Metal and by title address and is unknown for
/// anything it cannot name. On a Series X frame ~460 of ~630 resolve
/// dispatches end a translation batch this way (`xlate_split_unknown`).
/// `shadow` collects and counts (`[vm-rt-opt]`) without using the list.
/// Either value keeps the static access facts of resolve programs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RtResolveExact {
    #[default]
    Off,
    Shadow,
    On,
}

impl RtResolveExact {
    pub(super) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("1") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    #[cfg(windows)]
    pub(crate) fn get() -> Self {
        static MODE: std::sync::OnceLock<RtResolveExact> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let mode = Self::parse(std::env::var("VICTORY_METAL_RT_RESOLVE_EXACT").ok().as_deref());
            if mode != Self::Off {
                tracing::info!(?mode, "[vm-rt-opt] ray-resolve write sets from the exact hazard collector (VICTORY_METAL_RT_RESOLVE_EXACT)");
            }
            mode
        })
    }
}

/// Whether recording keeps a compute program's static access facts
/// (`metal_ccs_summary`): every program's for the particle planner, a
/// ray-resolve program's for [`RtResolveExact`]. `ray_resolve` is asked
/// only in that case.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn access_summaries_wanted(particle: bool, rt_exact: RtResolveExact, ray_resolve: impl FnOnce() -> bool) -> bool {
    particle || (rt_exact != RtResolveExact::Off && ray_resolve())
}

/// Where a dispatch whose store operands are unknown takes its write set
/// from ([`resolve_write_set`], [`write_list`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WriteList {
    /// Nowhere: it stays unknown.
    Off,
    /// A ray-resolve batch ([`RtResolveExact`]): the collector, for
    /// ray-resolve dispatches.
    Ray(RtResolveExact),
    /// `VICTORY_METAL_INDIRECT_BATCH_RESCUED` in an `INDIRECT_BATCH_V2`
    /// encoder with a live rescuer: the collector, for any dispatch, in the
    /// lever's mode.
    Rescued(RescuedMode),
}

/// `VICTORY_METAL_INDIRECT_BATCH_RESCUED` set (`1`, `shadow`; unset or any
/// other value is `None`, [`RescuedMode::parse`]). Its own type, so the
/// lever is never mistaken for [`RtResolveExact`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RescuedMode {
    /// Collected and counted; the write set stays unknown.
    Shadow,
    On,
}

impl RescuedMode {
    pub(super) fn parse(value: Option<&str>) -> Option<Self> {
        match value.map(str::trim) {
            Some("1") => Some(Self::On),
            Some("shadow") => Some(Self::Shadow),
            _ => None,
        }
    }
}

impl WriteList {
    /// The collector's list replaces an unknown write set.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(super) fn applies(self) -> bool {
        matches!(self, Self::Ray(RtResolveExact::On) | Self::Rescued(RescuedMode::On))
    }
}

/// The write list of one compute encoder's batch: the ray-resolve rule's
/// (`ray`) as before; else, for an `INDIRECT_BATCH_V2` encoder (`batch_v2`,
/// never one ordered by markers, concurrent or early) with
/// `VICTORY_METAL_INDIRECT_BATCH_RESCUED` (`rescued`) set, the collector's
/// when a rescuer is live (`rescuer_live`, asked only then); else none.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn write_list(
    ray: bool, rt_exact: RtResolveExact, batch_v2: bool, rescued: Option<RescuedMode>, rescuer_live: impl FnOnce() -> bool,
) -> WriteList {
    match rescued {
        _ if ray => WriteList::Ray(rt_exact),
        Some(mode) if batch_v2 && rescuer_live() => WriteList::Rescued(mode),
        _ => WriteList::Off,
    }
}

/// One dispatch's write set for [`compute_indirect_batches`]: its store
/// operands' (`stores`), else the exact collector's (`exact`, `None` while
/// it cannot list them) under `list`: for a ray-resolve dispatch with
/// [`WriteList::Ray`] (`ray_resolve` asked only with the switch on or
/// `shadow` and `stores` unknown), for any dispatch with
/// [`WriteList::Rescued`]. `shadow` asks it and keeps `None`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn resolve_write_set(
    stores: Option<Vec<IndirectMemoryRange>>,
    list: WriteList,
    ray_resolve: impl FnOnce() -> bool,
    exact: impl FnOnce() -> Option<Vec<IndirectMemoryRange>>,
) -> Option<Vec<IndirectMemoryRange>> {
    let apply = match list {
        _ if stores.is_some() => return stores,
        WriteList::Off | WriteList::Ray(RtResolveExact::Off) => return stores,
        WriteList::Ray(mode) if ray_resolve() => mode == RtResolveExact::On,
        WriteList::Ray(_) => return stores,
        WriteList::Rescued(mode) => mode == RescuedMode::On,
    };
    let writes = exact();
    if apply { writes } else { None }
}

/// [`resolve_write_set`], and whether the set is the collector's list
/// ([`ComputeBatchAccess::exact`]): asked for unknown store operands under
/// a `list` that [`WriteList::applies`], and listed. A dispatch that ends
/// its batch whatever it stores (`cuts`: a helper, or arguments not named)
/// asks nothing and keeps its store operands.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn batch_writes(
    stores: Option<Vec<IndirectMemoryRange>>,
    list: WriteList,
    cuts: bool,
    ray_resolve: impl FnOnce() -> bool,
    exact: impl FnOnce() -> Option<Vec<IndirectMemoryRange>>,
) -> (Option<Vec<IndirectMemoryRange>>, bool) {
    if cuts {
        return (stores, false);
    }
    let unknown = stores.is_none();
    let writes = resolve_write_set(stores, list, ray_resolve, exact);
    let listed = unknown && list.applies() && writes.is_some();
    (writes, listed)
}

/// A dispatch's store-operand write set under the `classes` rule
/// ([`compute_xlate_batch_rule`], `prove`): kept only when every range's
/// Metal address is the sole GPU name of its title bytes (`sole_gpu_name`),
/// else unknown (`None`, the batch ends there). Two writable views of one
/// section can be disjoint under both names, so
/// [`IndirectMemoryRange::overlaps`] alone does not clear them (Astra P1).
/// An empty set (texture-only stores) stays empty.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn prove_store_backing(
    stores: Option<Vec<IndirectMemoryRange>>,
    prove: bool,
    mut sole_gpu_name: impl FnMut(GpuRange, GpuRange) -> bool,
) -> Option<Vec<IndirectMemoryRange>> {
    if !prove {
        return stores;
    }
    stores.filter(|stores| stores.iter().all(|write| write.title.is_some_and(|title| sole_gpu_name(write.gpu, title))))
}

/// A dispatch's argument reads and possible buffer writes. A missing write
/// set is an unknown writer. Boundaries include explicit title barriers and
/// helper work whose effects are not described by these sets.
#[derive(Default)]
pub(super) struct ComputeBatchAccess {
    pub(super) args: Option<Vec<IndirectMemoryRange>>,
    pub(super) writes: Option<Vec<IndirectMemoryRange>>,
    /// `writes` is the exact collector's list ([`WriteList::applies`]): a
    /// write set the legacy rule did not have, which ended the batch.
    pub(super) exact: bool,
    /// Some range of `writes` is not proven the sole GPU name of its bytes
    /// (asked only under a [`WriteList`] that applies). Such a writer may store
    /// bytes a later dispatch reads under other names. It never shares a
    /// batch hoist with an `exact` member: the legacy rule would have ended
    /// the batch at that member, so no translation crossed both.
    pub(super) unproven_backing: bool,
    pub(super) boundary_before: bool,
    pub(super) boundary_after: bool,
}

#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct ComputeBatchStats {
    pub(super) merged: u64,
    pub(super) split_boundary: u64,
    pub(super) split_unknown: u64,
    pub(super) split_writer: u64,
    pub(super) shadow_conflicts: u64,
}

/// For each dispatch `n`, the start index of the batch `n` belongs to under the
/// legacy planner (where every `exact` resolve is treated as an unknown writer).
/// Dispatches not hoisted in the legacy plan map to `n` (they cross nothing).
fn legacy_hoist_starts(accesses: &[ComputeBatchAccess]) -> Vec<usize> {
    let mut starts: Vec<usize> = (0..accesses.len()).collect();
    let mut open = None;
    let mut last = 0;
    let mut count = 0u64;
    let mut writes: Vec<IndirectMemoryRange> = Vec::new();
    let close = |open: &mut Option<usize>, count: &mut u64, last: usize, writes: &mut Vec<_>, starts: &mut [usize]| {
        if let Some(first) = open.take() && *count > 1 {
            for slot in &mut starts[first..=last] {
                *slot = first;
            }
        }
        *count = 0;
        writes.clear();
    };
    for (n, access) in accesses.iter().enumerate() {
        if access.boundary_before && open.is_some() {
            close(&mut open, &mut count, last, &mut writes, &mut starts);
        }
        if let Some(args) = &access.args {
            if open.is_some() && args.iter().any(|&arg| writes.iter().any(|&write| arg.overlaps(write))) {
                close(&mut open, &mut count, last, &mut writes, &mut starts);
            }
            open.get_or_insert(n);
            last = n;
            count += 1;
        }
        if open.is_some() {
            match &access.writes {
                Some(ranges) if !access.boundary_after && !access.exact => {
                    writes.extend_from_slice(ranges);
                }
                _ => {
                    close(&mut open, &mut count, last, &mut writes, &mut starts);
                }
            }
        }
    }
    close(&mut open, &mut count, last, &mut writes, &mut starts);
    starts
}

/// The batches of [`compute_indirect_batches`] over `grids` whose head is an
/// `Indirect` dispatch: its `Translate` step runs the batch, and the later
/// `Indirect` members go `Direct` behind it. A head translated at an
/// interval site (`IndirectEarly`, `IndirectSite`) has no such step, so its
/// batch would leave its members' arena records unwritten; it is dropped.
pub(super) fn translated_batches(
    grids: &[DispatchGrid], groups: Vec<std::ops::Range<usize>>,
) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    groups.into_iter().filter(|range| grids[range.start] == DispatchGrid::Indirect)
}

/// The translations a batch over `range` saves: its indirect members past the first.
pub(super) fn batch_merges(accesses: &[ComputeBatchAccess], range: std::ops::Range<usize>) -> u64 {
    accesses[range].iter().filter(|a| a.args.is_some()).count().saturating_sub(1) as u64
}

/// `VICTORY_METAL_XLATE_ROLLING_SITES=shadow`: what the rolling plan saves
/// against the encoder's own (`base`): translation steps and barriers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RollingSavings {
    pub(super) sites: u64,
    pub(super) barriers: u64,
}

pub(super) fn rolling_savings(base: &[ComputeStep], rolled: &[ComputeStep]) -> RollingSavings {
    let count = |plan: &[ComputeStep], f: fn(&ComputeStep) -> bool| plan.iter().filter(|step| f(step)).count() as u64;
    let site = |step: &ComputeStep| matches!(step, ComputeStep::Translate(_) | ComputeStep::TranslateSite { .. });
    let barrier = |step: &ComputeStep| *step == ComputeStep::Barrier;
    RollingSavings {
        sites: count(base, site).saturating_sub(count(rolled, site)),
        barriers: count(base, barrier).saturating_sub(count(rolled, barrier)),
    }
}

/// Each returned range contains two or more indirect translations that
/// read the same memory as at their original positions. All title dispatches
/// retain their order; the range ends at the last indirect consumer.
pub(super) fn compute_indirect_batches(
    accesses: &[ComputeBatchAccess],
) -> (Vec<std::ops::Range<usize>>, ComputeBatchStats) {
    let legacy_starts = accesses.iter().any(|a| a.exact).then(|| legacy_hoist_starts(accesses));
    let mut batches = Vec::new();
    let mut stats = ComputeBatchStats::default();
    let mut open = None;
    let mut last = 0;
    let mut count = 0;
    let mut writes: Vec<IndirectMemoryRange> = Vec::new();
    // The open batch has an `exact` member / a writer of unproven backing.
    let mut mix = (false, false);
    let close = |open: &mut Option<usize>, count: &mut u64, last: usize, batches: &mut Vec<_>, writes: &mut Vec<_>, mix: &mut (bool, bool)| {
        if let Some(first) = open.take() && *count > 1 {
            batches.push(first..last + 1);
        }
        *count = 0;
        writes.clear();
        *mix = (false, false);
    };
    for (n, access) in accesses.iter().enumerate() {
        if access.boundary_before && open.is_some() {
            stats.split_boundary += 1;
            close(&mut open, &mut count, last, &mut batches, &mut writes, &mut mix);
        }
        // Never mix an exact member and a writer of unproven backing in the
        // same batch: close the prior batch *before* admitting `access` so
        // an unproven writer starts the next batch with its writes intact.
        if open.is_some() && ((access.exact && mix.1) || (access.unproven_backing && mix.0)) {
            stats.split_unknown += 1;
            close(&mut open, &mut count, last, &mut batches, &mut writes, &mut mix);
        }
        if let Some(args) = &access.args {
            if let Some(first) = open {
                if args.iter().any(|&arg| writes.iter().any(|&write| arg.overlaps(write))) {
                    stats.split_writer += 1;
                    close(&mut open, &mut count, last, &mut batches, &mut writes, &mut mix);
                } else if legacy_starts.as_ref().is_some_and(|starts| {
                    (first.min(starts[n])..first.max(starts[n])).any(|w| accesses[w].unproven_backing)
                }) {
                    // Reject any hoist whose read point moves across an unproven
                    // writer in either direction relative to the legacy plan
                    // (earlier or later batch head, e.g. E, A, B, R or
                    // E, A, U, Q, F, G, H, V, W, R).
                    stats.split_unknown += 1;
                    close(&mut open, &mut count, last, &mut batches, &mut writes, &mut mix);
                }
            }
            open.get_or_insert(n);
            last = n;
            count += 1;
        }
        if open.is_some() {
            match &access.writes {
                Some(ranges) if !access.boundary_after && !(access.exact && access.unproven_backing) => {
                    writes.extend_from_slice(ranges);
                    mix.0 |= access.exact;
                    mix.1 |= access.unproven_backing;
                }
                _ => {
                    if access.boundary_after {
                        stats.split_boundary += 1;
                    } else {
                        stats.split_unknown += 1;
                    }
                    close(&mut open, &mut count, last, &mut batches, &mut writes, &mut mix);
                }
            }
        }
    }
    close(&mut open, &mut count, last, &mut batches, &mut writes, &mut mix);
    // Check the actual hoist interval of every planned translation. A
    // rejected range uses the original individual translations.
    batches.retain(|range| {
        let whole = &accesses[range.clone()];
        if whole.iter().any(|a| a.exact) && whole.iter().any(|a| a.unproven_backing) {
            stats.shadow_conflicts += 1;
            return false;
        }
        for n in range.clone().skip(1) {
            let Some(args) = &accesses[n].args else { continue };
            let crossed = &accesses[range.start..n];
            if crossed.iter().any(|a| {
                a.boundary_after || a.writes.as_ref().is_none_or(|writes| {
                    args.iter().any(|&arg| writes.iter().any(|&write| arg.overlaps(write)))
                })
            }) || accesses[range.start + 1..=n].iter().any(|a| a.boundary_before)
                || legacy_starts.as_ref().is_some_and(|starts| {
                    (range.start.min(starts[n])..range.start.max(starts[n])).any(|w| accesses[w].unproven_backing)
                })
            {
                stats.shadow_conflicts += 1;
                return false;
            }
        }
        stats.merged += batch_merges(accesses, range.clone());
        true
    });
    (batches, stats)
}

/// Tracks CPU-known buffer-UAV GPU byte ranges written by earlier draws in
/// the current open render pass (or hoisted segment) and tests whether an
/// indirect draw's argument or count buffer overlaps any of them.
#[derive(Default, Debug)]
pub(super) struct IndirectOverlapGuard {
    uav_ranges: Vec<GpuRange>,
}

impl IndirectOverlapGuard {
    pub(super) fn clear(&mut self) {
        self.uav_ranges.clear();
    }

    pub(super) fn record_uav(&mut self, range: GpuRange) {
        self.uav_ranges.push(range);
    }

    pub(super) fn ranges(&self) -> &[GpuRange] {
        &self.uav_ranges
    }

    pub(super) fn overlaps_indirect(&self, args: Option<GpuRange>, count: Option<GpuRange>) -> bool {
        let hits = |target: Option<GpuRange>| {
            target.is_some_and(|range| self.uav_ranges.iter().any(|&uav| uav.overlaps(range)))
        };
        hits(args) || hits(count)
    }
}

/// Outcome of pushing a draw into [`RenderBatch`] under [`IndirectWriterExact`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RenderPush {
    /// Joined the current render pass. `sync_saved` is true when the legacy
    /// writer rule would have cut here and the sync rule avoided the cut.
    Joined { sync_saved: bool },
    /// Cut because attachments differ.
    Attachments,
    /// Cut because an earlier writer in this pass precedes an indirect read.
    /// `overlap_fallback` is true when the sync rule was active but the
    /// overlap guard forced a safety cut.
    /// `shadow_would_save` is true in `shadow` mode when the sync rule would
    /// have avoided this cut (no overlap, title barriers on, no in-pass barrier).
    WriterTranslate { overlap_fallback: bool, shadow_would_save: bool },
}

#[derive(Default)]
pub(super) struct RenderBatch {
    writes_indirect_args: bool,
    /// True if an in-pass `UavBarrier` was absorbed after a writer draw (e.g.
    /// `ENCODE_LEAN` barrier-joining, `L2-CHECKS.md:189`). Across an in-pass
    /// barrier the sync rule no longer applies.
    crossed_in_pass_barrier: bool,
}

impl RenderBatch {
    /// Pre-pass translation and native indirect argument fetches both stay
    /// after a possible producer. The render barrier orders shader accesses.
    pub(super) fn push(&mut self, same_attachments: bool, reads_indirect_args: bool, writes_indirect_args: bool) -> bool {
        if !same_attachments || (self.writes_indirect_args && reads_indirect_args) {
            return false;
        }
        self.writes_indirect_args |= writes_indirect_args;
        true
    }

    /// Record that an in-pass `UavBarrier` occurred inside this open pass.
    /// If any writer draw already ran before the barrier, later indirect draws
    /// in this same pass revert to the legacy writer cut (`L2-CHECKS.md:189`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn note_in_pass_barrier(&mut self) {
        if self.writes_indirect_args {
            self.crossed_in_pass_barrier = true;
        }
    }

    /// Push a draw under `VICTORY_METAL_INDIRECT_WRITER_EXACT`.
    /// `overlaps` is only evaluated when `reads_indirect_args`.
    pub(super) fn push_with_policy(
        &mut self,
        same_attachments: bool,
        reads_indirect_args: bool,
        writes_indirect_args: bool,
        mode: IndirectWriterExact,
        mut overlaps: impl FnMut() -> bool,
    ) -> RenderPush {
        if !same_attachments {
            return RenderPush::Attachments;
        }
        let legacy_cut = self.writes_indirect_args && reads_indirect_args;
        let overlap = if reads_indirect_args { overlaps() } else { false };
        let sync_eligible = !self.crossed_in_pass_barrier;
        match mode {
            IndirectWriterExact::Shadow => {
                if legacy_cut {
                    return RenderPush::WriterTranslate {
                        overlap_fallback: overlap,
                        shadow_would_save: sync_eligible && !overlap,
                    };
                }
                self.writes_indirect_args |= writes_indirect_args;
                RenderPush::Joined { sync_saved: false }
            }
            IndirectWriterExact::On => {
                if (legacy_cut && (!sync_eligible || overlap)) || overlap {
                    return RenderPush::WriterTranslate {
                        overlap_fallback: sync_eligible && overlap,
                        shadow_would_save: false,
                    };
                }
                self.writes_indirect_args |= writes_indirect_args;
                RenderPush::Joined { sync_saved: legacy_cut && sync_eligible }
            }
        }
    }
}

/// How one dispatch of a compute run executes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DispatchGrid {
    Direct,
    /// Its arguments were translated (`IndirectTranslator::prepare`).
    Indirect,
    /// As `Indirect`, and no earlier dispatch of its title barrier interval
    /// can store to its argument or count bytes: its translation may move to
    /// the start of the interval ([`IndirectInterval`]).
    IndirectEarly,
    /// As `Indirect` (translated right before it, fenced on both sides), and
    /// its translation opens a site the later `IndirectEarly` dispatches of
    /// its interval join ([`XlateRollingSites`]).
    IndirectSite,
    /// Its arguments could not be translated: it does not run.
    Dropped,
    Barrier,
    SkinFill(usize),
    /// A guest value write (`VICTORY_METAL_WRITE_BUFFER_IN_CS`) or blit
    /// buffer copy (`VICTORY_METAL_COPY_BUFFER_IN_CS`) at this op index kept
    /// in the encoder.
    WriteBuffer(usize),
}

/// `VICTORY_METAL_INDIRECT_INTERVAL`: where a title compute encoder
/// translates the arguments of its indirect dispatches.
/// - `Off` (unset or `0`, the base): each right before its dispatch, so a
///   serial encoder runs one translation dispatch per indirect dispatch and a
///   concurrent one fences each with `Barrier, Translate, Barrier`.
/// - `Shadow` (`shadow`): as `Off`, and counts what `On` would move.
/// - `On` (`1`): the translations of the indirect dispatches of one title
///   barrier interval (between the title's UAV barriers and skin fills) go
///   together at the interval's start, as one site
///   (`IndirectTranslator::append_site`, batched when it can); then the
///   interval's dispatches run with no fence of ours. D3D12 orders an
///   argument writer before `ExecuteIndirect` by a barrier, which ends the
///   interval; the overlap guard keeps a dispatch in place when an earlier
///   dispatch of its interval binds a buffer UAV over its argument or count
///   bytes, or binds what the guard cannot list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndirectInterval {
    Off,
    Shadow,
    On,
}

impl IndirectInterval {
    pub(super) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("1") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    #[cfg(windows)]
    pub(super) fn get() -> Self {
        static MODE: std::sync::OnceLock<IndirectInterval> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let mode = Self::parse(std::env::var("VICTORY_METAL_INDIRECT_INTERVAL").ok().as_deref());
            if mode != Self::Off {
                tracing::info!(?mode, "Metal indirect dispatch translation by title barrier interval");
            }
            mode
        })
    }
}

/// `VICTORY_METAL_XLATE_ROLLING_SITES` (W12-157; `1`, `shadow`; off by
/// default), on top of [`IndirectInterval`] (or the forced hoist of a
/// hazard-ordered encoder): where the interval's site closes.
///
/// Without it, a translation the guard keeps in place closes the
/// interval's site, and every later indirect dispatch of the interval pays
/// its own `Barrier, Translate, Barrier`, even one the guard would clear.
/// The `4e7bba07` particle encoder runs ~270 indirect dispatches a heavy
/// frame this way, most of them empty grids.
///
/// With `1`, the translation kept in place opens a site of its own
/// ([`DispatchGrid::IndirectSite`]): it stays right before its dispatch,
/// fenced as before, and the guard starts over from that dispatch. A
/// later translation joins the site when no dispatch from the site's own
/// onward writes its argument or count bytes, by the guard that hoists to
/// the interval's start. The fence before the site orders every earlier
/// dispatch of the encoder before every translation of the site, so what
/// the guard no longer checks (the dispatches before the site) is ordered
/// by that barrier. Every title dispatch keeps its place and its hazard
/// barriers; only translations move, and never past a dispatch that may
/// write what they read. Proof: `scripts/formal/xlate_rolling_sites.py`.
///
/// Sites open only on a forced guard that meets a store through another
/// mapping of the arguments' section (`metal_ccs_hazards::hoist_sees_aliases`):
/// never on a plain `VICTORY_METAL_INDIRECT_INTERVAL` encoder. An encoder
/// with a site takes no translation batch rule ([`compute_xlate_batch_rule`]).
///
/// `shadow` keeps the live plan and counts, with the frame profile on,
/// the barriers and translation steps `1`'s plan has fewer than the live
/// one (`xlate_rolling_saved_barriers`, `xlate_rolling_saved_sites`,
/// [`rolling_savings`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum XlateRollingSites {
    #[default]
    Off,
    Shadow,
    On,
}

impl XlateRollingSites {
    pub(super) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("1") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    #[cfg(windows)]
    pub(super) fn get() -> Self {
        static MODE: std::sync::OnceLock<XlateRollingSites> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let value = std::env::var("VICTORY_METAL_XLATE_ROLLING_SITES").ok();
            let mode = Self::parse(value.as_deref());
            if mode == Self::Off && value.as_deref().map(str::trim).is_some_and(|v| !matches!(v, "" | "0")) {
                tracing::warn!(value = ?value, "VICTORY_METAL_XLATE_ROLLING_SITES not recognized (0, 1, shadow): off");
            }
            if mode != Self::Off {
                tracing::info!(?mode, "Metal indirect translations kept in place open their own site (VICTORY_METAL_XLATE_ROLLING_SITES)");
            }
            mode
        })
    }
}

/// Where one indirect dispatch's translation goes within its title barrier
/// interval ([`IntervalSites::place`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SitePlace {
    /// Joins the open site ([`DispatchGrid::IndirectEarly`]).
    Early,
    /// Right before its dispatch ([`DispatchGrid::Indirect`]).
    InPlace,
    /// Right before its dispatch, opening a site there
    /// ([`DispatchGrid::IndirectSite`]): the caller's guard starts over
    /// from this dispatch.
    Restart,
}

/// The site state of one title barrier interval in `mark_interval_early`:
/// the base rule, or with `rolling` [`XlateRollingSites`].
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct IntervalSites {
    rolling: bool,
    open: bool,
    closed: bool,
}

impl IntervalSites {
    pub(super) fn new(rolling: bool) -> Self {
        Self { rolling, ..Self::default() }
    }

    /// A title barrier or a helper ended the interval.
    pub(super) fn clear(&mut self) {
        *self = Self::new(self.rolling);
    }

    /// Whether a site is open (the next `Early` adds no site).
    pub(super) fn open(&self) -> bool {
        self.open
    }

    /// The next indirect dispatch of the interval, whose translation the
    /// guard clears (`hoistable`) of every dispatch since the site (or the
    /// interval's start).
    pub(super) fn place(&mut self, hoistable: bool) -> SitePlace {
        if hoistable && !self.closed {
            self.open = true;
            return SitePlace::Early;
        }
        if self.rolling {
            (self.open, self.closed) = (true, false);
            return SitePlace::Restart;
        }
        // A site covers consecutive dispatches: one in place after it
        // keeps every later translation of the interval in place.
        self.closed = self.open;
        SitePlace::InPlace
    }
}

use super::metal_indirect_classes::IndirectClasses;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ConcurrentCs {
    Markers,
    EveryDispatch,
    /// The encoders `VICTORY_METAL_PARTICLE_CONCURRENT` takes
    /// ([`HazardScope`]): their interval translations hoisted
    /// ([`IndirectInterval::On`]) and their title dispatches ordered by exact
    /// data hazards (`metal_ccs_hazards::HazardWave`), keeping the title's
    /// barriers too.
    Hazards,
}

impl ConcurrentCs {
    /// Whether an encoder of `choice` hoists its interval translations by
    /// the exact guard (`metal_ccs_hazards::HoistGuard`) whatever the run's
    /// `VICTORY_METAL_INDIRECT_INTERVAL`: only one the hazard planner
    /// orders. Asked of the encoder's own choice, so a merged encoder that
    /// stays serial ([`SerialCs::WriteParts`]) keeps its translations at
    /// their dispatches even when its head alone would be [`Self::Hazards`].
    pub(super) fn hoists(choice: Result<Self, SerialCs>) -> bool {
        choice == Ok(Self::Hazards)
    }
}

/// The encoders `VICTORY_METAL_PARTICLE_CONCURRENT` orders by exact data
/// hazards, by first pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HazardScope {
    /// [`PARTICLE_HEAD`] alone (`1`, `shadow`).
    Particle,
    /// [`PARTICLE_HEAD`] and [`CULL_HEADS`] (`cull`, `shadow-cull`).
    Cull,
    /// Every multi-dispatch title compute encoder (`all`, `shadow-all`) but
    /// [`CONCURRENT_CS_HEADS`]: those keep [`ConcurrentCs::Markers`], the
    /// overlap they already win by default, which an unknown dispatch under
    /// hazards would give back.
    All,
}

impl HazardScope {
    /// Whether the encoder headed by `first_hash` is in the scope.
    pub(super) fn covers(self, first_hash: &str) -> bool {
        use super::metal_ccs_hazards::{RtResolveBatch, ccs_extended_enabled, ccs_hop_heads_enabled};
        // `VICTORY_METAL_RT_RESOLVE_BATCH=shadow` changes no live encoder
        // (W12-104b P1-3): only `1` takes its head live.
        let extended = ccs_extended_enabled() || RtResolveBatch::get() == RtResolveBatch::On;
        self.covers_with(first_hash, extended, ccs_hop_heads_enabled(), Top15::get() == Top15::On)
    }

    /// [`Self::covers_in`]; `top15` (`VICTORY_METAL_CS_TOP15_CONCURRENT=1`)
    /// adds [`TOP15_HEADS`] to the particle and cull scopes.
    fn covers_with(self, first_hash: &str, extended: bool, hop: bool, top15: bool) -> bool {
        self.covers_in(first_hash, extended, hop)
            || (top15 && matches!(self, Self::Particle | Self::Cull) && is_top15_head(first_hash))
    }

    /// [`Self::covers`]; `extended` (`VICTORY_METAL_CCS_EXTENDED`, E1, or
    /// `VICTORY_METAL_RT_RESOLVE_BATCH=1`, or its `shadow` on the shadow
    /// planner) adds [`EXTENDED_HEADS`], `hop` (`VICTORY_METAL_CCS_HOP_HEADS`)
    /// adds [`HOP_HEADS`].
    fn covers_in(self, first_hash: &str, extended: bool, hop: bool) -> bool {
        let named = |head: &str| head.eq_ignore_ascii_case(first_hash);
        match self {
            Self::Particle | Self::Cull if extended && EXTENDED_HEADS.into_iter().any(named) => true,
            Self::Particle | Self::Cull if hop && HOP_HEADS.into_iter().any(named) => true,
            Self::Particle => named(PARTICLE_HEAD),
            Self::Cull => named(PARTICLE_HEAD) || CULL_HEADS.into_iter().any(|head| named(head)),
            Self::All => !CONCURRENT_CS_HEADS.into_iter().any(|head| named(head)),
        }
    }
}

/// E1 of `VICTORY_METAL_CCS_EXTENDED`: the prescalarize-light-mask encoder
/// (W12-60: ~4.0 ms a frame, 184 serial hops), serial by default.
const EXTENDED_HEADS: [&str; 1] = ["11eeb27c2d15980d"];

/// The encoder `VICTORY_METAL_RT_RESOLVE_BATCH` takes (W12-90: the heaviest
/// Series X native RT compute encoder, ~540 serial native dispatches).
pub(super) const RT_RESOLVE_BATCH_HEAD: &str = EXTENDED_HEADS[0];

/// `VICTORY_METAL_CCS_HOP_HEADS` (W12-125): serial title compute encoders
/// whose GPU time on Series X native RT is mostly the hop between
/// dependent-looking dispatches (W12.1 `sxw121_gp_rt`, 300 3D frames):
/// - `b7de1a80` local-light inscattering: 176 title dispatches and 18
///   helpers a frame at 12.3 us each, 2.18 ms (Series S: 16 at 85 us);
/// - `969c1cef`: 274 title dispatches a frame at 3.3 us each, 0.91 ms.
///
/// Neither is in any other scope, nor in [`CONCURRENT_CS_HEADS`]: the
/// hazard planner (`metal_ccs_hazards::HazardWave`) orders their dispatches
/// by exact data hazards as it does the particle and cull encoders'.
pub(super) const HOP_HEADS: [&str; 2] = ["b7de1a805fbbac3c", "969c1cef8b783b39"];

/// Whether the encoder headed by `first_hash` is one of [`HOP_HEADS`],
/// whose buffer writes must prove their backing
/// (`metal_ccs_hazards::DispatchAccess::require_sole_backing`).
pub(super) fn is_hop_head(first_hash: &str) -> bool {
    HOP_HEADS.into_iter().any(|head| head.eq_ignore_ascii_case(first_hash))
}

/// `VICTORY_METAL_CS_TOP15_CONCURRENT` (W12-144): serial title compute
/// encoders of the U3 Series S top 15 whose dispatches the shader code shows
/// as independent instances (`shaders.rpf` disassembly):
/// - `970c4fbb` `ped_standard_head_cs` (`BlendshapeTranslationsHSSGraphOutputExtract`,
///   then the per-head stretch and normal passes): buffer loads and plain
///   stores only, no LDS, no texture; 51 dispatches a frame, 1.13 ms;
/// - `d3e5b737` `tiled_lighting:CS_ClusterLightsWorldSpace`: buffer loads and
///   format stores only; 19 dispatches a frame, 0.94 ms.
///
/// The hazard planner orders them as it does the hop heads, under the same
/// sole-backing rule ([`sole_backing_head`]). Left out: `4e65e428` and
/// `914e8614` (every class writes one texture: R1 orders them all),
/// `91b10a73` and `1f32b230` (cull heads already), `0e45e59e` (concurrent by
/// markers already), `88994c34` (mip chains: texture reads after texture
/// writes). Z3 twin: `formal/w12-144-top15-cs` on devbox.
pub(super) const TOP15_HEADS: [&str; 2] = ["970c4fbb3b017c0e", "d3e5b737ea7cc150"];

/// Whether the encoder headed by `first_hash` is one of [`TOP15_HEADS`].
pub(super) fn is_top15_head(first_hash: &str) -> bool {
    TOP15_HEADS.into_iter().any(|head| head.eq_ignore_ascii_case(first_hash))
}

/// `VICTORY_METAL_CS_TOP15_CONCURRENT` (W12-144; any other value is `Off`
/// and logs a warning):
/// - `Off` (unset, blank, `0`): every decision as before.
/// - `Shadow` (`shadow`): every encoder as `Off`; the shadow planner counts
///   what `1` would do for [`TOP15_HEADS`] (`ccs_hazard_*`,
///   `[vm-ccs-hazards] heads`), so a run shows each head's barrier ratio
///   before it goes live.
/// - `On` (`1`): [`TOP15_HEADS`] join the particle and cull scopes
///   ([`HazardScope::covers`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Top15 {
    Off,
    Shadow,
    On,
}

impl Top15 {
    fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("1") => Self::On,
            Some("shadow") => Self::Shadow,
            _ => Self::Off,
        }
    }

    /// Whether `value` is set to something [`Self::parse`] does not know.
    fn unrecognized(value: Option<&str>) -> bool {
        value.map(str::trim).is_some_and(|v| !matches!(v, "" | "0")) && Self::parse(value) == Self::Off
    }

    pub(crate) fn get() -> Self {
        static MODE: std::sync::OnceLock<Top15> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let value = std::env::var("VICTORY_METAL_CS_TOP15_CONCURRENT").ok();
            if Self::unrecognized(value.as_deref()) {
                tracing::warn!(value = ?value, "VICTORY_METAL_CS_TOP15_CONCURRENT not recognized (0, 1, shadow): off");
            }
            let mode = Self::parse(value.as_deref());
            if mode != Self::Off {
                tracing::info!(?mode, heads = ?TOP15_HEADS, "Metal compute hazards: top-15 heads (VICTORY_METAL_CS_TOP15_CONCURRENT)");
            }
            mode
        })
    }
}

/// Whether the planner and hoist guard of the encoder headed by `first_hash`
/// take a buffer store or atomic only through a sole GPU name of its bytes
/// (`metal_ccs_hazards::DispatchAccess::require_sole_backing`): the hop
/// heads, and the top-15 heads where `VICTORY_METAL_CS_TOP15_CONCURRENT`
/// takes them. `dry`: the shadow planner asks, which `shadow` takes them
/// for as `1` does; the live planner and hoist guard follow `1` alone, so
/// `shadow` never changes a live barrier or hoist (an encoder
/// `VICTORY_METAL_PARTICLE_CONCURRENT=all` orders by hazards plans as
/// without the switch).
pub(super) fn sole_backing_head(first_hash: &str, dry: bool) -> bool {
    sole_backing_head_in(first_hash, top15_backing(Top15::get(), dry))
}

/// Whether [`sole_backing_head`] takes the top-15 heads with the switch at
/// `mode`, for the shadow planner (`dry`) or the live one.
fn top15_backing(mode: Top15, dry: bool) -> bool {
    match mode {
        Top15::On => true,
        Top15::Shadow => dry,
        Top15::Off => false,
    }
}

/// [`sole_backing_head`] with `top15` for the switch taking the top-15 heads.
fn sole_backing_head_in(first_hash: &str, top15: bool) -> bool {
    is_hop_head(first_hash) || (top15 && is_top15_head(first_hash))
}

/// The dispatches of a submission, by ordinal among its dispatches, that a
/// command list boundary separates from the dispatch before them. `ops`
/// tells for each submitted op whether it is a dispatch; `list_starts`
/// holds the op indices that open a later list of its execute, ascending.
/// With concurrent title compute the guest queue puts a UAV barrier between
/// two lists whose dispatches meet inside a run that may be concurrent
/// (`queue::join_lists`), so an encoder `1` orders by hazards gets one
/// there, while a shadow head's lists got none live: the dry wave clears
/// before each of these dispatches as at that barrier (W12-144 Astra P2).
/// Any op between counts, so the dry wave clears at least where `1` would
/// and never counts overlap across lists. Ordinals, not op indices: the
/// submission's plans rewrite and reorder ops, never dispatches.
pub(super) fn dispatches_after_list_start(ops: impl IntoIterator<Item = bool>, list_starts: &[usize]) -> Vec<usize> {
    let mut splits = Vec::new();
    if list_starts.is_empty() {
        return splits;
    }
    let (mut dispatches, mut boundary) = (0, false);
    for (at, dispatch) in ops.into_iter().enumerate() {
        boundary |= list_starts.binary_search(&at).is_ok();
        if dispatch {
            if boundary && dispatches > 0 {
                splits.push(dispatches);
            }
            (dispatches, boundary) = (dispatches + 1, false);
        }
    }
    splits
}

/// The dispatches of a pass whose first dispatch has ordinal `first` among
/// the submission's and that holds `len` of them, by index in the pass,
/// that a list boundary of `splits` ([`dispatches_after_list_start`])
/// separates from the pass's dispatch before them. Never its first: the
/// pass's dry wave and hoist interval open there anyway.
pub(super) fn pass_list_splits(splits: &[usize], first: usize, len: usize) -> Vec<usize> {
    let from = splits.partition_point(|&at| at <= first);
    let to = splits.partition_point(|&at| at < first + len);
    splits[from..to].iter().map(|&at| at - first).collect()
}

/// A shadow pass's `ops` with `barrier` before each dispatch (`is_dispatch`)
/// whose index among them is in `splits` (ascending, [`pass_list_splits`]):
/// the list boundaries where `1` gets the guest queue's UAV barrier. The
/// barrier is an op of the boundary, not a mark on the dispatch after it,
/// so the dry planner honours it as a title barrier: the plan fences there
/// even when the list's first dispatch is `Dropped` and emits no `Dispatch`
/// step, and the hoist guard (`mark_interval_early`) opens a new interval
/// there, so a write of the list before never keeps a translation of this
/// one from its list's start (W12-144c Astra P2, P4).
pub(super) fn with_list_barriers<'a, T>(ops: &[&'a T], is_dispatch: impl Fn(&T) -> bool, splits: &[usize], barrier: &'a T) -> Vec<&'a T> {
    let mut out = Vec::with_capacity(ops.len() + splits.len());
    let (mut n, mut splits) = (0, splits.iter().copied().peekable());
    for &op in ops {
        if is_dispatch(op) {
            if splits.next_if_eq(&n).is_some() {
                out.push(barrier);
            }
            n += 1;
        }
        out.push(op);
    }
    out
}

/// Whether the shadow planner splits its dry wave at command list
/// boundaries: only while a dry pass may run (`shadow`) and the guest queue
/// puts live UAV barriers between lists (`queue::execute_ops`;
/// `VICTORY_METAL_CONCURRENT_CS=3` and `0` put none, so `1` gets none there
/// either). Otherwise the submission lists no boundary at all.
pub(super) fn dry_list_splits_on(config: &ConcurrentCsConfig, shadow: bool) -> bool {
    shadow && config.list_boundary_barriers() && config.shadow_live().is_some()
}

/// Whether a guest value write between runs headed by `head_hash` and
/// `next_hash` keeps them in separate encoders because exactly one is a
/// top-15 head (`top15`: the switch taking them): an encoder that holds
/// top-15 dispatches is then always headed by one, so
/// [`sole_backing_head`] covers them.
fn splits_top15_head(head_hash: &str, next_hash: &str, top15: bool) -> bool {
    top15 && is_top15_head(head_hash) != is_top15_head(next_hash)
}

/// Whether a guest value write between runs headed by `head_hash` and
/// `next_hash` keeps them in separate encoders because exactly one is a hop
/// head (`hop`: `VICTORY_METAL_CCS_HOP_HEADS`): an encoder that holds hop
/// dispatches is then always headed by one, so
/// `metal_ccs_hazards::DispatchAccess::require_sole_backing` covers them.
fn splits_hop_head(head_hash: &str, next_hash: &str, hop: bool) -> bool {
    hop && is_hop_head(head_hash) != is_hop_head(next_hash)
}

/// `VICTORY_METAL_PARTICLE_CONCURRENT` (W6-A, DESIGN-WAVE6-TOP-HOGS §5;
/// W8-1): the encoders of a [`HazardScope`] run their dispatches
/// concurrently where no exact data hazard orders them.
/// - `Off` (`0`, `off`, `false`, or anything unrecognized, which logs a
///   warning): as before the lever.
/// - `Shadow` (`shadow`, `shadow-cull`, `shadow-all`): every encoder is
///   encoded as with `Off`; with the frame profile on, the hazard planner
///   runs over the plan `On` of the same scope would make and counts
///   `ccs_hazard_dispatches`, `_concurrent`, `_barriers` and `_unknown`.
/// - `On` (`1`, `cull`, `all`; unset or blank is `cull`, the default since
///   the Wave 8 Series S ABBA `wave8-1b-ss-clean-pack-abba`): the scope's
///   encoders are concurrent
///   ([`ConcurrentCs::Hazards`]) unless `VICTORY_METAL_CONCURRENT_CS` is `0`
///   or `2`, or `_SKIP` names them. `_ONLY` does not limit them.
///
/// Any value but `Off` also makes the record side keep each compute
/// program's static access facts (`metal_ccs_summary`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ParticleConcurrent {
    Off,
    Shadow(HazardScope),
    On(HazardScope),
}

impl ParticleConcurrent {
    pub(super) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            None | Some("") => Self::On(HazardScope::Cull),
            Some("0" | "off" | "false") => Self::Off,
            Some("1") => Self::On(HazardScope::Particle),
            Some("shadow") => Self::Shadow(HazardScope::Particle),
            Some("cull") => Self::On(HazardScope::Cull),
            Some("shadow-cull") => Self::Shadow(HazardScope::Cull),
            Some("all") => Self::On(HazardScope::All),
            Some("shadow-all") => Self::Shadow(HazardScope::All),
            _ => Self::Off,
        }
    }

    /// Whether `value` is set to something [`Self::parse`] does not know, so
    /// it fell back to `Off` (`0`, `off` and `false` are `Off` on purpose).
    fn unrecognized(value: Option<&str>) -> bool {
        value.map(str::trim).is_some_and(|v| !matches!(v, "0" | "off" | "false")) && Self::parse(value) == Self::Off
    }

    #[cfg(windows)]
    pub(crate) fn get() -> Self {
        static MODE: std::sync::OnceLock<ParticleConcurrent> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            let value = std::env::var("VICTORY_METAL_PARTICLE_CONCURRENT").ok();
            if Self::unrecognized(value.as_deref()) {
                tracing::warn!(value = ?value, "VICTORY_METAL_PARTICLE_CONCURRENT not recognized (0, 1, shadow, cull, \
                    shadow-cull, all, shadow-all; case-sensitive): off");
            }
            Self::parse(value.as_deref())
        })
    }
}

/// Whether recording keeps the static access facts the hazard planner reads.
#[cfg(windows)]
pub(crate) fn particle_concurrent_enabled() -> bool {
    ParticleConcurrent::get() != ParticleConcurrent::Off || IndirectClasses::get() != IndirectClasses::Off
}

/// The particle encoder (`GpuParticleUpdate`) by its first pipeline,
/// `CS_InitFrameCompute`: some 270 tiny indirect per-emitter dispatches a
/// heavy frame, run one after another.
pub(super) const PARTICLE_HEAD: &str = "4e7bba07ffbe5625";

/// The BatchCull and MeshletCull encoders by first pipeline (wave 8
/// profile, `447bfe2f`: GPU hogs #6, #7 and #10, ~4.5-4.9 ms together):
/// dozens of small dispatches in each, most indirect, ordered by
/// `VICTORY_METAL_PARTICLE_CONCURRENT=cull`.
pub(super) const CULL_HEADS: [&str; 3] = ["1f32b2302bce7ce4", "91b10a73e48b2192", "9146291b38ea9ce1"];

/// `VICTORY_METAL_CONCURRENT_CS`:
/// `1` (the default) encodes multi-dispatch title compute encoders as
/// concurrent, ordered by the title's UAV barriers and a barrier at each
/// command list boundary of one `ExecuteCommandLists` that a concurrent
/// encoder may span; `0` keeps every encoder serial, as before the lever.
/// `2` also fences every native dispatch (the
/// control). `3` is a diagnostic only, never a candidate for use: mode 1
/// without the list boundary barriers, so a run shows what they cost; a
/// title that relies on the boundary races in it.
/// `VICTORY_METAL_CONCURRENT_CS_ONLY` and `_SKIP` select encoders by the
/// first dispatch's pipeline hash; an `ONLY` that is set but names no hash
/// selects none, `all` selects every encoder (a diagnostic), and unset it is
/// [`CONCURRENT_CS_HEADS`].
#[derive(Debug)]
pub(super) struct ConcurrentCsConfig {
    mode: Option<ConcurrentCs>,
    list_boundary: bool,
    /// `None`: every encoder.
    only: Option<Vec<String>>,
    skip: Vec<String>,
    particle: ParticleConcurrent,
    /// `VICTORY_METAL_CONCURRENT_INDIRECT_CLASSES`: the classified indirect
    /// chains it takes are hazard-ordered as the particle scope's are.
    classes: IndirectClasses,
    /// `VICTORY_METAL_HOIST_WRITES_ONLY`: a merged encoder ordered by
    /// hazards takes single-dispatch parts ([`Self::part_joins`]).
    single_parts: bool,
    /// `VICTORY_METAL_RT_RESOLVE_BATCH=shadow` (W12-104b P1-3): the live
    /// chooser leaves [`RT_RESOLVE_BATCH_HEAD`] as without the switch; the
    /// shadow planner plans it as `1` would ([`Self::shadow_head`]).
    rt_shadow: bool,
    /// `VICTORY_METAL_CS_TOP15_CONCURRENT=shadow` (W12-144): the live chooser
    /// leaves [`TOP15_HEADS`] as without the switch; the shadow planner plans
    /// them as `1` would ([`Self::shadow_head`]).
    top15_shadow: bool,
}

/// The encoders concurrent title compute takes by default, by first
/// pipeline: the title records almost no UAV barrier between dependent
/// dispatches of one encoder, so the rest stay serial. With every encoder
/// concurrent its exposure chain (`avgLuminanceCompute`, head
/// `5e436c09d90ed218`: histogram clear, atomics, average) read its
/// reduction before it was written and the picture went white. These
/// carried ~85-90% of the GPU time that every encoder saved, in an in-run
/// A/B: the ML graph (`compute_graph_ops` `CS_ZeroOperation`,
/// `CS_FormulaOperation`) and the hair simulation
/// (`smh_pose_1:CS_PreSkinSimNodes`).
const CONCURRENT_CS_HEADS: [&str; 3] = ["6a04b371a8e26853", "0aa7934094794dbf", "0e45e59e93b736e4"];

/// Why [`ConcurrentCsConfig::select`] kept a title compute encoder serial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SerialCs {
    /// Concurrent title compute is off.
    Off,
    /// Fewer than two title dispatches.
    Single,
    /// `VICTORY_METAL_CONCURRENT_CS_ONLY` (by default [`CONCURRENT_CS_HEADS`])
    /// does not name the first pipeline.
    NotOnly,
    /// `VICTORY_METAL_CONCURRENT_CS_SKIP` names it.
    Skipped,
    /// The encoder took guest value writes, and a part of it between them
    /// would not be concurrent in the same mode as its own encoder
    /// ([`ConcurrentCsConfig::choose_across_writes_with`]).
    WriteParts,
}

impl ConcurrentCsConfig {
    fn parse(mode: Option<&str>, only: Option<&str>, skip: Option<&str>) -> Self {
        let hashes = |list: &str| -> Vec<String> {
            list.split(',').map(str::trim)
                .filter(|hash| !hash.is_empty()).map(str::to_ascii_lowercase).collect()
        };
        let (mode, list_boundary) = match mode {
            None | Some("1") => (Some(ConcurrentCs::Markers), true),
            Some("2") => (Some(ConcurrentCs::EveryDispatch), true),
            Some("3") => (Some(ConcurrentCs::Markers), false),
            _ => (None, false),
        };
        let only = match only.map(str::trim) {
            None => Some(CONCURRENT_CS_HEADS.map(String::from).to_vec()),
            Some(all) if all.eq_ignore_ascii_case("all") => None,
            Some(list) => Some(hashes(list)),
        };
        Self {
            mode, list_boundary, only, skip: skip.map(hashes).unwrap_or_default(),
            particle: ParticleConcurrent::Off, classes: IndirectClasses::Off, single_parts: false, rt_shadow: false,
            top15_shadow: false,
        }
    }

    #[cfg(test)]
    fn with_particle(self, value: Option<&str>) -> Self {
        Self { particle: ParticleConcurrent::parse(value), ..self }
    }

    #[cfg(test)]
    fn with_classes(self, value: Option<&str>) -> Self {
        Self { classes: IndirectClasses::parse(value), ..self }
    }

    #[cfg(test)]
    fn with_rt_shadow(self) -> Self {
        Self { rt_shadow: true, ..self }
    }

    #[cfg(test)]
    fn with_top15_shadow(self) -> Self {
        Self { top15_shadow: true, ..self }
    }

    /// `VICTORY_METAL_PARTICLE_CONCURRENT=cull` with the RT head taken as
    /// `VICTORY_METAL_RT_RESOLVE_BATCH=1` takes it, through the shadow
    /// planner's live view (`*_as_live`, `hazards_shadow*`) host tests reach.
    #[cfg(test)]
    pub(super) fn rt_cull_for_tests() -> Self {
        Self::parse(None, None, None).with_particle(Some("cull")).with_rt_shadow()
    }

    /// `VICTORY_METAL_PARTICLE_CONCURRENT=all`: the live chooser orders every
    /// head by hazards (the RT head too, whatever the run's switches) but
    /// [`CONCURRENT_CS_HEADS`], which stay [`ConcurrentCs::Markers`].
    #[cfg(test)]
    pub(super) fn all_for_tests() -> Self {
        Self::parse(None, None, None).with_particle(Some("all"))
    }

    /// The switches as the live chooser of a shadow run sees them (each
    /// `Shadow` as its `On`; [`Self::rt_shadow`] is passed apart), or `None`
    /// when none is a shadow.
    fn shadow_live(&self) -> Option<(ParticleConcurrent, IndirectClasses)> {
        let particle = match self.particle {
            ParticleConcurrent::Shadow(scope) => Some(ParticleConcurrent::On(scope)),
            _ => None,
        };
        let classes = (self.classes == IndirectClasses::Shadow).then(|| self.classes.live());
        (particle.is_some() || classes.is_some() || self.rt_shadow || self.top15_shadow)
            .then(|| (particle.unwrap_or(self.particle), classes.unwrap_or(self.classes)))
    }

    #[cfg(test)]
    fn with_single_parts(self) -> Self {
        Self { single_parts: true, ..self }
    }

    /// Whether a part of `count` encoded dispatches headed by `head`, between
    /// guest value writes, keeps `mode` in the merged encoder with the
    /// particle switch at `particle`, the classes switch at `classes` and
    /// `shadow` as [`Self::choose_as`] takes them: its own encoder's mode is `mode`. With
    /// [`Self::single_parts`] a single dispatch (alone it is
    /// [`SerialCs::Single`]) joins an encoder ordered by hazards when its head
    /// would be: that planner takes each native record of a multi-record
    /// indirect dispatch on its own (`repeat`) and fences the records that
    /// conflict. [`ConcurrentCs::Markers`] places no barrier between records,
    /// so there a single dispatch stays a reason to be serial. `single` does
    /// the same for one encoder (`VICTORY_METAL_RT_RESOLVE_SCOPE=chain`'s
    /// taken encoder, `metal_rt_resolve_scope::scope_parts`).
    #[allow(clippy::too_many_arguments)]
    fn part_joins(
        &self, particle: ParticleConcurrent, classes: IndirectClasses, shadow: bool, single: bool, mode: ConcurrentCs, count: usize, head: &str,
    ) -> bool {
        let count = if (self.single_parts || single) && count == 1 && mode == ConcurrentCs::Hazards { 2 } else { count };
        self.choose_as(particle, classes, shadow, count, head) == Ok(mode)
    }

    /// Whether the encoder headed by `first_hash` is planned by data
    /// hazards ([`ConcurrentCs::Hazards`]), translations hoisted.
    pub(super) fn hazards(&self, first_hash: &str) -> bool {
        self.choose(2, first_hash) == Ok(ConcurrentCs::Hazards)
    }

    /// Whether the encoder headed by `first_hash` may be counted by the
    /// shadow planner ([`ParticleConcurrent::Shadow`]): its grids are kept
    /// before any hoisting for [`Self::hazards_shadow`]. A head the live
    /// chooser already orders by hazards (the other switch takes it) is
    /// counted live alone, never twice.
    pub(super) fn shadow_head(&self, first_hash: &str) -> bool {
        (matches!(self.particle, ParticleConcurrent::Shadow(scope) if scope.covers(first_hash))
            || self.classes.shadows(first_hash)
            || (self.rt_shadow && RT_RESOLVE_BATCH_HEAD.eq_ignore_ascii_case(first_hash))
            || (self.top15_shadow && is_top15_head(first_hash)))
            && !self.hazards(first_hash)
    }

    /// Whether the hazard planner counts what it would do for the encoder of
    /// `title_count` dispatches headed by `first_hash` without changing it
    /// ([`ParticleConcurrent::Shadow`]): exactly when the live chooser with
    /// the switch on for the same scope orders it by hazards, so
    /// `VICTORY_METAL_CONCURRENT_CS` `0` or `2`, `_SKIP` and a single
    /// dispatch count nothing.
    pub(super) fn hazards_shadow(&self, title_count: usize, first_hash: &str) -> bool {
        // Only a shadowed head: `VICTORY_METAL_RT_RESOLVE_BATCH=shadow` alone
        // counts the RT head, never the live particle scope's.
        if !self.shadow_head(first_hash) {
            return false;
        }
        let Some((particle, classes)) = self.shadow_live() else { return false };
        self.choose_as(particle, classes, true, title_count, first_hash) == Ok(ConcurrentCs::Hazards)
    }

    /// [`Self::joins_across_write`] evaluated with the shadow scope live
    /// (`ParticleConcurrent::On`): tells shadow profiling where live mode
    /// would have ended the particle encoder before an unrelated dispatch.
    pub(super) fn joins_across_write_as_live(&self, head_hash: &str, next_hash: &str) -> bool {
        let Some((particle, classes)) = self.shadow_live() else {
            return self.joins_across_write(head_hash, next_hash);
        };
        !splits_hop_head(head_hash, next_hash, super::metal_ccs_hazards::ccs_hop_heads_enabled())
            && !splits_top15_head(head_hash, next_hash, Top15::get() != Top15::Off)
            && self.choose_as(particle, classes, true, 2, head_hash).ok() == self.choose_as(particle, classes, true, 2, next_hash).ok()
    }

    /// [`Self::hazards_shadow`] for an encoder that took guest value writes
    /// between dispatches (`VICTORY_METAL_WRITE_BUFFER_IN_CS`): matches
    /// [`Self::choose_across_writes_with`] with the shadow scope active, stopping
    /// before the first part live mode would have split off at a write
    /// ([`Self::joins_across_write_as_live`]).
    pub(super) fn hazards_shadow_across_writes<'a>(
        &self, first_hash: &str, parts: impl IntoIterator<Item = (usize, &'a str)>,
    ) -> bool {
        if !self.shadow_head(first_hash) {
            return false;
        }
        let Some((particle, classes)) = self.shadow_live() else { return false };
        let mut kept = 0usize;
        let mut total = 0usize;
        for (count, head) in parts.into_iter().filter(|&(count, _)| count != 0) {
            if kept > 0 && !self.joins_across_write_as_live(first_hash, head) {
                break;
            }
            if !self.part_joins(particle, classes, true, false, ConcurrentCs::Hazards, count, head) {
                return false;
            }
            total += count;
            kept += 1;
        }
        kept > 0 && self.choose_as(particle, classes, true, total, first_hash) == Ok(ConcurrentCs::Hazards)
    }

    /// Whether the encoder headed by `first_hash` adds its indirect run
    /// census (`VICTORY_METAL_CONCURRENT_INDIRECT_CLASSES` `shadow` or `1`).
    pub(super) fn indirect_census(&self, first_hash: &str) -> bool {
        self.classes.census(first_hash)
    }

    /// Whether the hazard planner and hoist guard of the encoder headed by
    /// `first_hash` name each buffer access by its backing too
    /// (`metal_ccs_hazards::DispatchAccess::prove_backing`): the encoders
    /// `VICTORY_METAL_CONCURRENT_INDIRECT_CLASSES` covers, live or shadow.
    /// The particle and cull encoders plan as before.
    pub(super) fn proves_backing(&self, first_hash: &str) -> bool {
        self.classes.census(first_hash)
    }

    /// Whether a UAV barrier goes between the command lists of one execute.
    pub(super) fn list_boundary_barriers(&self) -> bool {
        self.mode.is_some() && self.list_boundary
    }

    /// Whether a multi-dispatch encoder whose first pipeline is `first_hash`
    /// is concurrent.
    pub(super) fn takes(&self, first_hash: &str) -> bool {
        self.choose(2, first_hash).is_ok()
    }

    /// Whether a run headed by `head_hash` may take a guest value write and
    /// the dispatch `next_hash` after it into one encoder
    /// (`VICTORY_METAL_WRITE_BUFFER_IN_CS`): only when `next_hash` would head
    /// an encoder of the same mode, so the merge neither makes the dispatches
    /// after the write concurrent nor serial where their own encoder was not,
    /// and the guest queue's list boundary barriers (which follow the
    /// dispatches' own [`Self::takes`]) still cover them. With
    /// `VICTORY_METAL_CCS_HOP_HEADS` a hop head never joins a run of
    /// another head ([`splits_hop_head`]).
    pub(super) fn joins_across_write(&self, head_hash: &str, next_hash: &str) -> bool {
        !splits_top15_head(head_hash, next_hash, Top15::get() == Top15::On)
            && self.joins_across_write_in(head_hash, next_hash, super::metal_ccs_hazards::ccs_hop_heads_enabled())
    }

    /// [`Self::joins_across_write`] with `hop` for `VICTORY_METAL_CCS_HOP_HEADS`.
    fn joins_across_write_in(&self, head_hash: &str, next_hash: &str, hop: bool) -> bool {
        !splits_hop_head(head_hash, next_hash, hop) && self.choose(2, head_hash).ok() == self.choose(2, next_hash).ok()
    }

    /// [`Self::choose`] for an encoder of `title_count` dispatches headed by
    /// `first_hash` that took guest value writes between them
    /// (`VICTORY_METAL_WRITE_BUFFER_IN_CS`). `parts` are the (encoded
    /// dispatch count, first pipeline) of the encoders it would be without
    /// the writes; a part with nothing encoded is not one. The encoder is
    /// concurrent only when every part would be on its own, in its mode:
    /// the merge never runs a part concurrently that its own encoder orders
    /// (a single multi-record indirect dispatch under
    /// [`ConcurrentCs::Markers`], an unlisted head; [`Self::part_joins`]), and
    /// serial still saves the encoders around the writes. With `single` a
    /// one-dispatch part joins a hazard-ordered encoder
    /// (`VICTORY_METAL_RT_RESOLVE_SCOPE=chain`'s taken encoder).
    pub(super) fn choose_across_writes_with<'a>(
        &self, title_count: usize, first_hash: &str, parts: impl IntoIterator<Item = (usize, &'a str)>, single: bool,
    ) -> Result<ConcurrentCs, SerialCs> {
        let mode = self.choose(title_count, first_hash)?;
        let mut parts = parts.into_iter().filter(|&(count, _)| count != 0);
        if parts.all(|(count, head)| self.part_joins(self.particle, self.classes, false, single, mode, count, head)) { Ok(mode) } else { Err(SerialCs::WriteParts) }
    }

    /// [`Self::choose_across_writes_with`] without `single`.
    #[cfg(test)]
    pub(super) fn choose_across_writes<'a>(
        &self, title_count: usize, first_hash: &str, parts: impl IntoIterator<Item = (usize, &'a str)>,
    ) -> Result<ConcurrentCs, SerialCs> {
        self.choose_across_writes_with(title_count, first_hash, parts, false)
    }

    #[cfg(windows)]
    pub(super) fn get() -> &'static Self {
        static CONFIG: std::sync::OnceLock<ConcurrentCsConfig> = std::sync::OnceLock::new();
        CONFIG.get_or_init(|| {
            let mode = std::env::var("VICTORY_METAL_CONCURRENT_CS").ok();
            let config = Self {
                particle: ParticleConcurrent::get(),
                classes: IndirectClasses::get(),
                single_parts: super::metal_ccs_hazards::hoist_writes_only_enabled(),
                rt_shadow: super::metal_ccs_hazards::RtResolveBatch::get() == super::metal_ccs_hazards::RtResolveBatch::Shadow,
                top15_shadow: Top15::get() == Top15::Shadow,
                ..Self::parse(
                    mode.as_deref(),
                    std::env::var("VICTORY_METAL_CONCURRENT_CS_ONLY").ok().as_deref(),
                    std::env::var("VICTORY_METAL_CONCURRENT_CS_SKIP").ok().as_deref(),
                )
            };
            if config.particle != ParticleConcurrent::Off {
                tracing::info!(particle = ?config.particle, particle_head = PARTICLE_HEAD, cull_heads = ?CULL_HEADS,
                    "Metal compute encoders ordered by exact data hazards (VICTORY_METAL_PARTICLE_CONCURRENT)");
            }
            if let Some(mode) = config.mode {
                tracing::info!(?mode, list_boundary = config.list_boundary, only = ?config.only, skip = ?config.skip,
                    "Metal concurrent title compute enabled");
                if !config.list_boundary {
                    tracing::warn!("VICTORY_METAL_CONCURRENT_CS=3 is a diagnostic: no barrier between command lists, results may be wrong");
                }
                if config.only.as_ref().is_some_and(Vec::is_empty) {
                    tracing::warn!("VICTORY_METAL_CONCURRENT_CS_ONLY is set but names no pipeline hash: no encoder is concurrent");
                }
            } else {
                tracing::info!(mode = ?mode, "Metal concurrent title compute off");
            }
            config
        })
    }

    #[cfg(test)]
    pub(super) fn select(&self, title_count: usize, first_hash: &str) -> Option<ConcurrentCs> {
        self.choose(title_count, first_hash).ok()
    }

    /// The mode of an encoder of `title_count` title dispatches whose first
    /// pipeline is `first_hash`, or why it stays serial.
    pub(super) fn choose(&self, title_count: usize, first_hash: &str) -> Result<ConcurrentCs, SerialCs> {
        self.choose_as(self.particle, self.classes, false, title_count, first_hash)
    }

    /// [`Self::choose`] with the particle switch at `particle`, the
    /// classified indirect switch at `classes`, and `shadow` (the shadow
    /// planner asks): [`Self::rt_shadow`] takes [`RT_RESOLVE_BATCH_HEAD`] and
    /// [`Self::top15_shadow`] takes [`TOP15_HEADS`] as their `1` does.
    fn choose_as(
        &self, particle: ParticleConcurrent, classes: IndirectClasses, shadow: bool, title_count: usize, first_hash: &str,
    ) -> Result<ConcurrentCs, SerialCs> {
        let rt = shadow && self.rt_shadow;
        let top15 = shadow && self.top15_shadow;
        let mode = self.mode.ok_or(SerialCs::Off)?;
        if title_count < 2 {
            return Err(SerialCs::Single);
        }
        // The control mode (2) fences every dispatch already.
        let hazards = (matches!(particle, ParticleConcurrent::On(scope) if scope.covers(first_hash)
                || (rt && scope.covers_in(first_hash, true, false))
                || (top15 && scope.covers_with(first_hash, false, false, true)))
            || classes.takes(first_hash))
            && mode != ConcurrentCs::EveryDispatch;
        if !hazards && self.only.as_ref().is_some_and(|only| !only.iter().any(|hash| hash.eq_ignore_ascii_case(first_hash))) {
            return Err(SerialCs::NotOnly);
        }
        if self.skip.iter().any(|hash| hash.eq_ignore_ascii_case(first_hash)) {
            return Err(SerialCs::Skipped);
        }
        Ok(if hazards { ConcurrentCs::Hazards } else { mode })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ComputeCommandKind {
    Dispatch,
    Barrier,
    Binding,
}

/// The control mode fences every native dispatch, even when a single title
/// command expands to several indirect records or helper dispatches.
pub(super) fn fence_each_dispatch<T: Copy>(
    steps: &mut Vec<T>, barrier: T, kind: impl Fn(&T) -> ComputeCommandKind,
) {
    use ComputeCommandKind::{Barrier, Dispatch};
    let original_len = steps.len();
    let needs_barrier = |steps: &[T], i: usize| {
        kind(&steps[i]) == Dispatch && steps.get(i + 1).is_none_or(|next| kind(next) != Barrier)
    };
    let extra = (0..original_len).filter(|&i| needs_barrier(steps, i)).count();
    steps.resize(original_len + extra, barrier);
    let mut write = steps.len();
    for i in (0..original_len).rev() {
        // The original next element has already moved, so inspect its new slot.
        if kind(&steps[i]) == Dispatch && steps.get(write).is_none_or(|next| kind(next) != Barrier) {
            write -= 1;
            steps[write] = barrier;
        }
        write -= 1;
        steps[write] = steps[i];
    }
    debug_assert_eq!(write, 0);
}

/// Counts dispatches eligible to overlap earlier dispatches in the encoder.
pub(super) fn unbarriered_dispatches(kinds: impl IntoIterator<Item = ComputeCommandKind>) -> u64 {
    let mut pending = false;
    let mut count = 0;
    for kind in kinds {
        match kind {
            ComputeCommandKind::Dispatch => {
                count += u64::from(pending);
                pending = true;
            }
            ComputeCommandKind::Barrier => pending = false,
            ComputeCommandKind::Binding => {}
        }
    }
    count
}

/// An empty vector holding `v`'s allocation, for elements of another
/// lifetime: per-pass vectors of borrowed steps and commands reuse one
/// allocation across passes and submissions. Elements are dropped first, so
/// none outlives its borrow.
pub(super) fn recycle<T, U>(mut v: Vec<T>) -> Vec<U> {
    const { assert!(size_of::<T>() == size_of::<U>() && align_of::<T>() == align_of::<U>()) };
    v.clear();
    // Collecting a vector's own iterator into a same-layout element reuses
    // its allocation.
    v.into_iter().map(|_| unreachable!("the vector is empty")).collect()
}

/// One step of the single compute encoder of a run of dispatches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ComputeStep {
    /// `memoryBarrierWithScope:` (buffers and textures) inside the encoder.
    Barrier,
    /// The argument translation of dispatch `n`.
    Translate(usize),
    /// The argument translations of the `IndirectEarly` dispatches
    /// `first..end` of one title barrier interval (`first` may be the
    /// `IndirectSite` that opened it), as one site; no other dispatch in the
    /// range is translated (`Direct` or `Dropped`).
    TranslateSite { first: usize, end: usize },
    /// In-place helper at the original op index.
    SkinFill(usize),
    /// The guest value writes and buffer copies at op indices `first..end`,
    /// in order, as the helper dispatches of `metal_write_in_cs` and
    /// `metal_copy_in_cs`. Ordered after every earlier step and before every
    /// later one, as the blit between two encoders was.
    WriteBuffer { first: usize, end: usize },
    /// Dispatch `n`: its pipeline, bindings and grid.
    Dispatch(usize),
}

/// The steps of one compute encoder running `grids` in order. Metal's
/// serial encoders already order dispatches; `memoryBarrierWithScope:` is
/// explicitly ignored on them (MTLComputeCommandEncoder.h). Concurrent
/// encoders must order title barriers and indirect translations.
/// Barrier entries do not consume dispatch indices. With `fence_helpers`
/// (concurrent title compute, `VICTORY_METAL_CONCURRENT_CS`) a skin fill is
/// also fenced from the title dispatch before it.
///
/// `IndirectEarly` dispatches of one title barrier interval share one
/// `TranslateSite` at the interval's start (on a concurrent encoder fenced
/// from the interval's dispatches), and then dispatch with no fence of ours.
/// A site covers consecutive dispatch indices, so an `Indirect` dispatch
/// after an open site sends the interval's later dispatches back to their
/// own translations. An `IndirectSite` dispatch is translated in place as
/// `Indirect` is, as a site the later `IndirectEarly` ones join.
pub(super) fn fill_compute_pass_plan(
    grids: impl IntoIterator<Item = DispatchGrid>, concurrent: bool, fence_helpers: bool, steps: &mut Vec<ComputeStep>,
) {
    steps.clear();
    let mut dispatch_index = 0;
    // Where the current interval starts in `steps`, and its open site.
    let mut interval_at = 0;
    let mut site: Option<usize> = None;
    let mut site_closed = false;
    for grid in grids {
        if let DispatchGrid::SkinFill(op) = grid {
            // append_skin_fill orders its preceding kernels. Fence its final
            // kernel before the next title dispatch on a concurrent encoder;
            // with concurrent title compute also its first after the last.
            if concurrent && fence_helpers && steps.last() != Some(&ComputeStep::Barrier) {
                steps.push(ComputeStep::Barrier);
            }
            steps.push(ComputeStep::SkinFill(op));
            if concurrent {
                steps.push(ComputeStep::Barrier);
            }
            (interval_at, site, site_closed) = (steps.len(), None, false);
            continue;
        }
        if let DispatchGrid::WriteBuffer(op) = grid {
            // A write right after the previous one joins its step (and its
            // trailing fence on a concurrent encoder).
            let at = steps.len().checked_sub(1 + usize::from(concurrent));
            if let Some(ComputeStep::WriteBuffer { end, .. }) = at.and_then(|at| steps.get_mut(at))
                && *end == op
            {
                *end = op + 1;
                continue;
            }
            // Bottom of pipe: after everything before it, whatever the
            // title's barriers say, and before everything after it.
            if concurrent && steps.last() != Some(&ComputeStep::Barrier) {
                steps.push(ComputeStep::Barrier);
            }
            steps.push(ComputeStep::WriteBuffer { first: op, end: op + 1 });
            if concurrent {
                steps.push(ComputeStep::Barrier);
            }
            (interval_at, site, site_closed) = (steps.len(), None, false);
            continue;
        }
        if grid == DispatchGrid::Barrier {
            if concurrent && steps.last() != Some(&ComputeStep::Barrier) {
                steps.push(ComputeStep::Barrier);
            }
            (interval_at, site, site_closed) = (steps.len(), None, false);
            continue;
        }
        let n = dispatch_index;
        dispatch_index += 1;
        if grid == DispatchGrid::Dropped {
            continue;
        }
        if grid == DispatchGrid::IndirectEarly && !site_closed {
            match site {
                Some(at) => {
                    let ComputeStep::TranslateSite { end, .. } = &mut steps[at] else { unreachable!("an open site") };
                    *end = n + 1;
                }
                None => {
                    // The interval's earlier dispatches neither write these
                    // arguments nor read the records the site writes.
                    let fence_before = concurrent && interval_at != 0 && steps[interval_at - 1] != ComputeStep::Barrier;
                    let at = interval_at + usize::from(fence_before);
                    let site_steps = [ComputeStep::Barrier, ComputeStep::TranslateSite { first: n, end: n + 1 }, ComputeStep::Barrier];
                    let fence_after = concurrent && steps.get(interval_at) != Some(&ComputeStep::Barrier);
                    let from = usize::from(!fence_before);
                    let to = 2 + usize::from(fence_after);
                    steps.splice(interval_at..interval_at, site_steps[from..to].iter().copied());
                    site = Some(at);
                }
            }
            steps.push(ComputeStep::Dispatch(n));
            continue;
        }
        if grid == DispatchGrid::IndirectSite {
            // In place, fenced as `Indirect`, as a site of one the later
            // `IndirectEarly` dispatches of the interval join.
            if concurrent && steps.last() != Some(&ComputeStep::Barrier) {
                steps.push(ComputeStep::Barrier);
            }
            site = Some(steps.len());
            site_closed = false;
            steps.push(ComputeStep::TranslateSite { first: n, end: n + 1 });
            if concurrent {
                steps.push(ComputeStep::Barrier);
            }
            steps.push(ComputeStep::Dispatch(n));
            continue;
        }
        if matches!(grid, DispatchGrid::Indirect | DispatchGrid::IndirectEarly) {
            site_closed = site.is_some();
            if concurrent && steps.last() != Some(&ComputeStep::Barrier) {
                steps.push(ComputeStep::Barrier);
            }
            steps.push(ComputeStep::Translate(n));
            if concurrent {
                steps.push(ComputeStep::Barrier);
            }
        }
        steps.push(ComputeStep::Dispatch(n));
    }
}

pub(crate) use super::metal_heap_access::HeapAccess;

/// An operation in a render segment. Unknown shader writes may address any
/// indirect buffer, so translation cannot move across them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HoistOp {
    Draw { writes: bool },
    Clear,
    /// Orders encoders at its original position and writes no arguments.
    Barrier,
    Boundary,
}

/// Number of operations whose indirect arguments can be translated together.
/// A writing draw can consume its own arguments but ends the segment.
pub(super) fn indirect_segment(ops: impl Iterator<Item = HoistOp>) -> usize {
    let mut count = 0;
    for op in ops {
        match op {
            HoistOp::Draw { writes } => {
                count += 1;
                if writes {
                    break;
                }
            }
            HoistOp::Clear | HoistOp::Barrier => count += 1,
            HoistOp::Boundary => break,
        }
    }
    count
}

/// Sync-rule counterpart to [`indirect_segment`] (`VICTORY_METAL_INDIRECT_WRITER_EXACT`, on unless `0`): a writing draw does not end the
/// segment on its own; any barrier after a writing draw, or any non-draw
/// boundary, ends it. Barriers before any writing draw stay transparent as in
/// [`indirect_segment`].
pub(super) fn indirect_segment_sync(ops: impl Iterator<Item = HoistOp>) -> usize {
    let mut count = 0;
    let mut seen_writer = false;
    for op in ops {
        match op {
            HoistOp::Draw { writes } => {
                seen_writer |= writes;
                count += 1;
            }
            HoistOp::Clear => count += 1,
            HoistOp::Barrier => {
                if seen_writer {
                    break;
                }
                count += 1;
            }
            HoistOp::Boundary => break,
        }
    }
    count
}

/// Counts how many legacy hoist splits between segments that each contain an
/// indirect draw are eliminated across `ops`.
pub(super) fn sync_hoist_splits_saved(ops: &[HoistOp], has_indirect: impl Fn(usize) -> bool) -> u64 {
    let mut legacy_with_indirect = 0u64;
    let mut at = 0;
    while at < ops.len() {
        let step = indirect_segment(ops[at..].iter().copied());
        if step == 0 {
            at += 1;
            continue;
        }
        if (at..at + step).any(&has_indirect) {
            legacy_with_indirect += 1;
        }
        at += step;
    }
    legacy_with_indirect.saturating_sub(1)
}

/// Indirect-argument translations hoisted ahead of the render passes of a
/// segment, by op index.
pub(super) struct HoistedIndirect<T> {
    batches: std::collections::BTreeMap<usize, Option<T>>,
    /// Where the last hoisted segment ends.
    until: usize,
}

impl<T> HoistedIndirect<T> {
    pub(super) const fn new() -> Self {
        Self { batches: std::collections::BTreeMap::new(), until: 0 }
    }

    /// Drops every translation: the ops from `at` on start a new command buffer.
    pub(super) fn reset(&mut self, at: usize) {
        self.batches.clear();
        self.until = at;
    }

    /// Whether a pass at `start` begins past every hoisted segment.
    pub(super) fn starts_segment(&self, start: usize) -> bool {
        start >= self.until
    }

    /// Records the segment `start..end` with its translations (none when
    /// nothing was translated up front).
    pub(super) fn hoist(&mut self, start: usize, end: usize, batches: impl IntoIterator<Item = Option<T>>) {
        self.until = end;
        self.batches.extend((start..end).zip(batches));
    }

    /// Takes the hoisted translations of the pass `pass`, in op order, and
    /// the index from which the pass was not hoisted: a pass may run past
    /// its segment (across a stripped barrier), and those ops still need
    /// their own translation.
    pub(super) fn take(&mut self, pass: std::ops::Range<usize>) -> (Vec<Option<T>>, usize) {
        let mut taken = Vec::new();
        let mut index = pass.start;
        while index < pass.end
            && let Some(batch) = self.batches.remove(&index)
        {
            taken.push(batch);
            index += 1;
        }
        (taken, index)
    }
}

/// Buffer wrappers with different Metal handles can still map the same title
/// pages. Without matching wrapper identities, conservatively split writers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CopyRegion {
    Buffer { handle: u64, lo: u64, hi: u64 },
    Texture { handle: u64, resource: usize, mip: u32, slice: u32, origin: [u64; 3], size: [u64; 3] },
}

impl CopyRegion {
    fn overlaps(self, other: Self) -> bool {
        match (self, other) {
            (Self::Buffer { handle, lo, hi }, Self::Buffer { handle: h, lo: l, hi: r }) =>
                handle != h || (lo < r && l < hi),
            (Self::Texture { handle, resource, mip, slice, origin, size },
             Self::Texture { handle: h, resource: r, mip: m, slice: s, origin: o, size: z }) =>
                ((handle == h) != (resource == r)) || (handle, mip, slice) == (h, m, s) && (0..3).all(|i|
                    origin[i] < o[i].saturating_add(z[i]) && o[i] < origin[i].saturating_add(size[i])),
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CopyAccess {
    pub(super) read: CopyRegion,
    pub(super) write: CopyRegion,
}

pub(super) fn texture_copy_run(copies: impl Iterator<Item = CopyAccess>) -> usize {
    let mut run: Vec<CopyAccess> = Vec::new();
    for copy in copies {
        if run.iter().any(|prev| prev.write.overlaps(copy.read) || prev.write.overlaps(copy.write) || prev.read.overlaps(copy.write)) {
            break;
        }
        run.push(copy);
    }
    run.len()
}

/// The title byte ranges `[start, end)` one buffer copy reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CopyRanges {
    pub(crate) src: (u64, u64),
    pub(crate) dst: (u64, u64),
}

impl CopyRanges {
    pub(crate) fn new(src: u64, dst: u64, len: u64) -> Self {
        Self { src: (src, src.saturating_add(len)), dst: (dst, dst.saturating_add(len)) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndirectCommand {
    Draw,
    DrawIndexed,
    Dispatch,
    Mesh,
}

pub(crate) struct IndirectPlan {
    pub(crate) command: IndirectCommand,
    pub(crate) stride: u32,
    pub(crate) max_count: u32,
    pub(crate) bytes: u64,
}

impl IndirectPlan {
    pub(crate) fn new(kind: u32, stride: u32, max: u32) -> Option<Self> {
        use IndirectCommand::*;
        let (command, record_bytes) = match kind {
            0 => (Draw, 16),
            1 => (DrawIndexed, 20),
            2 => (Dispatch, 12),
            10 => (Mesh, 12),
            _ => return None,
        };
        if stride < record_bytes || !stride.is_multiple_of(4) {
            return None;
        }
        let bytes = match max.checked_sub(1) {
            Some(last) => u64::from(last) * u64::from(stride) + u64::from(record_bytes),
            None => 0,
        };
        Some(Self { command, stride, max_count: max, bytes })
    }
}

pub(crate) fn indirect_address(base: u64, size: u64, offset: u64, bytes: u64) -> Option<u64> {
    let address = base.checked_add(offset)?;
    if !address.is_multiple_of(4) || offset.checked_add(bytes)? > size {
        return None;
    }
    address.checked_add(bytes)?;
    Some(address)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recycled_vector_keeps_its_allocation_for_another_lifetime() {
        let owned = [String::from("a"), String::from("b")];
        let mut borrowed: Vec<&str> = Vec::with_capacity(64);
        borrowed.extend(owned.iter().map(String::as_str));
        let allocation = borrowed.as_ptr().cast::<u8>();
        let reused: Vec<&'static str> = recycle(borrowed);
        assert!(reused.is_empty());
        assert_eq!(reused.capacity(), 64);
        assert_eq!(reused.as_ptr().cast::<u8>(), allocation);
        let again: Vec<&str> = recycle(reused);
        assert_eq!((again.capacity(), again.as_ptr().cast::<u8>()), (64, allocation));
    }

    #[test]
    fn folds_full_clears_into_the_next_matching_draw() {
        use ClearFoldOp::*;
        let red = [1.0, 0.0, 0.0, 1.0];
        let green = [0.0, 1.0, 0.0, 1.0];
        let plan = fold_clear_prefix([
            Color((1, 0, 0), red), Depth((2, 0, 0), Some(0.125), None),
            Color((1, 0, 0), green), Depth((2, 0, 0), None, Some(17)),
            Draw { colors: vec![None, Some((1, 0, 0)), Some((3, 0, 0))], depth: Some((2, 0, 0)) },
        ].into_iter());
        assert_eq!(plan, FoldedClears {
            count: 4, colors: vec![None, Some(green), None], depth: Some(0.125), stencil: Some(17),
        });
        let plan = fold_clear_prefix([
            Depth(2, Some(1.0), None), Depth(2, Some(0.0), None),
            Draw { colors: vec![Some(1)], depth: Some(2) },
        ].into_iter());
        assert_eq!(plan, FoldedClears { count: 2, colors: vec![None], depth: Some(0.0), stencil: None });
    }

    #[test]
    fn keeps_standalone_clears_at_access_boundaries_and_mismatched_attachments() {
        use ClearFoldOp::*;
        let color = [0.0; 4];
        // Copy, compute/sample, partial clear and present are all boundaries.
        assert_eq!(fold_clear_prefix([Color(1, color), Other, Draw { colors: vec![Some(1)], depth: None }].into_iter()).count, 0);
        assert_eq!(fold_clear_prefix([Color(1, color)].into_iter()).count, 0);
        assert_eq!(fold_clear_prefix([Color(1, color), Draw { colors: vec![Some(2)], depth: None }].into_iter()).count, 0);
        assert_eq!(fold_clear_prefix([Depth(1, Some(1.0), None), Draw { colors: vec![Some(1)], depth: None }].into_iter()).count, 0);
        assert_eq!(fold_clear_prefix([Color((1, 0, 0), color), Draw { colors: vec![Some((1, 0, 1))], depth: None }].into_iter()).count, 0);
        assert_eq!(fold_clear_prefix([Color((1, 0, 0), color), Draw { colors: vec![Some((1, 1, 0))], depth: None }].into_iter()).count, 0);
        assert_eq!(fold_clear_prefix([Color(1, color), Color(2, color), Draw { colors: vec![Some(1)], depth: None }].into_iter()).count, 0);
    }

    #[test]
    fn encoder_budget_cuts_at_the_next_pass_boundary() {
        assert!(encoders_per_buffer() <= MAX_ENCODERS_PER_BUFFER);
        assert!(!split_at(0, 5, 512));
        assert!(!split_at(511, 1, 512));
        assert!(split_at(512, 1, 512));
        assert!(!split_at(512, 0, 512));
        // Two blits, a depth conversion, indirect translation and the pass.
        assert!(!split_at(507, 5, 512));
        assert!(split_at(508, 5, 512));
        // A pass estimated past the cap still starts in an empty buffer.
        assert!(!split_at(0, 600, 512));
    }

    #[test]
    fn no_command_buffer_setting_exceeds_1024_encoders() {
        assert_eq!(MAX_ENCODERS_PER_BUFFER, 1024);
        assert_eq!(encoder_limit(None, 512, 512), 512);
        assert_eq!(encoder_limit(Some("1024"), 512, 512), 512);
        assert_eq!(encoder_limit(Some("900"), 448, 512), 512);
        assert_eq!(encoder_limit(Some("256"), 512, 512), 256);
        assert_eq!(encoder_limit(Some(" 300 "), 512, 512), 300);
        assert_eq!(encoder_limit(Some("garbage"), 448, 512), 448);
        assert_eq!(encoder_limit(Some("0"), 448, 512), MIN_ENCODERS_PER_BUFFER);
        // A ceiling above the hard maximum is itself clamped.
        assert_eq!(encoder_limit(Some("4096"), 4096, 4096), 1024);
        // The open-buffer threshold never exceeds a lowered hard cap.
        assert_eq!(encoder_limit(None, OPEN_FLUSH_ENCODERS, 256), 256);
        assert!(open_flush_encoders() <= OPEN_ENCODERS_PER_BUFFER);
        assert!(encoders_per_buffer() <= MAX_ENCODERS_PER_BUFFER);
    }

    #[test]
    fn synchronous_buffers_hold_1024_encoders_and_open_ones_512() {
        // Synchronous submission: a ~760-encoder frame fits one buffer.
        assert_eq!(buffer_cap(false, None), 1024);
        assert!(!split_at(755, 5, buffer_cap(false, None)));
        // Coalesced submission keeps the 512 watchdog cap by default.
        assert_eq!(buffer_cap(true, None), 512);
        assert!(split_at(508, 5, buffer_cap(true, None)));
        // The setting overrides either default, up to 1024.
        assert_eq!(buffer_cap(true, Some("1024")), 1024);
        assert_eq!(buffer_cap(true, Some("768")), 768);
        assert_eq!(buffer_cap(true, Some("4096")), 1024);
        assert_eq!(buffer_cap(false, Some("256")), 256);
        assert_eq!(buffer_cap(false, Some("garbage")), 1024);
        assert_eq!(buffer_cap(true, Some("garbage")), 512);
        assert_eq!(buffer_cap(true, Some("0")), MIN_ENCODERS_PER_BUFFER);
        // Host tests never coalesce.
        assert_eq!(encoders_per_buffer(), buffer_cap(false, std::env::var("VICTORY_METAL_CB_ENCODER_CAP").ok().as_deref()));
    }

    #[test]
    fn a_resumed_open_buffer_is_never_discarded() {
        use BufferEnd::*;
        // An earlier submission's open buffer with nothing added this time.
        assert_eq!(buffer_end(true, true, false, false), Keep);
        assert_eq!(buffer_end(true, true, false, true), Commit);
        assert_eq!(buffer_end(false, true, false, false), Commit);
        // A fresh, empty buffer carries no work.
        assert_eq!(buffer_end(true, false, false, false), Discard);
        assert_eq!(buffer_end(false, false, false, true), Discard);
        assert_eq!(buffer_end(true, false, true, false), Keep);
        assert_eq!(buffer_end(false, false, true, false), Commit);
    }

    #[test]
    fn capped_depth_rounds_are_counted_before_the_next_pass() {
        assert!(!depth_sync_overruns(DEPTH_SYNC_ENCODERS));
        assert!(!depth_sync_overruns(2));
        // 819 rounds of a 48 GiB packed batch, three encoders each.
        let rounds = 819 * DEPTH_SYNC_ENCODERS;
        assert!(depth_sync_overruns(rounds));
        // A pass counted for one round fit; the extra rounds land on the
        // command buffer's count, so the next pass starts a new buffer.
        assert!(!split_before_next_pass(16, 5));
        assert!(split_before_next_pass(16 - DEPTH_SYNC_ENCODERS + rounds, 1));
        assert!(!split_before_next_pass(0, 1));
        assert!(split_at(16 - DEPTH_SYNC_ENCODERS + rounds, 1, MAX_ENCODERS_PER_BUFFER));
    }

    #[test]
    fn read_only_indirect_draws_share_a_pass() {
        let mut batch = RenderBatch::default();
        for _ in 0..64 {
            assert!(batch.push(true, true, false));
        }
        assert!(!batch.push(false, true, false));
    }

    #[test]
    fn translation_stays_after_a_producer_in_the_same_pass() {
        let mut batch = RenderBatch::default();
        assert!(batch.push(true, true, true));
        assert!(batch.push(true, false, false));
        assert!(!batch.push(true, true, false));
        assert!(RenderBatch::default().push(true, true, false));
    }

    #[test]
    fn indirect_writer_exact_is_on_but_for_shadow() {
        assert_eq!(IndirectWriterExact::parse(None), IndirectWriterExact::On);
        assert_eq!(IndirectWriterExact::parse(Some("0")), IndirectWriterExact::On);
        assert_eq!(IndirectWriterExact::parse(Some(" shadow ")), IndirectWriterExact::Shadow);
        assert!(IndirectWriterExact::On.active());
        assert!(!IndirectWriterExact::Shadow.active());
    }

    #[test]
    fn overlap_guard_detects_args_and_count_overlaps_and_forces_fallback_cut() {
        let mut guard = IndirectOverlapGuard::default();
        guard.record_uav(GpuRange::new(0x1000, 0x100).unwrap());
        let args_hit = GpuRange::new(0x10f0, 0x20);
        let args_disjoint = GpuRange::new(0x1100, 0x20);
        let count_hit = GpuRange::new(0x1004, 4);
        let count_disjoint = GpuRange::new(0x2000, 4);

        assert!(guard.overlaps_indirect(args_hit, None));
        assert!(guard.overlaps_indirect(args_disjoint, count_hit));
        assert!(!guard.overlaps_indirect(args_disjoint, count_disjoint));

        // (a) Active mode forces a fallback WriterTranslate cut and increments overlap count.
        let mut overlaps = 0u64;
        let mut batch = RenderBatch::default();
        batch.push(true, false, true);
        let res = batch.push_with_policy(true, true, false, IndirectWriterExact::On, || {
            let hit = guard.overlaps_indirect(args_hit, None);
            overlaps += u64::from(hit);
            hit
        });
        assert_eq!(overlaps, 1);
        assert_eq!(res, RenderPush::WriterTranslate { overlap_fallback: true, shadow_would_save: false });

        // Count-buffer overlap also triggers fallback cut and increments overlap count.
        let mut batch = RenderBatch::default();
        batch.push(true, false, true);
        let res = batch.push_with_policy(true, true, false, IndirectWriterExact::On, || {
            let hit = guard.overlaps_indirect(args_disjoint, count_hit);
            overlaps += u64::from(hit);
            hit
        });
        assert_eq!(overlaps, 2);
        assert_eq!(res, RenderPush::WriterTranslate { overlap_fallback: true, shadow_would_save: false });

        // Shadow mode also detects overlap and does NOT count it as shadow_would_save.
        let mut batch = RenderBatch::default();
        batch.push(true, false, true);
        let res = batch.push_with_policy(true, true, false, IndirectWriterExact::Shadow, || {
            let hit = guard.overlaps_indirect(args_hit, None);
            overlaps += u64::from(hit);
            hit
        });
        assert_eq!(overlaps, 3);
        assert_eq!(res, RenderPush::WriterTranslate { overlap_fallback: true, shadow_would_save: false });
    }

    #[test]
    fn sync_rule_avoids_cuts_for_disjoint_and_image_only_writers() {
        // (b) Disjoint buffer UAV: 0 overlaps, 0 cuts.
        let mut guard = IndirectOverlapGuard::default();
        guard.record_uav(GpuRange::new(0x1000, 0x100).unwrap());
        let args_disjoint = GpuRange::new(0x2000, 0x20);

        let mut batch = RenderBatch::default();
        batch.push(true, false, true);
        let mut overlaps = 0u64;
        let res = batch.push_with_policy(true, true, false, IndirectWriterExact::On, || {
            let hit = guard.overlaps_indirect(args_disjoint, None);
            overlaps += u64::from(hit);
            hit
        });
        assert_eq!(overlaps, 0);
        assert_eq!(res, RenderPush::Joined { sync_saved: true });

        // Image-stores-only draw records no buffer UAV ranges -> 0 overlaps, 0 cuts.
        guard.clear();
        let mut batch = RenderBatch::default();
        batch.push(true, false, true);
        let res = batch.push_with_policy(true, true, false, IndirectWriterExact::On, || {
            let hit = guard.overlaps_indirect(GpuRange::new(0x1000, 0x20), None);
            overlaps += u64::from(hit);
            hit
        });
        assert_eq!(overlaps, 0);
        assert_eq!(res, RenderPush::Joined { sync_saved: true });

        // Shadow mode preserves the legacy cut and reports shadow_would_save = true.
        let mut batch = RenderBatch::default();
        batch.push(true, false, true);
        let res = batch.push_with_policy(true, true, false, IndirectWriterExact::Shadow, || {
            guard.overlaps_indirect(args_disjoint, None)
        });
        assert_eq!(res, RenderPush::WriterTranslate { overlap_fallback: false, shadow_would_save: true });
    }

    #[test]
    fn legacy_cuts_stay_when_in_pass_barrier_crossed() {
        // ENCODE_LEAN in-pass barrier after a writer re-engages legacy cuts.
        let mut batch = RenderBatch::default();
        batch.push(true, false, true);
        batch.note_in_pass_barrier();
        let res = batch.push_with_policy(true, true, false, IndirectWriterExact::On, || false);
        assert_eq!(res, RenderPush::WriterTranslate { overlap_fallback: false, shadow_would_save: false });
    }

    #[test]
    fn sync_hoist_crosses_writers_without_barriers_and_stops_at_barrier_after_writer() {
        use HoistOp::*;
        let read = Draw { writes: false };
        let write = Draw { writes: true };

        // Same-segment writer without barrier does not stop hoisting.
        let ops = [write, read, write, read];
        assert_eq!(indirect_segment(ops.iter().copied()), 1);
        assert_eq!(indirect_segment_sync(ops.iter().copied()), 4);
        assert_eq!(sync_hoist_splits_saved(&ops, |i| i == 0 || i == 1 || i == 3), 2);

        // Barrier AFTER a writer stops sync hoisting so indirect reads after the barrier stay ordered.
        let ops = [write, read, Barrier, read];
        assert_eq!(indirect_segment_sync(ops.iter().copied()), 2);

        // Barrier BEFORE any writer stays transparent (no regression vs f11749aa).
        let ops = [read, Barrier, read, Clear, write, read, Barrier, read];
        assert_eq!(indirect_segment_sync(ops.iter().copied()), 6);

        // Non-draw boundaries always stop sync hoisting.
        assert_eq!(indirect_segment_sync([write, Boundary, read].into_iter()), 1);
        assert_eq!(indirect_segment_sync([Boundary, read].into_iter()), 0);
    }

    use DispatchGrid::{Direct, Dropped, Indirect, IndirectEarly, IndirectSite};

    /// Encoders the same run took before coalescing: one per run of direct
    /// dispatches, and a translation encoder plus one of its own per
    /// indirect dispatch.
    fn encoders_before(grids: &[DispatchGrid]) -> usize {
        let mut encoders = 0;
        let mut direct_run = false;
        for grid in grids {
            match grid {
                Direct if direct_run => {}
                Direct => {
                    encoders += 1;
                    direct_run = true;
                }
                Indirect | IndirectEarly | IndirectSite => {
                    encoders += 2;
                    direct_run = false;
                }
                Dropped | DispatchGrid::Barrier | DispatchGrid::SkinFill(_) | DispatchGrid::WriteBuffer(_) => direct_run = false,
            }
        }
        encoders
    }

    /// A plan without concurrent title compute: `concurrent` is the
    /// single-dispatch encoder of title barriers.
    fn compute_pass_plan(grids: &[DispatchGrid], concurrent: bool) -> Vec<ComputeStep> {
        let mut steps = Vec::new();
        fill_compute_pass_plan(grids.iter().copied(), concurrent, false, &mut steps);
        steps
    }

    /// A plan of a concurrent title compute encoder (`VICTORY_METAL_CONCURRENT_CS`).
    fn concurrent_cs_plan(grids: &[DispatchGrid]) -> Vec<ComputeStep> {
        let mut steps = Vec::new();
        fill_compute_pass_plan(grids.iter().copied(), true, true, &mut steps);
        steps
    }

    /// Steps `before` comes before step `after`, with a barrier between.
    fn ordered(plan: &[ComputeStep], before: ComputeStep, after: ComputeStep) -> bool {
        let at = |step| plan.iter().position(|&s| s == step).unwrap();
        let (a, b) = (at(before), at(after));
        a < b && plan[a + 1..b].contains(&ComputeStep::Barrier)
    }

    #[test]
    fn a_run_of_indirect_dispatches_takes_one_encoder() {
        // A GPU-driven frame: cull, then dispatches sized by the cull.
        let grids = [Direct, Indirect, Indirect, Direct, Indirect, Direct, Direct];
        assert_eq!(encoders_before(&grids), 9);
        let plan = compute_pass_plan(&grids, false);
        let dispatched: Vec<_> = plan.iter().filter_map(|s| match s {
            ComputeStep::Dispatch(n) => Some(*n),
            _ => None,
        }).collect();
        assert_eq!(dispatched, [0, 1, 2, 3, 4, 5, 6]);
        // 1100 indirect dispatches a frame at 2 encoders each were the bulk
        // of the 2,400 compute encoders; now they share their run's one.
        let frame: Vec<_> = (0..1100).flat_map(|_| [Indirect, Direct, Direct]).collect();
        assert_eq!(encoders_before(&frame), 3300);
        assert_eq!(compute_pass_plan(&frame, false).iter().filter(|s| matches!(s, ComputeStep::Translate(_))).count(), 1100);
    }

    #[test]
    fn concurrent_translation_reads_arguments_after_earlier_dispatches() {
        let grids = [Direct, Indirect, Direct, Indirect];
        let plan = compute_pass_plan(&grids, true);
        use ComputeStep::{Dispatch, Translate};
        // RAW: a dispatch writes the arguments the next translation reads.
        assert!(ordered(&plan, Dispatch(0), Translate(1)));
        assert!(ordered(&plan, Dispatch(2), Translate(3)));
        assert!(ordered(&plan, Dispatch(1), Translate(3)));
        // The translated grid is read by its own dispatch only after the translation.
        assert!(ordered(&plan, Translate(1), Dispatch(1)));
        assert!(ordered(&plan, Translate(3), Dispatch(3)));
        assert_eq!(
            plan,
            [
                Dispatch(0), ComputeStep::Barrier, Translate(1), ComputeStep::Barrier, Dispatch(1),
                Dispatch(2), ComputeStep::Barrier, Translate(3), ComputeStep::Barrier,
                Dispatch(3),
            ]
        );
    }

    fn access(args: Option<u64>, writes: &[u64]) -> ComputeBatchAccess {
        let range = |start| IndirectMemoryRange { gpu: GpuRange::new(start, 12).unwrap(), title: None };
        ComputeBatchAccess {
            args: args.map(|start| vec![range(start)]),
            writes: Some(writes.iter().copied().map(range).collect()),
            ..Default::default()
        }
    }

    #[test]
    fn disjoint_writers_and_read_only_direct_dispatches_share_translation() {
        let accesses = [
            access(None, &[100]),
            access(Some(100), &[200]),
            access(None, &[]),
            access(Some(300), &[400]),
            access(Some(500), &[]),
        ];
        let (groups, stats) = compute_indirect_batches(&accesses);
        assert_eq!(groups, [1..5]);
        assert_eq!(stats.merged, 2);
        assert_eq!(stats.shadow_conflicts, 0);
    }

    #[test]
    fn writers_split_before_their_indirect_consumers() {
        let accesses = [
            access(Some(100), &[]),
            access(Some(200), &[300]),
            access(Some(300), &[]),
            access(Some(400), &[]),
        ];
        let (groups, stats) = compute_indirect_batches(&accesses);
        assert_eq!(groups, [0..2, 2..4]);
        assert_eq!(stats.split_writer, 1);
        assert_eq!(stats.merged, 2);
        assert_eq!(stats.shadow_conflicts, 0);
    }

    #[test]
    fn count_buffer_and_title_alias_overlap_split_batches() {
        let range = |gpu, title| IndirectMemoryRange {
            gpu: GpuRange::new(gpu, 4).unwrap(),
            title: GpuRange::new(title, 4),
        };
        let mut accesses = [access(Some(100), &[]), access(Some(200), &[])];
        accesses[0].writes = Some(vec![range(300, 900)]);
        accesses[1].args.as_mut().unwrap().push(range(400, 900));
        let (groups, stats) = compute_indirect_batches(&accesses);
        assert!(groups.is_empty());
        assert_eq!(stats.split_writer, 1);
        assert_eq!(stats.shadow_conflicts, 0);
    }

    /// `VICTORY_METAL_RT_XLATE_BATCH` takes serial encoders with a resolve
    /// dispatch only; the general switch keeps concurrent marker encoders.
    #[test]
    fn rt_xlate_batch_takes_serial_resolve_encoders_only() {
        use IndirectXlateBatch::{Off, On, Shadow};
        let rule = |markers, concurrent, general, rt, early, resolve: bool| {
            compute_xlate_batch_rule(markers, concurrent, general, rt, early, false, false, || resolve)
        };
        // Concurrent marker encoders: the general switch alone, as before.
        assert_eq!(rule(true, true, On, Off, false, false), Some((On, false)));
        assert_eq!(rule(true, true, Shadow, On, false, true), Some((Shadow, false)));
        assert_eq!(rule(true, true, Off, On, false, true), None);
        // Serial encoders: only the ray-resolve switch, only with a resolve dispatch.
        assert_eq!(rule(false, false, On, Off, false, true), None);
        assert_eq!(rule(false, false, Off, On, false, true), Some((On, true)));
        assert_eq!(rule(false, false, Off, Shadow, false, true), Some((Shadow, true)));
        assert_eq!(rule(false, false, Off, On, false, false), None);
        // Every-dispatch concurrent encoders and interval sites are left alone.
        assert_eq!(rule(false, true, On, On, false, true), None);
        assert_eq!(rule(false, false, Off, On, true, true), None);
        // The resolve check is not asked when the switch is off.
        assert_eq!(compute_xlate_batch_rule(false, false, On, Off, false, false, false, || unreachable!()), None);
        assert_eq!(IndirectXlateBatch::parse(None), Off);
        assert_eq!(IndirectXlateBatch::parse(Some("0")), Off);
        assert_eq!(IndirectXlateBatch::parse(Some("shadow")), Shadow);
        assert_eq!(IndirectXlateBatch::parse(Some("1")), On);
    }

    /// `VICTORY_METAL_SKIP_EMPTY_INDIRECT=1` (`classes`) batches the class
    /// translations of serial encoders only; concurrent encoders, interval
    /// sites and marker encoders keep their rules, and a ray-resolve
    /// encoder with the ray switch on keeps the ray-resolve rule.
    #[test]
    fn skip_empty_classes_batch_serial_class_encoders_only() {
        use IndirectXlateBatch::{Off, On, Shadow};
        let rule = |markers, concurrent, general, rt, early, classes, resolve: bool| {
            compute_xlate_batch_rule(markers, concurrent, general, rt, early, false, classes, || resolve)
        };
        assert_eq!(rule(false, false, Off, Off, false, true, false), Some((On, false)));
        assert_eq!(rule(false, false, Off, Off, false, false, false), None);
        assert_eq!(rule(false, true, Off, Off, false, true, false), None);
        assert_eq!(rule(false, false, Off, Off, true, true, false), None);
        assert_eq!(rule(true, true, Off, Off, false, true, false), None);
        assert_eq!(rule(true, true, Shadow, Off, false, true, false), Some((Shadow, false)));
        assert_eq!(rule(false, false, Off, On, false, true, true), Some((On, true)));
        assert_eq!(rule(false, false, Off, Shadow, false, true, true), Some((Shadow, true)));
        assert_eq!(rule(false, false, Off, On, false, true, false), Some((On, false)));
        // The resolve check is not asked with the ray switch off.
        assert_eq!(compute_xlate_batch_rule(false, false, Off, Off, false, false, true, || unreachable!()), Some((On, false)));
    }

    /// The `a1bf269d` class run in a serial encoder (Z3 suite
    /// `formal/empty-indirect-skip`, witness `A_W2_sortraytiles_shape`):
    /// `SortRayTiles` writes every class's arguments, then the classes read
    /// them and store only textures (an empty listed write set). The
    /// classes share one translation after the writer; the writer is not in
    /// the batch.
    #[test]
    fn class_run_shares_one_translation_after_its_argument_writer() {
        let classes: Vec<u64> = (0..32).map(|c| 1000 + 12 * c).collect();
        let mut accesses = vec![access(None, &classes)];
        accesses.extend(classes.iter().map(|&at| access(Some(at), &[])));
        let (groups, stats) = compute_indirect_batches(&accesses);
        assert_eq!(groups, vec![1..33]);
        assert_eq!(stats, ComputeBatchStats { merged: 31, ..ComputeBatchStats::default() });
    }

    /// Z3 mutations `A_M1`/`A_M3`/`A_M2` locked: a class writing a later
    /// class's arguments, an unknown writer and a boundary each end the
    /// class batch before the reader.
    #[test]
    fn class_run_splits_at_writer_unknown_and_boundary() {
        // d1 stores into d2's arguments: d2 starts a new batch.
        let mut writer = vec![access(Some(100), &[112]), access(Some(112), &[]), access(Some(124), &[])];
        let (groups, stats) = compute_indirect_batches(&writer);
        assert_eq!(groups, vec![1..3]);
        assert_eq!(stats.split_writer, 1);
        // An unknown writer between two classes keeps the later one in place.
        writer[0] = access(Some(100), &[]);
        writer[1].writes = None;
        let (groups, stats) = compute_indirect_batches(&writer);
        assert_eq!(groups, vec![0..2]);
        assert_eq!(stats.split_unknown, 1);
        // A helper or title barrier before a class ends the batch.
        let mut boundary = vec![access(Some(100), &[]), access(Some(112), &[]), access(Some(124), &[])];
        boundary[2].boundary_before = true;
        let (groups, stats) = compute_indirect_batches(&boundary);
        assert_eq!(groups, vec![0..2]);
        assert_eq!(stats.split_boundary, 1);
    }

    /// Astra P1 (Z3 mutation `MutIgnoreAliasBacking`): under the `classes`
    /// rule a class storing through a view not proven the sole GPU name of
    /// its bytes is an unknown writer, though its range is disjoint from the
    /// next class's arguments under both names (another view of the same
    /// bytes). Texture-only classes keep their empty write set.
    #[test]
    fn classes_unproven_store_backing_ends_the_batch() {
        let alias = IndirectMemoryRange { gpu: GpuRange::new(0x9000, 12).unwrap(), title: GpuRange::new(0x5000, 12) };
        let untitled = IndirectMemoryRange { gpu: GpuRange::new(0x9000, 12).unwrap(), title: None };
        // Unproven, missing title, or not asked.
        assert_eq!(prove_store_backing(Some(vec![alias]), true, |_, _| false), None);
        assert_eq!(prove_store_backing(Some(vec![untitled]), true, |_, _| unreachable!()), None);
        assert_eq!(prove_store_backing(Some(vec![alias]), true, |_, _| true), Some(vec![alias]));
        assert_eq!(prove_store_backing(Some(vec![alias]), false, |_, _| unreachable!()), Some(vec![alias]));
        assert_eq!(prove_store_backing(Some(Vec::new()), true, |_, _| unreachable!()), Some(Vec::new()));
        assert_eq!(prove_store_backing(None, true, |_, _| unreachable!()), None);
        // d1 stores through the alias; d2 reads its arguments at disjoint
        // title and Metal addresses (the same bytes under another view).
        let mut run = vec![access(Some(100), &[]), access(Some(112), &[]), access(Some(124), &[])];
        run[1].writes = Some(vec![alias]);
        let (groups, stats) = compute_indirect_batches(&run);
        assert_eq!(groups, vec![0..3], "disjoint under both names: the unproven alias merges");
        assert_eq!(stats.merged, 2);
        run[1].writes = prove_store_backing(run[1].writes.take(), true, |_, _| false);
        let (groups, stats) = compute_indirect_batches(&run);
        assert_eq!(groups, vec![0..2]);
        assert_eq!(stats.split_unknown, 1);
        // Texture-only classes lose no merge.
        let mut classes = vec![access(Some(100), &[]), access(Some(112), &[]), access(Some(124), &[])];
        for class in &mut classes {
            class.writes = prove_store_backing(class.writes.take(), true, |_, _| false);
        }
        assert_eq!(compute_indirect_batches(&classes).0, vec![0..3]);
    }

    /// The Series X shape: `GenerateShaderBins` writes the bins' arguments,
    /// then resolve dispatches read one bin each and shade into textures. In
    /// a serial encoder the resolves share one translation after the writer.
    #[test]
    fn resolve_bins_share_one_translation_after_their_writer_in_a_serial_encoder() {
        use ComputeStep::{Dispatch, Translate};
        // The bins at 100, 112, 124, 136 (12-byte dispatch arguments).
        let bins = [100, 112, 124, 136];
        let mut accesses = vec![access(None, &bins)];
        accesses.extend(bins.iter().map(|&bin| access(Some(bin), &[])));
        let (groups, stats) = compute_indirect_batches(&accesses);
        assert_eq!(groups, [1..5]);
        assert_eq!(stats.merged, 3);
        assert_eq!(stats.shadow_conflicts, 0);
        // The grids as the encoder plans them with the batch on: the head
        // keeps its translation, the others dispatch on their records.
        let grids = [Direct, Indirect, Direct, Direct, Direct];
        assert_eq!(
            compute_pass_plan(&grids, false),
            [Dispatch(0), Translate(1), Dispatch(1), Dispatch(2), Dispatch(3), Dispatch(4)]
        );
        // A resolve that also stores into a later bin ends the batch before it.
        accesses[2].writes = Some(vec![IndirectMemoryRange { gpu: GpuRange::new(124, 12).unwrap(), title: None }]);
        let (groups, stats) = compute_indirect_batches(&accesses);
        assert_eq!(groups, [1..3, 3..5]);
        assert_eq!(stats.split_writer, 1);
        // A resolve whose stores are unknown ends it after itself.
        accesses[2].writes = None;
        let (groups, stats) = compute_indirect_batches(&accesses);
        assert_eq!(groups, [1..3, 3..5]);
        assert_eq!(stats.split_unknown, 1);
        // An unknown writer before the first resolve does not matter: the
        // head's translation follows it.
        accesses[2].writes = Some(Vec::new());
        accesses[0].writes = None;
        assert_eq!(compute_indirect_batches(&accesses).0, [1..5]);
    }

    /// `VICTORY_METAL_RT_RESOLVE_EXACT`: off, for another dispatch, or with
    /// the store operands known, nothing changes and the collector is never
    /// asked; `shadow` asks it and keeps the write set unknown; `1` takes
    /// its list, and keeps unknown what it cannot list.
    #[test]
    fn rt_resolve_exact_takes_the_collector_list_for_unknown_resolves_only() {
        use RtResolveExact::{Off, On, Shadow};
        let range = |start| IndirectMemoryRange { gpu: GpuRange::new(start, 12).unwrap(), title: GpuRange::new(start + 0x1000, 12) };
        let stores = || Some(vec![range(100)]);
        let listed = || Some(vec![range(200)]);
        // Whether the dispatch is a resolve is asked only with the switch
        // on and the store operands unknown (Astra P2: zero cost otherwise).
        for mode in [Off, Shadow, On] {
            assert_eq!(resolve_write_set(stores(), WriteList::Ray(mode), || unreachable!(), || unreachable!()), stores());
        }
        for mode in [Shadow, On] {
            assert_eq!(resolve_write_set(None, WriteList::Ray(mode), || false, || unreachable!()), None);
        }
        assert_eq!(resolve_write_set(None, WriteList::Ray(Off), || unreachable!(), || unreachable!()), None);
        let mut asked = false;
        assert_eq!(resolve_write_set(None, WriteList::Ray(Shadow), || true, || { asked = true; listed() }), None);
        assert!(asked);
        assert_eq!(resolve_write_set(None, WriteList::Ray(On), || true, listed), listed());
        assert_eq!(resolve_write_set(None, WriteList::Ray(On), || true, || Some(Vec::new())), Some(Vec::new()));
        assert_eq!(resolve_write_set(None, WriteList::Ray(On), || true, || None), None);
        assert_eq!(RtResolveExact::parse(None), Off);
        assert_eq!(RtResolveExact::parse(Some("0")), Off);
        assert_eq!(RtResolveExact::parse(Some(" shadow ")), Shadow);
        assert_eq!(RtResolveExact::parse(Some("1")), On);
        assert_eq!(RtResolveExact::default(), Off);
    }

    /// Summaries for resolve programs only with the switch on; every
    /// program's with the particle planner, as before.
    #[test]
    fn access_summaries_follow_the_particle_planner_or_resolve_exact() {
        use RtResolveExact::{Off, On, Shadow};
        assert!(access_summaries_wanted(true, Off, || unreachable!()));
        assert!(access_summaries_wanted(true, On, || unreachable!()));
        assert!(!access_summaries_wanted(false, Off, || unreachable!()));
        for mode in [Shadow, On] {
            assert!(access_summaries_wanted(false, mode, || true));
            assert!(!access_summaries_wanted(false, mode, || false));
        }
    }

    /// L8-1 W7: `VICTORY_METAL_INDIRECT_BATCH_RESCUED` takes the collector
    /// only in an `INDIRECT_BATCH_V2` encoder (never one ordered by markers,
    /// concurrent or early) with a live rescuer; a ray-resolve batch keeps
    /// its own rule and the rescuer is asked last. The lever parses alone.
    #[test]
    fn rescued_write_lists_only_in_v2_encoders_with_a_live_rescuer() {
        use super::super::metal_indirect_batch_v2::rule;
        use RtResolveExact::{Off, On, Shadow};
        let modes = [None, Some(RescuedMode::Shadow), Some(RescuedMode::On)];
        for rt in [Off, Shadow, On] {
            for rescued in modes {
                assert_eq!(write_list(true, rt, true, rescued, || unreachable!()), WriteList::Ray(rt));
                assert_eq!(write_list(false, rt, false, rescued, || unreachable!()), WriteList::Off);
            }
            assert_eq!(write_list(false, rt, true, None, || unreachable!()), WriteList::Off);
            for mode in [RescuedMode::Shadow, RescuedMode::On] {
                assert_eq!(write_list(false, rt, true, Some(mode), || false), WriteList::Off);
                assert_eq!(write_list(false, rt, true, Some(mode), || true), WriteList::Rescued(mode));
            }
        }
        // The encoder's `batch_v2` as the planner reads it: markers,
        // concurrent or early encoders, and those with a base rule, are not V2's.
        for v2 in [IndirectXlateBatch::Shadow, IndirectXlateBatch::On] {
            for (base, ordered_elsewhere) in [(None, true), (Some((IndirectXlateBatch::On, false)), false), (Some((v2, true)), false)] {
                let (_, batch_v2) = rule(base, v2, ordered_elsewhere);
                assert_eq!(write_list(false, Off, batch_v2, Some(RescuedMode::On), || unreachable!()), WriteList::Off);
            }
            let (_, batch_v2) = rule(None, v2, false);
            assert_eq!(write_list(false, Off, batch_v2, Some(RescuedMode::On), || true), WriteList::Rescued(RescuedMode::On));
        }
        assert!(WriteList::Rescued(RescuedMode::On).applies() && WriteList::Ray(On).applies());
        assert!(![WriteList::Off, WriteList::Ray(Off), WriteList::Ray(Shadow), WriteList::Rescued(RescuedMode::Shadow)]
            .into_iter().any(WriteList::applies));
        for (value, mode) in [(None, None), (Some("0"), None), (Some("on"), None), (Some(" shadow "), Some(RescuedMode::Shadow)), (Some("1"), Some(RescuedMode::On))] {
            assert_eq!(RescuedMode::parse(value), mode, "{value:?}");
        }
    }

    /// L8-1 W4/W6/F6: a rescued list replaces any unknown write set (whatever
    /// the program) and is marked the collector's (`exact`); known store
    /// operands never ask it, nor a dispatch that cuts its batch anyway;
    /// `shadow` asks it and keeps the set unknown.
    #[test]
    fn rescued_lists_join_unknown_writers_and_shadow_keeps_the_groups() {
        use RescuedMode::{On, Shadow};
        let range = |start| IndirectMemoryRange { gpu: GpuRange::new(start, 12).unwrap(), title: GpuRange::new(start + 0x1000, 12) };
        let listed = || Some(vec![range(200)]);
        for mode in [Shadow, On] {
            let stores = Some(vec![range(100)]);
            assert_eq!(batch_writes(stores.clone(), WriteList::Rescued(mode), false, || unreachable!(), || unreachable!()), (stores, false));
            // A helper or unnamed arguments: the batch ends there, no collect.
            assert_eq!(batch_writes(None, WriteList::Rescued(mode), true, || unreachable!(), || unreachable!()), (None, false));
        }
        assert_eq!(batch_writes(None, WriteList::Ray(RtResolveExact::On), true, || unreachable!(), || unreachable!()), (None, false));
        assert_eq!(resolve_write_set(None, WriteList::Rescued(On), || unreachable!(), listed), listed());
        assert_eq!(batch_writes(None, WriteList::Rescued(On), false, || unreachable!(), listed), (listed(), true));
        assert_eq!(batch_writes(None, WriteList::Rescued(On), false, || unreachable!(), || Some(Vec::new())), (Some(Vec::new()), true));
        assert_eq!(batch_writes(None, WriteList::Rescued(On), false, || unreachable!(), || None), (None, false));
        let mut asked = false;
        assert_eq!(batch_writes(None, WriteList::Rescued(Shadow), false, || unreachable!(), || { asked = true; listed() }), (None, false));
        assert!(asked);
        assert_eq!(batch_writes(None, WriteList::Off, false, || unreachable!(), || unreachable!()), (None, false));
        // Particle/cull shape: indirect dispatches read their own args and
        // store through binding slots the operands do not name.
        let args = [100u64, 112, 124, 136];
        let encoder = |list: WriteList, writes: &dyn Fn(usize) -> Option<Vec<IndirectMemoryRange>>| -> Vec<ComputeBatchAccess> {
            args.iter().enumerate().map(|(n, &at)| {
                let (writes, exact) = batch_writes(None, list, false, || unreachable!(), || writes(n));
                ComputeBatchAccess { args: Some(vec![range(at)]), writes, exact, ..Default::default() }
            }).collect()
        };
        let elsewhere = |n: usize| Some(vec![range(0x8000 + n as u64 * 0x100)]);
        let off = compute_indirect_batches(&encoder(WriteList::Off, &elsewhere));
        assert!(off.0.is_empty());
        assert_eq!(off.1.split_unknown, 4);
        // W6: `shadow` plans exactly what off does.
        assert_eq!(compute_indirect_batches(&encoder(WriteList::Rescued(Shadow), &elsewhere)), off);
        let on = encoder(WriteList::Rescued(On), &elsewhere);
        assert!(on.iter().all(|a| a.exact));
        let (groups, stats) = compute_indirect_batches(&on);
        assert_eq!(groups, [0..4]);
        assert_eq!(stats.merged, 3);
        assert_eq!(super::super::metal_indirect_batch_v2::verified(&on, groups.clone()), groups);
        // The second writes the third's args by title through another Metal buffer.
        let cull = |n: usize| if n == 1 {
            Some(vec![IndirectMemoryRange { gpu: GpuRange::new(0x7_0000, 12).unwrap(), title: GpuRange::new(124 + 0x1000, 12) }])
        } else {
            elsewhere(n)
        };
        let (groups, stats) = compute_indirect_batches(&encoder(WriteList::Rescued(On), &cull));
        assert_eq!(groups, [0..2, 2..4]);
        assert_eq!(stats.split_writer, 1);
    }

    /// L8-1 W4: a rescued list is the collector's (`exact`), so it never
    /// shares a batch with a writer of unproven backing (Astra P1): A stores
    /// bytes C reads through another mapping; B's rescued list joins B and C.
    #[test]
    fn rescued_lists_keep_the_boundary_after_writers_of_unproven_backing() {
        let (writes, exact) = batch_writes(None, WriteList::Rescued(RescuedMode::On), false, || unreachable!(), || {
            Some(vec![IndirectMemoryRange { gpu: GpuRange::new(600, 12).unwrap(), title: None }])
        });
        let mut a = access(Some(100), &[500]);
        a.unproven_backing = true;
        let b = ComputeBatchAccess { args: Some(vec![IndirectMemoryRange { gpu: GpuRange::new(112, 12).unwrap(), title: None }]), writes, exact, ..Default::default() };
        let (groups, stats) = compute_indirect_batches(&[a, b, access(Some(124), &[])]);
        assert_eq!(groups, [1..3], "C's translation must not cross A");
        assert_eq!(stats.split_unknown, 1);
    }

    /// The Series X shape after `GenerateShaderBins`: resolves whose store
    /// operands are unknown cut every batch. The collector's lists join them
    /// when they store elsewhere, and still split before a bin one of them
    /// writes (by title address through another Metal buffer as well).
    #[test]
    fn exact_resolve_write_sets_join_the_batches_unknown_stores_cut() {
        let bins = [100, 112, 124, 136, 148];
        let mut accesses = vec![access(None, &bins)];
        accesses.extend(bins.iter().map(|&bin| access(Some(bin), &[])));
        for access in &mut accesses[1..] {
            access.writes = None;
        }
        let (groups, stats) = compute_indirect_batches(&accesses);
        assert!(groups.is_empty());
        assert_eq!(stats.merged, 0);
        assert_eq!(stats.split_unknown, 5);
        // With `1`: each resolve stores to its own output, past the bins.
        let output = |n: u64| IndirectMemoryRange {
            gpu: GpuRange::new(0x10_000 + n * 0x100, 0x100).unwrap(),
            title: GpuRange::new(0x90_000 + n * 0x100, 0x100),
        };
        let exact: Vec<_> = (1..accesses.len()).map(|n| {
            resolve_write_set(None, WriteList::Ray(RtResolveExact::On), || true, || Some(vec![output(n as u64)]))
        }).collect();
        for (access, writes) in accesses[1..].iter_mut().zip(&exact) {
            access.writes = writes.clone();
        }
        let (groups, stats) = compute_indirect_batches(&accesses);
        assert_eq!(groups, [1..6]);
        assert_eq!(stats.merged, 4);
        assert_eq!(stats.split_unknown, 0);
        assert_eq!(stats.shadow_conflicts, 0);
        // The third resolve also writes the fourth's bin: the batch ends
        // before the fourth, whose translation stays after that writer.
        accesses[3].writes.as_mut().unwrap().push(IndirectMemoryRange { gpu: GpuRange::new(136, 12).unwrap(), title: None });
        let (groups, stats) = compute_indirect_batches(&accesses);
        assert_eq!(groups, [1..4, 4..6]);
        assert_eq!(stats.split_writer, 1);
        // The same through another Metal buffer, named by the title address
        // the fourth's arguments are read at.
        let title_bins = |start: u64| IndirectMemoryRange { gpu: GpuRange::new(start, 12).unwrap(), title: GpuRange::new(start + 0x7000, 12) };
        for (access, &bin) in accesses[1..].iter_mut().zip(&bins) {
            access.args = Some(vec![title_bins(bin)]);
        }
        accesses[3].writes = Some(vec![output(3), IndirectMemoryRange {
            gpu: GpuRange::new(0x50_000, 12).unwrap(),
            title: GpuRange::new(136 + 0x7000, 12),
        }]);
        let (groups, stats) = compute_indirect_batches(&accesses);
        assert_eq!(groups, [1..4, 4..6]);
        assert_eq!(stats.split_writer, 1);
        // `shadow` keeps the resolves unknown: the plan is the one without the switch.
        for access in &mut accesses[1..] {
            access.writes = resolve_write_set(None, WriteList::Ray(RtResolveExact::Shadow), || true, || Some(vec![output(9)]));
        }
        let (groups, stats) = compute_indirect_batches(&accesses);
        assert!(groups.is_empty());
        assert_eq!(stats.split_unknown, 5);
    }

    /// Astra P1: dispatch A stores through static operands to bytes not
    /// proven unaliased (a scatter snapshot, an unregistered `Direct`
    /// wrapper); resolve B, unknown before, now lists its writes; C reads
    /// A's bytes through another mapping, disjoint under both names. The
    /// legacy rule ended the batch at B, so C's translation never crossed
    /// A: it still must not, whichever of A and B comes first.
    #[test]
    fn exact_resolves_keep_the_boundary_after_writers_of_unproven_backing() {
        let unproven = |mut access: ComputeBatchAccess| { access.unproven_backing = true; access };
        let exact = |mut access: ComputeBatchAccess| { access.exact = true; access };
        // A (unproven static writer) -> B (exact) -> C (reads A's alias):
        // batch closes BEFORE B, so A finishes before [B, C] translates C.
        let accesses = [unproven(access(Some(100), &[500])), exact(access(Some(112), &[600])), access(Some(124), &[])];
        let (groups, stats) = compute_indirect_batches(&accesses);
        assert_eq!(groups, [1..3], "A completes before [B, C], so C is not hoisted past A");
        assert_eq!(stats.split_unknown, 1);
        assert_eq!(stats.merged, 1);
        assert_eq!(stats.shadow_conflicts, 0);
        // With A's backing proven the exact list joins all three.
        let mut proven = accesses.each_ref().map(|a| ComputeBatchAccess { args: a.args.clone(), writes: a.writes.clone(), exact: a.exact, ..Default::default() });
        let (groups, stats) = compute_indirect_batches(&proven);
        assert_eq!(groups, [0..3]);
        assert_eq!(stats.merged, 2);
        // Astra E, A, B, R counterexample: E (exact) -> A (unproven writes X=500)
        // -> B (unproven overwrites X via alias Y=700) -> R (reads X=500).
        // Closing before A keeps A's write X alive across B so R splits before R,
        // matching legacy [A, B], [R] instead of hoisting R past B!
        let eabr = [
            exact(access(Some(100), &[400])),
            unproven(access(Some(112), &[500])),
            unproven(access(Some(124), &[700])),
            access(Some(500), &[]),
        ];
        let (groups, stats) = compute_indirect_batches(&eabr);
        assert_eq!(groups, [1..3], "E closes before A, keeping A's write X so [A, B] splits before R");
        assert_eq!(stats.split_unknown, 1);
        assert_eq!(stats.split_writer, 1);
        assert_eq!(stats.shadow_conflicts, 0);
        let mut eabr_legacy = eabr.each_ref().map(|a| ComputeBatchAccess { args: a.args.clone(), writes: a.writes.clone(), ..Default::default() });
        eabr_legacy[0].writes = None;
        assert_eq!(compute_indirect_batches(&eabr_legacy).0, [1..3]);
        // Two-buffer Astra counterexample: E (exact) -> A (proven writes R's
        // count=500) -> B (unproven writes R's args via disjoint alias=700)
        // -> R (reads args=600 + count=500). R must translate AFTER B!
        let mut r_two_buf = access(Some(600), &[]);
        r_two_buf.args.as_mut().unwrap().push(IndirectMemoryRange { gpu: GpuRange::new(500, 4).unwrap(), title: None });
        let two_buf = [
            exact(access(Some(100), &[400])),
            access(Some(112), &[500]),
            unproven(access(Some(124), &[700])),
            r_two_buf,
        ];
        let (groups, stats) = compute_indirect_batches(&two_buf);
        assert_eq!(groups, [0..2], "R must not newly cross unproven B relative to legacy");
        assert_eq!(stats.shadow_conflicts, 0);
        // A writer of unproven backing with no exact member keeps the legacy plan.
        proven[0].exact = false;
        proven[1].unproven_backing = true;
        proven[1].exact = false;
        assert_eq!(compute_indirect_batches(&proven).0, [0..3]);
        // A new batch after the boundary starts clean: consecutive exact members
        // join a later reader.
        let accesses = [
            unproven(access(Some(100), &[500])), exact(access(Some(112), &[600])),
            exact(access(Some(124), &[700])), access(Some(136), &[]),
        ];
        assert_eq!(compute_indirect_batches(&accesses).0, [1..4]);
        // Astra 10-dispatch counterexample: E A U Q F G H V W R.
        // E and F are exact; U, V, W have unproven backing. Visible deps:
        // A->Q, Q->H, G->V, H->W. Legacy batches [V, W, R]; exact must NOT
        // shift R forward into [W, R] (reading between unproven V and W).
        let ten = [
            exact(access(Some(100), &[1000])),       // 0: E
            access(Some(112), &[2000]),              // 1: A -> Q
            unproven(access(Some(124), &[1100])),    // 2: U
            access(Some(2000), &[3000]),             // 3: Q -> H
            exact(access(Some(136), &[1200])),       // 4: F
            access(Some(148), &[4000]),              // 5: G -> V
            access(Some(3000), &[5000]),             // 6: H -> W
            unproven(access(Some(4000), &[1300])),   // 7: V
            unproven(access(Some(5000), &[1400])),   // 8: W
            access(Some(160), &[]),                  // 9: R
        ];
        let (groups, _) = compute_indirect_batches(&ten);
        assert!(
            !groups.iter().any(|r| r.contains(&9) && r.start == 8),
            "R must not hoist to W (between unproven V and W); got {groups:?}",
        );
    }

    #[test]
    fn unknown_writers_title_barriers_and_helpers_end_the_batch() {
        let mut accesses = [
            access(Some(100), &[]), access(None, &[]), access(Some(200), &[]),
            access(Some(300), &[]), access(Some(400), &[]), access(Some(500), &[]),
        ];
        accesses[1].writes = None;
        accesses[3].boundary_before = true;
        accesses[4].boundary_after = true;
        let (groups, stats) = compute_indirect_batches(&accesses);
        assert_eq!(groups, [3..5]);
        assert_eq!(stats.split_unknown, 1);
        assert_eq!(stats.split_boundary, 2);
        assert_eq!(stats.shadow_conflicts, 0);
    }

    #[test]
    fn a_heap_read_does_not_hide_a_statically_bound_buffer_store() {
        use victory_shader::{RootParam, RootType, gfx10, ir};
        use victory_shader::resource::{Address, Descriptor, Resources, Role, Source};
        let code = [0xe030_0000u32, 0, 0xe070_0000, 0, 0xbf81_0000].map(u32::to_le_bytes).concat();
        let insts = gfx10::decode(&code).unwrap().into_iter().map(|machine| ir::Inst {
            fields: machine.fields(false), machine, reads: Vec::new(), writes: Vec::new(),
        }).collect();
        let program = ir::Program {
            wave64: false, vgprs: 16, inputs: Vec::new(),
            blocks: vec![ir::Block { offset: 0, preds: Vec::new(), phis: Vec::new(), insts, exit: ir::Exit::End }],
        };
        let root = |kind, slot| RootParam { root: kind, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: slot, slot };
        let layout = [root(RootType::ResourceHeap, 0), root(RootType::Table, 1)];
        let mut resources = Resources {
            scalar: vec![
                ((0, 3), Address { param: 0, offset: 0, dynamic: Some(ir::Value(1)) }),
                ((0, 4), Address { param: 1, offset: 64, dynamic: None }),
            ],
            descriptors: vec![
                Descriptor { site: (0, 0), role: Role::Resource, source: Source::Loaded { load: (0, 3), first: 0 } },
                Descriptor { site: (0, 1), role: Role::Resource, source: Source::Loaded { load: (0, 4), first: 0 } },
            ],
            ..Resources::default()
        };
        assert_eq!(indirect_write_bindings(&layout, &program, &resources), Some(vec![IndirectWriteBinding::Table { slot: 1, offset: 64 }]));
        resources.descriptors[1].source = Source::Loaded { load: (0, 3), first: 0 };
        assert_eq!(indirect_write_bindings(&layout, &program, &resources), None);
    }

    #[test]
    fn serial_plan_preserves_work_and_reuses_allocation() {
        use ComputeStep::{Dispatch, SkinFill, Translate};
        let grids = [Direct, DispatchGrid::Barrier, Indirect, Dropped, DispatchGrid::SkinFill(8), Direct];
        let mut steps = Vec::with_capacity(32);
        let allocation = steps.as_ptr();
        fill_compute_pass_plan(grids, false, false, &mut steps);
        assert_eq!(steps, [Dispatch(0), Translate(1), Dispatch(1), SkinFill(8), Dispatch(3)]);
        fill_compute_pass_plan([Indirect], false, false, &mut steps);
        assert_eq!(steps, [Translate(0), Dispatch(0)]);
        assert_eq!(steps.as_ptr(), allocation);
    }

    #[test]
    fn dropped_dispatches_leave_no_steps_or_stray_barriers() {
        assert_eq!(
            compute_pass_plan(&[Dropped, Indirect, Dropped], false),
            [ComputeStep::Translate(1), ComputeStep::Dispatch(1)]
        );
        assert!(compute_pass_plan(&[Dropped, Dropped], false).is_empty());
        assert_eq!(compute_pass_plan(&[Direct, Dropped, Direct], false).len(), 2);
    }

    #[test]
    fn value_writes_stay_between_their_dispatches() {
        use ComputeStep::{Barrier, Dispatch, Translate, WriteBuffer};
        let w = DispatchGrid::WriteBuffer;
        // Contiguous writes share one step; serial encoders order it implicitly.
        let grids = [Direct, w(1), w(2), Direct];
        assert_eq!(compute_pass_plan(&grids, false), [Dispatch(0), WriteBuffer { first: 1, end: 3 }, Dispatch(1)]);
        // Concurrent encoders fence it from both neighbours.
        let plan = compute_pass_plan(&grids, true);
        assert_eq!(plan, [Dispatch(0), Barrier, WriteBuffer { first: 1, end: 3 }, Barrier, Dispatch(1)]);
        assert!(ordered(&plan, Dispatch(0), WriteBuffer { first: 1, end: 3 }));
        assert!(ordered(&plan, WriteBuffer { first: 1, end: 3 }, Dispatch(1)));
        assert_eq!(concurrent_cs_plan(&grids), plan);
        // A title barrier between writes keeps two steps, one fence between.
        let grids = [Direct, w(1), DispatchGrid::Barrier, w(3), Direct];
        assert_eq!(compute_pass_plan(&grids, false), [
            Dispatch(0), WriteBuffer { first: 1, end: 2 }, WriteBuffer { first: 3, end: 4 }, Dispatch(1),
        ]);
        assert_eq!(compute_pass_plan(&grids, true), [
            Dispatch(0), Barrier, WriteBuffer { first: 1, end: 2 }, Barrier, WriteBuffer { first: 3, end: 4 }, Barrier, Dispatch(1),
        ]);
        // Indirect translations stay on their own side of a write.
        let grids = [Direct, w(1), Indirect];
        assert_eq!(compute_pass_plan(&grids, true), [
            Dispatch(0), Barrier, WriteBuffer { first: 1, end: 2 }, Barrier, Translate(1), Barrier, Dispatch(1),
        ]);
    }

    #[test]
    fn a_value_write_ends_an_indirect_interval_site() {
        use ComputeStep::{Barrier, Dispatch, TranslateSite, WriteBuffer};
        let grids = [IndirectEarly, DispatchGrid::WriteBuffer(1), IndirectEarly];
        assert_eq!(compute_pass_plan(&grids, false), [
            TranslateSite { first: 0, end: 1 }, Dispatch(0), WriteBuffer { first: 1, end: 2 },
            TranslateSite { first: 1, end: 2 }, Dispatch(1),
        ]);
        assert_eq!(concurrent_cs_plan(&grids), [
            TranslateSite { first: 0, end: 1 }, Barrier, Dispatch(0), Barrier, WriteBuffer { first: 1, end: 2 }, Barrier,
            TranslateSite { first: 1, end: 2 }, Barrier, Dispatch(1),
        ]);
    }

    #[test]
    fn value_writes_leave_the_rest_of_the_plan_unchanged() {
        // Without writes (the lever off) the plan is the base one; with them,
        // only their steps are added, in their places.
        let base = [Direct, DispatchGrid::Barrier, Indirect, Dropped, DispatchGrid::SkinFill(8), Direct];
        let with = [Direct, DispatchGrid::WriteBuffer(1), DispatchGrid::Barrier, Indirect, Dropped,
            DispatchGrid::SkinFill(8), DispatchGrid::WriteBuffer(9), Direct];
        let plan = compute_pass_plan(&with, false);
        let (writes, rest): (Vec<_>, Vec<_>) = plan.iter().copied()
            .partition(|step| matches!(step, ComputeStep::WriteBuffer { .. }));
        assert_eq!(rest, compute_pass_plan(&base, false));
        assert_eq!(writes, [ComputeStep::WriteBuffer { first: 1, end: 2 }, ComputeStep::WriteBuffer { first: 9, end: 10 }]);
        assert_eq!(plan[1], writes[0]);
        assert_eq!(plan[plan.len() - 2], writes[1]);
    }

    #[test]
    fn concurrent_dispatches_only_barrier_at_title_barriers_and_translations() {
        use ComputeStep::{Barrier, Dispatch, Translate};
        let grids = [Direct, Direct, DispatchGrid::Barrier, Direct, Indirect, Direct];
        assert_eq!(compute_pass_plan(&grids, true), [
            Dispatch(0), Dispatch(1), Barrier, Dispatch(2), Barrier,
            Translate(3), Barrier, Dispatch(3), Dispatch(4),
        ]);
        assert_eq!(compute_pass_plan(&[Indirect], true), [Barrier, Translate(0), Barrier, Dispatch(0)]);
        assert_eq!(compute_pass_plan(&grids, false), [
            Dispatch(0), Dispatch(1), Dispatch(2), Translate(3), Dispatch(3), Dispatch(4),
        ]);
    }

    #[test]
    fn indirect_interval_parses_off_by_default() {
        assert_eq!(IndirectInterval::parse(None), IndirectInterval::Off);
        assert_eq!(IndirectInterval::parse(Some("0")), IndirectInterval::Off);
        assert_eq!(IndirectInterval::parse(Some("2")), IndirectInterval::Off);
        assert_eq!(IndirectInterval::parse(Some(" 1 ")), IndirectInterval::On);
        assert_eq!(IndirectInterval::parse(Some("shadow")), IndirectInterval::Shadow);
    }

    #[test]
    fn early_translations_share_one_site_at_their_interval_start() {
        use ComputeStep::{Barrier, Dispatch, TranslateSite};
        let grids = [Direct, IndirectEarly, IndirectEarly, DispatchGrid::Barrier, IndirectEarly, Direct, IndirectEarly];
        assert_eq!(compute_pass_plan(&grids, false), [
            TranslateSite { first: 1, end: 3 }, Dispatch(0), Dispatch(1), Dispatch(2),
            TranslateSite { first: 3, end: 6 }, Dispatch(3), Dispatch(4), Dispatch(5),
        ]);
        // Concurrent: one fence after each site and none around the
        // interval's dispatches; the title barrier stays.
        assert_eq!(compute_pass_plan(&grids, true), [
            TranslateSite { first: 1, end: 3 }, Barrier, Dispatch(0), Dispatch(1), Dispatch(2), Barrier,
            TranslateSite { first: 3, end: 6 }, Barrier, Dispatch(3), Dispatch(4), Dispatch(5),
        ]);
        // A dropped dispatch inside a site is not translated (no batch).
        assert_eq!(compute_pass_plan(&[IndirectEarly, Dropped, IndirectEarly], false), [
            TranslateSite { first: 0, end: 3 }, Dispatch(0), Dispatch(2),
        ]);
    }

    #[test]
    fn a_kept_translation_closes_its_interval_site() {
        use ComputeStep::{Barrier, Dispatch, SkinFill, Translate, TranslateSite};
        // After an open site, later dispatches keep their own translations:
        // a site covers consecutive dispatches only.
        assert_eq!(compute_pass_plan(&[IndirectEarly, Indirect, IndirectEarly], false), [
            TranslateSite { first: 0, end: 1 }, Dispatch(0), Translate(1), Dispatch(1), Translate(2), Dispatch(2),
        ]);
        // Before it opens, a kept translation leaves the site free to open.
        assert_eq!(compute_pass_plan(&[Indirect, IndirectEarly], false), [
            TranslateSite { first: 1, end: 2 }, Translate(0), Dispatch(0), Dispatch(1),
        ]);
        assert_eq!(compute_pass_plan(&[Indirect, IndirectEarly], true), [
            TranslateSite { first: 1, end: 2 }, Barrier, Translate(0), Barrier, Dispatch(0), Dispatch(1),
        ]);
        // A skin fill ends the interval.
        assert_eq!(compute_pass_plan(&[IndirectEarly, DispatchGrid::SkinFill(7), IndirectEarly], false), [
            TranslateSite { first: 0, end: 1 }, Dispatch(0), SkinFill(7), TranslateSite { first: 1, end: 2 }, Dispatch(1),
        ]);
    }

    #[test]
    fn xlate_rolling_sites_parse_and_place() {
        assert_eq!(XlateRollingSites::parse(None), XlateRollingSites::Off);
        assert_eq!(XlateRollingSites::parse(Some("0")), XlateRollingSites::Off);
        assert_eq!(XlateRollingSites::parse(Some("on")), XlateRollingSites::Off);
        assert_eq!(XlateRollingSites::parse(Some(" 1 ")), XlateRollingSites::On);
        assert_eq!(XlateRollingSites::parse(Some("shadow")), XlateRollingSites::Shadow);
        let places = |rolling: bool, hoistable: &[bool]| {
            let mut sites = IntervalSites::new(rolling);
            hoistable.iter().map(|&h| sites.place(h)).collect::<Vec<_>>()
        };
        use SitePlace::{Early, InPlace, Restart};
        // The base: one kept after the site opened keeps every later one in place.
        assert_eq!(places(false, &[true, false, true, true]), [Early, InPlace, InPlace, InPlace]);
        assert_eq!(places(false, &[false, true, true]), [InPlace, Early, Early]);
        // Rolling: each kept translation opens a site the later ones join.
        assert_eq!(places(true, &[true, false, true, true]), [Early, Restart, Early, Early]);
        assert_eq!(places(true, &[false, true, false, false, true]), [Restart, Early, Restart, Restart, Early]);
        // Every hoistable translation in the base is hoistable under rolling too.
        let mut sites = IntervalSites::new(true);
        assert_eq!(sites.place(false), Restart);
        sites.clear();
        assert!(!sites.open());
        assert_eq!(sites.place(true), Early);
    }

    #[test]
    fn a_rolling_site_translates_in_place_and_takes_later_ones() {
        use ComputeStep::{Barrier, Dispatch, TranslateSite};
        // The base plan of a kept translation, with its site joined by the next two.
        assert_eq!(compute_pass_plan(&[IndirectEarly, IndirectSite, IndirectEarly, IndirectEarly], false), [
            TranslateSite { first: 0, end: 1 }, Dispatch(0), TranslateSite { first: 1, end: 4 }, Dispatch(1), Dispatch(2), Dispatch(3),
        ]);
        // Concurrent: the site keeps the fences of the translation it was,
        // and the dispatches that joined it run with no fence of ours.
        let grids = [Direct, IndirectSite, IndirectEarly, DispatchGrid::Barrier, IndirectSite, IndirectEarly, Direct, IndirectSite];
        let plan = compute_pass_plan(&grids, true);
        assert_eq!(plan, [
            Dispatch(0), Barrier, TranslateSite { first: 1, end: 3 }, Barrier, Dispatch(1), Dispatch(2), Barrier,
            TranslateSite { first: 3, end: 5 }, Barrier, Dispatch(3), Dispatch(4), Dispatch(5), Barrier,
            TranslateSite { first: 6, end: 7 }, Barrier, Dispatch(6),
        ]);
        // Against every translation in place: the two fences of each that joined are gone.
        let base: Vec<_> = grids.iter().map(|&g| if matches!(g, IndirectSite | IndirectEarly) { Indirect } else { g }).collect();
        let base = compute_pass_plan(&base, true);
        let count = |plan: &[ComputeStep]| plan.iter().filter(|s| **s == Barrier).count();
        assert_eq!(count(&base) - count(&plan), 2 * 2);
        // A later kept translation in the interval closes the site as before.
        assert_eq!(compute_pass_plan(&[IndirectSite, IndirectEarly, Indirect, IndirectEarly], false), [
            TranslateSite { first: 0, end: 2 }, Dispatch(0), Dispatch(1), ComputeStep::Translate(2), Dispatch(2), ComputeStep::Translate(3), Dispatch(3),
        ]);
    }

    /// The dispatches whose arena records the plan writes, as `metal_render`
    /// runs it: a `Translate` at a batch head writes the whole batch, a
    /// `TranslateSite` its site's interval dispatches. Panics when a batch's
    /// head never runs (its members, `Direct` in the plan, would read
    /// unwritten records).
    fn translated_by(grids: &[DispatchGrid], batches: &[std::ops::Range<usize>], concurrent: bool) -> Vec<usize> {
        let mut grouped = grids.to_vec();
        for range in batches {
            for grid in &mut grouped[range.start + 1..range.end] {
                if *grid == Indirect {
                    *grid = Direct;
                }
            }
        }
        let mut batches = batches.iter().peekable();
        let mut done = Vec::new();
        for step in compute_pass_plan(&grouped, concurrent) {
            match step {
                ComputeStep::Translate(n) => match batches.next_if(|range| range.start == n) {
                    Some(range) => done.extend(range.clone().filter(|&k| grids[k] == Indirect)),
                    None => done.push(n),
                },
                ComputeStep::TranslateSite { first, end } => {
                    done.extend((first..end).filter(|&k| matches!(grids[k], IndirectEarly | IndirectSite)));
                }
                _ => {}
            }
        }
        assert!(batches.next().is_none(), "a batch whose head never translates: {grids:?}");
        done.sort_unstable();
        done
    }

    /// W12-157 Astra P1: `VICTORY_METAL_INDIRECT_XLATE_BATCH=1` on a marker
    /// encoder with a rolling site. A site S joined by B, then C and D kept
    /// in place (lone sites back to `Indirect`): a general batch over S..D
    /// would make C and D `Direct` behind S, whose translation is a site, so
    /// nothing writes their records. The rule takes no such encoder, and a
    /// batch whose head is translated at a site is dropped.
    #[test]
    fn marker_xlate_batch_never_skips_translations_behind_a_rolling_site() {
        use IndirectXlateBatch::{Off, On};
        let grids = [IndirectSite, IndirectEarly, Indirect, Indirect];
        assert_eq!(compute_xlate_batch_rule(true, true, On, Off, true, true, false, || false), None);
        assert_eq!(compute_xlate_batch_rule(false, false, Off, On, true, true, true, || true), None);
        // Without a rolling site the marker rule is as before.
        assert_eq!(compute_xlate_batch_rule(true, true, On, Off, true, false, false, || false), Some((On, false)));
        let every: Vec<usize> = (0..grids.len()).collect();
        // One batch, as `compute_indirect_batches` may group it.
        let one = |range: std::ops::Range<usize>| std::iter::once(range).collect::<Vec<_>>();
        for concurrent in [false, true] {
            // Over S..D: its head never runs.
            let unfiltered = std::panic::catch_unwind(|| translated_by(&grids, &one(0..4), concurrent));
            assert!(unfiltered.is_err(), "the unguarded batch loses C and D");
            let kept: Vec<_> = translated_batches(&grids, one(0..4)).collect();
            assert!(kept.is_empty());
            assert_eq!(translated_by(&grids, &kept, concurrent), every);
            // A batch of C and D alone stays: C's translation writes both.
            let kept: Vec<_> = translated_batches(&grids, one(2..4)).collect();
            assert_eq!(kept, one(2..4));
            assert_eq!(translated_by(&grids, &kept, concurrent), every);
        }
        // The base interval's site heads no batch either.
        let base = [IndirectEarly, Indirect, Indirect];
        assert_eq!(translated_batches(&base, one(0..3)).count(), 0);
        // `xlate_would_merge` counts only the batches kept: the dropped one saves nothing.
        let accesses = [access(Some(100), &[]), access(Some(200), &[]), access(Some(300), &[])];
        let (groups, stats) = compute_indirect_batches(&accesses);
        assert_eq!((groups.clone(), stats.merged), (one(0..3), 2));
        let kept: u64 = translated_batches(&base, groups).map(|range| batch_merges(&accesses, range)).sum();
        assert_eq!(kept, 0);
    }

    /// W12-157 Astra P2: `shadow` counts the rolling plan against the
    /// encoder's own, not every joined translation: a translation the base
    /// rule already moved to its interval's site saves nothing.
    #[test]
    fn rolling_savings_are_the_delta_against_the_base_plan() {
        // Kept, then hoistable: the base already hoists the second to the
        // interval's site, fenced from the dispatches as the kept one's
        // site is. Rolling only folds the two translation steps into one:
        // no barrier saved, where counting the joiner would claim two.
        let base = compute_pass_plan(&[Indirect, IndirectEarly], true);
        let rolled = compute_pass_plan(&[IndirectSite, IndirectEarly], true);
        assert_eq!(rolling_savings(&base, &rolled), RollingSavings { sites: 1, barriers: 0 });
        // Hoistable, kept, hoistable twice: the base pays two more in-place translations.
        let base = compute_pass_plan(&[IndirectEarly, Indirect, Indirect, Indirect], true);
        let rolled = compute_pass_plan(&[IndirectEarly, IndirectSite, IndirectEarly, IndirectEarly], true);
        assert_eq!(rolling_savings(&base, &rolled), RollingSavings { sites: 2, barriers: 4 });
        // Serial: no barriers to save.
        let base = compute_pass_plan(&[IndirectEarly, Indirect, Indirect], false);
        let rolled = compute_pass_plan(&[IndirectEarly, IndirectSite, IndirectEarly], false);
        assert_eq!(rolling_savings(&base, &rolled), RollingSavings { sites: 1, barriers: 0 });
    }

    #[test]
    fn concurrent_cs_selects_multi_encoders_by_first_hash() {
        for mode in [Some("0"), Some("garbage")] {
            assert_eq!(ConcurrentCsConfig::parse(mode, None, None).select(3, "aa"), None);
            assert_eq!(ConcurrentCsConfig::parse(mode, None, None).select(3, CONCURRENT_CS_HEADS[0]), None);
        }
        let all = ConcurrentCsConfig::parse(Some("1"), Some(" ALL "), None);
        assert_eq!(all.select(1, "aa"), None);
        assert_eq!(all.select(2, "aa"), Some(ConcurrentCs::Markers));
        let filtered = ConcurrentCsConfig::parse(Some("2"), Some(" AA, bb, "), Some("BB, cc"));
        assert_eq!(filtered.select(2, "aa"), Some(ConcurrentCs::EveryDispatch));
        assert_eq!(filtered.select(2, "bb"), None);
        assert_eq!(filtered.select(2, "dd"), None);
        assert_eq!(ConcurrentCsConfig::parse(Some("1"), Some("all"), Some("dd")).select(2, "dd"), None);
    }

    #[test]
    fn concurrent_cs_takes_only_its_heads_by_default() {
        // Unset is mode 1 with list boundary barriers.
        let default = ConcurrentCsConfig::parse(None, None, None);
        assert!(default.list_boundary_barriers());
        for head in CONCURRENT_CS_HEADS {
            assert_eq!(default.select(2, head), Some(ConcurrentCs::Markers), "{head}");
            assert_eq!(default.select(2, &head.to_ascii_uppercase()), Some(ConcurrentCs::Markers), "{head}");
            assert!(default.takes(head));
        }
        // The exposure chain whose reduction raced stays serial.
        assert_eq!(default.choose(10, "5e436c09d90ed218"), Err(SerialCs::NotOnly));
        assert_eq!(default.choose(2, "aa"), Err(SerialCs::NotOnly));
        assert!(!default.takes("5e436c09d90ed218"));
        // A skip still applies to a default head.
        let skipped = ConcurrentCsConfig::parse(Some("1"), None, Some(CONCURRENT_CS_HEADS[0]));
        assert_eq!(skipped.choose(2, CONCURRENT_CS_HEADS[0]), Err(SerialCs::Skipped));
        assert_eq!(skipped.choose(2, CONCURRENT_CS_HEADS[1]), Ok(ConcurrentCs::Markers));
    }

    #[test]
    fn a_run_takes_a_value_write_only_into_an_encoder_of_the_same_mode() {
        // `[allowlisted A, write, unlisted B]`: B keeps its own serial
        // encoder, so the write cannot make B concurrent with A's encoder
        // (and with a next list's C, whose boundary barrier follows B).
        let default = ConcurrentCsConfig::parse(None, None, None);
        let (a, b) = (CONCURRENT_CS_HEADS[0], "5e436c09d90ed218");
        assert!(!default.joins_across_write(a, b));
        // Nor the other way: an unlisted head does not make A serial.
        assert!(!default.joins_across_write(b, a));
        // Same mode on both sides: one encoder, as without the write.
        assert!(default.joins_across_write(a, CONCURRENT_CS_HEADS[1]));
        assert!(default.joins_across_write(b, "aa"));
        // A skipped head is serial like an unlisted one.
        let skipped = ConcurrentCsConfig::parse(Some("1"), None, Some(CONCURRENT_CS_HEADS[0]));
        assert!(skipped.joins_across_write(a, b));
        assert!(!skipped.joins_across_write(a, CONCURRENT_CS_HEADS[1]));
        // Off: every encoder is serial.
        let off = ConcurrentCsConfig::parse(Some("0"), None, None);
        assert!(off.joins_across_write(a, b));
    }

    #[test]
    fn a_merged_pass_is_concurrent_only_when_every_part_is() {
        let default = ConcurrentCsConfig::parse(None, None, None);
        let (a, b) = (CONCURRENT_CS_HEADS[0], CONCURRENT_CS_HEADS[1]);
        assert!(default.joins_across_write(a, b));
        // `[allowlisted A (one multi-record indirect dispatch), write,
        // allowlisted B]`: two dispatches, but A alone is serial, so its
        // records keep their order.
        assert_eq!(default.choose(2, a), Ok(ConcurrentCs::Markers));
        assert_eq!(default.choose_across_writes(2, a, [(1, a), (1, b)]), Err(SerialCs::WriteParts));
        assert_eq!(default.choose_across_writes(3, a, [(1, a), (2, b)]), Err(SerialCs::WriteParts));
        assert_eq!(default.choose_across_writes(3, a, [(2, a), (1, b)]), Err(SerialCs::WriteParts));
        // Every part concurrent in the run's mode: concurrent.
        assert_eq!(default.choose_across_writes(4, a, [(2, a), (2, b)]), Ok(ConcurrentCs::Markers));
        // A part with nothing encoded (its indirect translation failed) is no encoder.
        assert_eq!(default.choose_across_writes(2, a, [(2, a), (0, b)]), Ok(ConcurrentCs::Markers));
        // An unlisted part is serial on its own.
        assert_eq!(default.choose_across_writes(4, a, [(2, a), (2, "5e436c09d90ed218")]), Err(SerialCs::WriteParts));
        // A serial run stays serial for its own reason.
        assert_eq!(default.choose_across_writes(4, "aa", [(2, "aa"), (2, "aa")]), Err(SerialCs::NotOnly));
        let off = ConcurrentCsConfig::parse(Some("0"), None, None);
        assert_eq!(off.choose_across_writes(4, a, [(2, a), (2, b)]), Err(SerialCs::Off));
        // The particle head by hazards: each part must be hazards too.
        let particle = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("1"));
        assert_eq!(particle.choose_across_writes(4, PARTICLE_HEAD, [(2, PARTICLE_HEAD), (2, a)]), Err(SerialCs::WriteParts));
        assert_eq!(particle.choose_across_writes(4, PARTICLE_HEAD, [(2, PARTICLE_HEAD), (2, PARTICLE_HEAD)]), Ok(ConcurrentCs::Hazards));
    }

    /// `VICTORY_METAL_HOIST_WRITES_ONLY` (Z3 `hoist-writes-only`, P2): the
    /// `4e65e428` pass (18 dispatches, a write, the single `b7953a05`, a
    /// write, 32 `a1bf269d`) is concurrent by hazards; `Markers` still keeps
    /// a single part serial (`MutSinglePartInMarkers`: three single parts).
    #[test]
    fn z3_single_parts_join_only_a_hazards_encoder() {
        let (a, b, c) = ("4e65e428aaaaaaaa", "b7953a05bbbbbbbb", "a1bf269dcccccccc");
        let parts = [(18, a), (1, b), (32, c)];
        let all = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("all"));
        assert_eq!(all.choose_across_writes(51, a, parts), Err(SerialCs::WriteParts));
        let single = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("all")).with_single_parts();
        assert_eq!(single.choose_across_writes(51, a, parts), Ok(ConcurrentCs::Hazards));
        // A part with nothing encoded is still no part; a lone dispatch is
        // still `Single`.
        assert_eq!(single.choose_across_writes(18, a, [(18, a), (0, b)]), Ok(ConcurrentCs::Hazards));
        assert_eq!(single.choose(1, b), Err(SerialCs::Single));
        // A single part whose own head is not ordered by hazards stays apart.
        let particle = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("1")).with_single_parts();
        assert_eq!(particle.choose_across_writes(3, PARTICLE_HEAD, [(2, PARTICLE_HEAD), (1, b)]), Err(SerialCs::WriteParts));
        assert_eq!(particle.choose_across_writes(3, PARTICLE_HEAD, [(2, PARTICLE_HEAD), (1, PARTICLE_HEAD)]), Ok(ConcurrentCs::Hazards));
        // Markers: single parts keep the merged encoder serial.
        let (x, y) = (CONCURRENT_CS_HEADS[0], CONCURRENT_CS_HEADS[1]);
        let markers = ConcurrentCsConfig::parse(None, None, None).with_single_parts();
        assert_eq!(markers.choose_across_writes(3, x, [(1, x), (1, y), (1, x)]), Err(SerialCs::WriteParts));
        assert_eq!(markers.choose_across_writes(4, x, [(2, x), (2, y)]), Ok(ConcurrentCs::Markers));
        // Shadow counts what live would do, single parts included.
        let shadow = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("shadow-all")).with_single_parts();
        assert!(shadow.hazards_shadow_across_writes(a, parts));
        let shadow_base = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("shadow-all"));
        assert!(!shadow_base.hazards_shadow_across_writes(a, parts));
    }

    #[test]
    fn concurrent_cs_list_boundary_barriers_follow_the_mode() {
        let parse = |mode| ConcurrentCsConfig::parse(mode, None, None);
        assert!(parse(None).list_boundary_barriers());
        assert!(parse(Some("1")).list_boundary_barriers());
        assert!(parse(Some("2")).list_boundary_barriers());
        // The diagnostic: mode 1's encoders, no boundary barriers.
        let diagnostic = parse(Some("3"));
        assert!(!diagnostic.list_boundary_barriers());
        assert_eq!(diagnostic.select(2, CONCURRENT_CS_HEADS[0]), Some(ConcurrentCs::Markers));
        // Off: no barrier and no concurrent encoder, as before the lever.
        for mode in [Some("0"), Some("garbage")] {
            assert!(!parse(mode).list_boundary_barriers());
            assert_eq!(parse(mode).select(2, "aa"), None);
            assert!(!parse(mode).takes(CONCURRENT_CS_HEADS[0]));
        }
    }

    #[test]
    fn particle_concurrent_parses_cull_by_default() {
        for value in [None, Some(""), Some(" ")] {
            assert_eq!(ParticleConcurrent::parse(value), ParticleConcurrent::On(HazardScope::Cull), "{value:?}");
        }
        for value in [Some("0"), Some(" 0 "), Some("off"), Some("false"), Some("2"), Some("on"), Some("Shadow")] {
            assert_eq!(ParticleConcurrent::parse(value), ParticleConcurrent::Off, "{value:?}");
        }
        assert_eq!(ParticleConcurrent::parse(Some(" 1 ")), ParticleConcurrent::On(HazardScope::Particle));
        assert_eq!(ParticleConcurrent::parse(Some("shadow")), ParticleConcurrent::Shadow(HazardScope::Particle));
    }

    #[test]
    fn particle_concurrent_off_or_shadow_leaves_every_choice_as_before() {
        let heads = [PARTICLE_HEAD, "5e436c09d90ed218", CONCURRENT_CS_HEADS[0], "aa"];
        for (mode, only, skip) in [
            (None, None, None), (Some("0"), None, None), (Some("1"), Some("all"), None),
            (Some("2"), None, None), (Some("3"), None, None), (Some("1"), Some(PARTICLE_HEAD), None),
            (None, None, Some(PARTICLE_HEAD)),
        ] {
            let base = ConcurrentCsConfig::parse(mode, only, skip);
            for value in [Some("0"), Some("off"), Some("shadow"), Some("shadow-cull"), Some("shadow-all"), Some("garbage")] {
                let config = ConcurrentCsConfig::parse(mode, only, skip).with_particle(value);
                assert_eq!(config.list_boundary_barriers(), base.list_boundary_barriers());
                for head in heads {
                    for count in [1, 2, 3] {
                        assert_eq!(config.choose(count, head), base.choose(count, head), "{mode:?} {only:?} {value:?} {head}");
                    }
                    assert!(!config.hazards(head));
                    assert_eq!(config.takes(head), base.takes(head));
                }
            }
        }
        // Shadow counts for the particle head only.
        let shadow = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("shadow"));
        assert!(shadow.hazards_shadow(2, PARTICLE_HEAD));
        assert!(shadow.hazards_shadow(270, &PARTICLE_HEAD.to_ascii_uppercase()));
        assert!(shadow.shadow_head(PARTICLE_HEAD));
        assert!(!shadow.hazards_shadow(2, CONCURRENT_CS_HEADS[0]));
        assert!(!shadow.shadow_head(CONCURRENT_CS_HEADS[0]));
        assert!(!ConcurrentCsConfig::parse(None, None, None).with_particle(Some("1")).hazards_shadow(2, PARTICLE_HEAD));
        assert!(!ConcurrentCsConfig::parse(None, None, None).with_particle(Some("1")).shadow_head(PARTICLE_HEAD));
    }

    #[test]
    fn particle_shadow_counts_exactly_what_on_would_order_by_hazards() {
        // Shadow asks the live chooser with the switch at `1`: whenever that
        // takes the encoder by hazards, shadow counts it, and never else.
        let heads = [PARTICLE_HEAD, CONCURRENT_CS_HEADS[0], "aa"];
        for (mode, only, skip) in [
            (None, None, None), (Some("0"), None, None), (Some("1"), Some("all"), None), (Some("2"), None, None),
            (Some("2"), Some("all"), None), (Some("3"), None, None), (Some("1"), Some(PARTICLE_HEAD), None),
            (None, None, Some(PARTICLE_HEAD)), (Some("1"), Some("aa"), None),
        ] {
            let shadow = ConcurrentCsConfig::parse(mode, only, skip).with_particle(Some("shadow"));
            let on = ConcurrentCsConfig::parse(mode, only, skip).with_particle(Some("1"));
            for head in heads {
                for count in [0, 1, 2, 3, 270] {
                    let expected = on.choose(count, head) == Ok(ConcurrentCs::Hazards);
                    assert_eq!(shadow.hazards_shadow(count, head), expected, "{mode:?} {only:?} {skip:?} {head} {count}");
                }
            }
        }
        // The cases the counterfactual must refuse.
        for (mode, skip) in [(Some("0"), None), (Some("2"), None), (None, Some(PARTICLE_HEAD))] {
            let shadow = ConcurrentCsConfig::parse(mode, None, skip).with_particle(Some("shadow"));
            assert!(!shadow.hazards_shadow(2, PARTICLE_HEAD), "{mode:?} {skip:?}");
        }
        let shadow = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("shadow"));
        assert!(!shadow.hazards_shadow(1, PARTICLE_HEAD));
    }

    #[test]
    fn particle_concurrent_on_takes_only_the_particle_head_by_hazards() {
        let on = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("1"));
        assert_eq!(on.choose(2, PARTICLE_HEAD), Ok(ConcurrentCs::Hazards));
        assert_eq!(on.choose(270, &PARTICLE_HEAD.to_ascii_uppercase()), Ok(ConcurrentCs::Hazards));
        assert!(on.hazards(PARTICLE_HEAD));
        assert!(on.takes(PARTICLE_HEAD));
        assert!(on.list_boundary_barriers());
        assert_eq!(on.choose(1, PARTICLE_HEAD), Err(SerialCs::Single));
        // The other encoders keep their modes.
        for head in CONCURRENT_CS_HEADS {
            assert_eq!(on.choose(2, head), Ok(ConcurrentCs::Markers));
        }
        assert_eq!(on.choose(10, "5e436c09d90ed218"), Err(SerialCs::NotOnly));
        // Named by ONLY (the racy ceiling probe), it is still ordered by hazards.
        let named = ConcurrentCsConfig::parse(Some("1"), Some(PARTICLE_HEAD), None).with_particle(Some("1"));
        assert_eq!(named.choose(2, PARTICLE_HEAD), Ok(ConcurrentCs::Hazards));
        // Off, the control mode and a skip keep it as they say.
        assert_eq!(ConcurrentCsConfig::parse(Some("0"), None, None).with_particle(Some("1")).choose(2, PARTICLE_HEAD), Err(SerialCs::Off));
        assert_eq!(ConcurrentCsConfig::parse(Some("2"), Some("all"), None).with_particle(Some("1")).choose(2, PARTICLE_HEAD),
            Ok(ConcurrentCs::EveryDispatch));
        assert_eq!(ConcurrentCsConfig::parse(Some("2"), None, None).with_particle(Some("1")).choose(2, PARTICLE_HEAD),
            Err(SerialCs::NotOnly));
        let skipped = ConcurrentCsConfig::parse(None, None, Some(PARTICLE_HEAD)).with_particle(Some("1"));
        assert_eq!(skipped.choose(2, PARTICLE_HEAD), Err(SerialCs::Skipped));
        assert!(!skipped.hazards(PARTICLE_HEAD));
    }

    use super::super::metal_indirect_classes::CLASS_HEADS;

    /// The `4e65e428` encoder as `VICTORY_METAL_COPY_BUFFER_IN_CS` merged
    /// it: (encoded dispatches, first pipeline) of each part between writes.
    const CLASS_PARTS: [(usize, &str); 3] = [(18, CLASS_HEADS[0]), (1, CLASS_HEADS[1]), (36, CLASS_HEADS[2])];

    #[test]
    fn indirect_classes_off_keeps_the_base_choice() {
        let heads = CLASS_HEADS.into_iter().chain(CONCURRENT_CS_HEADS).chain([PARTICLE_HEAD, CULL_HEADS[0], "5e436c09d90ed218"]);
        for head in heads {
            for (mode, only, skip) in [(None, None, None), (Some("0"), None, None), (Some("2"), None, None), (Some("1"), Some("all"), None)] {
                for particle in [None, Some(""), Some("shadow"), Some("0")] {
                    let base = ConcurrentCsConfig::parse(mode, only, skip).with_particle(particle);
                    for value in [None, Some("0"), Some(""), Some("garbage")] {
                        let off = ConcurrentCsConfig::parse(mode, only, skip).with_particle(particle).with_classes(value);
                        for count in [1, 2, 55] {
                            assert_eq!(off.choose(count, head), base.choose(count, head), "{head} {mode:?} {particle:?} {value:?}");
                            assert_eq!(off.hazards_shadow(count, head), base.hazards_shadow(count, head));
                        }
                        assert_eq!(off.shadow_head(head), base.shadow_head(head));
                        assert_eq!(off.joins_across_write(head, CLASS_HEADS[2]), base.joins_across_write(head, CLASS_HEADS[2]));
                        assert_eq!(off.joins_across_write_as_live(head, CLASS_HEADS[2]),
                            base.joins_across_write_as_live(head, CLASS_HEADS[2]));
                        assert!(!off.indirect_census(head));
                    }
                }
            }
        }
        // The base keeps the class chains serial.
        let base = ConcurrentCsConfig::parse(None, None, None).with_particle(None);
        for head in CLASS_HEADS {
            assert_eq!(base.choose(32, head), Err(SerialCs::NotOnly));
        }
    }

    #[test]
    fn indirect_classes_on_orders_only_the_class_chains_by_hazards() {
        let on = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("")).with_classes(Some("1"));
        for head in CLASS_HEADS {
            assert_eq!(on.choose(2, head), Ok(ConcurrentCs::Hazards), "{head}");
            assert_eq!(on.choose(55, &head.to_ascii_uppercase()), Ok(ConcurrentCs::Hazards));
            assert!(on.hazards(head) && on.indirect_census(head) && !on.shadow_head(head));
            assert_eq!(on.choose(1, head), Err(SerialCs::Single));
        }
        assert!(on.list_boundary_barriers());
        // Every other encoder keeps its mode.
        for head in CONCURRENT_CS_HEADS {
            assert_eq!(on.choose(2, head), Ok(ConcurrentCs::Markers));
        }
        assert_eq!(on.choose(2, PARTICLE_HEAD), Ok(ConcurrentCs::Hazards));
        assert_eq!(on.choose(10, "5e436c09d90ed218"), Err(SerialCs::NotOnly));
        assert!(!on.indirect_census("5e436c09d90ed218"));
        // The merged encoder is hazard-ordered only when each part is: its
        // single-dispatch part `b7953a05` keeps it serial, as in the base.
        assert_eq!(on.choose_across_writes(55, CLASS_HEADS[0], CLASS_PARTS), Err(SerialCs::WriteParts));
        let split = [CLASS_PARTS[0], CLASS_PARTS[2]];
        assert_eq!(on.choose_across_writes(54, CLASS_HEADS[0], split), Ok(ConcurrentCs::Hazards));
        assert_eq!(on.choose(36, CLASS_HEADS[2]), Ok(ConcurrentCs::Hazards));
        assert_eq!(on.choose_across_writes(56, CLASS_HEADS[0], [CLASS_PARTS[0], (2, "5e436c09d90ed218")]), Err(SerialCs::WriteParts));
        assert!(on.joins_across_write(CLASS_HEADS[0], CLASS_HEADS[2]));
        assert!(!on.joins_across_write(CLASS_HEADS[0], "5e436c09d90ed218"));
        // Off, the control mode and a skip keep them as they say.
        let classes = |mode, only, skip| ConcurrentCsConfig::parse(mode, only, skip).with_classes(Some("1"));
        assert_eq!(classes(Some("0"), None, None).choose(2, CLASS_HEADS[0]), Err(SerialCs::Off));
        assert_eq!(classes(Some("2"), None, None).choose(2, CLASS_HEADS[0]), Err(SerialCs::NotOnly));
        assert_eq!(classes(Some("2"), Some("all"), None).choose(2, CLASS_HEADS[0]), Ok(ConcurrentCs::EveryDispatch));
        assert_eq!(classes(None, None, Some(CLASS_HEADS[3])).choose(2, CLASS_HEADS[3]), Err(SerialCs::Skipped));
        // Named by ONLY (title barriers alone, the racy order), still hazards.
        assert_eq!(classes(Some("1"), Some(CLASS_HEADS[3]), None).choose(2, CLASS_HEADS[3]), Ok(ConcurrentCs::Hazards));
    }

    #[test]
    fn indirect_classes_shadow_counts_what_on_would_without_changing_the_encoder() {
        for particle in [None, Some(""), Some("shadow"), Some("0")] {
            let base = ConcurrentCsConfig::parse(None, None, None).with_particle(particle);
            let shadow = ConcurrentCsConfig::parse(None, None, None).with_particle(particle).with_classes(Some("shadow"));
            let on = ConcurrentCsConfig::parse(None, None, None).with_particle(particle).with_classes(Some("1"));
            for head in CLASS_HEADS {
                assert_eq!(shadow.choose(32, head), base.choose(32, head));
                assert!(shadow.shadow_head(head) && shadow.indirect_census(head));
                for count in [1, 2, 33] {
                    assert_eq!(shadow.hazards_shadow(count, head), on.choose(count, head) == Ok(ConcurrentCs::Hazards));
                }
            }
            assert!(!shadow.hazards_shadow_across_writes(CLASS_HEADS[0], CLASS_PARTS));
            assert!(shadow.hazards_shadow_across_writes(CLASS_HEADS[0], [CLASS_PARTS[0], CLASS_PARTS[2]]));
            assert!(shadow.joins_across_write_as_live(CLASS_HEADS[0], CLASS_HEADS[2]));
            assert!(!shadow.shadow_head("5e436c09d90ed218"));
        }
        for (mode, skip) in [(Some("0"), None), (Some("2"), None), (None, Some(CLASS_HEADS[3]))] {
            let shadow = ConcurrentCsConfig::parse(mode, None, skip).with_classes(Some("shadow"));
            assert!(!shadow.hazards_shadow(33, CLASS_HEADS[3]), "{mode:?} {skip:?}");
        }
    }

    /// The merged `4e65e428` encoder stays serial (`WriteParts`), so it
    /// hoists nothing by the exact guard: its head alone would be
    /// hazard-ordered, and asking the head (as before) turned its `Indirect`
    /// grids into `IndirectEarly` on a serial encoder.
    #[test]
    fn a_merged_serial_class_encoder_is_not_forced_to_hoist() {
        let on = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("")).with_classes(Some("1"));
        let merged = on.choose_across_writes(55, CLASS_HEADS[0], CLASS_PARTS);
        assert_eq!(merged, Err(SerialCs::WriteParts));
        assert!(on.hazards(CLASS_HEADS[0]), "the head alone");
        assert!(!ConcurrentCs::hoists(merged));
        assert!(ConcurrentCs::hoists(on.choose_across_writes(54, CLASS_HEADS[0], [CLASS_PARTS[0], CLASS_PARTS[2]])));
        assert!(ConcurrentCs::hoists(on.choose(36, CLASS_HEADS[2])));
        assert!(!ConcurrentCs::hoists(on.choose(1, CLASS_HEADS[2])));
        assert!(!ConcurrentCs::hoists(on.choose(2, CONCURRENT_CS_HEADS[0])));
        // The particle encoder as before.
        assert!(ConcurrentCs::hoists(on.choose(2, PARTICLE_HEAD)));
        let off = ConcurrentCsConfig::parse(None, None, None).with_particle(Some(""));
        assert!(!ConcurrentCs::hoists(off.choose_across_writes(55, CLASS_HEADS[0], CLASS_PARTS)));
    }

    /// A head the live chooser orders by hazards is never counted again by
    /// the other switch's shadow; backing proof covers the class heads only.
    #[test]
    fn a_head_driven_live_is_not_a_shadow_head() {
        // `all` takes the class heads live; the class shadow counts nothing.
        let live = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("all")).with_classes(Some("shadow"));
        for head in CLASS_HEADS {
            assert!(live.hazards(head) && !live.shadow_head(head), "{head}");
            assert!(live.indirect_census(head) && live.proves_backing(head));
        }
        // Classes live, the particle shadow of every encoder skips them.
        let live = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("shadow-all")).with_classes(Some("1"));
        for head in CLASS_HEADS {
            assert!(live.hazards(head) && !live.shadow_head(head), "{head}");
        }
        assert!(live.shadow_head("5e436c09d90ed218"));
        // Neither live: shadow as before.
        let shadow = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("0")).with_classes(Some("shadow"));
        assert!(CLASS_HEADS.iter().all(|head| shadow.shadow_head(head)));
        let off = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("all"));
        assert!(!off.proves_backing(PARTICLE_HEAD) && !off.proves_backing(CLASS_HEADS[0]));
        assert!(!live.proves_backing(PARTICLE_HEAD) && !live.proves_backing(CULL_HEADS[0]));
    }

    /// A class chain with no title barrier between its 32 indirect
    /// dispatches: once the exact guard hoists their translations to one
    /// site, the dispatches run with no fence of ours between them (the
    /// hazard planner adds only those its accesses need).
    #[test]
    fn class_chain_without_title_barriers_has_no_fence_between_classes() {
        use ComputeStep::{Barrier, Dispatch, TranslateSite};
        let grids: Vec<DispatchGrid> = [Direct, Direct].into_iter().chain([IndirectEarly; 32]).collect();
        let mut expected = vec![TranslateSite { first: 2, end: 34 }, Barrier];
        expected.extend((0..34).map(Dispatch));
        assert_eq!(concurrent_cs_plan(&grids), expected);
    }

    /// Every title barrier, refused hoist and helper between classes stays
    /// a Metal barrier on the concurrent encoder.
    #[test]
    fn class_chain_keeps_a_barrier_at_every_title_barrier_translation_and_helper() {
        use ComputeStep::{Barrier, Dispatch, Translate, TranslateSite, WriteBuffer};
        assert_eq!(concurrent_cs_plan(&[IndirectEarly, DispatchGrid::Barrier, IndirectEarly]), [
            TranslateSite { first: 0, end: 1 }, Barrier, Dispatch(0), Barrier, TranslateSite { first: 1, end: 2 }, Barrier, Dispatch(1),
        ]);
        // The guard refused: each translation fenced on both sides.
        assert_eq!(concurrent_cs_plan(&[Indirect, Indirect]), [
            Barrier, Translate(0), Barrier, Dispatch(0), Barrier, Translate(1), Barrier, Dispatch(1),
        ]);
        assert_eq!(concurrent_cs_plan(&[IndirectEarly, DispatchGrid::WriteBuffer(5), IndirectEarly]), [
            TranslateSite { first: 0, end: 1 }, Barrier, Dispatch(0), Barrier, WriteBuffer { first: 5, end: 6 }, Barrier,
            TranslateSite { first: 1, end: 2 }, Barrier, Dispatch(1),
        ]);
        let plan = concurrent_cs_plan(&[IndirectEarly, DispatchGrid::SkinFill(9), IndirectEarly]);
        let fill = plan.iter().position(|step| *step == ComputeStep::SkinFill(9)).expect("planned");
        assert_eq!((plan[fill - 1], plan[fill + 1]), (Barrier, Barrier));
    }

    /// The base (switch off): a serial encoder, one translation before each
    /// class and no barrier step (Metal orders a serial encoder).
    #[test]
    fn class_chain_off_stays_a_serial_translate_dispatch_chain() {
        use ComputeStep::{Dispatch, Translate};
        let grids = [Direct, Indirect, Indirect, Indirect];
        assert_eq!(compute_pass_plan(&grids, false), [Dispatch(0), Translate(1), Dispatch(1), Translate(2), Dispatch(2), Translate(3), Dispatch(3)]);
    }

    #[test]
    fn particle_concurrent_parses_every_scope() {
        use HazardScope::{All, Cull, Particle};
        use ParticleConcurrent::{On, Shadow};
        for (value, mode) in [
            ("1", On(Particle)), ("shadow", Shadow(Particle)), (" cull ", On(Cull)), ("shadow-cull", Shadow(Cull)),
            ("all", On(All)), ("shadow-all", Shadow(All)),
        ] {
            assert_eq!(ParticleConcurrent::parse(Some(value)), mode, "{value:?}");
        }
        for value in ["Cull", "ALL", "shadow_cull", "shadow-", "cull,all", "shadow-particle", "2"] {
            assert_eq!(ParticleConcurrent::parse(Some(value)), ParticleConcurrent::Off, "{value:?}");
            assert!(ParticleConcurrent::unrecognized(Some(value)), "{value:?}");
        }
        for value in [None, Some(""), Some(" "), Some("0"), Some(" 0 "), Some("off"), Some("false"), Some("1"), Some(" cull "),
            Some("shadow-all")] {
            assert!(!ParticleConcurrent::unrecognized(value), "{value:?}");
        }
    }

    #[test]
    fn hazard_scopes_name_their_heads() {
        let others = [CONCURRENT_CS_HEADS[0], "5e436c09d90ed218", "aa"];
        assert!(HazardScope::Particle.covers(PARTICLE_HEAD));
        assert!(HazardScope::Particle.covers(&PARTICLE_HEAD.to_ascii_uppercase()));
        for head in CULL_HEADS.into_iter().chain(others) {
            assert!(!HazardScope::Particle.covers(head), "{head}");
        }
        for head in [PARTICLE_HEAD].into_iter().chain(CULL_HEADS) {
            assert!(HazardScope::Cull.covers(head), "{head}");
            assert!(HazardScope::Cull.covers(&head.to_ascii_uppercase()), "{head}");
        }
        for head in others {
            assert!(!HazardScope::Cull.covers(head), "{head}");
        }
        for head in [PARTICLE_HEAD].into_iter().chain(CULL_HEADS).chain(others[1..].iter().copied()) {
            assert!(HazardScope::All.covers(head), "{head}");
        }
        for head in CONCURRENT_CS_HEADS {
            assert!(!HazardScope::All.covers(head), "{head}");
            assert!(!HazardScope::All.covers(&head.to_ascii_uppercase()), "{head}");
        }
    }

    /// `VICTORY_METAL_CCS_EXTENDED` (E1): the light-mask head joins every
    /// scope that does not hold it yet; off, every scope is as before.
    #[test]
    fn extended_scope_adds_the_light_mask_head_and_nothing_else() {
        let heads = [PARTICLE_HEAD, CULL_HEADS[0], CONCURRENT_CS_HEADS[0], "5e436c09d90ed218", EXTENDED_HEADS[0]];
        for scope in [HazardScope::Particle, HazardScope::Cull, HazardScope::All] {
            assert!(scope.covers_in(EXTENDED_HEADS[0], true, false), "{scope:?}");
            assert!(scope.covers_in(&EXTENDED_HEADS[0].to_ascii_uppercase(), true, false), "{scope:?}");
            for head in heads {
                if head != EXTENDED_HEADS[0] {
                    assert_eq!(scope.covers_in(head, true, false), scope.covers_in(head, false, false), "{scope:?} {head}");
                }
            }
        }
        // Off: the head stays out of the particle and cull scopes.
        assert!(!HazardScope::Particle.covers_in(EXTENDED_HEADS[0], false, false));
        assert!(!HazardScope::Cull.covers_in(EXTENDED_HEADS[0], false, false));
        assert!(HazardScope::All.covers_in(EXTENDED_HEADS[0], false, false));
        assert!(!CONCURRENT_CS_HEADS.contains(&EXTENDED_HEADS[0]) && !CULL_HEADS.contains(&EXTENDED_HEADS[0]));
    }

    /// W12-104b P1-3: `VICTORY_METAL_RT_RESOLVE_BATCH=shadow` leaves every
    /// live choice as without it, and the shadow planner takes the RT head
    /// exactly where `1` would order it by hazards (the particle scope with
    /// the head added), never another head.
    #[test]
    fn rt_shadow_changes_no_live_choice_and_shadows_the_rt_head_alone() {
        let heads = [RT_RESOLVE_BATCH_HEAD, PARTICLE_HEAD, CULL_HEADS[0], CONCURRENT_CS_HEADS[0], "aa"];
        let cases = [
            (None, None, true), (None, Some("1"), true), (None, Some("all"), true), (None, Some("shadow-cull"), true),
            (None, Some("0"), false), (Some("0"), None, false), (Some("2"), None, false), (Some("3"), None, true),
        ];
        for (mode, particle, takes_rt) in cases {
            let base = ConcurrentCsConfig::parse(mode, None, None).with_particle(particle);
            let shadow = ConcurrentCsConfig::parse(mode, None, None).with_particle(particle).with_rt_shadow();
            for head in heads {
                for count in [0, 1, 2, 270] {
                    assert_eq!(shadow.choose(count, head), base.choose(count, head), "{mode:?} {particle:?} {head} {count}");
                }
                assert_eq!(shadow.hazards(head), base.hazards(head), "{mode:?} {particle:?} {head}");
                assert_eq!(shadow.joins_across_write(head, RT_RESOLVE_BATCH_HEAD), base.joins_across_write(head, RT_RESOLVE_BATCH_HEAD));
                if head != RT_RESOLVE_BATCH_HEAD {
                    assert_eq!(shadow.shadow_head(head), base.shadow_head(head), "{mode:?} {particle:?} {head}");
                    assert_eq!(shadow.hazards_shadow(2, head), base.hazards_shadow(2, head), "{mode:?} {particle:?} {head}");
                }
            }
            // A head the live chooser already orders by hazards (`3`) is
            // counted live alone, never by the shadow planner too (W12-85).
            let live = base.hazards(RT_RESOLVE_BATCH_HEAD);
            assert_eq!(shadow.shadow_head(RT_RESOLVE_BATCH_HEAD), !live, "{mode:?} {particle:?}");
            assert_eq!(shadow.shadow_head(&RT_RESOLVE_BATCH_HEAD.to_ascii_uppercase()), !live, "{mode:?} {particle:?}");
            assert!(!base.shadow_head(RT_RESOLVE_BATCH_HEAD) && !base.hazards_shadow(2, RT_RESOLVE_BATCH_HEAD), "{mode:?} {particle:?}");
            assert_eq!(shadow.hazards_shadow(2, RT_RESOLVE_BATCH_HEAD), takes_rt && !live, "{mode:?} {particle:?}");
            assert_eq!(shadow.hazards_shadow(540, RT_RESOLVE_BATCH_HEAD), takes_rt && !live, "{mode:?} {particle:?}");
            assert!(!shadow.hazards_shadow(1, RT_RESOLVE_BATCH_HEAD));
        }
        // Live, the head stays out of the particle and cull scopes.
        let base = ConcurrentCsConfig::parse(None, None, None).with_particle(None).with_rt_shadow();
        assert_eq!(base.choose(540, RT_RESOLVE_BATCH_HEAD), Err(SerialCs::NotOnly));
    }

    /// `VICTORY_METAL_CCS_HOP_HEADS` (W12-125): exactly the hop heads join
    /// the particle and cull scopes, whatever `VICTORY_METAL_CCS_EXTENDED`
    /// says; off, every scope decides every head as before. Z3 twin:
    /// `formal/gpu-top15-next-lever/hop_scope_z3.py` (`ScopeParity`).
    #[test]
    fn hop_heads_join_the_particle_and_cull_scopes_and_nothing_else() {
        let others = [PARTICLE_HEAD, CULL_HEADS[0], CULL_HEADS[1], CULL_HEADS[2], CONCURRENT_CS_HEADS[0],
            CONCURRENT_CS_HEADS[2], EXTENDED_HEADS[0], "5e436c09d90ed218", "4e65e4280be47b4b"];
        for scope in [HazardScope::Particle, HazardScope::Cull, HazardScope::All] {
            for extended in [false, true] {
                for head in HOP_HEADS {
                    assert!(scope.covers_in(head, extended, true), "{scope:?} {head}");
                    assert!(scope.covers_in(&head.to_ascii_uppercase(), extended, true), "{scope:?} {head}");
                    assert_eq!(scope.covers_in(head, extended, false), scope == HazardScope::All, "{scope:?} {head}");
                }
                for head in others {
                    assert_eq!(scope.covers_in(head, extended, true), scope.covers_in(head, extended, false),
                        "{scope:?} {head}");
                }
            }
        }
        for head in HOP_HEADS {
            assert!(!CONCURRENT_CS_HEADS.contains(&head) && !CULL_HEADS.contains(&head) && !EXTENDED_HEADS.contains(&head));
            assert!(head != PARTICLE_HEAD && !super::super::metal_indirect_classes::CLASS_HEADS.contains(&head));
        }
    }

    /// `VICTORY_METAL_CS_TOP15_CONCURRENT` (W12-144): exactly the top-15
    /// heads join the particle and cull scopes; off, every scope decides
    /// every head as before, whatever the other switches say. Z3 twin:
    /// `formal/w12-144-top15-cs/top15_z3.py` (`P1`..`P3`).
    #[test]
    fn top15_heads_join_the_particle_and_cull_scopes_and_nothing_else() {
        let others = [PARTICLE_HEAD, CULL_HEADS[0], CULL_HEADS[1], CULL_HEADS[2], CONCURRENT_CS_HEADS[0],
            CONCURRENT_CS_HEADS[1], CONCURRENT_CS_HEADS[2], EXTENDED_HEADS[0], HOP_HEADS[0], HOP_HEADS[1],
            "5e436c09d90ed218", "4e65e4280be47b4b", "914e86141fa3b37f", "88994c3496045f51", ""];
        for scope in [HazardScope::Particle, HazardScope::Cull, HazardScope::All] {
            for (extended, hop) in [(false, false), (true, false), (false, true), (true, true)] {
                for head in TOP15_HEADS {
                    for name in [head.to_owned(), head.to_ascii_uppercase()] {
                        assert!(scope.covers_with(&name, extended, hop, true), "{scope:?} {name}");
                        assert_eq!(scope.covers_with(&name, extended, hop, false), scope == HazardScope::All, "{scope:?} {name}");
                        assert_eq!(scope.covers_with(&name, extended, hop, false), scope.covers_in(&name, extended, hop));
                    }
                }
                for head in others {
                    assert_eq!(scope.covers_with(head, extended, hop, true), scope.covers_in(head, extended, hop), "{scope:?} {head}");
                    assert_eq!(scope.covers_with(head, extended, hop, false), scope.covers_in(head, extended, hop), "{scope:?} {head}");
                }
            }
        }
        for head in TOP15_HEADS {
            assert!(!CONCURRENT_CS_HEADS.contains(&head) && !CULL_HEADS.contains(&head) && !EXTENDED_HEADS.contains(&head));
            assert!(!HOP_HEADS.contains(&head) && head != PARTICLE_HEAD);
            assert!(!super::super::metal_indirect_classes::CLASS_HEADS.contains(&head));
        }
    }

    #[test]
    fn top15_switch_takes_one_and_shadow_alone() {
        assert_eq!(Top15::parse(Some("1")), Top15::On);
        assert_eq!(Top15::parse(Some(" 1 ")), Top15::On);
        assert_eq!(Top15::parse(Some("shadow")), Top15::Shadow);
        for off in [None, Some(""), Some("0"), Some("on"), Some("true"), Some("SHADOW"), Some("2")] {
            assert_eq!(Top15::parse(off), Top15::Off, "{off:?}");
        }
        assert!(!Top15::unrecognized(None) && !Top15::unrecognized(Some("")) && !Top15::unrecognized(Some("0")));
        assert!(!Top15::unrecognized(Some("1")) && !Top15::unrecognized(Some("shadow")));
        assert!(Top15::unrecognized(Some("on")) && Top15::unrecognized(Some("2")));
    }

    /// `shadow` leaves every live choice as without it, and the shadow
    /// planner takes a top-15 head exactly where `1` would order it by
    /// hazards (the particle or cull scope with the head added), never
    /// another head.
    #[test]
    fn top15_shadow_changes_no_live_choice_and_shadows_the_top15_heads_alone() {
        let heads = [TOP15_HEADS[0], TOP15_HEADS[1], PARTICLE_HEAD, CULL_HEADS[0], CONCURRENT_CS_HEADS[0], RT_RESOLVE_BATCH_HEAD, "aa"];
        let cases = [
            (None, None, true), (None, Some("1"), true), (None, Some("all"), true), (None, Some("shadow-cull"), true),
            (None, Some("0"), false), (Some("0"), None, false), (Some("2"), None, false), (Some("3"), None, true),
        ];
        for (mode, particle, takes) in cases {
            for rt in [false, true] {
                let build = || {
                    let config = ConcurrentCsConfig::parse(mode, None, None).with_particle(particle);
                    if rt { config.with_rt_shadow() } else { config }
                };
                let (base, shadow) = (build(), build().with_top15_shadow());
                for head in heads {
                    for count in [0, 1, 2, 51] {
                        assert_eq!(shadow.choose(count, head), base.choose(count, head), "{mode:?} {particle:?} {head} {count}");
                    }
                    assert_eq!(shadow.hazards(head), base.hazards(head), "{mode:?} {particle:?} {head}");
                    assert_eq!(shadow.joins_across_write(head, TOP15_HEADS[0]), base.joins_across_write(head, TOP15_HEADS[0]));
                    if !is_top15_head(head) {
                        assert_eq!(shadow.shadow_head(head), base.shadow_head(head), "{mode:?} {particle:?} {head}");
                        assert_eq!(shadow.hazards_shadow(2, head), base.hazards_shadow(2, head), "{mode:?} {particle:?} {head}");
                    }
                }
                for head in TOP15_HEADS {
                    let live = base.hazards(head);
                    assert!(!base.shadow_head(head) && !base.hazards_shadow(2, head), "{mode:?} {particle:?}");
                    assert_eq!(shadow.shadow_head(head), !live, "{mode:?} {particle:?}");
                    assert_eq!(shadow.shadow_head(&head.to_ascii_uppercase()), !live, "{mode:?} {particle:?}");
                    // `all` already orders them live; `0` and `off` scope nothing.
                    assert_eq!(shadow.hazards_shadow(2, head), takes && !live, "{mode:?} {particle:?} {head}");
                    assert_eq!(shadow.hazards_shadow(51, head), takes && !live, "{mode:?} {particle:?} {head}");
                    assert!(!shadow.hazards_shadow(1, head));
                }
            }
        }
        // `_SKIP` still wins under the shadow.
        let skip = ConcurrentCsConfig::parse(None, None, Some(TOP15_HEADS[0])).with_particle(None).with_top15_shadow();
        assert!(!skip.hazards_shadow(51, TOP15_HEADS[0]));
        assert!(skip.hazards_shadow(51, TOP15_HEADS[1]));
    }

    /// Astra P1 (W12-144): with `VICTORY_METAL_PARTICLE_CONCURRENT=all` the
    /// live chooser orders the top-15 heads by hazards already, and
    /// `VICTORY_METAL_CS_TOP15_CONCURRENT=shadow` may not change that live
    /// plan: its sole-backing rule (hence every live barrier and hoist and
    /// the F2 memo's key) is the one without the switch, and no dry pass
    /// shadows the head. Only `1` and the dry planner take the stricter rule.
    #[test]
    fn top15_shadow_leaves_the_live_sole_backing_rule_under_particle_all() {
        let all = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("all"));
        let shadow = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("all")).with_top15_shadow();
        for head in TOP15_HEADS {
            assert!(all.hazards(head) && shadow.hazards(head), "{head}");
            assert_eq!(shadow.choose(51, head), all.choose(51, head));
            assert!(!shadow.shadow_head(head) && !shadow.hazards_shadow(51, head), "{head}");
            let live = |mode| sole_backing_head_in(head, top15_backing(mode, false));
            assert!(!live(Top15::Off) && !live(Top15::Shadow), "{head}");
            assert!(live(Top15::On), "{head}");
            assert!(sole_backing_head_in(head, top15_backing(Top15::Shadow, true)), "{head}");
            assert!(!sole_backing_head_in(head, top15_backing(Top15::Off, true)), "{head}");
        }
        for head in HOP_HEADS {
            for mode in [Top15::Off, Top15::Shadow, Top15::On] {
                for dry in [false, true] {
                    assert!(sole_backing_head_in(head, top15_backing(mode, dry)));
                }
            }
        }
    }

    /// Astra P2 (W12-144): the dry wave clears at each dispatch a list start
    /// separates from the dispatch before, by ordinal among dispatches,
    /// whatever ops lie between; never at the first dispatch.
    #[test]
    fn dry_wave_splits_at_dispatches_after_a_list_start() {
        // d d | d x | x d d | | d
        let ops = [true, true, true, false, false, true, true, true];
        assert_eq!(dispatches_after_list_start(ops, &[]), Vec::<usize>::new());
        assert_eq!(dispatches_after_list_start(ops, &[2, 4, 7, 7]), [2, 3, 5]);
        assert_eq!(dispatches_after_list_start(ops, &[3, 4]), [3]);
        // A list of non-dispatches alone still separates its neighbours.
        assert_eq!(dispatches_after_list_start([false, true, false, true], &[1, 2, 3]), [1]);
        assert_eq!(dispatches_after_list_start([false, true, true], &[0, 1]), Vec::<usize>::new());
        // A pass sees the splits inside it, by its own dispatch index.
        assert_eq!(pass_list_splits(&[2, 3, 5], 0, 8), [2, 3, 5]);
        assert_eq!(pass_list_splits(&[2, 3, 5], 2, 3), [1]);
        assert_eq!(pass_list_splits(&[2, 3, 5], 3, 2), Vec::<usize>::new());
    }

    /// A shadow pass's grids with the list boundary barriers in, as the dry
    /// planner plans them (concurrent, fenced helpers).
    fn dry_plan(grids: &[DispatchGrid], splits: &[usize]) -> Vec<ComputeStep> {
        let ops: Vec<&DispatchGrid> = grids.iter().collect();
        let is_dispatch = |grid: &DispatchGrid| !matches!(grid, DispatchGrid::Barrier | DispatchGrid::SkinFill(_) | DispatchGrid::WriteBuffer(_));
        let split = with_list_barriers(&ops, is_dispatch, splits, &DispatchGrid::Barrier);
        let mut plan = Vec::new();
        fill_compute_pass_plan(split.into_iter().copied(), true, true, &mut plan);
        plan
    }

    /// Astra P2 (W12-144c): list B's first dispatch fails translation
    /// (`Dropped`, no `Dispatch` step); its next valid one is still fenced
    /// from list A, as `1`'s list boundary barrier fences it.
    #[test]
    fn dropped_first_dispatch_of_a_list_keeps_its_boundary() {
        use ComputeStep::{Barrier, Dispatch};
        let (d, x) = (DispatchGrid::Direct, DispatchGrid::Dropped);
        // A: d0 d1 | B: d2 (dropped) d3
        let splits = dispatches_after_list_start([true; 4], &[2]);
        assert_eq!(dry_plan(&[d, d, x, d], &pass_list_splits(&splits, 0, 4)), [Dispatch(0), Dispatch(1), Barrier, Dispatch(3)]);
        // A whole dropped list B still separates A from C.
        let splits = dispatches_after_list_start([true; 3], &[1, 2]);
        assert_eq!(dry_plan(&[d, x, d], &pass_list_splits(&splits, 0, 3)), [Dispatch(0), Barrier, Dispatch(2)]);
        assert_eq!(dry_plan(&[d, x, d], &[]), [Dispatch(0), Dispatch(2)]);
    }

    /// Astra P4 (W12-144c): the boundary is an op of the pass, so the hoist
    /// guard (`mark_interval_early`, which opens a new interval at any
    /// non-dispatch op) and the plan both start list B's interval there: an
    /// indirect dispatch of B that list A's argument write kept in place
    /// before hoists to B's start, after the boundary barrier.
    #[test]
    fn dry_hoist_starts_at_the_list_boundary() {
        use ComputeStep::{Barrier, Dispatch, TranslateSite};
        let (d, early) = (DispatchGrid::Direct, DispatchGrid::IndirectEarly);
        // A: d0 (writes d2's arguments) | B: d1 d2
        let grids = [d, d, early];
        let ops: Vec<&DispatchGrid> = grids.iter().collect();
        let split = with_list_barriers(&ops, |g| *g != DispatchGrid::Barrier, &[1], &DispatchGrid::Barrier);
        assert_eq!(split.iter().map(|g| **g).collect::<Vec<_>>(), [d, DispatchGrid::Barrier, d, early]);
        assert_eq!(dry_plan(&grids, &[1]),
            [Dispatch(0), Barrier, TranslateSite { first: 2, end: 3 }, Barrier, Dispatch(1), Dispatch(2)]);
        // A split at a pass's first dispatch is never listed: its interval opens there.
        assert_eq!(pass_list_splits(&[4], 4, 2), Vec::<usize>::new());
    }

    /// Astra P3 (W12-144c): the dry wave splits at list boundaries only
    /// where the guest queue puts live barriers between lists, and only
    /// while a dry pass may run; `VICTORY_METAL_CONCURRENT_CS=3` (and `0`)
    /// put none, so `1` gets none there either.
    #[test]
    fn dry_list_splits_follow_the_live_list_boundary_barriers() {
        let shadow = |mode| ConcurrentCsConfig::parse(mode, None, None).with_top15_shadow();
        for mode in [None, Some("1"), Some("2")] {
            assert!(dry_list_splits_on(&shadow(mode), true), "{mode:?}");
            assert!(!dry_list_splits_on(&shadow(mode), false), "{mode:?}");
            assert!(!dry_list_splits_on(&ConcurrentCsConfig::parse(mode, None, None), true), "{mode:?}");
            assert!(dry_list_splits_on(&ConcurrentCsConfig::parse(mode, None, None).with_rt_shadow(), true), "{mode:?}");
            assert!(dry_list_splits_on(&ConcurrentCsConfig::parse(mode, None, None).with_particle(Some("shadow")), true), "{mode:?}");
        }
        for mode in [Some("3"), Some("0")] {
            assert!(!dry_list_splits_on(&shadow(mode), true), "{mode:?}");
        }
    }

    /// Top-15 heads prove sole backing exactly while the switch is not off,
    /// hop heads always, others never; a value write never merges a top-15
    /// head's run with another head's while the switch takes them, in
    /// either order, so every top-15 dispatch is planned under its own head.
    #[test]
    fn top15_heads_prove_backing_and_never_join_another_head() {
        for head in TOP15_HEADS {
            assert!(sole_backing_head_in(head, true) && sole_backing_head_in(&head.to_ascii_uppercase(), true));
            assert!(!sole_backing_head_in(head, false));
        }
        for head in HOP_HEADS {
            assert!(sole_backing_head_in(head, true) && sole_backing_head_in(head, false));
        }
        for head in [PARTICLE_HEAD, CULL_HEADS[0], EXTENDED_HEADS[0], CONCURRENT_CS_HEADS[2], "88994c3496045f51"] {
            assert!(!sole_backing_head_in(head, true) && !sole_backing_head_in(head, false), "{head}");
        }
        let others = [PARTICLE_HEAD].into_iter().chain(CULL_HEADS).chain(EXTENDED_HEADS).chain(HOP_HEADS);
        for other in others {
            for head in TOP15_HEADS {
                for (a, b) in [(other, head), (head, other)] {
                    assert!(splits_top15_head(a, b, true) && splits_top15_head(a, &b.to_ascii_uppercase(), true), "{a} {b}");
                    assert!(!splits_top15_head(a, b, false), "{a} {b}");
                }
            }
        }
        for a in TOP15_HEADS {
            for b in TOP15_HEADS {
                assert!(!splits_top15_head(a, b, true));
            }
        }
        assert!(!splits_top15_head(PARTICLE_HEAD, CULL_HEADS[0], true));
    }

    /// `VICTORY_METAL_CCS_HOP_HEADS`: a value write never merges a hop head's
    /// run with another head's, in either order, so every hop dispatch stays
    /// in a hop-headed encoder (`require_sole_backing`); two hop heads still
    /// join, and off nothing changes. `all` puts every side in one mode, so
    /// only the hop split can refuse.
    #[test]
    fn a_value_write_never_merges_a_hop_head_with_another_head() {
        let all = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("all"));
        let others = [PARTICLE_HEAD].into_iter().chain(CULL_HEADS).chain(EXTENDED_HEADS);
        for other in others {
            for hop in HOP_HEADS {
                for (a, b) in [(other, hop), (hop, other)] {
                    assert!(!all.joins_across_write_in(a, b, true), "{a} {b}");
                    assert!(!all.joins_across_write_in(a, &b.to_ascii_uppercase(), true), "{a} {b}");
                    assert!(all.joins_across_write_in(a, b, false), "{a} {b}");
                }
            }
        }
        for a in HOP_HEADS {
            for b in HOP_HEADS {
                assert!(all.joins_across_write_in(a, b, true), "{a} {b}");
            }
        }
        assert!(all.joins_across_write_in(PARTICLE_HEAD, CULL_HEADS[0], true));
    }

    /// With the hop heads in scope the live chooser plans them by hazards
    /// under the default `cull` scope; `_SKIP` and the control mode (`2`)
    /// still win, and a single dispatch stays serial.
    #[test]
    fn hop_heads_are_planned_by_hazards_only_when_in_scope() {
        let on = |scope: HazardScope| ParticleConcurrent::On(scope);
        let base = ConcurrentCsConfig::parse(None, None, None);
        for head in HOP_HEADS {
            // Not in scope (switch off): serial, as before the lever.
            assert_eq!(base.choose_as(ParticleConcurrent::Off, IndirectClasses::Off, false, 176, head), Err(SerialCs::NotOnly));
            // All scope (a diagnostic) already took them.
            assert_eq!(base.choose_as(on(HazardScope::All), IndirectClasses::Off, false, 176, head), Ok(ConcurrentCs::Hazards));
            assert_eq!(base.choose_as(on(HazardScope::All), IndirectClasses::Off, false, 1, head), Err(SerialCs::Single));
            let skip = ConcurrentCsConfig::parse(None, None, Some(head));
            assert_eq!(skip.choose_as(on(HazardScope::All), IndirectClasses::Off, false, 176, head), Err(SerialCs::Skipped));
            let control = ConcurrentCsConfig::parse(Some("2"), None, None);
            assert_eq!(control.choose_as(on(HazardScope::All), IndirectClasses::Off, false, 176, head),
                Err(SerialCs::NotOnly));
        }
    }

    #[test]
    fn particle_concurrent_cull_takes_the_particle_and_cull_heads_by_hazards() {
        let base = ConcurrentCsConfig::parse(None, None, None);
        let cull = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("cull"));
        assert!(cull.list_boundary_barriers());
        for head in [PARTICLE_HEAD].into_iter().chain(CULL_HEADS) {
            for count in [2, 73, 270] {
                assert_eq!(cull.choose(count, head), Ok(ConcurrentCs::Hazards), "{head}");
                assert_eq!(cull.choose(count, &head.to_ascii_uppercase()), Ok(ConcurrentCs::Hazards), "{head}");
            }
            assert_eq!(cull.choose(1, head), Err(SerialCs::Single));
            assert!(cull.hazards(head) && cull.takes(head));
            assert!(!cull.hazards_shadow(2, head) && !cull.shadow_head(head));
        }
        // Every other encoder keeps what it had.
        for head in CONCURRENT_CS_HEADS.into_iter().chain(["5e436c09d90ed218", "aa"]) {
            for count in [1, 2, 10] {
                assert_eq!(cull.choose(count, head), base.choose(count, head), "{head}");
            }
        }
        // `1` leaves the cull heads as they were: serial, not in ONLY.
        let on = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("1"));
        for head in CULL_HEADS {
            assert_eq!(on.choose(2, head), Err(SerialCs::NotOnly), "{head}");
            assert_eq!(on.choose(2, head), base.choose(2, head), "{head}");
        }
        // A skip names one head; the rest stay ordered by hazards.
        let skipped = ConcurrentCsConfig::parse(None, None, Some(CULL_HEADS[1].to_ascii_uppercase().as_str())).with_particle(Some("cull"));
        assert_eq!(skipped.choose(2, CULL_HEADS[1]), Err(SerialCs::Skipped));
        assert!(!skipped.takes(CULL_HEADS[1]));
        assert_eq!(skipped.choose(2, CULL_HEADS[0]), Ok(ConcurrentCs::Hazards));
        assert_eq!(skipped.choose(2, PARTICLE_HEAD), Ok(ConcurrentCs::Hazards));
        // Off and the control mode keep them as they say.
        for head in CULL_HEADS {
            assert_eq!(ConcurrentCsConfig::parse(Some("0"), None, None).with_particle(Some("cull")).choose(2, head), Err(SerialCs::Off));
            assert_eq!(ConcurrentCsConfig::parse(Some("2"), None, None).with_particle(Some("cull")).choose(2, head),
                Err(SerialCs::NotOnly));
            assert_eq!(ConcurrentCsConfig::parse(Some("2"), Some("all"), None).with_particle(Some("cull")).choose(2, head),
                Ok(ConcurrentCs::EveryDispatch));
        }
    }

    #[test]
    fn particle_concurrent_all_takes_every_multi_encoder_by_hazards() {
        let heads = [PARTICLE_HEAD, CULL_HEADS[2], "5e436c09d90ed218", "aa"];
        let all = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("all"));
        assert!(all.list_boundary_barriers());
        for head in heads {
            for count in [2, 3, 270] {
                assert_eq!(all.choose(count, head), Ok(ConcurrentCs::Hazards), "{head}");
            }
            for count in [0, 1] {
                assert_eq!(all.choose(count, head), Err(SerialCs::Single), "{head}");
            }
            assert!(all.hazards(head) && all.takes(head));
        }
        // ONLY does not limit the scope.
        let only = ConcurrentCsConfig::parse(Some("1"), Some("bb"), None).with_particle(Some("all"));
        assert_eq!(only.choose(2, "aa"), Ok(ConcurrentCs::Hazards));
        // SKIP does, by hash in any case.
        let skipped = ConcurrentCsConfig::parse(None, None, Some("AA, 5E436C09D90ED218")).with_particle(Some("all"));
        assert_eq!(skipped.choose(2, "aa"), Err(SerialCs::Skipped));
        assert_eq!(skipped.choose(2, "5e436c09d90ed218"), Err(SerialCs::Skipped));
        assert_eq!(skipped.choose(2, PARTICLE_HEAD), Ok(ConcurrentCs::Hazards));
        // Off: nothing concurrent, no boundary barriers, as before the lever.
        for mode in [Some("0"), Some("garbage")] {
            let off = ConcurrentCsConfig::parse(mode, None, None).with_particle(Some("all"));
            assert!(!off.list_boundary_barriers());
            for head in heads {
                assert_eq!(off.choose(2, head), Err(SerialCs::Off), "{mode:?} {head}");
                assert!(!off.takes(head));
            }
        }
        // The control mode fences every dispatch: as without the switch.
        for only in [None, Some("all")] {
            let base = ConcurrentCsConfig::parse(Some("2"), only, None);
            let control = ConcurrentCsConfig::parse(Some("2"), only, None).with_particle(Some("all"));
            for head in heads {
                assert_eq!(control.choose(2, head), base.choose(2, head), "{only:?} {head}");
                assert!(!control.hazards(head));
            }
        }
        // The diagnostic mode 3 keeps hazards, without boundary barriers.
        let diagnostic = ConcurrentCsConfig::parse(Some("3"), None, None).with_particle(Some("all"));
        assert!(!diagnostic.list_boundary_barriers());
        assert_eq!(diagnostic.choose(2, "aa"), Ok(ConcurrentCs::Hazards));
    }

    #[test]
    fn particle_concurrent_all_keeps_the_default_heads_on_markers() {
        for value in ["all", "shadow-all"] {
            for (mode, only, skip) in [
                (None, None, None), (Some("1"), Some("all"), None), (Some("1"), Some("bb"), None), (Some("2"), None, None),
                (Some("3"), None, None), (None, None, Some(CONCURRENT_CS_HEADS[1])),
            ] {
                let base = ConcurrentCsConfig::parse(mode, only, skip);
                let all = ConcurrentCsConfig::parse(mode, only, skip).with_particle(Some(value));
                for head in CONCURRENT_CS_HEADS {
                    for head in [head.to_string(), head.to_ascii_uppercase()] {
                        for count in [0, 1, 2, 3, 270] {
                            assert_eq!(all.choose(count, &head), base.choose(count, &head), "{value} {mode:?} {only:?} {skip:?} {head}");
                            assert!(!all.hazards_shadow(count, &head));
                        }
                        assert!(!all.hazards(&head) && !all.shadow_head(&head));
                    }
                }
            }
        }
        let all = ConcurrentCsConfig::parse(None, None, None).with_particle(Some("all"));
        for head in CONCURRENT_CS_HEADS {
            assert_eq!(all.choose(2, head), Ok(ConcurrentCs::Markers), "{head}");
            assert_eq!(all.choose(270, &head.to_ascii_uppercase()), Ok(ConcurrentCs::Markers), "{head}");
        }
    }

    #[test]
    fn hazard_shadows_count_exactly_what_their_live_scope_would() {
        let heads = [PARTICLE_HEAD, CULL_HEADS[0], CULL_HEADS[1], CULL_HEADS[2], CONCURRENT_CS_HEADS[0], "aa"];
        for (shadow_value, live_value, scope) in [
            ("shadow", "1", HazardScope::Particle), ("shadow-cull", "cull", HazardScope::Cull), ("shadow-all", "all", HazardScope::All),
        ] {
            for (mode, only, skip) in [
                (None, None, None), (Some("0"), None, None), (Some("1"), Some("all"), None), (Some("2"), None, None),
                (Some("2"), Some("all"), None), (Some("3"), None, None), (Some("1"), Some("aa"), None),
                (None, None, Some(CULL_HEADS[0])), (None, None, Some(PARTICLE_HEAD)), (None, None, Some("aa")),
            ] {
                let base = ConcurrentCsConfig::parse(mode, only, skip);
                let shadow = ConcurrentCsConfig::parse(mode, only, skip).with_particle(Some(shadow_value));
                let live = ConcurrentCsConfig::parse(mode, only, skip).with_particle(Some(live_value));
                for head in heads {
                    assert_eq!(shadow.shadow_head(head), scope.covers(head), "{shadow_value} {head}");
                    assert!(!live.shadow_head(head));
                    for count in [0, 1, 2, 3, 270] {
                        let expected = live.choose(count, head) == Ok(ConcurrentCs::Hazards);
                        assert_eq!(shadow.hazards_shadow(count, head), expected, "{shadow_value} {mode:?} {only:?} {skip:?} {head} {count}");
                        assert!(!live.hazards_shadow(count, head));
                        // Shadow encodes every encoder as without the switch.
                        assert_eq!(shadow.choose(count, head), base.choose(count, head));
                    }
                    assert!(!shadow.hazards(head));
                    assert_eq!(shadow.takes(head), base.takes(head));
                    // Two dispatches separated by an eligible value write: each part
                    // has 1 dispatch, so live runs serially and shadow must match.
                    let single_parts = [(1, head), (1, head)];
                    assert_eq!(
                        shadow.hazards_shadow_across_writes(head, single_parts),
                        live.choose_across_writes(2, head, single_parts) == Ok(ConcurrentCs::Hazards),
                        "across single-dispatch write parts: {shadow_value} {mode:?} {only:?} {skip:?} {head}",
                    );
                    let multi_parts = [(2, head), (2, head)];
                    assert_eq!(
                        shadow.hazards_shadow_across_writes(head, multi_parts),
                        live.choose_across_writes(4, head, multi_parts) == Ok(ConcurrentCs::Hazards),
                        "across multi-dispatch write parts: {shadow_value} {mode:?} {only:?} {skip:?} {head}",
                    );
                    // Two particle dispatches, a write, then an unrelated unlisted
                    // dispatch ("aa"): live mode splits before "aa" and runs the
                    // first part by hazards; shadow stops before "aa" and matches.
                    let mixed_parts = [(2, head), (1, "aa")];
                    let expected_mixed = if live.joins_across_write(head, "aa") {
                        live.choose_across_writes(3, head, mixed_parts) == Ok(ConcurrentCs::Hazards)
                    } else {
                        live.choose(2, head) == Ok(ConcurrentCs::Hazards)
                    };
                    assert_eq!(
                        shadow.hazards_shadow_across_writes(head, mixed_parts),
                        expected_mixed,
                        "across write to unrelated head: {shadow_value} {mode:?} {only:?} {skip:?} {head}",
                    );
                }
            }
        }
    }

    #[test]
    fn hazard_plans_fence_every_hoisted_site_from_its_dispatches() {
        use ComputeStep::{Barrier, Dispatch, SkinFill, Translate, TranslateSite};
        // The particle encoder under `1`: interval translations hoisted, the
        // concurrent plan with helpers fenced. A dispatch only ever follows
        // its translation across a barrier, and a barrier separates each
        // site and each kept translation from every dispatch before it.
        let grids = [Direct, IndirectEarly, IndirectEarly, Indirect, IndirectEarly, DispatchGrid::Barrier,
            IndirectEarly, DispatchGrid::SkinFill(40), IndirectEarly, Direct];
        let mut plan = Vec::new();
        fill_compute_pass_plan(grids, true, true, &mut plan);
        assert_eq!(plan, [
            TranslateSite { first: 1, end: 3 }, Barrier, Dispatch(0), Dispatch(1), Dispatch(2),
            Barrier, Translate(3), Barrier, Dispatch(3), Barrier, Translate(4), Barrier, Dispatch(4), Barrier,
            TranslateSite { first: 5, end: 6 }, Barrier, Dispatch(5), Barrier, SkinFill(40), Barrier,
            TranslateSite { first: 6, end: 7 }, Barrier, Dispatch(6), Dispatch(7),
        ]);
        for (at, step) in plan.iter().enumerate() {
            let site = match *step {
                TranslateSite { first, end } => first..end,
                Translate(n) => n..n + 1,
                _ => continue,
            };
            for n in site {
                let dispatch = plan.iter().position(|&s| s == Dispatch(n)).unwrap();
                assert!(at < dispatch && plan[at + 1..dispatch].contains(&Barrier), "{n}");
            }
            // Every dispatch planned before the translation step is fenced from it.
            for (before, _) in plan[..at].iter().enumerate().filter(|(_, s)| matches!(s, Dispatch(_))) {
                assert!(plan[before + 1..at].contains(&Barrier), "{step:?}");
            }
        }
    }

    #[test]
    fn a_serial_encoder_drops_list_boundary_barriers() {
        let mut with = Vec::new();
        let mut without = Vec::new();
        fill_compute_pass_plan([Direct, DispatchGrid::Barrier, Indirect, Direct], false, false, &mut with);
        fill_compute_pass_plan([Direct, Indirect, Direct], false, false, &mut without);
        assert_eq!(with, without);
    }

    #[test]
    fn concurrent_cs_only_set_but_empty_selects_nothing() {
        for only in ["", ",", " , ,"] {
            let config = ConcurrentCsConfig::parse(Some("1"), Some(only), None);
            assert_eq!(config.select(2, "aa"), None, "{only:?}");
            assert!(config.list_boundary_barriers());
        }
        // An empty skip list skips nothing.
        assert_eq!(ConcurrentCsConfig::parse(Some("1"), Some("all"), Some(",")).select(2, "aa"), Some(ConcurrentCs::Markers));
    }

    #[test]
    fn concurrent_cs_names_why_an_encoder_stays_serial() {
        let off = ConcurrentCsConfig::parse(Some("0"), None, None);
        assert_eq!(off.choose(3, "aa"), Err(SerialCs::Off));
        let filtered = ConcurrentCsConfig::parse(Some("1"), Some("aa,bb"), Some("bb"));
        assert_eq!(filtered.choose(1, "aa"), Err(SerialCs::Single));
        assert_eq!(filtered.choose(2, "cc"), Err(SerialCs::NotOnly));
        assert_eq!(filtered.choose(2, "BB"), Err(SerialCs::Skipped));
        assert_eq!(filtered.choose(2, "AA"), Ok(ConcurrentCs::Markers));
    }

    #[test]
    fn concurrent_cs_marker_plan_orders_helpers_and_indirect_consumers() {
        use ComputeStep::{Barrier, Dispatch, SkinFill, Translate};
        let grids = [Direct, Direct, DispatchGrid::Barrier, Direct, DispatchGrid::SkinFill(17),
            Dropped, Indirect, Direct];
        assert_eq!(concurrent_cs_plan(&grids), [
            Dispatch(0), Dispatch(1), Barrier, Dispatch(2), Barrier, SkinFill(17),
            Barrier, Translate(4), Barrier, Dispatch(4), Dispatch(5),
        ]);
        assert_eq!(compute_pass_plan(&grids, false), [
            Dispatch(0), Dispatch(1), Dispatch(2), SkinFill(17), Translate(4), Dispatch(4), Dispatch(5),
        ]);
    }

    #[test]
    fn concurrent_cs_control_fences_each_native_record_and_helper() {
        use ComputeCommandKind::{Barrier, Binding, Dispatch};
        // Title, title, marker, translator, bindings, two indirect records,
        // then backend helper and its preexisting barrier.
        let mut steps = vec![Dispatch, Dispatch, Barrier, Dispatch, Binding, Dispatch,
            Dispatch, Barrier, Binding, Dispatch, Barrier, Dispatch];
        assert_eq!(unbarriered_dispatches(steps.iter().copied()), 3);
        fence_each_dispatch(&mut steps, Barrier, |step| *step);
        assert_eq!(steps, [
            Dispatch, Barrier, Dispatch, Barrier, Dispatch, Barrier, Binding, Dispatch,
            Barrier, Dispatch, Barrier, Binding, Dispatch, Barrier, Dispatch, Barrier,
        ]);
        assert_eq!(unbarriered_dispatches(steps.iter().copied()), 0);
        // A second pass adds no barriers, including after the final dispatch.
        let fenced = steps.clone();
        fence_each_dispatch(&mut steps, Barrier, |step| *step);
        assert_eq!(steps, fenced);
        let mut empty = Vec::new();
        fence_each_dispatch(&mut empty, Barrier, |step| *step);
        assert!(empty.is_empty());
    }

    #[test]
    fn indirect_hoists_across_passes_and_stops_at_potential_argument_producers() {
        use HoistOp::*;
        let read = Draw { writes: false };
        let write = Draw { writes: true };
        assert_eq!(indirect_segment([read, Clear, read, read].into_iter()), 4);
        assert_eq!(indirect_segment([read, write, read].into_iter()), 2);
        assert_eq!(indirect_segment([read, Boundary, read].into_iter()), 1);
        assert_eq!(indirect_segment([Boundary, read].into_iter()), 0);
    }

    /// The translation encoder count and translated draws from each render pass.
    fn translate_passes(ops: &[HoistOp], barriers: &std::collections::BTreeSet<usize>, passes: &[std::ops::Range<usize>]) -> (usize, Vec<Vec<Option<usize>>>) {
        let mut hoisted = HoistedIndirect::new();
        let mut encoders = 0;
        // An op's translation is its own index: a draw left untranslated is a drop.
        let mut translate = |range: std::ops::Range<usize>| {
            let batches: Vec<_> = range.map(|index| matches!(ops[index], HoistOp::Draw { .. }).then_some(index)).collect();
            encoders += usize::from(batches.iter().any(Option::is_some));
            batches
        };
        let translated = passes
            .iter()
            .map(|pass| {
                if hoisted.starts_segment(pass.start) {
                    let segment = indirect_segment(ops[pass.start..].iter().enumerate().map(|(offset, op)| {
                        if offset != 0 && barriers.contains(&(pass.start + offset)) { HoistOp::Boundary } else { *op }
                    }));
                    let end = pass.end.max(pass.start + segment);
                    let batches = if end > pass.end { translate(pass.start..end) } else { Vec::new() };
                    hoisted.hoist(pass.start, end, batches);
                }
                let (mut translated, rest) = hoisted.take(pass.clone());
                translated.extend(translate(rest..pass.end));
                translated
            })
            .collect();
        (encoders, translated)
    }

    #[test]
    fn a_pass_across_a_stripped_barrier_translates_every_indirect_draw() {
        let draw = HoistOp::Draw { writes: false };
        // P1 = 0..2, then the stripped barrier at 3 ends the hoisted
        // segment 0..3, and P2 = 2..6 runs across it.
        let ops = [draw; 6];
        let barriers = [3].into_iter().collect();
        let (_, translated) = translate_passes(&ops, &barriers, &[0..2, 2..6]);
        assert_eq!(translated[0], [Some(0), Some(1)]);
        assert_eq!(translated[1], [Some(2), Some(3), Some(4), Some(5)]);

        // The pass past the barrier takes its hoisted prefix and translates the rest.
        let mut hoisted = HoistedIndirect::new();
        hoisted.hoist(0, 3, [Some('a'), Some('b'), Some('c')]);
        assert_eq!(hoisted.take(0..2), (vec![Some('a'), Some('b')], 2));
        assert!(!hoisted.starts_segment(2));
        assert_eq!(hoisted.take(2..6), (vec![Some('c')], 3));
        // A segment translated as one pass, or not at all, hoists nothing.
        hoisted.hoist(6, 6, []);
        assert!(hoisted.starts_segment(6));
        assert_eq!(hoisted.take(6..9), (Vec::new(), 6));
        // A new command buffer drops what was hoisted for the old one.
        hoisted.hoist(9, 12, [Some('d'), None, Some('e')]);
        hoisted.reset(10);
        assert!(hoisted.starts_segment(10));
        assert_eq!(hoisted.take(10..12), (Vec::new(), 10));
    }

    #[test]
    fn passes_inside_a_hoisted_segment_take_only_their_own_translations() {
        let draw = HoistOp::Draw { writes: false };
        let ops = [draw, HoistOp::Clear, draw, draw, draw];
        let barriers = std::collections::BTreeSet::new();
        let (_, translated) = translate_passes(&ops, &barriers, &[0..1, 1..3, 3..5]);
        assert_eq!(translated, [vec![Some(0)], vec![None, Some(2)], vec![Some(3), Some(4)]]);
    }

    #[test]
    fn explicit_barriers_share_translations_until_an_argument_producer() {
        use HoistOp::*;
        let read = Draw { writes: false };
        let write = Draw { writes: true };
        let ops = [read, Barrier, read, Clear, Barrier, write, Barrier, read, Boundary, read];
        let passes = [0..1, 2..3, 5..6, 7..8, 9..10];
        let (encoders, translated) = translate_passes(&ops, &Default::default(), &passes);
        assert_eq!(encoders, 3);
        assert_eq!(translated, [0, 2, 5, 7, 9].map(|op| vec![Some(op)]));
        let previous = ops.map(|op| if op == Barrier { Boundary } else { op });
        assert_eq!(translate_passes(&previous, &Default::default(), &passes), (5, translated));

        // A shader that might write the arguments of the next pass keeps
        // all five translations after their producers.
        let all_write = ops.map(|op| if op == read { write } else { op });
        assert_eq!(translate_passes(&all_write, &Default::default(), &passes).0, 5);
    }

    #[test]
    fn heap_access_requires_a_proof_for_every_dynamic_view_index() {
        use victory_shader::{RootParam, RootType, ir::Value};
        use victory_shader::resource::{Address, Descriptor, Resources, Role, RootIndexedView, Source};
        let root = |kind| RootParam { root: kind, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 };
        let layout = [root(RootType::Table), root(RootType::ResourceHeap)];
        let mut resources = Resources {
            scalar: vec![((0, 0), Address { param: 0, offset: 64, dynamic: None })],
            descriptors: vec![Descriptor { site: (0, 1), role: Role::Resource, source: Source::Loaded { load: (0, 0), first: 0 } }],
            ..Resources::default()
        };
        assert_eq!(HeapAccess::from_resources(&layout, &resources).unwrap().tables, [(0, 64)]);
        // A wide descriptor load may supply a view from its second slot.
        resources.descriptors[0].source = Source::Loaded { load: (0, 0), first: 8 };
        assert_eq!(HeapAccess::from_resources(&layout, &resources).unwrap().tables, [(0, 96)]);
        resources.descriptors[0].source = Source::Loaded { load: (0, 0), first: 0 };
        // The root layout may declare the heap without accessing it.
        resources.scalar[0].1.param = 1;
        assert!(HeapAccess::from_resources(&layout, &resources).is_none());
        resources.scalar[0].1.param = 0;
        resources.scalar[0].1.dynamic = Some(Value(1));
        assert!(HeapAccess::from_resources(&layout, &resources).is_none());
        let index = RootIndexedView { table_slot: 0, constant_slot: 1, constant_dword: 0, byte_offset: 64, shift: 5 };
        resources.root_indexed_views.push(index);
        let access = HeapAccess::from_resources(&layout, &resources).unwrap();
        assert!(access.tables.is_empty());
        assert_eq!(access.indexed, [index]);
        // A second unresolved dynamic load must force the whole-heap fallback.
        resources.scalar.push(((0, 2), Address { param: 0, offset: 64, dynamic: Some(Value(2)) }));
        assert!(HeapAccess::from_resources(&layout, &resources).is_none());
    }

    #[test]
    fn texture_copy_runs_split_on_raw_waw_war() {
        let tex = |handle, mip, x| CopyRegion::Texture { handle, resource: handle as usize, mip, slice: 0, origin: [x, 0, 0], size: [4, 8, 1] };
        let buf = |lo| CopyRegion::Buffer { handle: 3, lo, hi: lo + 16 };
        let first = CopyAccess { read: tex(1, 0, 0), write: tex(2, 0, 0) };
        for next in [
            CopyAccess { read: tex(2, 0, 3), write: buf(0) },
            CopyAccess { read: buf(0), write: tex(2, 0, 3) },
            CopyAccess { read: buf(0), write: tex(1, 0, 3) },
        ] { assert_eq!(texture_copy_run([first, next].into_iter()), 1); }
        let row = CopyAccess { read: tex(1, 0, 0), write: buf(0) };
        let adjacent = CopyAccess { read: buf(16), write: tex(2, 0, 4) };
        let other_mip = CopyAccess { read: tex(2, 1, 0), write: tex(1, 1, 0) };
        assert_eq!(texture_copy_run([first, row, adjacent, other_mip].into_iter()), 4);
        assert_eq!(texture_copy_run([row, CopyAccess { read: buf(15), ..adjacent }].into_iter()), 1);
        let alias = CopyRegion::Buffer { handle: 77, lo: 100, hi: 116 };
        assert_eq!(texture_copy_run([row, CopyAccess { read: alias, ..adjacent }].into_iter()), 1);
    }

    #[test]
    fn pass_key_ignores_only_trailing_null_targets() {
        assert_eq!(attachment_slots(&[Some(1), None, None]), &[Some(1)]);
        assert_ne!(attachment_slots(&[None, Some(1)]), attachment_slots(&[Some(1)]));
        assert!(attachment_slots(&[None::<u8>; 8]).is_empty());
    }

    #[test]
    fn unmatched_clear_is_materialized_before_matching_load_actions() {
        let a = plane(1, 0, 0, 0);
        let b = plane(2, 0, 0, 0);
        let ops = [ScheduleOp::Clear(a, 1), ScheduleOp::Clear(b, 1), ScheduleOp::Draw];
        let order = clear_order(ops.into_iter(), false, |_, p| if p == a { ClearUse::Attach } else { ClearUse::Unrelated });
        assert_eq!(order, [1, 0, 2]);
    }

    #[test]
    fn lazy_clear_survives_unrelated_draws_and_materializes_before_consumers() {
        let a = plane(1, 0, 0, 0);
        let ops = [ScheduleOp::Clear(a, 1), ScheduleOp::Draw, ScheduleOp::Draw];
        for consumer in [ClearUse::Attach, ClearUse::MayRead] {
            assert_eq!(clear_order(ops.into_iter(), true, |i, _| if i == 1 { ClearUse::Unrelated }
                else { consumer }), [1, 0, 2]);
        }
        assert_eq!(clear_order([ops[0], ops[1], ScheduleOp::Boundary].into_iter(), true, |_, _| ClearUse::Unrelated), [1, 0, 2]);
        assert_eq!(clear_order(ops[..2].iter().copied(), true, |_, _| ClearUse::Unrelated), [1, 0]);
    }

    #[test]
    fn lazy_clear_drops_only_overwritten_aspects_and_keeps_alias_order() {
        let a = plane(1, 0, 0, 0);
        let alias = Plane { texture: a.texture + 100, ..a };
        let order = |ops: &[ScheduleOp]| clear_order(ops.iter().copied(), true, |_, _| ClearUse::Attach);
        assert_eq!(order(&[ScheduleOp::Clear(a, 1), ScheduleOp::Clear(a, 3), ScheduleOp::Draw]), [1, 2]);
        assert_eq!(order(&[ScheduleOp::Clear(a, 3), ScheduleOp::Clear(a, 1), ScheduleOp::Draw]), [0, 1, 2]);
        assert_eq!(order(&[ScheduleOp::Clear(a, 1), ScheduleOp::Clear(alias, 1), ScheduleOp::Clear(a, 1)]), [0, 1, 2]);
    }

    #[test]
    fn pass_hoist_requires_every_crossed_pair_to_be_independent() {
        let mut render = [0, 1, 2, 3, 4];
        let draw = |i| matches!(i, 0 | 1 | 4);
        hoist_windows(&mut render, draw, |a,b| draw(a) && draw(b), |_,_| true);
        assert_eq!(render, [2, 3, 0, 1, 4]);
        let mut blocked = [0, 1, 2, 3, 4];
        hoist_windows(&mut blocked, draw, |a,b| draw(a) && draw(b), |p,x| (p,x) != (1,3));
        assert_eq!(blocked, [0, 1, 2, 3, 4]);
        let mut long: Vec<usize> = (0..40).collect();
        hoist_windows(&mut long, |i| i == 0 || i == 39, |_,b| b == 39, |_,_| true);
        assert!(long.iter().copied().eq(0..40));
    }

    #[test]
    fn barrier_scopes_name_attachments_only_when_they_may_order_them() {
        let scope = BarrierScope::of([BarrierTarget::Resource(9), BarrierTarget::Resource(3), BarrierTarget::Resource(9)]);
        assert!(scope.names_attachment(3) && scope.names_attachment(9) && !scope.names_attachment(4));
        // A UAV barrier without a resource orders UAV accesses, not attachments.
        let uavs = BarrierScope::of([BarrierTarget::AnyUav]);
        assert!(!uavs.names_attachment(3));
        // Aliasing barriers, console syncs and list joins may stand for any.
        assert!(BarrierScope::of([BarrierTarget::Resource(1), BarrierTarget::Any]).names_attachment(3));
        assert!(BarrierScope::all().names_attachment(3));
        let mut joined = uavs.clone();
        joined.join(&scope);
        assert!(joined.names_attachment(9) && !joined.names_attachment(4));
        joined.join(&BarrierScope::all());
        assert!(joined.names_attachment(4));
        // A list too long to keep stands for any resource.
        let long = BarrierScope::of((0..=BarrierScope::MAX_RESOURCES).map(BarrierTarget::Resource));
        assert!(long.names_attachment(usize::MAX));
    }

    #[test]
    fn a_stage_with_a_root_uav_is_never_read_only() {
        use victory_shader::emit::SLOT_FAULTS;
        assert!(stage_read_only(false, false, &[]));
        assert!(!stage_read_only(true, false, &[]));
        assert!(!stage_read_only(false, true, &[]));
        // `image_bvh` (or any read of title memory by address) stores the
        // pages it misses to SLOT_FAULTS, though the guest code stores nothing.
        assert!(!stage_read_only(false, false, &[SLOT_FAULTS]));
        assert!(!stage_read_only(false, false, &[3]));

        // [indirect draw 0, barrier 1, indirect draw 2 reading through
        // image_bvh]: the faulting draw neither joins nor heads a run.
        let draw = |root_uavs: &[u8]| MergeDraw { read_only: stage_read_only(false, false, root_uavs), ..MergeDraw::default() };
        let (plain, faulting) = (draw(&[]), draw(&[SLOT_FAULTS]));
        assert_eq!(barrier_merge(plain, faulting, ReadOnlyRuns::Strict), Err(MergeBlock::Writes));
        assert_eq!(barrier_merge(faulting, plain, ReadOnlyRuns::Strict), Err(MergeBlock::Indirect));
        let plan = |draws: [MergeDraw; 2]| enclose_readonly_draws(&[0, 1, 2], |i| i == 1,
            |a, b, _: &()| a != 1 && b != 1 && barrier_merge(draws[a / 2], draws[b / 2], ReadOnlyRuns::Strict).is_ok(), |_, _| {}, |_, _| true, |_, _, _, _| {}, |_| {});
        assert_eq!(plan([plain, plain]), Some(vec![1, 0, 2, 1]));
        for draws in [[plain, faulting], [faulting, plain], [faulting, faulting]] {
            assert_eq!(plan(draws), None, "{draws:?}");
        }
    }

    #[test]
    fn read_only_indirect_and_mesh_draws_merge_across_barriers_that_spare_their_attachments() {
        let ro_indirect = MergeDraw { read_only: true, ..MergeDraw::default() };
        let ro_direct = MergeDraw { direct: true, read_only: true, ..MergeDraw::default() };
        let writer_indirect = MergeDraw::default();
        let writer_direct = MergeDraw { direct: true, ..MergeDraw::default() };
        // (a) Read-only indirect/mesh runs take read-only members of any kind.
        assert_eq!(barrier_merge(ro_indirect, ro_indirect, ReadOnlyRuns::Strict), Ok(BarrierMerge::ReadOnly));
        assert_eq!(barrier_merge(ro_indirect, ro_direct, ReadOnlyRuns::Strict), Ok(BarrierMerge::ReadOnly));
        // Off, or a direct head: the old rule alone.
        assert_eq!(barrier_merge(ro_indirect, ro_indirect, ReadOnlyRuns::Off), Err(MergeBlock::Indirect));
        assert_eq!(barrier_merge(ro_direct, ro_indirect, ReadOnlyRuns::Strict), Err(MergeBlock::Indirect));
        assert_eq!(barrier_merge(writer_direct, ro_direct, ReadOnlyRuns::Strict), Ok(BarrierMerge::Direct));
        assert_eq!(barrier_merge(ro_direct, writer_direct, ReadOnlyRuns::Off), Ok(BarrierMerge::Direct));
        // (b) A draw that writes memory never joins an indirect run, nor heads one.
        assert_eq!(barrier_merge(ro_indirect, writer_indirect, ReadOnlyRuns::Strict), Err(MergeBlock::Writes));
        assert_eq!(barrier_merge(ro_indirect, writer_direct, ReadOnlyRuns::Strict), Err(MergeBlock::Writes));
        assert_eq!(barrier_merge(writer_indirect, ro_indirect, ReadOnlyRuns::Strict), Err(MergeBlock::Indirect));
        assert_eq!(barrier_merge(writer_indirect, writer_indirect, ReadOnlyRuns::Strict), Err(MergeBlock::Indirect));
        // Depth images or a UAV raster on either side.
        let depth = MergeDraw { depth_images: true, ..ro_indirect };
        let raster = MergeDraw { uav_boundary: true, ..ro_indirect };
        for (a, b, block) in [(depth, ro_indirect, MergeBlock::DepthImages), (ro_indirect, depth, MergeBlock::DepthImages),
            (raster, ro_indirect, MergeBlock::UavBoundary), (ro_indirect, raster, MergeBlock::UavBoundary)] {
            assert_eq!(barrier_merge(a, b, ReadOnlyRuns::Strict), Err(block));
        }

        // Ops: 0 draw, 1 barrier(UAV, no resource), 2 draw, 3 barrier(resource 7 = the run's
        // render target), 4 draw, 5 barrier(resource 8), 6 draw that writes, 7 barrier(5), 8 draw.
        let draws = [Some(ro_indirect), None, Some(ro_indirect), None, Some(ro_indirect), None, Some(writer_indirect), None, Some(ro_indirect)];
        let scopes = [None, Some(BarrierScope::of([BarrierTarget::AnyUav])), None,
            Some(BarrierScope::of([BarrierTarget::Resource(7)])), None, Some(BarrierScope::of([BarrierTarget::Resource(8)])),
            None, Some(BarrierScope::of([BarrierTarget::Resource(5)])), None];
        let attachments = [7usize, 70];
        let order: Vec<usize> = (0..draws.len()).collect();
        let plan = |order: &[usize]| {
            let mut runs = Vec::new();
            let planned = enclose_readonly_draws(order, |i| draws[i].is_none(),
                |a, b, _: &()| matches!((draws[a], draws[b]), (Some(a), Some(b)) if barrier_merge(a, b, ReadOnlyRuns::Strict).is_ok()),
                |_, _| {},
                |_, barrier| scopes[barrier].as_ref().is_some_and(|scope| !attachments.iter().any(|&r| scope.names_attachment(r))),
                |head, barriers, draws, _| runs.push((head, barriers, draws)), |_| {});
            (planned, runs)
        };
        // 0 and 2 merge across the resource-less UAV barrier; the barrier on
        // the render target (3) ends the run; 4 cannot take the writer 6.
        let (planned, runs) = plan(&order);
        assert_eq!(planned.unwrap(), [1, 0, 2, 1, 3, 4, 5, 6, 7, 8]);
        assert_eq!(runs, [(0, 1, 2)]);
        // Without the writer, 4 and 8 merge across barriers 5 and 7 too.
        let order: Vec<usize> = [0, 1, 2, 3, 4, 5, 7, 8].to_vec();
        let (planned, runs) = plan(&order);
        assert_eq!(planned.unwrap(), [1, 0, 2, 1, 3, 5, 4, 8, 5]);
        assert_eq!(runs, [(0, 1, 2), (4, 2, 2)]);
    }

    /// Every `MergeDraw`: six flags.
    fn all_merge_draws() -> impl Iterator<Item = MergeDraw> + Clone {
        (0..64u8).map(|bits| MergeDraw {
            direct: bits & 1 != 0,
            read_only: bits & 2 != 0,
            depth_images: bits & 4 != 0,
            uav_boundary: bits & 8 != 0,
            writes_depth: bits & 16 != 0,
            samples_attachment: bits & 32 != 0,
            ..MergeDraw::default()
        })
    }

    /// Every `RunDepth`.
    fn all_run_depths() -> [RunDepth; 4] {
        [(false, false), (false, true), (true, false), (true, true)]
            .map(|(wrote, sampled_attachment)| RunDepth { wrote, sampled_attachment, stored: false })
    }

    #[test]
    fn the_merge_switch_defaults_to_attachment_legal_and_keeps_its_opt_outs() {
        use ReadOnlyRuns::{AttachmentLegal, DepthChecked, Off, Strict};
        for (value, runs) in [(None, AttachmentLegal), (Some(""), AttachmentLegal), (Some("on"), AttachmentLegal),
            (Some("4"), AttachmentLegal), (Some("3"), AttachmentLegal), (Some(" 3 "), AttachmentLegal),
            (Some("1"), Strict), (Some(" 1 "), Strict),
            (Some("0"), Off), (Some(" 0 "), Off), (Some("off"), Off), (Some("OFF"), Off), (Some(" Off\n"), Off),
            (Some("false"), Off), (Some("FALSE"), Off), (Some(" False "), Off),
            (Some("2"), DepthChecked), (Some(" 2\n"), DepthChecked)] {
            assert_eq!(ReadOnlyRuns::parse(value), runs, "{value:?}");
            // `0` and `1` still read as the old switch did.
            if matches!(value.map(str::trim), Some("0" | "1")) {
                assert_eq!(runs == Strict, lever_on(value), "{value:?}");
            }
        }
        assert_eq!([Off, Strict, DepthChecked, AttachmentLegal].map(ReadOnlyRuns::key),
            ["off", "strict", "depth_checked", "attachment_legal"]);
        assert_eq!([Off, Strict, DepthChecked, AttachmentLegal].map(ReadOnlyRuns::checks_depth), [false, false, true, true]);
    }

    /// `3` changes no merge rule: only what `samples_attachment` says of a
    /// writer of the attachment ([`WrittenAttachment`]).
    #[test]
    fn attachment_legal_merges_exactly_as_depth_checked() {
        for head in all_merge_draws() {
            for member in all_merge_draws() {
                assert_eq!(barrier_merge(head, member, ReadOnlyRuns::AttachmentLegal),
                    barrier_merge(head, member, ReadOnlyRuns::DepthChecked), "{head:?} {member:?}");
                for prior in all_run_depths() {
                    assert_eq!(barrier_merge_in_run(head, member, prior, ReadOnlyRuns::AttachmentLegal),
                        barrier_merge_in_run(head, member, prior, ReadOnlyRuns::DepthChecked), "{head:?} {member:?} {prior:?}");
                }
            }
        }
    }

    /// A writer is excused only the planes it writes of the very
    /// subresource it binds: not other levels, slices or planes, not
    /// another texture over the same guest resource.
    #[test]
    fn a_writer_is_excused_only_its_written_planes_of_its_bound_subresource() {
        assert_eq!(WrittenAttachment::of(7, 0, 0, false, false), None);
        let depth = WrittenAttachment::of(7, 2, 3, true, false).unwrap();
        assert!(depth.excuses(7, 2, 3, 0));
        // The stencil plane it does not write (a depth-read-only-stencil
        // view may leave it readable), other levels and slices, other
        // textures (an alias wrapper's levels need not match) and planes.
        for (texture, level, slice, plane) in [(7, 2, 3, 1), (7, 1, 3, 0), (7, 2, 0, 0), (8, 2, 3, 0), (7, 2, 3, 2)] {
            assert!(!depth.excuses(texture, level, slice, plane), "{texture} {level} {slice} {plane}");
        }
        let stencil = WrittenAttachment::of(7, 0, 0, false, true).unwrap();
        assert!(stencil.excuses(7, 0, 0, 1) && !stencil.excuses(7, 0, 0, 0));
        let both = WrittenAttachment::of(7, 0, 0, true, true).unwrap();
        assert!(both.excuses(7, 0, 0, 0) && both.excuses(7, 0, 0, 1) && !both.excuses(7, 0, 1, 0));
    }

    /// One heap, one pipeline writing depth and stencil, one bound
    /// subresource: only the DSV changes. A read-only plane of the view is
    /// in a read state, so the pipeline's write flag never excuses it.
    #[test]
    fn a_read_only_dsv_plane_is_never_excused() {
        const READ_ONLY_DEPTH: u32 = 1;
        const READ_ONLY_STENCIL: u32 = 2;
        let (texture, level, slice) = (7, 2, 3);
        // The heap's views of the bound subresource: depth plane, stencil plane.
        let heap = [(texture, level, slice, 0), (texture, level, slice, 1)];
        let (pso_depth_write, pso_stencil_write) = (true, true);
        let excused = |flags: u32| {
            let written = WrittenAttachment::through_view(texture, level, slice, DsvReadOnly::from_flags(flags),
                pso_depth_write, pso_stencil_write);
            heap.map(|(t, l, s, plane)| written.is_some_and(|w| w.excuses(t, l, s, plane)))
        };
        assert_eq!(excused(0), [true, true], "writable DSV");
        assert_eq!(excused(READ_ONLY_DEPTH), [false, true], "READ_ONLY_DEPTH");
        assert_eq!(excused(READ_ONLY_STENCIL), [true, false], "READ_ONLY_STENCIL");
        assert_eq!(excused(READ_ONLY_DEPTH | READ_ONLY_STENCIL), [false, false], "both read-only");
        assert_eq!(WrittenAttachment::through_view(texture, level, slice,
            DsvReadOnly::from_flags(READ_ONLY_DEPTH | READ_ONLY_STENCIL), true, true), None);
        // Back to the writable view: the same heap is excused again.
        assert_eq!(excused(0), [true, true], "writable DSV again");
    }

    #[test]
    fn off_and_strict_keep_the_old_rule_for_every_pair() {
        // The rule before `ReadOnlyRuns`, `read_only_runs` its old switch.
        let old = |head: MergeDraw, member: MergeDraw, read_only_runs: bool| {
            if head.depth_images || member.depth_images {
                return Err(MergeBlock::DepthImages);
            }
            if head.uav_boundary || member.uav_boundary {
                return Err(MergeBlock::UavBoundary);
            }
            if read_only_runs && head.read_only && !head.direct {
                return if member.read_only { Ok(BarrierMerge::ReadOnly) } else { Err(MergeBlock::Writes) };
            }
            if head.direct && member.direct { Ok(BarrierMerge::Direct) } else { Err(MergeBlock::Indirect) }
        };
        for head in all_merge_draws() {
            for member in all_merge_draws() {
                assert_eq!(barrier_merge(head, member, ReadOnlyRuns::Off), old(head, member, false), "{head:?} {member:?}");
                assert_eq!(barrier_merge(head, member, ReadOnlyRuns::Strict), old(head, member, true), "{head:?} {member:?}");
                // A head that writes keeps the strict rule under `2`.
                if !head.read_only {
                    assert_eq!(barrier_merge(head, member, ReadOnlyRuns::DepthChecked), old(head, member, true), "{head:?} {member:?}");
                }
                // Prior run depth state (and `samples_attachment`, which
                // `old` never saw) changes only `2`'s read-only runs.
                for prior in all_run_depths() {
                    assert_eq!(barrier_merge_in_run(head, member, prior, ReadOnlyRuns::Off), old(head, member, false));
                    assert_eq!(barrier_merge_in_run(head, member, prior, ReadOnlyRuns::Strict), old(head, member, true));
                    if !head.read_only {
                        assert_eq!(barrier_merge_in_run(head, member, prior, ReadOnlyRuns::DepthChecked), old(head, member, true));
                    }
                }
            }
        }
    }

    #[test]
    fn depth_checked_runs_take_read_only_draws_with_depth_images_of_any_kind() {
        use ReadOnlyRuns::{DepthChecked, Strict};
        let ro_indirect = MergeDraw { read_only: true, ..MergeDraw::default() };
        let ro_direct = MergeDraw { direct: true, ..ro_indirect };
        // `depth_images` stands for unknown slots and for named ones (a shadow map) alike.
        let depth = |draw: MergeDraw| MergeDraw { depth_images: true, ..draw };
        let writer = |draw: MergeDraw| MergeDraw { read_only: false, ..draw };
        let ro = [ro_indirect, ro_direct, depth(ro_indirect), depth(ro_direct)];
        for head in ro {
            for member in ro {
                assert_eq!(barrier_merge(head, member, DepthChecked), Ok(BarrierMerge::ReadOnly), "{head:?} {member:?}");
            }
            // Never a member that writes memory or an image, or a UAV raster.
            for member in ro.map(writer) {
                assert_eq!(barrier_merge(head, member, DepthChecked), Err(MergeBlock::Writes), "{head:?} {member:?}");
            }
            let raster = MergeDraw { uav_boundary: true, ..writer(ro_indirect) };
            assert_eq!(barrier_merge(head, raster, DepthChecked), Err(MergeBlock::UavBoundary));
            // A UAV raster writes: it heads by the strict rule, and nothing across a barrier.
            assert!(barrier_merge(raster, head, DepthChecked).is_err());
        }
        // What `1` refused: depth images on either side, a direct head of an indirect member.
        assert_eq!(barrier_merge(depth(ro_indirect), ro_indirect, Strict), Err(MergeBlock::DepthImages));
        assert_eq!(barrier_merge(ro_indirect, depth(ro_direct), Strict), Err(MergeBlock::DepthImages));
        assert_eq!(barrier_merge(ro_direct, ro_indirect, Strict), Err(MergeBlock::Indirect));
        // A direct read-only head heads a read-only run, not a direct one: it
        // takes no direct writer the direct rule took.
        assert_eq!(barrier_merge(ro_direct, writer(ro_direct), Strict), Ok(BarrierMerge::Direct));
        assert_eq!(barrier_merge(ro_direct, writer(ro_direct), DepthChecked), Err(MergeBlock::Writes));
        // A writer head with depth images still heads nothing across a barrier.
        assert_eq!(barrier_merge(depth(writer(ro_indirect)), ro_indirect, DepthChecked), Err(MergeBlock::DepthImages));

        // Ops: 0 direct draw with depth images (unknown), 1 barrier(UAV, no
        // resource), 2 indirect draw sampling a shadow map, 3 barrier(7 = the
        // run's depth attachment: a depth transition), 4 indirect draw, 5
        // barrier(8 = the shadow map's transition to a shader resource), 6 direct
        // draw sampling it, 7 barrier(any: a console sync), 8 indirect draw,
        // 9 barrier(UAV), 10 draw that writes memory, 11 barrier(UAV),
        // 12 draw of other attachments.
        let draws = [Some(depth(ro_direct)), None, Some(depth(ro_indirect)), None, Some(ro_indirect), None,
            Some(depth(ro_direct)), None, Some(ro_indirect), None, Some(writer(depth(ro_indirect))), None, Some(ro_indirect)];
        let uavs = || Some(BarrierScope::of([BarrierTarget::AnyUav]));
        let scopes = [None, uavs(), None, Some(BarrierScope::of([BarrierTarget::Resource(7)])), None,
            Some(BarrierScope::of([BarrierTarget::Resource(8)])), None, Some(BarrierScope::all()), None, uavs(), None, uavs(), None];
        let attachments = [70usize, 7];
        let plan = |runs: ReadOnlyRuns| {
            let mut merged = Vec::new();
            let planned = enclose_readonly_draws(&(0..draws.len()).collect::<Vec<_>>(), |i| draws[i].is_none(),
                |a, b, _: &()| a != 12 && b != 12 && matches!((draws[a], draws[b]), (Some(a), Some(b)) if barrier_merge(a, b, runs).is_ok()),
                |_, _| {},
                |_, barrier| scopes[barrier].as_ref().is_some_and(|scope| !attachments.iter().any(|&r| scope.names_attachment(r))),
                |head, barriers, draws, run| merged.push((head, barriers, draws, run.to_vec())), |_| {});
            (planned, merged)
        };
        // `1`: every run names depth images, or crosses an attachment barrier.
        assert_eq!(plan(Strict), (None, Vec::new()));
        // `2`: 0+2 across the UAV barrier and 4+6 across the shadow map's
        // transition, each fenced on both ends; the depth transition (3) and
        // the console sync (7) end runs; 8 cannot take the writer 10.
        let (planned, merged) = plan(DepthChecked);
        assert_eq!(planned.unwrap(), [1, 0, 2, 1, 3, 5, 4, 6, 5, 7, 8, 9, 10, 11, 12]);
        assert_eq!(merged, [(0, 1, 2, vec![0, 1, 2]), (4, 1, 2, vec![4, 5, 6])]);
    }

    #[test]
    fn depth_checked_runs_never_mix_depth_writes_and_depth_samples_in_either_order() {
        use ReadOnlyRuns::{DepthChecked, Strict};
        let ro = MergeDraw { read_only: true, ..MergeDraw::default() };
        // `writes`: writes the bound depth-stencil attachment Z; `samples`:
        // may sample Z (a depth image of it is listed or unknown).
        let writes = MergeDraw { writes_depth: true, ..ro };
        let samples = MergeDraw { depth_images: true, samples_attachment: true, ..ro };
        let z = 7usize;
        let wrote_only = RunDepth { wrote: true, sampled_attachment: false, stored: false };
        let sampled_only = RunDepth { wrote: false, sampled_attachment: true, stored: false };
        assert_eq!(barrier_merge_in_run(writes, samples, wrote_only, DepthChecked), Err(MergeBlock::DepthWriteRead));
        assert_eq!(barrier_merge_in_run(samples, writes, sampled_only, DepthChecked), Err(MergeBlock::DepthWriteRead));
        assert_eq!(barrier_merge_in_run(writes, samples, wrote_only, Strict), Err(MergeBlock::DepthImages));
        assert_eq!(barrier_merge_in_run(samples, writes, sampled_only, Strict), Err(MergeBlock::DepthImages));
        assert_eq!(barrier_merge_in_run(writes, ro, wrote_only, DepthChecked), Ok(BarrierMerge::ReadOnly));
        assert_eq!(barrier_merge_in_run(writes, writes, wrote_only, DepthChecked), Ok(BarrierMerge::ReadOnly));
        assert_eq!(barrier_merge_in_run(samples, samples, sampled_only, DepthChecked), Ok(BarrierMerge::ReadOnly));
        // Every barrier below is a UAV barrier without a resource: the
        // transition of Z between them (GDK `ResourceBarrierX`) left no marker.
        let uav = BarrierScope::of([BarrierTarget::AnyUav]);
        assert!(!uav.names_attachment(z));
        let plan = |draws: &[Option<MergeDraw>]| {
            let mut runs = Vec::new();
            let planned = enclose_readonly_draws(&(0..draws.len()).collect::<Vec<_>>(), |i| draws[i].is_none(),
                |a, b, prior: &RunDepth| matches!((draws[a], draws[b]), (Some(a), Some(b)) if barrier_merge_in_run(a, b, *prior, DepthChecked).is_ok()),
                |prior, op| if let Some(d) = draws[op] { prior.record(d); },
                |_, _| !uav.names_attachment(z), |head, barriers, draws, _| runs.push((head, barriers, draws)), |_| {});
            (planned, runs)
        };
        // Draw A writes Z, B samples it: keep two passes.
        assert_eq!(plan(&[Some(writes), None, Some(samples)]), (None, vec![]));
        // Draw A samples Z, B writes it: Apple Silicon forbids sampling and
        // updating a depth texture in the same render pass in either order.
        assert_eq!(plan(&[Some(samples), None, Some(writes)]), (None, vec![]));
        // Neither writes Z: both sample in one pass.
        assert_eq!(plan(&[Some(samples), None, Some(samples)]), (Some(vec![1, 0, 2, 1]), vec![(0, 1, 2)]));
        // A, then B writing Z, merge; C, sampling after B's write, starts anew.
        assert_eq!(plan(&[Some(ro), None, Some(writes), None, Some(samples)]),
            (Some(vec![1, 0, 2, 1, 3, 4]), vec![(0, 1, 2)]));
        // A sampling Z, then B read-only, merge; C writing Z starts anew.
        assert_eq!(plan(&[Some(samples), None, Some(ro), None, Some(writes)]),
            (Some(vec![1, 0, 2, 1, 3, 4]), vec![(0, 1, 2)]));
        // A run that only writes Z goes on.
        assert_eq!(plan(&[Some(writes), None, Some(writes), None, Some(ro)]),
            (Some(vec![3, 0, 2, 4, 3]), vec![(0, 2, 3)]));
        // A head that both writes Z and samples it takes only draws that
        // neither sample nor write Z.
        let both = MergeDraw { samples_attachment: true, ..MergeDraw { depth_images: true, ..writes } };
        assert_eq!(plan(&[Some(both), None, Some(ro)]), (Some(vec![1, 0, 2, 1]), vec![(0, 1, 2)]));
        assert_eq!(plan(&[Some(both), None, Some(samples)]), (None, vec![]));
        assert_eq!(plan(&[Some(both), None, Some(writes)]), (None, vec![]));
        // A head that writes Z and samples only other depth images (a
        // G-buffer draw's textures) takes writers of Z, not samplers of it.
        let gbuffer = MergeDraw { depth_images: true, ..writes };
        assert_eq!(plan(&[Some(gbuffer), None, Some(writes)]), (Some(vec![1, 0, 2, 1]), vec![(0, 1, 2)]));
        assert_eq!(plan(&[Some(gbuffer), None, Some(samples)]), (None, vec![]));
        // Linear O(N) check count: 1,000 consecutive depth-sampling draws make
        // one O(1) check per draw (no quadratic prefix scan).
        let many = vec![Some(samples); 1000];
        let checks = std::cell::Cell::new(0usize);
        let planned = enclose_readonly_draws(&(0..many.len()).collect::<Vec<_>>(), |_| false,
            |a, b, prior: &RunDepth| {
                checks.set(checks.get() + 1);
                matches!((many[a], many[b]), (Some(a), Some(b)) if barrier_merge_in_run(a, b, *prior, DepthChecked).is_ok())
            },
            |prior, op| if let Some(d) = many[op] { prior.record(d); },
            |_, _| true, |_, _, _, _| {}, |_| {});
        assert!(planned.is_none());
        assert_eq!(checks.get(), 1000);
    }

    /// A read-only draw that writes the run's depth attachment Z and samples
    /// other textures (a G-buffer draw: its texture slots are tracked as
    /// depth images whatever their format).
    fn gbuffer_draw() -> MergeDraw {
        MergeDraw { read_only: true, writes_depth: true, depth_images: true, ..MergeDraw::default() }
    }

    /// `enclose_readonly_draws` over `draws` (`None`: a UAV barrier without
    /// a resource) under `runs`: the new order, each run as (head, barriers,
    /// draws, its ops), and how many draw-to-draw checks it made.
    fn plan_in_run(draws: &[Option<MergeDraw>], runs: ReadOnlyRuns) -> (Option<Vec<usize>>, Vec<(usize, usize, usize, Vec<usize>)>, usize) {
        let checks = std::cell::Cell::new(0usize);
        let mut merged = Vec::new();
        let uav = BarrierScope::of([BarrierTarget::AnyUav]);
        let planned = enclose_readonly_draws(&(0..draws.len()).collect::<Vec<_>>(), |i| draws[i].is_none(),
            |a, b, prior: &RunDepth| match (draws[a], draws[b]) {
                (Some(a), Some(b)) => {
                    checks.set(checks.get() + 1);
                    barrier_merge_in_run(a, b, *prior, runs).is_ok()
                }
                _ => false,
            },
            |prior, op| if let Some(d) = draws[op] { prior.record(d); },
            |_, _| !uav.names_attachment(7), |head, barriers, draws, run| merged.push((head, barriers, draws, run.to_vec())), |_| {});
        (planned, merged, checks.get())
    }

    #[test]
    fn depth_checked_merges_gbuffer_draws_across_resourceless_uav_barriers() {
        use ReadOnlyRuns::{DepthChecked, Off, Strict};
        let gbuffer = gbuffer_draw();
        let direct = MergeDraw { direct: true, ..gbuffer };
        let wrote = RunDepth { wrote: true, sampled_attachment: false, stored: false };
        for (head, member) in [(gbuffer, gbuffer), (gbuffer, direct), (direct, gbuffer), (direct, direct)] {
            // `2`: Z is written, never sampled: one pass.
            assert_eq!(barrier_merge_in_run(head, member, wrote, DepthChecked), Ok(BarrierMerge::ReadOnly), "{head:?} {member:?}");
            // `0` and `1` keep refusing the depth images, as before.
            assert_eq!(barrier_merge_in_run(head, member, wrote, Strict), Err(MergeBlock::DepthImages));
            assert_eq!(barrier_merge_in_run(head, member, wrote, Off), Err(MergeBlock::DepthImages));
        }
        let three = [Some(gbuffer), None, Some(gbuffer), None, Some(direct)];
        let (planned, merged, _) = plan_in_run(&three, DepthChecked);
        assert_eq!(planned, Some(vec![3, 0, 2, 4, 3]));
        assert_eq!(merged, [(0, 2, 3, vec![0, 1, 2, 3, 4])]);
        for runs in [Strict, Off] {
            let (planned, merged, _) = plan_in_run(&three, runs);
            assert_eq!((planned, merged), (None, vec![]), "{runs:?}");
        }
        // 1,000 G-buffer draws, a UAV barrier between each two: one pass and
        // one O(1) check per draw.
        let many: Vec<_> = (0..1999).map(|i| (i % 2 == 0).then_some(gbuffer)).collect();
        let (planned, merged, checks) = plan_in_run(&many, DepthChecked);
        assert_eq!(checks, 1000);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].0, 0);
        assert!(merged[0].3.iter().copied().eq(0..1999));
        assert_eq!((merged[0].1, merged[0].2), (999, 1000));
        let planned = planned.unwrap();
        assert_eq!(planned.len(), 1002);
        assert_eq!((planned[0], planned[1001]), (1997, 1997));
        assert!(planned[1..1001].iter().copied().eq((0..1999).step_by(2)));
        let (planned, merged, checks) = plan_in_run(&many, Strict);
        assert_eq!((planned, merged.len(), checks), (None, 0, 1000));
    }

    #[test]
    fn depth_checked_never_mixes_z_writes_and_z_samples_across_neutral_draws() {
        use ReadOnlyRuns::DepthChecked;
        let ro = MergeDraw { read_only: true, ..MergeDraw::default() };
        let gbuffer = gbuffer_draw();
        let writes = MergeDraw { writes_depth: true, ..ro };
        let samples = MergeDraw { samples_attachment: true, ..ro };
        // Known or unknown slots alike: `samples_attachment` decides.
        let samples_unknown = MergeDraw { depth_images: true, ..samples };
        // The rule for the last of `run`, the draws before it accepted.
        let last = |run: &[MergeDraw]| {
            let mut prior = RunDepth::default();
            run[..run.len() - 1].iter().for_each(|&d| prior.record(d));
            barrier_merge_in_run(run[0], run[run.len() - 1], prior, DepthChecked)
        };
        for sampler in [samples, samples_unknown] {
            // write -> sample and sample -> write, neutral draws (or none) between.
            let betweens: [&[MergeDraw]; 4] = [&[], &[ro], &[gbuffer], &[ro, gbuffer, ro]];
            for between in betweens {
                for writer in [writes, gbuffer] {
                    let mut run = vec![writer];
                    run.extend_from_slice(between);
                    run.push(sampler);
                    assert_eq!(last(&run), Err(MergeBlock::DepthWriteRead), "{run:?}");
                    let mut run = vec![sampler];
                    run.extend_from_slice(between);
                    run.push(writer);
                    assert_eq!(last(&run), Err(MergeBlock::DepthWriteRead), "{run:?}");
                    // A neutral head: the writer and the sampler further in.
                    let mut run = vec![ro, writer];
                    run.extend_from_slice(between);
                    run.push(sampler);
                    assert_eq!(last(&run), Err(MergeBlock::DepthWriteRead), "{run:?}");
                }
            }
        }
        // Planned: no run ever holds a draw writing Z and another sampling it.
        let kinds = [ro, gbuffer, writes, samples, samples_unknown];
        for code in 0..kinds.len().pow(4) {
            let draws: Vec<_> = (0..7).map(|i| (i % 2 == 0).then(|| kinds[code / kinds.len().pow((i / 2) as u32) % kinds.len()])).collect();
            let (_, merged, _) = plan_in_run(&draws, DepthChecked);
            for (_, _, _, run) in merged {
                let members: Vec<_> = run.iter().filter_map(|&op| draws[op]).collect();
                let wrote = members.iter().any(|d| d.writes_depth);
                let sampled = members.iter().any(|d| d.samples_attachment);
                assert!(!(wrote && sampled), "{draws:?}");
            }
        }
        // G-buffer draws on both sides of a sampler of Z: two passes.
        let (planned, merged, _) = plan_in_run(&[Some(gbuffer), None, Some(gbuffer), None, Some(samples), None, Some(ro)], DepthChecked);
        assert_eq!(planned, Some(vec![1, 0, 2, 1, 3, 5, 4, 6, 5]));
        assert_eq!(merged.iter().map(|r| (r.0, r.1, r.2)).collect::<Vec<_>>(), [(0, 1, 2), (4, 1, 2)]);
    }

    #[test]
    fn depth_checked_runs_read_samples_attachment_not_depth_images() {
        use ReadOnlyRuns::DepthChecked;
        for head in all_merge_draws().filter(|d| d.read_only) {
            for member in all_merge_draws() {
                for prior in all_run_depths() {
                    let got = barrier_merge_in_run(head, member, prior, DepthChecked);
                    let want = match barrier_merge(head, member, DepthChecked) {
                        Ok(BarrierMerge::ReadOnly) if (member.samples_attachment && prior.wrote)
                            || (member.writes_depth && prior.sampled_attachment) => Err(MergeBlock::DepthWriteRead),
                        merge => merge,
                    };
                    assert_eq!(got, want, "{head:?} {member:?} {prior:?}");
                    // Depth images other than Z neither block nor unlock.
                    let flipped = MergeDraw { depth_images: !member.depth_images, ..member };
                    assert_eq!(barrier_merge_in_run(head, flipped, prior, DepthChecked), got, "{head:?} {member:?} {prior:?}");
                }
            }
        }
        let mut prior = RunDepth::default();
        prior.record(gbuffer_draw());
        assert_eq!(prior, RunDepth { wrote: true, sampled_attachment: false, stored: false });
        prior.record(MergeDraw { samples_attachment: true, ..MergeDraw::default() });
        assert_eq!(prior, RunDepth { wrote: true, sampled_attachment: true, stored: false });
    }

    #[test]
    fn a_depth_view_names_the_attachment_by_texture_or_guest_resource() {
        let z = AttachmentDepth { texture: 0x50, resource: 7 };
        // Any subresource of Z's texture, through any resource key.
        assert!(z.named_by(0x50, 7) && z.named_by(0x50, 9));
        // Another wrapper over Z's guest resource.
        assert!(z.named_by(0x51, 7));
        // Another texture of another resource.
        assert!(!z.named_by(0x51, 9));
    }

    #[test]
    fn dontcare_skip_draw_switch_is_exactly_one() {
        for (value, on) in [(None, false), (Some(""), false), (Some("0"), false), (Some("1"), true), (Some(" 1"), false),
            (Some("on"), false), (Some("2"), false)] {
            assert_eq!(parse_dontcare_skip_draw(value), on, "{value:?}");
        }
    }

    #[test]
    fn stores_look_past_resourceless_draws_of_other_attachments_only() {
        let rt = plane(7, 0, 0, 0);
        let other = plane(8, 0, 0, 0);
        let full = TileOp::Clear { cleared: vec![rt], kept: Vec::new() };
        let unrelated = TileOp::AttachmentDraw { attachments: vec![other] };
        // A resourceless draw into another target cannot read the plane.
        assert!(overwritten_after(&[unrelated.clone(), full.clone()], &rt));
        assert!(overwritten_after(&[unrelated.clone(), TileOp::Inert, unrelated.clone(), full.clone()], &rt));
        // Off: the same draw planned as `Draw` (no writes) still stops it.
        assert!(!overwritten_after(&[TileOp::Draw { attachments: vec![other], writes: false }, full.clone()], &rt));
        // A sampling draw, with or without writes, stops it.
        assert!(!overwritten_after(&[TileOp::Draw { attachments: vec![other], writes: true }, unrelated.clone(), full.clone()], &rt));
        // Binding the plane, or a view or wrapper that may share it, loads it.
        let view = Plane { texture: 0x9999, ..rt };
        let wrapper = Plane { resource: 99, ..rt };
        for attachments in [vec![rt], vec![other, rt], vec![view], vec![wrapper]] {
            assert!(!overwritten_after(&[TileOp::AttachmentDraw { attachments }, full.clone()], &rt));
        }
        // Another mip of the same texture is another subresource.
        assert!(overwritten_after(&[TileOp::AttachmentDraw { attachments: vec![plane(7, 1, 0, 0)] }, full.clone()], &rt));
        // A partial clear, another op or the end of the submission still stop it.
        assert!(!overwritten_after(&[unrelated.clone(), TileOp::Clear { cleared: Vec::new(), kept: vec![rt] }, full.clone()], &rt));
        assert!(!overwritten_after(&[unrelated.clone(), TileOp::Other, full.clone()], &rt));
        assert!(!overwritten_after(&[unrelated.clone()], &rt));
        // A discard after it still reaches back.
        assert!(overwritten_after(&[unrelated.clone(), discard(7, None)], &rt));
        // Loads: it neither defines nor reads the plane.
        assert!(discarded_before(&[discard(7, None), unrelated.clone()], &rt));
        assert!(!discarded_before(&[discard(7, None), TileOp::AttachmentDraw { attachments: vec![rt] }], &rt));
    }

    #[test]
    fn a_merged_pass_loads_once_and_stores_once_without_losing_writes() {
        let rt = plane(7, 0, 0, 0);
        let draw = TileOp::Draw { attachments: vec![rt], writes: false };
        // Split at a barrier, the first pass must store and the second load:
        // the second pass's draw reads and writes the plane after the first.
        assert!(!overwritten_after(&[TileOp::Other, draw.clone()], &rt));
        assert!(!discarded_before(&[draw.clone(), TileOp::Other], &rt));
        // Merged, the inner store and load are gone. The pass still loads what
        // came before it and stores for a later reader...
        assert!(!discarded_before(&[draw.clone()], &rt));
        assert!(!overwritten_after(&[TileOp::Other], &rt));
        assert!(!overwritten_after(&[draw.clone()], &rt));
        // ...and its store becomes DontCare only when a later full clear or
        // discard overwrites the plane before anything reads it.
        assert!(overwritten_after(&[TileOp::Inert, TileOp::Clear { cleared: vec![rt], kept: Vec::new() }], &rt));
        assert!(overwritten_after(&[TileOp::Discard(DiscardScope { texture: rt.texture, resource: rt.resource, sub: None })], &rt));
        assert!(!overwritten_after(&[draw, TileOp::Clear { cleared: vec![rt], kept: Vec::new() }], &rt));
    }

    #[test]
    fn dependent_blits_never_move_ahead_of_a_pass() {
        // Texture blits on an attachment, guest buffer work and any other
        // work stay; a texture blit off the attachments moves.
        assert!(!blit_crosses_pass(PassBlit::Texture { touches: true }));
        assert!(!blit_crosses_pass(PassBlit::GuestBuffer));
        assert!(!blit_crosses_pass(PassBlit::Other));
        assert!(blit_crosses_pass(PassBlit::Texture { touches: false }));

        // [pass 0, texture blit 1, pass 2]: the blit moves ahead and the passes meet.
        let kind = |i: usize| if i == 1 { PassBlit::Texture { touches: false } } else { PassBlit::Other };
        let draw = |i: usize| i != 1;
        let mut moved = [0, 1, 2];
        hoist_windows(&mut moved, draw, |a, b| draw(a) && draw(b), |_, x| blit_crosses_pass(kind(x)));
        assert_eq!(moved, [1, 0, 2]);
        // [pass 0, texture blit 1, other 2, pass 3]: the dispatch keeps both passes apart.
        let kind = |i: usize| [PassBlit::Other, PassBlit::Texture { touches: false }, PassBlit::Other, PassBlit::Other][i];
        let draw = |i: usize| i == 0 || i == 3;
        let mut blocked = [0, 1, 2, 3];
        hoist_windows(&mut blocked, draw, |a, b| draw(a) && draw(b), |_, x| blit_crosses_pass(kind(x)));
        assert_eq!(blocked, [0, 1, 2, 3]);
    }

    #[test]
    fn guest_buffer_writes_and_copies_never_move_ahead_of_a_pass() {
        // [draw A, WriteBuffer or CopyBuffer, draw B]: the CPU may read
        // either as A done (a bottom-of-pipe write, a polled CopyMemory), so
        // it stays after A and the passes stay apart.
        let kind = |i: usize| if i == 1 { PassBlit::GuestBuffer } else { PassBlit::Other };
        let draw = |i: usize| i != 1;
        let mut order = [0, 1, 2];
        hoist_windows(&mut order, draw, |a, b| draw(a) && draw(b), |_, x| blit_crosses_pass(kind(x)));
        assert_eq!(order, [0, 1, 2]);
    }

    #[test]
    fn lever_switches_are_on_unless_zero() {
        assert!(lever_on(None));
        assert!(lever_on(Some("1")));
        assert!(lever_on(Some("")));
        assert!(!lever_on(Some("0")));
        assert!(!lever_on(Some(" 0 ")));
    }

    #[test]
    fn a_depthless_twin_of_other_geometry_never_stands_in() {
        let rects = DrawAbi {
            mesh: false,
            geometry: Some([64, 2, 0]),
            triangle_list_only: false,
            needs_draw_params: true,
            mesh_tg: [32, 1, 1],
            vertex_slots: 0b11,
        };
        assert!(depthless_twin_fits(rects, rects, true, (0, 0)));
        // A rectangle pipeline whose twin fell back to triangles, or the other way.
        let triangles = DrawAbi { geometry: None, mesh_tg: [0; 3], ..rects };
        assert!(!depthless_twin_fits(rects, triangles, true, (0, 0)));
        assert!(!depthless_twin_fits(triangles, rects, true, (0, 0)));
        // Other geometry sizes, stage kind, slots, bindings, or formats left in.
        for twin in [
            DrawAbi { geometry: Some([48, 2, 0]), ..rects },
            DrawAbi { mesh: true, ..rects },
            DrawAbi { triangle_list_only: true, ..rects },
            DrawAbi { needs_draw_params: false, ..rects },
            DrawAbi { mesh_tg: [64, 1, 1], ..rects },
            DrawAbi { vertex_slots: 0b1, ..rects },
        ] {
            assert!(!depthless_twin_fits(rects, twin, true, (0, 0)), "{twin:?}");
        }
        assert!(!depthless_twin_fits(rects, rects, false, (0, 0)));
        assert!(!depthless_twin_fits(rects, rects, true, (252, 0)));
        assert!(!depthless_twin_fits(rects, rects, true, (0, 253)));
    }

    #[test]
    fn an_unused_depth_attachment_drops_only_when_no_draw_or_clear_touches_it() {
        let free = DepthUse { twin: true, ..DepthUse::default() };
        assert!(omit_depth_attachment(true, true, false, [free, free]));
        // The switch, a pass without colors, an empty pass, a folded clear.
        assert!(!omit_depth_attachment(false, true, false, [free]));
        assert!(!omit_depth_attachment(true, false, false, [free]));
        assert!(!omit_depth_attachment(true, true, false, std::iter::empty()));
        assert!(!omit_depth_attachment(true, true, true, [free]));
        // Any draw that tests or writes depth, or tests or writes stencil, keeps it.
        for used in [
            DepthUse { test: true, ..free },
            DepthUse { write: true, ..free },
            DepthUse { stencil: true, ..free },
        ] {
            assert!(!used.untouched());
            assert!(!omit_depth_attachment(true, true, false, [free, used]));
            assert!(!omit_depth_attachment(true, true, false, [used, free]));
        }
        // A draw whose depthless pipeline is not built yet keeps it too.
        let pending = DepthUse { twin: false, ..free };
        assert!(pending.untouched());
        assert!(!omit_depth_attachment(true, true, false, [free, pending]));
    }

    /// `trim_color_mask`, one case per bug of Loopy's `TrimColor.tla`.
    #[test]
    fn unwritten_colors_trim_only_as_a_whole_with_twins_and_an_attachment_left() {
        let ready = |_| true;
        // Slots 0 and 2 bound, the draws write slot 0: slot 2 goes.
        assert_eq!(trim_color_mask(true, 0b101, 0b001, 0, false, ready), 0b100);
        // Every unwritten slot goes together.
        assert_eq!(trim_color_mask(true, 0b1111, 0b0010, 0, false, ready), 0b1101);
        // The switch.
        assert_eq!(trim_color_mask(false, 0b101, 0b001, 0, false, ready), 0);
        // FoldedClear: a slot with a folded clear stays (its store keeps the clear).
        assert_eq!(trim_color_mask(true, 0b101, 0b001, 0b100, false, ready), 0);
        assert_eq!(trim_color_mask(true, 0b111, 0b001, 0b100, false, ready), 0b010);
        // WrittenSlot: a slot a draw writes stays.
        assert_eq!(trim_color_mask(true, 0b11, 0b11, 0, true, ready), 0);
        // WrittenFirstDraw: `written` is the union over the draws (a write in the
        // second draw only keeps the slot).
        let written = [0b001u8, 0b100].into_iter().fold(0, |all, draw| all | draw);
        assert_eq!(trim_color_mask(true, 0b101, written, 0, false, ready), 0);
        // LastAttachment: one color, no depth, no write: the pass keeps it.
        assert_eq!(trim_color_mask(true, 0b1, 0, 0, false, ready), 0);
        // With depth left, every color may go.
        assert_eq!(trim_color_mask(true, 0b1, 0, 0, true, ready), 0b1);
        // DepthBeforeOmit: one color and depth that `omit_depth_attachment` dropped
        // (`has_depth` = depth && !omit_depth = false): the color stays.
        let (depth, omit_depth) = (true, true);
        assert_eq!(trim_color_mask(true, 0b1, 0, 0, depth && !omit_depth, ready), 0);
        // NoTwin / ReadyFirstDraw: a draw without its twin keeps the whole pass,
        // and the twins asked for are those of the whole mask.
        let mut asked = Vec::new();
        assert_eq!(trim_color_mask(true, 0b101, 0b001, 0, false, |mask| { asked.push(mask); false }), 0);
        assert_eq!(asked, [0b100]);
        let draws_ready = [true, false];
        assert_eq!(trim_color_mask(true, 0b101, 0b001, 0, false, |_| draws_ready.iter().all(|&ready| ready)), 0);
        // Nothing to trim asks for no twin.
        assert_eq!(trim_color_mask(true, 0b1, 0b1, 0, true, |_| panic!("no twin to ask for")), 0);
        assert_eq!(trim_color_mask(true, 0b1, 0, 0, false, |_| panic!("no twin to ask for")), 0);
    }

    #[test]
    fn a_trimmed_twin_fits_only_for_the_formats_asked() {
        let abi = DrawAbi { mesh: false, geometry: None, triangle_list_only: false, needs_draw_params: true, mesh_tg: [0; 3], vertex_slots: 0b11 };
        let colors = [70, 115, 80, 0, 0, 0, 0, 0];
        let want = TrimKey::of(colors, 0b100, 252, 0);
        assert_eq!(want.colors, [70, 115, 0, 0, 0, 0, 0, 0]);
        assert!(trimmed_twin_fits(abi, abi, true, want, want));
        // ForeignTwin: the same mask built for other formats of a bound color.
        let foreign = TrimKey::of([71, 115, 80, 0, 0, 0, 0, 0], 0b100, 252, 0);
        assert!(!trimmed_twin_fits(abi, abi, true, want, foreign));
        // Another mask, the depth or stencil format, bindings or encoding.
        assert!(!trimmed_twin_fits(abi, abi, true, want, TrimKey::of(colors, 0b010, 252, 0)));
        assert!(!trimmed_twin_fits(abi, abi, true, want, TrimKey::of(colors, 0b100, 0, 0)));
        assert!(!trimmed_twin_fits(abi, abi, true, want, TrimKey::of(colors, 0b100, 252, 253)));
        assert!(!trimmed_twin_fits(abi, abi, false, want, want));
        assert!(!trimmed_twin_fits(abi, DrawAbi { vertex_slots: 0b1, ..abi }, true, want, want));
    }

    #[test]
    fn read_only_draws_join_with_both_external_epoch_boundaries() {
        let order = [0, 1, 2, 3, 4, 5, 6, 7];
        let read_only = |a, b, _: &()| [1, 3, 5].contains(&a) && [1, 3, 5].contains(&b);
        let mut runs = Vec::new();
        let mut unfollowed = Vec::new();
        let planned = enclose_readonly_draws(&order, |i| i == 2 || i == 4, read_only, |_, _| {}, |_, _| true,
            |head, barriers, draws, _| runs.push((head, barriers, draws)), |head| unfollowed.push(head)).unwrap();
        assert_eq!(planned, [0, 4, 1, 3, 5, 4, 6, 7]);
        assert_eq!(runs, [(1, 2, 3)]);
        assert!(unfollowed.is_empty());
        assert!(enclose_readonly_draws(&order, |i| i == 2, |a, b, _: &()| a == 1 && b == 1, |_, _| {}, |_, _| true, |_, _, _, _| {}, |_| {}).is_none());
        // A barrier the run may not cross ends it there.
        let planned = enclose_readonly_draws(&order, |i| i == 2 || i == 4, read_only, |_, _| {}, |_, barrier| barrier != 4, |_, _, _, _| {}, |_| {}).unwrap();
        assert_eq!(planned, [0, 2, 1, 3, 2, 4, 5, 6, 7]);
        // A head before trailing barriers, or last, reaches the end with no
        // run: unfollowed. One stopped by another op is not.
        for (order, heads) in [(&[0, 1, 2][..], vec![1]), (&[0, 1][..], vec![1]), (&[1, 2, 6][..], vec![])] {
            let mut unfollowed = Vec::new();
            assert!(enclose_readonly_draws(order, |i| i == 2, read_only, |_, _| {}, |_, _| true, |_, _, _, _| {},
                |head| unfollowed.push(head)).is_none());
            assert_eq!(unfollowed, heads, "{order:?}");
        }
    }

    #[test]
    fn coalesced_dispatches_keep_title_and_translation_dependencies() {
        use DispatchGrid::{Barrier as B, Direct as D, Indirect as I};
        use ComputeStep::{Barrier, Dispatch, Translate};
        let ops = [D, B, B, D, DispatchGrid::SkinFill(19), I, D];
        // Title barriers alone: the plan of dd209833.
        assert_eq!(compute_pass_plan(&ops, true),
            [Dispatch(0), Barrier, Dispatch(1), ComputeStep::SkinFill(19), Barrier, Translate(2), Barrier, Dispatch(2), Dispatch(3)]);
        // Concurrent title compute also fences the skin fill from the dispatch before it.
        assert_eq!(concurrent_cs_plan(&ops),
            [Dispatch(0), Barrier, Dispatch(1), Barrier, ComputeStep::SkinFill(19), Barrier, Translate(2), Barrier, Dispatch(2), Dispatch(3)]);
    }

    #[test]
    fn indirect_dispatch_and_mesh_plan_the_full_strided_window() {
        let dispatch = IndirectPlan::new(2, 16, 100).unwrap();
        let mesh = IndirectPlan::new(10, 16, 100).unwrap();
        assert_eq!(dispatch.command, IndirectCommand::Dispatch);
        assert_eq!(mesh.command, IndirectCommand::Mesh);
        assert_eq!(dispatch.bytes, 1596);
        assert_eq!(mesh.bytes, 1596);
        assert_eq!(mesh.max_count, 100);
        assert_eq!(dispatch.stride, 16);
        assert_eq!(IndirectPlan::new(10, 12, 0).unwrap().bytes, 0);
        assert!(IndirectPlan::new(2, 8, 1).is_none());
        assert!(IndirectPlan::new(10, 13, 1).is_none());
        assert!(IndirectPlan::new(9, 12, 1).is_none());
    }

    #[test]
    fn a_frame_that_outgrows_its_staging_slot_grows_the_ring_once() {
        const MIN: usize = 1 << 16;
        const MAX: usize = 1 << 20;
        // The first submission makes the ring at its smallest.
        assert_eq!(staging(0, 0, 0, MIN, MAX), Staging::Fits);
        assert_eq!(staging(0, 0, 100, MIN, MAX), Staging::Grow(MIN));
        assert_eq!(staging(MIN, 60_000, 5_000, MIN, MAX), Staging::Fits);
        // ~3,000 draws of ~30 table entries each outgrow 65,536 entries:
        // the slot grows to twice the frame instead of waiting for the GPU
        // on every further overflow of the frame.
        let grown = match staging(MIN, 65_000, 1_000, MIN, MAX) {
            Staging::Grow(n) => n,
            other => panic!("{other:?}"),
        };
        assert_eq!(grown, 1 << 18);
        let mut used = 66_000;
        for _ in 0..60 {
            assert_eq!(staging(grown, used, 1_500, MIN, MAX), Staging::Fits);
            used += 1_500;
        }
    }

    #[test]
    fn a_staging_ring_at_its_limit_waits_and_one_huge_submission_still_fits() {
        const MIN: usize = 4 << 20;
        const MAX: usize = 32 << 20;
        assert_eq!(staging(MAX, MAX - 10, 100, MIN, MAX), Staging::Wait);
        assert_eq!(staging(16 << 20, 15 << 20, 2 << 20, MIN, MAX), Staging::Grow(MAX));
        // One submission larger than the limit gets a slot of its own size.
        assert_eq!(staging(MAX, 0, 40 << 20, MIN, MAX), Staging::Grow(40 << 20));
        assert_eq!(staging(40 << 20, 1, 40 << 20, MIN, MAX), Staging::Wait);
    }

    fn plane(resource: usize, level: u16, slice: u16, plane: u8) -> Plane {
        Plane { texture: resource as u64 + 0x1000, resource, level, slice, plane }
    }

    fn discard(resource: usize, sub: Option<(u16, u16)>) -> TileOp {
        TileOp::Discard(DiscardScope { texture: resource as u64 + 0x1000, resource, sub })
    }

    fn draw(attachments: &[Plane], writes: bool) -> TileOp {
        TileOp::Draw { attachments: attachments.to_vec(), writes }
    }

    fn clear(cleared: &[Plane], kept: &[Plane]) -> TileOp {
        TileOp::Clear { cleared: cleared.to_vec(), kept: kept.to_vec() }
    }

    /// Whether op `at` of `ops` may skip loading `plane`.
    fn load_skips(ops: &[TileOp], at: usize, plane: &Plane) -> bool {
        discarded_before(&ops[..at], plane)
    }

    /// Whether a pass ending before op `from` of `ops` may skip storing `plane`.
    fn store_skips(ops: &[TileOp], from: usize, plane: &Plane) -> bool {
        overwritten_after(ops.get(from..).unwrap_or_default(), plane)
    }

    #[test]
    fn a_discarded_attachment_skips_its_load() {
        let (color, other) = (plane(1, 0, 0, 0), plane(2, 0, 0, 0));
        // Whole resource, then the exact subresource.
        let ops = [discard(1, None), draw(&[color], false)];
        assert!(load_skips(&ops, 1, &color));
        let ops = [discard(1, Some((0, 0))), draw(&[color], false)];
        assert!(load_skips(&ops, 1, &color));
        // Other discards, clears and draws into other targets in between
        // that write no memory, and an inert op, keep it undefined.
        let ops = [
            discard(1, None), discard(3, None), clear(&[other], &[]), draw(&[other], false), TileOp::Inert,
            draw(&[color], false),
        ];
        assert!(load_skips(&ops, 5, &color));
        // Both planes of a discarded depth-stencil subresource.
        let (depth, stencil) = (plane(4, 0, 2, 0), plane(4, 0, 2, 1));
        let ops = [discard(4, Some((0, 2))), clear(&[depth], &[stencil])];
        assert!(load_skips(&ops, 1, &stencil));
    }

    #[test]
    fn a_load_is_kept_unless_the_discard_provably_reaches_it() {
        let (color, other) = (plane(1, 0, 0, 0), plane(2, 0, 0, 0));
        // Nothing discarded, or only another subresource or texture.
        assert!(!load_skips(&[draw(&[color], false)], 0, &color));
        assert!(!load_skips(&[discard(1, Some((1, 0))), draw(&[color], false)], 1, &color));
        assert!(!load_skips(&[discard(1, Some((0, 1))), draw(&[color], false)], 1, &color));
        assert!(!load_skips(&[discard(2, None), draw(&[color], false)], 1, &color));
        let alias = TileOp::Discard(DiscardScope { texture: 0x9999, resource: 1, sub: None });
        assert!(!load_skips(&[alias, draw(&[color], false)], 1, &color));
        // Anything that may write it in between: a dispatch or copy, a draw
        // writing memory, a partial clear, an earlier pass rendering it.
        for between in [
            TileOp::Other, draw(&[other], true), clear(&[], &[color]), draw(&[color], false), clear(&[color], &[]),
        ] {
            let ops = [discard(1, None), between, draw(&[color], false)];
            assert!(!load_skips(&ops, 2, &color));
        }
        // The first pass after the discard is the only one that skips.
        let ops = [discard(1, None), draw(&[color], false), draw(&[color], false)];
        assert!(load_skips(&ops, 1, &color));
        assert!(!load_skips(&ops, 2, &color));
    }

    #[test]
    fn a_store_overwritten_by_the_next_full_clear_or_discard_is_dropped() {
        let (color, other) = (plane(1, 0, 0, 0), plane(2, 0, 0, 0));
        let pass = draw(&[color], false);
        assert!(store_skips(&[pass.clone(), clear(&[color], &[])], 1, &color));
        assert!(store_skips(&[pass.clone(), discard(1, None)], 1, &color));
        assert!(store_skips(&[pass.clone(), discard(1, Some((0, 0)))], 1, &color));
        // Clears and discards of other subresources run no shaders.
        let ops = [pass.clone(), clear(&[other], &[]), discard(2, None), TileOp::Inert, clear(&[color], &[])];
        assert!(store_skips(&ops, 1, &color));
        // A depth-only clear overwrites the depth plane, not the stencil.
        let (depth, stencil) = (plane(3, 0, 0, 0), plane(3, 0, 0, 1));
        let ops = [draw(&[depth, stencil], false), clear(&[depth], &[stencil])];
        assert!(store_skips(&ops, 1, &depth));
        assert!(!store_skips(&ops, 1, &stencil));
    }

    #[test]
    fn a_store_is_kept_whenever_anything_might_read_it_first() {
        let (color, other) = (plane(1, 0, 0, 0), plane(2, 0, 0, 0));
        let pass = draw(&[color], false);
        // The submission ends: the next one, a present or a readback may read it.
        assert!(!store_skips(&[pass.clone()], 1, &color));
        assert!(!store_skips(&[pass.clone(), clear(&[other], &[])], 1, &color));
        // Any draw may sample it, even into other targets and writing nothing;
        // a dispatch, copy or resolve may read it; a partial clear keeps it.
        for between in [draw(&[other], false), draw(&[color], false), TileOp::Other, clear(&[], &[color])] {
            assert!(!store_skips(&[pass.clone(), between, clear(&[color], &[])], 1, &color));
        }
        // Clears or discards of another mip, slice, plane or texture.
        for other in [
            clear(&[plane(1, 1, 0, 0)], &[]), clear(&[plane(1, 0, 1, 0)], &[]), clear(&[plane(1, 0, 0, 1)], &[]),
            discard(1, Some((1, 0))), discard(2, None),
            TileOp::Discard(DiscardScope { texture: 0x9999, resource: 1, sub: None }),
        ] {
            assert!(!store_skips(&[pass.clone(), other], 1, &color));
        }
        // A pass folded with a later op looks after its last op.
        let (depth, stencil) = (plane(3, 0, 0, 0), plane(3, 0, 0, 1));
        let ops = [clear(&[color], &[]), clear(&[depth, stencil], &[])];
        assert!(!store_skips(&ops, 2, &depth));
        assert!(!store_skips(&ops, 9, &depth));
    }

    #[test]
    fn a_resolve_of_the_pass_source_runs_in_its_store() {
        let msaa = Plane { texture: 0x10, resource: 1, level: 0, slice: 3, plane: 0 };
        let other = Plane { texture: 0x20, resource: 2, level: 0, slice: 0, plane: 0 };
        let fit = ResolveFit { src: (0x10, 3), dst: 0x30, whole: true, unread: true };
        assert_eq!(inline_resolve_slot(&[Some(other), None, Some(msaa)], Some(0x40), &fit, false), Some(2));
        assert_eq!(inline_resolve_slot(&[Some(msaa)], None, &fit, false), Some(0));
    }

    #[test]
    fn a_resolve_stays_a_pass_of_its_own_unless_provably_equivalent() {
        let msaa = Plane { texture: 0x10, resource: 1, level: 0, slice: 0, plane: 0 };
        let fit = ResolveFit { src: (0x10, 0), dst: 0x30, whole: true, unread: true };
        let colors = [Some(msaa)];
        // Not whole (crop, format view, compute path), or the destination
        // may be read by the pass, or the draws write memory.
        assert_eq!(inline_resolve_slot(&colors, None, &ResolveFit { whole: false, ..fit }, false), None);
        assert_eq!(inline_resolve_slot(&colors, None, &ResolveFit { unread: false, ..fit }, false), None);
        assert_eq!(inline_resolve_slot(&colors, None, &fit, true), None);
        // The pass binds the destination, or does not render the source.
        let dst = Plane { texture: 0x30, ..msaa };
        assert_eq!(inline_resolve_slot(&[Some(msaa), Some(dst)], None, &fit, false), None);
        assert_eq!(inline_resolve_slot(&colors, Some(0x30), &fit, false), None);
        assert_eq!(inline_resolve_slot(&[Some(Plane { texture: 0x11, ..msaa })], None, &fit, false), None);
        assert_eq!(inline_resolve_slot(&[None], None, &fit, false), None);
        // Another slice of the source, or the source bound twice.
        assert_eq!(inline_resolve_slot(&[Some(Plane { slice: 1, ..msaa })], None, &fit, false), None);
        assert_eq!(inline_resolve_slot(&[Some(Plane { level: 1, ..msaa })], None, &fit, false), None);
        assert_eq!(inline_resolve_slot(&[Some(msaa), Some(Plane { slice: 1, ..msaa })], None, &fit, false), None);
        // A resolve onto its own source.
        assert_eq!(inline_resolve_slot(&colors, None, &ResolveFit { dst: 0x10, ..fit }, false), None);
    }

    #[test]
    fn an_inlined_resolve_drops_the_multisampled_store_only_when_it_is_overwritten() {
        let msaa = plane(1, 0, 0, 0);
        // draw, hint, resolve, then the source is cleared for the next frame.
        let ops = [draw(&[msaa], false), TileOp::Inert, TileOp::Other, clear(&[msaa], &[])];
        assert!(store_skips(&ops, 3, &msaa));
        // Read again (e.g. a second resolve or a sample) before the clear.
        let ops = [draw(&[msaa], false), TileOp::Inert, TileOp::Other, draw(&[plane(2, 0, 0, 0)], false), clear(&[msaa], &[])];
        assert!(!store_skips(&ops, 3, &msaa));
        assert!(!store_skips(&ops[..3], 3, &msaa));
    }

    #[test]
    fn a_resolve_destination_in_resolve_dest_is_out_of_the_draws_reach() {
        const RT: u32 = 0x4;
        const SRV: u32 = 0x80 | 0x40;
        const RESOLVE_DEST: u32 = 0x1000;
        const COPY_SOURCE: u32 = 0x800;
        let at = |at, states| LoggedBarrier { at, resource: 7, states };
        // No barrier on it in the draws (ops 4..6): it stays where the
        // resolve needs it.
        assert!(out_of_shader_reach(&[], 4..6, 7));
        assert!(out_of_shader_reach(&[at(2, Some((SRV, RESOLVE_DEST))), LoggedBarrier { resource: 8, ..at(5, None) }], 4..6, 7));
        // Put in RESOLVE_DEST right before the draws, out of a copy after them.
        assert!(out_of_shader_reach(&[at(4, Some((SRV, RESOLVE_DEST)))], 4..6, 7));
        assert!(out_of_shader_reach(&[at(6, Some((COPY_SOURCE, RESOLVE_DEST)))], 4..6, 7));
        assert!(out_of_shader_reach(&[at(5, Some((RT, RESOLVE_DEST)))], 4..6, 7));
    }

    #[test]
    fn a_resolve_destination_the_draws_might_sample_is_in_their_reach() {
        const SRV: u32 = 0x80;
        const RESOLVE_DEST: u32 = 0x1000;
        let at = |at, states| LoggedBarrier { at, resource: 7, states };
        // The common pattern: sampled by the pass, then moved to RESOLVE_DEST.
        assert!(!out_of_shader_reach(&[at(6, Some((SRV, RESOLVE_DEST)))], 4..6, 7));
        assert!(!out_of_shader_reach(&[at(6, Some((0x8, RESOLVE_DEST)))], 4..6, 7));
        // COMMON is promoted on first use; unknown and generic read states.
        assert!(!out_of_shader_reach(&[at(6, Some((0, RESOLVE_DEST)))], 4..6, 7));
        assert!(!out_of_shader_reach(&[at(6, Some((0xac3, RESOLVE_DEST)))], 4..6, 7));
        assert!(!out_of_shader_reach(&[at(6, Some((0x4000_0000, RESOLVE_DEST)))], 4..6, 7));
        // Made readable before or during the draws, or a UAV, aliasing or
        // enhanced barrier on it.
        assert!(!out_of_shader_reach(&[at(4, Some((RESOLVE_DEST, SRV)))], 4..6, 7));
        assert!(!out_of_shader_reach(&[at(5, Some((RESOLVE_DEST, SRV)))], 4..6, 7));
        assert!(!out_of_shader_reach(&[at(5, None)], 4..6, 7));
    }

    #[test]
    fn a_load_or_store_next_to_another_view_of_the_same_memory_is_kept() {
        let color = plane(1, 0, 0, 0);
        let view = Plane { texture: 0x7777, ..color };
        let shared = Plane { resource: 9, ..color };
        for alias in [view, shared] {
            let ops = [discard(1, None), clear(&[alias], &[]), draw(&[color], false)];
            assert!(!load_skips(&ops, 2, &color));
            let ops = [discard(1, None), draw(&[alias], false), draw(&[color], false)];
            assert!(!load_skips(&ops, 2, &color));
            let ops = [draw(&[color], false), clear(&[], &[alias]), clear(&[color], &[])];
            assert!(!store_skips(&ops, 1, &color));
        }
        // Another mip of the same texture and resource is other memory.
        let ops = [discard(1, None), clear(&[plane(1, 1, 0, 0)], &[]), draw(&[color], false)];
        assert!(load_skips(&ops, 2, &color));
    }

    #[test]
    fn a_discard_too_far_back_is_not_looked_for() {
        let color = plane(1, 0, 0, 0);
        let mut ops = vec![discard(1, None)];
        ops.extend(std::iter::repeat_n(TileOp::Inert, TILE_LOOKBACK));
        assert!(!load_skips(&ops, ops.len(), &color));
        ops.pop();
        assert!(load_skips(&ops, ops.len(), &color));
    }

    #[test]
    fn indirect_windows_cannot_cross_resource_bounds() {
        assert_eq!(indirect_address(0x1000, 28, 4, 24), Some(0x1004));
        assert_eq!(indirect_address(0x1000, 28, 8, 24), None);
        assert_eq!(indirect_address(0x1000, 28, 2, 4), None);
        assert_eq!(indirect_address(0x1000, 28, 28, 4), None);
        assert_eq!(indirect_address(u64::MAX - 3, 4, 0, 4), None);
    }

    #[test]
    fn trailing_draws_skip_the_barrier_markers_after_them() {
        #[derive(PartialEq)]
        enum Op { Draw, Barrier, Other }
        let draw = |op: &Op| *op == Op::Draw;
        let barrier = |op: &Op| *op == Op::Barrier;
        // [Draw, Draw, UavBarrier] + Resolve: two unread draws, and a
        // barrier logged after the marker (at 3) is in the window.
        let ops = [Op::Other, Op::Draw, Op::Draw, Op::Barrier];
        assert_eq!(trailing_draws(&ops, draw, barrier), (2, 1..4));
        let log = [LoggedBarrier { at: 4, resource: 7, states: Some((0x80, 0x1000)) }];
        assert!(!out_of_shader_reach(&log, 1..4, 7), "a shader resource during the draws");
        let log = [LoggedBarrier { at: 4, resource: 7, states: Some((0x1000, 0x2000)) }];
        assert!(out_of_shader_reach(&log, 1..4, 7));
        assert_eq!(trailing_draws(&ops[..3], draw, barrier), (2, 1..3), "no marker");
        assert_eq!(trailing_draws(&[Op::Draw, Op::Other, Op::Barrier], draw, barrier).0, 0);
        assert_eq!(trailing_draws::<Op>(&[], draw, barrier), (0, 0..0));
    }
}

/// A negative lookup is reusable only for the identical request while
/// the registry has exactly the version that refused it. Partial windows may
/// still be mappable; budget and contention failures never enter this cache.
#[derive(Default)]
pub(crate) struct GuestHoles {
    entries: [(u64, u64, u64); 8],
    next: usize,
}

impl GuestHoles {
    pub(crate) fn contains(&self, at: u64, len: u64, generation: u64) -> bool {
        len != 0 && self.entries.contains(&(at, len, generation))
    }

    pub(crate) fn record(&mut self, at: u64, len: u64, before: u64, after: u64) {
        if before != after || len == 0 { return; }
        self.entries[self.next] = (at, len, before);
        self.next = (self.next + 1) % self.entries.len();
    }
}

#[cfg(test)]
#[test]
fn only_the_same_hole_in_a_stable_registry_can_skip_resolution() {
    let mut holes = GuestHoles::default();
    holes.record(72, 128, 1, 2);
    assert!(!holes.contains(72, 128, 2));
    holes.record(72, 128, 2, 2);
    assert!(holes.contains(72, 128, 2));
    assert!(!holes.contains(72, 64, 2));
    assert!(!holes.contains(73, 128, 2));
    assert!(!holes.contains(72, 128, 3));
    for i in 0..8 { holes.record(i, 1, 3, 3); }
    assert!(!holes.contains(72, 128, 2));
}

/// References to each Metal texture or view ID. The caller holds the same
/// heap lock for replacing the entry and updating its references
/// (`VICTORY_METAL_TEX_INDEX_LEAN`: [`super::metal_tex_index`]).
pub(super) type ViewReferences<T> = super::metal_tex_index::RefIndex<T>;

#[cfg(test)]
#[test]
fn view_references_match_an_exhaustive_scan_after_every_overwrite() {
    let mut index = ViewReferences::default();
    let mut heap = [None; 40];
    // Include duplicated views, ordinary cells, extra twin destinations,
    // replacements with a different ID, and evictions to a null entry.
    for i in 0..500 {
        let cell = (17 * i) % heap.len();
        let new = (i % 4 != 0).then_some((i % 13) as u64 + 1);
        index.replace(cell, heap[cell], new);
        heap[cell] = new;
        for id in 1..=13 {
            let mut named: Vec<_> = index.cells(id).collect();
            named.sort_unstable();
            assert!(named.into_iter().eq((0..heap.len()).filter(|&slot| heap[slot] == Some(id))));
        }
    }
    for (cell, old) in heap.into_iter().enumerate() { index.replace(cell, old, None); }
    assert!(index.is_empty());
}

/// Bindless heaps may name every slot. Retrying every budget denial on every
/// command list is quadratic in lists and denied slots. Real evictions and
/// lock contention still retry immediately. Explicit bindings always resolve
/// on demand, even in the same frame.
#[derive(Default)]
pub(super) struct RetrySlots {
    ready: std::collections::HashMap<u32, [u32; 2]>,
    denied: std::collections::HashMap<u32, [u32; 2]>,
    last: Option<RetryBudget>,
}

#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) struct RetryBudget {
    pub(super) frame: u64,
    pub(super) released: u64,
    pub(super) limit: u64,
    pub(super) wrapped: u64,
    pub(super) breaker: bool,
}

impl RetrySlots {
    pub(super) fn is_empty(&self) -> bool {
        self.ready.is_empty() && self.denied.is_empty()
    }

    pub(super) fn contains(&self, slot: u32) -> bool {
        (!self.ready.is_empty() && self.ready.contains_key(&slot))
            || (!self.denied.is_empty() && self.denied.contains_key(&slot))
    }

    pub(super) fn get(&self, slot: u32) -> Option<([u32; 2], bool)> {
        if let Some(&key) = self.ready.get(&slot) {
            Some((key, false))
        } else {
            self.denied.get(&slot).map(|&key| (key, true))
        }
    }

    pub(super) fn insert(&mut self, slot: u32, key: [u32; 2]) {
        self.denied.remove(&slot);
        self.ready.insert(slot, key);
    }

    pub(super) fn retry(&mut self, slot: u32, key: [u32; 2], denied: bool) {
        if denied {
            self.ready.remove(&slot);
            self.denied.insert(slot, key);
        } else {
            self.insert(slot, key);
        }
    }

    pub(super) fn remove(&mut self, slot: &u32) {
        self.ready.remove(slot);
        self.denied.remove(slot);
    }

    pub(super) fn take(&mut self, slots: Option<&std::collections::HashSet<u32>>, budget: RetryBudget) -> Vec<(u32, [u32; 2])> {
        if self.last.replace(budget) != Some(budget) {
            self.ready.extend(self.denied.drain());
        }
        if self.ready.is_empty() { return Vec::new(); }
        match slots {
            None => self.ready.drain().collect(),
            Some(slots) if slots.len() < self.ready.len() => slots.iter()
                .filter_map(|slot| self.ready.remove_entry(slot)).collect(),
            Some(slots) => self.ready.extract_if(|slot, _| slots.contains(slot)).collect(),
        }
    }
}

#[cfg(test)]
#[test]
fn bindless_boundaries_retry_denials_once_until_admission_changes() {
    let mut retries = RetrySlots::default();
    let budget = RetryBudget { frame: 8417, released: 2, limit: 9, wrapped: 4, breaker: false };
    retries.take(None, budget);
    for slot in 0..8192 { retries.retry(slot, [slot, 1], true); }
    for _ in 0..200 { assert!(retries.take(None, budget).is_empty()); }
    retries.insert(9, [9, 2]);
    assert_eq!(retries.take(None, budget), [(9, [9, 2])]);
    let recovered = RetryBudget { released: 3, ..budget };
    assert_eq!(retries.take(Some(&[4].into()), recovered), [(4, [4, 1])]);
    assert_eq!(retries.take(None, recovered).len(), 8190);
}

/// A recorded descriptor use, resolved with the title's current record at
/// submission. Twin slots have a fixed bias allocated during recording.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct DeferredSlot {
    pub(crate) heap: usize,
    pub(crate) index: u32,
    pub(crate) handle: u64,
    pub(crate) twin: Option<u32>,
}

/// `VICTORY_METAL_DEFERRED_PLAN_FLAT=1`: deduplicate a boundary's slot
/// references with per-heap dense stamp arrays instead of hashing each one.
/// Unset (or empty) defaults on for Series S (`VICTORY_CONSOLE=series-s`)
/// without native ray tracing (`VICTORY_RT != native`); explicit `0`/`off`
/// keeps it off, and Series X or native RT keep it off by default.
pub(super) fn deferred_plan_flat_for(
    value: Option<&str>,
    console: crate::console::Console,
    rt: crate::rt::Mode,
) -> bool {
    let trimmed = value.map(str::trim).filter(|v| !v.is_empty());
    match trimmed {
        Some(v) => v == "1",
        None => super::metal_async_queue::series_default(None, console, rt),
    }
}

pub(super) fn deferred_plan_flat() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_METAL_DEFERRED_PLAN_FLAT").ok();
        deferred_plan_flat_for(raw.as_deref(), crate::console::current(), crate::rt::mode())
    })
}

/// Slots at or past this index go to the hashed overflow, so a stray index
/// can never grow a dense table past 8 MiB.
const FLAT_SLOT_CAP: u32 = 1 << 20;
/// Dense tables kept at once; a further heap goes to the overflow until a
/// table goes a boundary without use.
const FLAT_HEAPS: usize = 8;

/// One heap's dense table: `slots[at] = [generation, write position]`.
struct FlatHeap {
    heap: usize,
    /// The last generation that touched this table.
    used: u32,
    slots: Vec<[u32; 2]>,
}

/// The flat destination index of `BoundarySlots`. A slot is present this
/// boundary when its stamp equals `generation`; nothing is cleared between
/// boundaries except the overflow map. Within one boundary a `(heap, at)`
/// always resolves to the same place: tables used in it are never reassigned.
#[derive(Default)]
struct FlatSeen {
    heaps: Vec<FlatHeap>,
    last: usize,
    generation: u32,
    overflow: crate::fx::Map<(usize, u32), usize>,
}

impl FlatSeen {
    fn begin(&mut self) {
        self.overflow.clear();
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            for table in &mut self.heaps {
                table.slots.fill([0; 2]);
                table.used = 0;
            }
            self.generation = 1;
        }
    }

    fn find(&self, heap: usize) -> Option<usize> {
        if self.heaps.get(self.last).is_some_and(|table| table.heap == heap) { return Some(self.last); }
        self.heaps.iter().position(|table| table.heap == heap)
    }

    /// A table for `heap`, taking a free one or one not used this boundary
    /// (its stamps are all older than `generation`, so none reads as present).
    fn table(&mut self, heap: usize) -> Option<usize> {
        let at = match self.find(heap) {
            Some(at) => at,
            None if self.heaps.len() < FLAT_HEAPS => {
                self.heaps.push(FlatHeap { heap, used: 0, slots: Vec::new() });
                self.heaps.len() - 1
            }
            None => {
                let at = self.heaps.iter().position(|table| table.used != self.generation)?;
                self.heaps[at].heap = heap;
                at
            }
        };
        self.last = at;
        Some(at)
    }

    /// The write position of `(heap, at)` this boundary, claiming `next` if new.
    fn claim(&mut self, heap: usize, at: u32, next: usize) -> usize {
        let table = if at < FLAT_SLOT_CAP { self.table(heap) } else { None };
        let Some(table) = table else { return *self.overflow.entry((heap, at)).or_insert(next); };
        let generation = self.generation;
        let table = &mut self.heaps[table];
        table.used = generation;
        let index = at as usize;
        if index >= table.slots.len() {
            // index < FLAT_SLOT_CAP, so the rounded length stays ≤ the cap and > index.
            table.slots.resize((index + 1).next_power_of_two(), [0; 2]);
        }
        let cell = &mut table.slots[index];
        if cell[0] == generation { return cell[1] as usize; }
        match u32::try_from(next) {
            Ok(position) => {
                *cell = [generation, position];
                next
            }
            // A position past u32 cannot be stamped; positions only grow, so
            // every later claim of this destination also lands here.
            Err(_) => *self.overflow.entry((heap, at)).or_insert(next),
        }
    }

    fn position(&self, heap: usize, at: u32) -> Option<usize> {
        if at < FLAT_SLOT_CAP && let Some(table) = self.find(heap) {
            let cell = self.heaps[table].slots.get(at as usize).filter(|cell| cell[0] == self.generation);
            if let Some(cell) = cell { return Some(cell[1] as usize); }
            // A dense miss is final unless a position past u32 went to the overflow.
            if self.overflow.is_empty() { return None; }
        }
        self.overflow.get(&(heap, at)).copied()
    }
}

/// One write per physical destination. Keep the last source handle when
/// two records occupy different offsets of the same title descriptor.
#[derive(Default)]
pub(super) struct BoundarySlots {
    pub(super) writes: Vec<DeferredSlot>,
    /// The hashed index; empty after a flat or epoch fill (`flat_filled` / `epoch_filled`).
    pub(super) destinations: crate::fx::Map<(usize, u32), usize>,
    flat: FlatSeen,
    flat_filled: bool,
    epoch: super::metal_plan_pso_depth_fast::EpochSlotTable,
    epoch_filled: bool,
}

impl BoundarySlots {
    fn fill_with(&mut self, slots: impl IntoIterator<Item = DeferredSlot>, flat: bool) {
        self.destinations.clear();
        self.writes.clear();
        self.flat_filled = flat;
        self.epoch_filled = false;
        if flat {
            self.flat.begin();
            let mut dedup_hits = 0u64;
            for slot in slots {
                let at = slot.twin.unwrap_or(slot.index);
                let index = self.flat.claim(slot.heap, at, self.writes.len());
                if index == self.writes.len() {
                    self.writes.push(slot);
                } else {
                    self.writes[index] = slot;
                    dedup_hits += 1;
                }
            }
            if dedup_hits != 0 && super::metal_plan_pso_depth_fast::is_on() {
                super::metal_plan_pso_depth_fast::add_plan_dedup_hits(dedup_hits);
            }
            return;
        }
        for slot in slots {
            let at = slot.twin.unwrap_or(slot.index);
            let index = *self.destinations.entry((slot.heap, at)).or_insert(self.writes.len());
            if index == self.writes.len() { self.writes.push(slot); } else { self.writes[index] = slot; }
        }
    }

    pub(super) fn fill_epoch(&mut self, slots: impl IntoIterator<Item = DeferredSlot>, hint: usize) {
        self.destinations.clear();
        self.writes.clear();
        self.flat_filled = false;
        self.epoch_filled = true;
        if hint > self.writes.capacity() {
            self.writes.reserve(hint - self.writes.len());
        }
        self.epoch.begin(hint);
        let dedup_hits = self.epoch.fill_slots(
            slots.into_iter().map(|slot| (slot.heap, slot.twin.unwrap_or(slot.index), slot)),
            &mut self.writes,
        );
        super::metal_plan_pso_depth_fast::add_plan_dedup_hits(dedup_hits);
    }

    /// Reapplying the same group consecutively gives the same final source
    /// at every destination. A different group in between must still run.
    pub(super) fn fill_groups<'a>(&mut self, groups: impl IntoIterator<Item = &'a [DeferredSlot]>) {
        match super::metal_plan_pso_depth_fast::mode() {
            super::metal_plan_pso_depth_fast::Mode::Off => {
                self.fill_groups_with(groups, deferred_plan_flat());
            }
            super::metal_plan_pso_depth_fast::Mode::On => {
                if deferred_plan_flat() {
                    self.fill_groups_with(groups, true);
                } else {
                    self.fill_groups_epoch(groups);
                }
            }
            super::metal_plan_pso_depth_fast::Mode::Shadow => {
                let collected: Vec<&'a [DeferredSlot]> = groups.into_iter().collect();
                self.fill_groups_with(collected.iter().copied(), deferred_plan_flat());
                let mut shadow = BoundarySlots::default();
                shadow.fill_groups_epoch(collected.iter().copied());
                let same = self.writes == shadow.writes
                    && self.writes.iter().all(|s| {
                        let at = s.twin.unwrap_or(s.index);
                        self.position(s.heap, at) == shadow.position(s.heap, at)
                    });
                if !same {
                    super::metal_plan_pso_depth_fast::note_mismatch("deferred_plan");
                }
            }
        }
    }

    pub(super) fn fill_groups_epoch<'a>(&mut self, groups: impl IntoIterator<Item = &'a [DeferredSlot]>) {
        let iter = groups.into_iter();
        let (lower, _) = iter.size_hint();
        let mut previous = &[][..];
        self.fill_epoch(
            iter.filter(|group| {
                if group.is_empty() || *group == previous { return false; }
                previous = group;
                true
            })
            .flatten()
            .copied(),
            lower,
        );
    }

    pub(super) fn fill_groups_with<'a>(&mut self, groups: impl IntoIterator<Item = &'a [DeferredSlot]>, flat: bool) {
        let mut previous = &[][..];
        self.fill_with(groups.into_iter().filter(|group| {
            if group.is_empty() || *group == previous { return false; }
            previous = group;
            true
        }).flatten().copied(), flat);
    }

    /// The write at physical destination `at` (`twin`, else `index`) of `heap`.
    pub(super) fn position(&self, heap: usize, at: u32) -> Option<usize> {
        if self.epoch_filled {
            self.epoch.position(heap, at)
        } else if self.flat_filled {
            self.flat.position(heap, at)
        } else {
            self.destinations.get(&(heap, at)).copied()
        }
    }

    pub(super) fn contains(&self, heap: usize, at: u32) -> bool {
        self.position(heap, at).is_some()
    }

    /// Entries the destination index of the last fill holds: every write is
    /// one destination, flat, epoch or hashed.
    pub(super) fn index_len(&self) -> usize {
        if self.epoch_filled || self.flat_filled { self.writes.len() } else { self.destinations.len() }
    }

    /// Capacity of the destination index of the last fill: the dense/epoch tables
    /// plus the overflow when flat/epoch, the hashed map otherwise.
    pub(super) fn index_capacity(&self) -> usize {
        if self.epoch_filled { return self.epoch.capacity(); }
        if !self.flat_filled { return self.destinations.capacity(); }
        self.flat.heaps.iter().map(|table| table.slots.capacity()).sum::<usize>() + self.flat.overflow.capacity()
    }

    pub(super) fn ordinary(&self) -> impl Iterator<Item = &DeferredSlot> {
        self.writes.iter().filter(|slot| slot.twin.is_none())
    }
}

#[cfg(test)]
pub(super) fn unique_deferred(slots: impl IntoIterator<Item = DeferredSlot>) -> BoundarySlots {
    let mut plan = BoundarySlots::default();
    plan.fill_with(slots, false);
    plan
}

#[cfg(test)]
#[test]
fn repeated_groups_keep_the_last_source_over_intervening_changes() {
    let slot = DeferredSlot { heap: 4, index: 7, handle: 64, twin: None };
    let a = [slot, DeferredSlot { twin: Some(40), ..slot }];
    let b = [DeferredSlot { handle: 80, ..slot }];
    let groups = [&a[..], &a, &[], &b, &a, &a];
    let expected = unique_deferred(groups.into_iter().flatten().copied());
    let mut got = BoundarySlots::default();
    got.fill_groups_with(groups, false);
    assert_eq!(got.writes, expected.writes);
    assert_eq!(got.destinations, expected.destinations);
    let capacities = (got.writes.capacity(), got.destinations.capacity());
    got.fill_groups_with([&[][..]], false);
    assert!(got.writes.is_empty());
    assert!(got.destinations.is_empty());
    got.fill_groups_with([&b[..]], false);
    assert_eq!(got.writes, b);
    assert_eq!(got.destinations.len(), 1);
    assert_eq!(got.destinations[&(slot.heap, slot.index)], 0);
    assert_eq!((got.writes.capacity(), got.destinations.capacity()), capacities);
}

#[cfg(test)]
#[test]
fn deferred_slots_read_overwritten_descriptors_at_each_execution() {
    let slot = DeferredSlot { heap: 4, index: 2, handle: 64, twin: None };
    let requests = unique_deferred([slot, slot]);
    let mut records = std::collections::HashMap::from([((4, 2), 11)]);
    let execute = |records: &std::collections::HashMap<_, _>| requests.ordinary().filter_map(|slot| records.get(&(slot.heap, slot.index)).copied()).collect::<Vec<_>>();
    records.insert((4, 2), 29);
    assert_eq!(execute(&records), [29]);
    records.insert((4, 2), 37);
    assert_eq!(execute(&records), [37]);
    records.remove(&(4, 2));
    assert!(execute(&records).is_empty());
}

#[cfg(test)]
#[test]
fn deferred_slots_are_deduplicated_per_heap_and_twin() {
    let slot = DeferredSlot { heap: 4, index: 2, handle: 64, twin: None };
    let other_heap = DeferredSlot { heap: 8, ..slot };
    let twin = DeferredSlot { twin: Some(15), ..slot };
    assert_eq!(unique_deferred([slot, slot, other_heap, twin, slot, twin]).writes, [slot, other_heap, twin]);
}

#[cfg(test)]
#[test]
fn boundary_uses_the_record_at_the_requested_byte_offset() {
    let first = DeferredSlot { heap: 1, index: 3, handle: 96, twin: None };
    let second = DeferredSlot { handle: 112, ..first };
    let requests = unique_deferred([first, second, second]);
    assert_eq!(requests.ordinary().map(|slot| slot.handle).collect::<Vec<_>>(), [112]);
}

/// The flat plan matches the hashed one: same writes in the same order, the
/// same position for every destination, and nothing else present.
#[cfg(test)]
fn assert_flat_matches_hashed(flat: &BoundarySlots, groups: &[&[DeferredSlot]], probes: &[(usize, u32)]) {
    let mut hashed = BoundarySlots::default();
    hashed.fill_groups_with(groups.iter().copied(), false);
    assert!(flat.flat_filled && flat.destinations.is_empty());
    assert_eq!(flat.writes, hashed.writes);
    assert_eq!(hashed.destinations.len(), hashed.writes.len());
    for (&(heap, at), &position) in &hashed.destinations {
        assert_eq!(flat.position(heap, at), Some(position), "heap {heap:#x} slot {at}");
        assert!(flat.contains(heap, at));
    }
    for &(heap, at) in probes {
        assert_eq!(flat.position(heap, at), hashed.position(heap, at), "probe heap {heap:#x} slot {at}");
    }
}

#[cfg(test)]
#[test]
fn flat_plan_matches_hashed_plan_across_boundaries() {
    // 12 heaps > FLAT_HEAPS tables, indices past the cap, twins and repeats.
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move |bound: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % bound
    };
    let heap_ids: Vec<usize> = (0..12).map(|h| 0x7000_0000 + h * 0x1000).collect();
    let mut flat = BoundarySlots::default();
    let mut probes = Vec::new();
    for boundary in 0..64 {
        // Early boundaries use few heaps; later ones rotate through all of them.
        let live = if boundary < 16 { 3 } else { 12 };
        let groups: Vec<Vec<DeferredSlot>> = (0..24).map(|_| {
            (0..next(40)).map(|_| {
                let heap = heap_ids[(next(live) as usize + boundary) % heap_ids.len()];
                let index = match next(16) {
                    0 => FLAT_SLOT_CAP + next(5) as u32,
                    1 => u32::MAX - next(3) as u32,
                    2 => FLAT_SLOT_CAP - 1,
                    _ => next(300) as u32,
                };
                let twin = (next(5) == 0).then(|| next(300) as u32 + if next(4) == 0 { FLAT_SLOT_CAP } else { 0 });
                DeferredSlot { heap, index, handle: next(8) * 16, twin }
            }).collect()
        }).collect();
        let mut refs: Vec<&[DeferredSlot]> = Vec::new();
        for (i, group) in groups.iter().enumerate() {
            refs.push(group.as_slice());
            if i.is_multiple_of(5) { refs.push(group.as_slice()); }
            if i.is_multiple_of(7) { refs.push(&[][..]); }
        }
        flat.fill_groups_with(refs.iter().copied(), true);
        probes.clear();
        for &heap in &heap_ids {
            for at in [0, 1, 150, 299, 300, FLAT_SLOT_CAP - 1, FLAT_SLOT_CAP, FLAT_SLOT_CAP + 2, u32::MAX] {
                probes.push((heap, at));
            }
        }
        probes.push((0xdead_0000, 1));
        assert_flat_matches_hashed(&flat, &refs, &probes);
        assert!(flat.flat.heaps.len() <= FLAT_HEAPS);
        assert!(flat.flat.heaps.iter().all(|table| table.slots.len() <= FLAT_SLOT_CAP as usize));
    }
}

#[cfg(test)]
#[test]
fn flat_plan_keeps_first_position_and_last_source_per_destination() {
    let slot = DeferredSlot { heap: 4, index: 7, handle: 64, twin: None };
    let a = [slot, DeferredSlot { twin: Some(40), ..slot }, DeferredSlot { heap: 8, ..slot }];
    let b = [DeferredSlot { handle: 80, ..slot }, DeferredSlot { index: 40, handle: 96, ..slot }];
    let groups: [&[DeferredSlot]; 6] = [&a, &a, &[], &b, &a, &a];
    let mut flat = BoundarySlots::default();
    flat.fill_groups_with(groups, true);
    // (4, 40) is written by the twin first and the ordinary slot 40 next.
    assert_eq!(flat.writes, [slot, a[1], a[2]]);
    assert_eq!(flat.index_len(), 3, "one destination per write");
    assert!(flat.index_capacity() >= flat.index_len());
    assert_flat_matches_hashed(&flat, &groups, &[(4, 41), (8, 40)]);
    // The next boundary sees nothing of the last one.
    flat.fill_groups_with([&b[1..]], true);
    assert_eq!(flat.writes, b[1..]);
    assert!(!flat.contains(4, 7) && !flat.contains(8, 7) && flat.contains(4, 40));
    flat.fill_groups_with([&[][..]], true);
    assert!(flat.writes.is_empty() && !flat.contains(4, 40));
}

#[cfg(test)]
#[test]
fn flat_plan_survives_generation_wraparound() {
    let x = DeferredSlot { heap: 4, index: 7, handle: 64, twin: None };
    let y = DeferredSlot { heap: 4, index: 9, handle: 80, twin: None };
    let z = DeferredSlot { heap: 4, index: 11, handle: 96, twin: None };
    let mut flat = BoundarySlots::default();
    flat.fill_groups_with([&[y, x][..]], true);
    assert_eq!(flat.flat.generation, 1);
    // x keeps the stamp [1, 1]: read at generation 1 without the wrap reset,
    // it would claim position 1 of an empty plan.
    flat.flat.generation = u32::MAX - 1;
    flat.fill_groups_with([&[z][..]], true);
    assert_eq!(flat.flat.generation, u32::MAX);
    assert_flat_matches_hashed(&flat, &[&[z][..]], &[(4, 7), (4, 9)]);
    flat.fill_groups_with([&[x, y, y][..]], true);
    assert_eq!(flat.flat.generation, 1);
    assert_eq!(flat.writes, [x, y]);
    assert_flat_matches_hashed(&flat, &[&[x, y, y][..]], &[(4, 11), (4, 8)]);
    flat.fill_groups_with([&[y][..]], true);
    assert_eq!(flat.flat.generation, 2);
    assert_eq!(flat.writes, [y]);
    assert!(!flat.contains(4, 7) && !flat.contains(4, 11));
}

#[cfg(test)]
#[test]
fn flat_plan_sends_huge_indices_and_extra_heaps_to_the_overflow() {
    let huge = DeferredSlot { heap: 4, index: u32::MAX, handle: 64, twin: None };
    let twin = DeferredSlot { index: 3, twin: Some(FLAT_SLOT_CAP), ..huge };
    let heaps: Vec<DeferredSlot> = (0..FLAT_HEAPS + 3).map(|h| DeferredSlot { heap: 100 + h, index: 1, handle: 16, twin: None }).collect();
    let mut slots = vec![huge, twin, DeferredSlot { handle: 96, ..huge }];
    slots.extend(&heaps);
    slots.extend(heaps.iter().map(|slot| DeferredSlot { handle: 32, ..*slot }));
    let mut flat = BoundarySlots::default();
    flat.fill_groups_with([&slots[..]], true);
    assert_flat_matches_hashed(&flat, &[&slots[..]], &[(4, 3), (4, FLAT_SLOT_CAP + 1), (99, 1)]);
    assert_eq!(flat.flat.heaps.len(), FLAT_HEAPS);
    assert_eq!(flat.flat.overflow.len(), 2 + 3);
    // Slot 1 rounds to a 2-cell table; the huge indices allocate nothing.
    assert!(flat.flat.heaps.iter().all(|table| table.slots.len() == 2));
    // Tables idle for a boundary are taken by new heaps.
    let fresh: Vec<DeferredSlot> = (0..FLAT_HEAPS).map(|h| DeferredSlot { heap: 900 + h, index: 5, handle: 16, twin: None }).collect();
    flat.fill_groups_with([&fresh[..]], true);
    assert!(flat.flat.overflow.is_empty());
    assert_flat_matches_hashed(&flat, &[&fresh[..]], &[(100, 1), (4, u32::MAX)]);
}

#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn flat_plan_sends_positions_past_u32_to_the_overflow() {
    let past = 1usize << 32;
    let mut seen = FlatSeen::default();
    seen.begin();
    assert_eq!(seen.claim(4, 7, 3), 3);
    assert_eq!(seen.claim(4, 9, past), past);
    assert_eq!(seen.claim(4, 9, past + 5), past);
    assert_eq!(seen.claim(4, 7, past + 6), 3);
    assert_eq!(seen.overflow.len(), 1);
    assert_eq!((seen.position(4, 7), seen.position(4, 9), seen.position(4, 8)), (Some(3), Some(past), None));
    seen.begin();
    assert_eq!((seen.position(4, 7), seen.position(4, 9)), (None, None));
}

#[cfg(test)]
#[test]
fn hashed_plan_is_unchanged_with_the_flag_off() {
    let slot = DeferredSlot { heap: 4, index: 2, handle: 64, twin: None };
    let slots = [slot, DeferredSlot { heap: 8, ..slot }, DeferredSlot { twin: Some(15), ..slot }, DeferredSlot { handle: 80, ..slot }];
    let mut plan = BoundarySlots::default();
    plan.fill_groups_with([&slots[..]], true);
    plan.fill_groups_with([&slots[..]], false);
    assert!(!plan.flat_filled);
    assert_eq!(plan.writes, [DeferredSlot { handle: 80, ..slot }, slots[1], slots[2]]);
    assert_eq!(plan.destinations.len(), 3);
    assert_eq!(plan.destinations[&(4, 15)], 2);
    assert_eq!(plan.position(4, 2), Some(0));
    assert!(plan.contains(8, 2) && !plan.contains(8, 15));
    if !deferred_plan_flat() && super::metal_plan_pso_depth_fast::mode() == super::metal_plan_pso_depth_fast::Mode::Off {
        let mut env = BoundarySlots::default();
        env.fill_groups([&slots[..]]);
        assert_eq!((env.writes, env.destinations), (plan.writes.clone(), plan.destinations.clone()));
    }
}

#[cfg(test)]
mod op_plan_fast_tests {
    use super::*;
    use std::hash::{BuildHasher, Hash};

    /// `clear_order` as it was before it kept its scratch across draws.
    fn clear_order_reference(ops: impl Iterator<Item = ScheduleOp>, lazy: bool,
        mut relation: impl FnMut(usize, Plane) -> ClearUse) -> Vec<usize> {
        let mut out = Vec::new();
        let mut pending: Vec<(usize, Plane, u8)> = Vec::new();
        let flush = |out: &mut Vec<_>, pending: &mut Vec<(_, _, _)>| out.extend(pending.drain(..).map(|(i, _, _)| i));
        for (i, op) in ops.enumerate() {
            match op {
                ScheduleOp::Clear(key, mask) => {
                    if pending.iter().any(|&(_, p, _)| key != p && key.touches(&p)) {
                        flush(&mut out, &mut pending);
                    }
                    if lazy { pending.retain(|&(_, p, prior)| p != key || prior & !mask != 0); }
                    pending.push((i, key, mask));
                }
                ScheduleOp::Draw if !pending.is_empty() => {
                    let mut fold = Vec::new();
                    pending.retain(|&(index, plane, _)| match relation(i, plane) {
                        ClearUse::Attach => { fold.push(index); false }
                        ClearUse::Unrelated if lazy => true,
                        _ => { out.push(index); false }
                    });
                    out.extend(fold);
                    out.push(i);
                }
                ScheduleOp::Draw => out.push(i),
                ScheduleOp::Discard(scope) => {
                    if lazy { pending.retain(|&(_, p, _)| !scope.covers(&p)); }
                    flush(&mut out, &mut pending);
                    out.push(i);
                }
                ScheduleOp::Boundary => {
                    flush(&mut out, &mut pending);
                    out.push(i);
                }
            }
        }
        flush(&mut out, &mut pending);
        out
    }

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    fn plane(rng: &mut Rng) -> Plane {
        // Few textures and resources, so planes meet, touch and alias.
        let texture = rng.below(3);
        Plane { texture, resource: rng.below(3) as usize, level: rng.below(2) as u16, slice: 0, plane: rng.below(2) as u8 }
    }

    fn submission(rng: &mut Rng, draws_and_clears: bool) -> Vec<ScheduleOp> {
        (0..rng.below(40)).map(|_| match rng.below(if draws_and_clears { 4 } else { 2 }) {
            0 => ScheduleOp::Boundary,
            1 => {
                let p = plane(rng);
                let sub = (rng.below(2) == 0).then_some((p.level, p.slice));
                ScheduleOp::Discard(DiscardScope { texture: p.texture, resource: p.resource, sub })
            }
            2 => ScheduleOp::Clear(plane(rng), 1 + rng.below(3) as u8),
            _ => ScheduleOp::Draw,
        }).collect()
    }

    /// The relation of draw `i` to `plane`: any fixed function of both.
    fn relation(seed: u64) -> impl FnMut(usize, Plane) -> ClearUse {
        move |i, plane| match (seed ^ (i as u64 * 31) ^ (plane.texture * 7) ^ (plane.resource as u64 * 3) ^ u64::from(plane.plane)) % 3 {
            0 => ClearUse::Attach,
            1 => ClearUse::MayRead,
            _ => ClearUse::Unrelated,
        }
    }

    #[test]
    fn clear_order_with_kept_scratch_plans_as_before() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        for case in 0..4000 {
            let ops = submission(&mut rng, true);
            for lazy in [false, true] {
                let seed = rng.below(1 << 20);
                assert_eq!(
                    clear_order(ops.iter().copied(), lazy, relation(seed)),
                    clear_order_reference(ops.iter().copied(), lazy, relation(seed)),
                    "case {case} lazy={lazy}",
                );
            }
        }
    }

    /// `plan_merge_order`'s `VICTORY_METAL_OP_PLAN_FAST` exit: with no draw
    /// and no RTV/DSV clear (only discards and boundaries to `clear_order`),
    /// every planner keeps the submission in order and hears of nothing.
    #[test]
    fn submissions_without_draws_or_clears_keep_their_order() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..2000 {
            let ops = submission(&mut rng, false);
            let identity: Vec<usize> = (0..ops.len()).collect();
            for lazy in [false, true] {
                let order = clear_order(ops.iter().copied(), lazy, |_, _| unreachable!("no draw"));
                assert_eq!(order, identity);
            }
            let mut order = identity.clone();
            // `pass` holds only of draws that need no encoder but their pass.
            hoist_windows(&mut order, |_| false, |_, _| unreachable!(), |_, _| unreachable!());
            assert_eq!(order, identity);
            // `same_readonly` holds of draws only (`rule` is `None` otherwise).
            let barrier = |i: usize| matches!(ops[i], ScheduleOp::Boundary);
            let planned = enclose_readonly_draws::<()>(&order, barrier, |_, _, _| false, |_, _| unreachable!(),
                |_, _| unreachable!(), |_, _, _, _| unreachable!(), |_| unreachable!());
            assert_eq!(planned, None);
        }
    }

    fn hash_of(build: &PlanHash, key: impl Hash) -> u64 {
        build.hash_one(key)
    }

    #[test]
    fn plan_hash_is_a_function_of_the_key_in_both_modes() {
        type Key = (u64, AttachmentDepth, Option<WrittenAttachment>);
        let mut rng = Rng(0xd1b5_4a32_d192_ed03);
        let keys: Vec<Key> = (0..512).map(|_| (
            rng.below(64),
            AttachmentDepth { texture: rng.below(8), resource: rng.below(8) as usize },
            None,
        )).collect();
        for fast in [false, true] {
            let build = PlanHash::with(fast);
            let mut map = std::collections::HashMap::with_hasher(build.clone());
            let mut reference = std::collections::BTreeMap::new();
            for (n, key) in keys.iter().enumerate() {
                assert_eq!(hash_of(&build, key), hash_of(&build.clone(), *key));
                let first = *map.entry(*key).or_insert(n);
                let expected = *reference.entry(format!("{key:?}")).or_insert(n);
                assert_eq!(first, expected, "fast={fast}");
            }
            assert_eq!(map.len(), reference.len());
        }
        // Word hashing reads every byte, in place and length.
        let fast = PlanHash::with(true);
        let bytes = |b: &[u8]| { let mut h = fast.build_hasher(); std::hash::Hasher::write(&mut h, b); std::hash::Hasher::finish(&h) };
        let mut seen = std::collections::HashSet::new();
        for len in 0..24 {
            for at in 0..len {
                let mut b = vec![0u8; len];
                b[at] = 1;
                assert!(seen.insert(bytes(&b)), "len={len} at={at}");
            }
            assert!(seen.insert(bytes(&vec![0u8; len])), "zeros len={len}");
        }
    }

    #[test]
    fn boundary_slots_epoch_matches_hashed_above_1m_and_across_boundaries() {
        let g1 = [
            DeferredSlot { heap: 79_365_376, index: 1_224_702, handle: 1, twin: None },
            DeferredSlot { heap: 79_365_376, index: 1_048_576, handle: 2, twin: None },
            DeferredSlot { heap: 79_365_376, index: 5, handle: 3, twin: Some(1_200_000) },
        ];
        let g2 = [
            DeferredSlot { heap: 79_365_376, index: 1_224_702, handle: 99, twin: None },
            DeferredSlot { heap: 79_366_656, index: 12, handle: 4, twin: None },
        ];
        let groups = [&g1[..], &g1, &[], &g2, &g1];
        let mut epoch_plan = BoundarySlots::default();
        let mut hash_plan = BoundarySlots::default();
        for _ in 0..3 {
            epoch_plan.fill_groups_epoch(groups.iter().copied());
            hash_plan.fill_groups_with(groups.iter().copied(), false);
            assert_eq!(epoch_plan.writes, hash_plan.writes);
            assert_eq!(epoch_plan.index_len(), hash_plan.index_len());
            for s in &hash_plan.writes {
                let at = s.twin.unwrap_or(s.index);
                assert_eq!(epoch_plan.position(s.heap, at), hash_plan.position(s.heap, at));
            }
            assert_eq!(epoch_plan.position(79_365_376, 777_777), None);
        }
    }

    #[test]
    fn deferred_plan_flat_defaults_on_for_series_s_non_native_only() {
        use crate::console::Console::{SeriesS, SeriesX};
        use crate::rt::Mode::{Log, Native, Off};

        assert!(deferred_plan_flat_for(None, SeriesS, Off));
        assert!(deferred_plan_flat_for(None, SeriesS, Log));
        assert!(deferred_plan_flat_for(Some("  "), SeriesS, Off));
        assert!(!deferred_plan_flat_for(None, SeriesS, Native));
        assert!(!deferred_plan_flat_for(None, SeriesX, Off));
        assert!(!deferred_plan_flat_for(None, SeriesX, Native));
        assert!(!deferred_plan_flat_for(Some("0"), SeriesS, Off));
        assert!(!deferred_plan_flat_for(Some("off"), SeriesS, Off));
        assert!(deferred_plan_flat_for(Some("1"), SeriesX, Native));
        assert!(deferred_plan_flat_for(Some("1"), SeriesS, Native));
    }
}
