pub(crate) fn use_fence(available: bool, encoders: usize) -> bool {
    available && encoders != 0
}

// MTLRenderStages bits.
pub(crate) const VERTEX: u8 = 1;
pub(crate) const FRAGMENT: u8 = 2;
pub(crate) const TILE: u8 = 4;
pub(crate) const OBJECT: u8 = 8;
pub(crate) const MESH: u8 = 16;
pub(crate) const ALL_RENDER_STAGES: u8 = VERTEX | FRAGMENT | TILE | OBJECT | MESH;

/// What a render encoder's wait on the fence chain blocks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RenderWait {
    /// Every stage (the default).
    #[default]
    AllStages,
    /// Fragment and tile work only. The caller proved that no pre-fragment
    /// stage of the pass (vertex, object and mesh shaders, vertex and index
    /// fetch, indirect arguments) touches memory that an earlier encoder of
    /// the buffer can access. Those stages then run beside the earlier
    /// encoders (`VICTORY_METAL_STAGE_FENCE_FRAGMENT`, #5924 L4-2).
    AfterPreFragment,
}

/// Stages a render encoder names on the fence chain.
///
/// A wait names every stage unless the caller narrows it: the chain carries
/// no access information, and any stage can read what the previous encoder
/// wrote (compute output as vertex data, a render target sampled by the next
/// vertex shader, attachment loads) or overwrite what it read. An update
/// names only `Fragment`, which Metal defines as the completion of all
/// rendering work, so it already covers vertex, object, mesh and tile writes.
pub(crate) fn render_stages(update: bool, wait: RenderWait) -> u8 {
    match (update, wait) {
        (true, _) => FRAGMENT,
        (false, RenderWait::AllStages) => ALL_RENDER_STAGES,
        (false, RenderWait::AfterPreFragment) => FRAGMENT | TILE,
    }
}

// Alternating fences keep the update and wait on different objects in each pass.
pub(crate) fn fence_indices(encoder: usize) -> (Option<usize>, usize) {
    let update = encoder % 2;
    ((encoder != 0).then_some(1 - update), update)
}

/// A group of independent encoders waits on the last ordered producer.
/// Before returning to serial encoding the caller must join the group with
/// an event, since waiting on one sibling alone cannot join all siblings.
#[derive(Default)]
pub(crate) struct FenceSequence {
    last: Option<usize>,
    last_barrier_fence: Option<usize>,
    group_size: usize,
    wait_prev: bool,
}

impl FenceSequence {
    pub(crate) fn new() -> Self {
        Self { wait_prev: true, ..Self::default() }
    }

    pub(crate) fn set_wait_prev(&mut self, wait_prev: bool) {
        self.wait_prev = wait_prev;
    }

    pub(crate) fn close_group(&mut self, event_joined: bool) {
        assert!(event_joined || !self.needs_join(), "independent fence group requires an event join");
        self.group_size = 0;
    }

    pub(crate) fn in_group(&self) -> bool {
        self.group_size != 0
    }

    pub(crate) fn needs_join(&self) -> bool {
        self.group_size > 1
    }

    pub(crate) fn next(&self) -> (Option<usize>, usize) {
        assert!(!self.wait_prev || !self.needs_join(), "serial encoder requires an event join");
        let wait = if self.wait_prev || !self.in_group() {
            self.last
        } else {
            self.last_barrier_fence
        };
        (wait, wait.map_or(0, |index| 1 - index))
    }

    pub(crate) fn recorded(&mut self) {
        let (wait, update) = self.next();
        if !self.wait_prev && !self.in_group() {
            self.last_barrier_fence = wait;
        }
        self.group_size = if self.wait_prev { 0 } else { self.group_size + 1 };
        self.last = Some(update);
    }
}

pub(crate) const SLOTS: usize = 16;
type Attachment = (usize, u64);

fn aliases(a: Attachment, b: Attachment) -> bool {
    a.0 == b.0 || a.1 == b.1
}

#[derive(Clone, Copy)]
struct FencePlan { waits: u16, update: usize }

#[derive(Default)]
struct EpochFences {
    previous: u16,
    current: u16,
    #[cfg(test)]
    used: u16,
    next: usize,
    // Reusing a slot orders its earlier owners too. Keep all of their
    // attachment keys until the epoch ends.
    attachments: [Vec<Attachment>; SLOTS],
    epoch: usize,
}

impl EpochFences {
    fn boundary(&mut self) {
        if self.current != 0 {
            self.previous = self.current;
            self.current = 0;
            for keys in &mut self.attachments { keys.clear(); }
        }
        self.epoch += 1;
    }

    // Unclassified encoders (copies, helpers, translations) fully serialize.
    fn plan(&self, title: Option<&[Attachment]>) -> FencePlan {
        let bit = 1 << self.next;
        // All older epochs are already covered by the previous frontier.
        // A reused slot needs a separate wait only inside the current epoch.
        let mut waits = self.previous | (self.current & bit);
        match title.filter(|keys| !keys.is_empty()) {
            None => waits |= self.current,
            Some(keys) => {
                for (slot, earlier) in self.attachments.iter().enumerate() {
                    if keys.iter().any(|&a| earlier.iter().any(|&b| aliases(a, b))) {
                        waits |= 1 << slot;
                    }
                }
            }
        }
        FencePlan { waits, update: self.next }
    }

    fn recorded(&mut self, title: Option<&[Attachment]>) {
        let bit = 1 << self.next;
        #[cfg(test)]
        { self.used |= bit; }
        if let Some(keys) = title.filter(|keys| !keys.is_empty()) {
            self.current |= bit;
            let slot = &mut self.attachments[self.next];
            for key in keys {
                if !slot.contains(key) { slot.push(*key); }
            }
        } else {
            // This helper has joined both epochs. Its own fence covers them.
            self.current = bit;
            self.boundary();
        }
        self.next = (self.next + 1) % SLOTS;
    }
}

/// Diagnostic reference: compare the proposed fence graph's transitive
/// coverage with required pairs in the original encoder history.
#[derive(Default)]
struct VerifyGraph {
    clocks: [[usize; SLOTS]; SLOTS],
    history: Vec<(usize, usize, Option<Vec<Attachment>>)>,
}

impl VerifyGraph {
    fn record(&mut self, plan: FencePlan, epoch: usize, title: Option<&[Attachment]>) -> usize {
        let title = title.filter(|keys| !keys.is_empty());
        let mut clock = [0; SLOTS];
        for (i, predecessor) in self.clocks.iter().enumerate() {
            if plan.waits & (1 << i) != 0 {
                for (dest, &src) in clock.iter_mut().zip(predecessor) { *dest = (*dest).max(src); }
            }
        }
        let missing = self.history.iter().enumerate().filter(|(i, (e, slot, earlier))| {
            let required = e != &epoch || earlier.is_none() || title.is_none() ||
                title.iter().flat_map(|keys| keys.iter()).any(|&a| earlier.iter().flatten().any(|&b| aliases(a, b)));
            required && clock[*slot] < i + 1
        }).count();
        clock[plan.update] = self.history.len() + 1;
        self.clocks[plan.update] = clock;
        self.history.push((epoch, plan.update, title.map(<[_]>::to_vec)));
        missing
    }
}

#[cfg(windows)]
pub(crate) mod hazard {
    use super::*;
    use crate::{CommandBuffer, Device, Object, sys};
    use std::sync::{Mutex, OnceLock};

    use std::sync::atomic::{AtomicU64, Ordering};

    static VIOLATIONS: AtomicU64 = AtomicU64::new(0);
    type SlotPool = Mutex<Vec<(u64, Vec<Object>)>>;
    static POOL: SlotPool = Mutex::new(Vec::new());

    pub(crate) struct HazardFences {
        device: u64,
        objects: Vec<Object>,
        epochs: EpochFences,
        verify: Option<VerifyGraph>,
        title: Option<Vec<Attachment>>,
    }

    impl HazardFences {
        /// Returns the fences to the pool; false when it is full (they are
        /// released with `self`) or there are none.
        pub(crate) fn recycle(&mut self) -> bool {
            if self.objects.is_empty() { return false; }
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < 64 {
                pool.push((self.device, std::mem::take(&mut self.objects)));
                return true;
            }
            false
        }

        pub(crate) fn owns_fences(&self) -> bool {
            !self.objects.is_empty()
        }

        pub(crate) fn new(device: &Device) -> Option<Mutex<Self>> {
            // `VICTORY_METAL_FENCE_ELISION=verify` checks the planned waits
            // against the full hazard graph instead of eliding fences.
            static VERIFY: OnceLock<bool> = OnceLock::new();
            let verify = *VERIFY.get_or_init(|| std::env::var("VICTORY_METAL_FENCE_ELISION").as_deref() == Ok("verify"));
            let handle = device.handle();
            let objects = if verify { Vec::new() } else {
                let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(i) = pool.iter().position(|(d, _)| *d == handle) {
                    crate::bridge_diet::count(crate::bridge_diet::Counter::FenceReused, 1);
                    pool.swap_remove(i).1
                } else {
                    drop(pool);
                    (0..SLOTS).map(|_| {
                        crate::bridge_diet::count(crate::bridge_diet::Counter::FenceNew, 1);
                        // SAFETY: newFence returns an owned object on the live device.
                        Object::adopt(unsafe { sys::MTLDevice_newFence(handle) })
                    }).collect::<Option<Vec<_>>>()?
                }
            };
            Some(Mutex::new(Self { device: handle, objects, epochs: EpochFences::default(),
                verify: verify.then(VerifyGraph::default), title: None }))
        }

        pub(crate) fn planned_handles(&self) -> Option<([u64; SLOTS], u64)> {
            if self.verify.is_some() { return None; }
            let plan = self.epochs.plan(self.title.as_deref());
            let mut waits = [0; SLOTS];
            let mut n = 0;
            for (i, fence) in self.objects.iter().enumerate() {
                if plan.waits & (1 << i) != 0 { waits[n] = fence.handle(); n += 1; }
            }
            Some((waits, self.objects[plan.update].handle()))
        }

        pub(crate) fn recorded(&mut self) {
            let title = self.title.as_deref();
            if let Some(verify) = &mut self.verify {
                let missing = verify.record(self.epochs.plan(title), self.epochs.epoch, title);
                if missing != 0 {
                    VIOLATIONS.fetch_add(missing as u64, Ordering::Relaxed);
                    tracing::error!(elision_violations = missing, "Metal fence plan omitted dependencies");
                }
            }
            self.epochs.recorded(title);
        }
    }

    impl CommandBuffer {
        pub fn take_elision_violations() -> u64 { VIOLATIONS.swap(0, Ordering::Relaxed) }

        pub fn tracks_encoder_hazards(&self) -> bool {
            self.fences.as_ref().is_some_and(|f| f.hazard.is_some())
        }

        pub fn hazard_boundary(&self) {
            if let Some(h) = self.fences.as_ref().and_then(|f| f.hazard.as_ref()) {
                h.lock().unwrap_or_else(|e| e.into_inner()).epochs.boundary();
            }
        }

        /// The caller has proven these attachments cover every access of the
        /// title encoder. An empty footprint is unknown and fully joins. Any
        /// helper encoded before or after it uses the default serial plan.
        pub fn title_encoder<T>(&self, attachments: impl Iterator<Item = (usize, u64)>, encode: impl FnOnce() -> T) -> T {
            let Some(h) = self.fences.as_ref().and_then(|f| f.hazard.as_ref()) else { return encode() };
            struct Restore<'a>(&'a Mutex<HazardFences>);
            impl Drop for Restore<'_> {
                fn drop(&mut self) { self.0.lock().unwrap_or_else(|e| e.into_inner()).title = None; }
            }
            h.lock().unwrap_or_else(|e| e.into_inner()).title = Some(attachments.collect());
            let _restore = Restore(h);
            encode()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_elides_independent_waits_and_preserves_attachment_hazards() {
        let mut state = EpochFences::default();
        let a = [(1, 100)];
        let b = [(2, 200)];
        state.recorded(Some(&a));
        assert_eq!(state.plan(Some(&b)).waits, 0);
        state.recorded(Some(&b));
        assert_eq!(state.plan(Some(&[(1, 300)])).waits, 1);
        assert_eq!(state.plan(Some(&[(9, 200)])).waits, 2);
        state.boundary();
        state.boundary();
        assert_eq!(state.plan(Some(&[])).waits, 3);
        state.recorded(Some(&[(3, 300)]));
        assert_eq!(state.plan(None).waits, 7);
        state.recorded(None);
        assert_eq!(state.plan(Some(&[])).waits, 8);
    }

    #[test]
    fn unclassified_histogram_dispatch_joins_render_targets_and_orders_its_consumer() {
        let mut state = EpochFences::default();
        state.recorded(Some(&[(1, 101)]));
        state.recorded(Some(&[(2, 102)]));
        // Descriptor and root-address inputs do not appear in depth attachments.
        assert_eq!(state.plan(Some(&[])).waits, 0b11);
        state.recorded(Some(&[]));
        assert_eq!(state.plan(Some(&[(3, 103)])).waits, 0b100);
    }

    #[test]
    fn serial_helpers_only_wait_on_the_latest_join_after_slot_wraparound() {
        let mut state = EpochFences::default();
        for _ in 0..SLOTS * 2 {
            state.recorded(None);
            assert_eq!(state.plan(None).waits.count_ones(), 1);
        }
    }

    #[test]
    fn reused_fences_cover_every_prior_owner_until_the_epoch_ends() {
        let mut state = EpochFences::default();
        state.recorded(Some(&[(1, 100)]));
        for n in 1..SLOTS { state.recorded(Some(&[(n + 2, n as u64 + 200)])); }
        let independent = [(101, 1001)];
        assert_eq!(state.plan(Some(&independent)).waits, 1);
        state.recorded(Some(&independent));
        assert_ne!(state.plan(Some(&[(1, 999)])).waits & 1, 0);
    }

    #[test]
    fn verify_graph_checks_required_pairs_and_initialized_waits() {
        let mut seed = 0x67c4_9301u32;
        let mut state = EpochFences::default();
        let mut graph = VerifyGraph::default();
        for _ in 0..700 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            if seed % 29 == 0 { state.boundary(); }
            let keys = [((seed % 17) as usize, u64::from(seed % 23))];
            let title = (seed % 11 != 0).then_some(&keys[..]);
            let plan = state.plan(title);
            assert_eq!(plan.waits & !state.used, 0);
            assert_eq!(graph.record(plan, state.epoch, title), 0);
            state.recorded(title);
        }
        let broken = FencePlan { waits: 0, update: state.next };
        assert!(graph.record(broken, state.epoch, None) > 0);
    }

    #[test]
    fn unavailable_fences_keep_shared_events() {
        assert!(!use_fence(false, 3));
        assert!(!use_fence(true, 0));
        assert!(use_fence(true, 1));
    }

    #[test]
    fn render_waits_block_every_stage() {
        // Geometry stages read compute and earlier pass output; fragment and
        // tile stages read and overwrite attachments and memory.
        assert_eq!(render_stages(false, RenderWait::default()), ALL_RENDER_STAGES);
        for stage in [VERTEX, OBJECT, MESH, FRAGMENT, TILE] {
            assert_ne!(render_stages(false, RenderWait::AllStages) & stage, 0);
        }
    }

    #[test]
    fn a_narrowed_wait_frees_only_the_pre_fragment_stages() {
        let narrow = render_stages(false, RenderWait::AfterPreFragment);
        assert_eq!(narrow, FRAGMENT | TILE);
        assert_eq!(narrow & (VERTEX | OBJECT | MESH), 0);
        // The update never narrows: it publishes after all rendering.
        assert_eq!(render_stages(true, RenderWait::AfterPreFragment), FRAGMENT);
    }

    #[test]
    fn all_waits_reference_an_updated_fence_in_both_modes() {
        for gated in [false, true] {
            let mut sequence = FenceSequence::new();
            let mut updated = [false; 2];
            for i in 0..1024 {
                let wait_prev = !gated || i % 5 == 0;
                if wait_prev && sequence.needs_join() {
                    sequence.close_group(true);
                }
                sequence.set_wait_prev(wait_prev);
                let (wait, update) = sequence.next();
                if let Some(wait) = wait {
                    assert!(updated[wait]);
                    assert_ne!(wait, update);
                }
                if !gated {
                    assert_eq!((wait, update), fence_indices(i));
                }
                updated[update] = true;
                sequence.recorded();
            }
        }
    }

    #[test]
    fn narrow_render_updates_publish_after_all_rendering_completes() {
        assert_eq!(render_stages(true, RenderWait::AllStages), FRAGMENT);
        assert_eq!(ALL_RENDER_STAGES, 1 | 2 | 4 | 8 | 16);
    }

    #[test]
    fn siblings_wait_on_the_same_preceding_barrier_fence() {
        let mut sequence = FenceSequence::new();
        sequence.recorded();
        sequence.set_wait_prev(false);
        for _ in 0..4 {
            assert_eq!(sequence.next(), (Some(0), 1));
            sequence.recorded();
        }
        assert!(sequence.needs_join());
        sequence.close_group(true);
        sequence.set_wait_prev(true);
        assert_eq!(sequence.next(), (Some(1), 0));
        sequence.recorded();
        assert!(!sequence.in_group());
    }

    #[test]
    fn a_group_at_buffer_start_never_waits_on_an_uninitialized_fence() {
        let mut sequence = FenceSequence::new();
        sequence.set_wait_prev(false);
        assert_eq!(sequence.next(), (None, 0));
        // A failed encoder never records its update, so a retry sees the
        // same pair and cannot wait on an uninitialized fence.
        assert_eq!(sequence.next(), (None, 0));
        for _ in 0..3 {
            assert_eq!(sequence.next(), (None, 0));
            sequence.recorded();
        }
        assert!(sequence.needs_join());
        sequence.close_group(true);
        sequence.set_wait_prev(true);
        assert_eq!(sequence.next(), (Some(0), 1));
    }

    #[test]
    fn closing_a_submission_joins_all_siblings_before_the_next_render_group() {
        let mut sequence = FenceSequence::new();
        sequence.recorded();
        sequence.set_wait_prev(false);
        // Two independent RT passes in the first submission.
        sequence.recorded();
        sequence.recorded();
        assert!(sequence.needs_join());
        // Even when the same buffer is reused, the next submission must
        // start a new group. Its first pass may target either previous RT.
        sequence.set_wait_prev(true);
        sequence.close_group(true);
        assert!(!sequence.in_group());
        sequence.set_wait_prev(false);
        assert_eq!(sequence.next(), (Some(1), 0));
        sequence.recorded();
        assert!(!sequence.needs_join());
    }

    #[test]
    #[should_panic(expected = "serial encoder requires an event join")]
    fn serial_encoder_cannot_silently_drop_a_multi_encoder_group() {
        let mut sequence = FenceSequence::new();
        sequence.set_wait_prev(false);
        sequence.recorded();
        sequence.recorded();
        sequence.set_wait_prev(true);
        sequence.recorded();
    }

    #[test]
    #[should_panic(expected = "independent fence group requires an event join")]
    fn multi_encoder_group_cannot_close_without_an_event_join() {
        let mut sequence = FenceSequence::new();
        sequence.set_wait_prev(false);
        sequence.recorded();
        sequence.recorded();
        sequence.close_group(false);
    }

    #[test]
    fn a_singleton_group_can_close_with_its_fence_alone() {
        let mut sequence = FenceSequence::new();
        sequence.set_wait_prev(false);
        sequence.recorded();
        sequence.set_wait_prev(true);
        sequence.close_group(false);
        assert_eq!(sequence.next(), (Some(0), 1));
        sequence.recorded();
        assert!(!sequence.in_group());
    }

    #[test]
    fn each_encoder_waits_on_its_predecessor_and_updates_a_different_fence() {
        assert_eq!(fence_indices(0), (None, 0));
        for encoder in 1..1024 {
            let (wait, update) = fence_indices(encoder);
            assert_eq!(wait, Some(fence_indices(encoder - 1).1));
            assert_ne!(wait, Some(update));
        }
    }
}
