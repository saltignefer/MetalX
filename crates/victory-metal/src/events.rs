//! Shared events: CPU/GPU fences and command-buffer signal/wait encodings.
//!
//! A [`SharedEvent`] carries a monotonically increasing `u64` value. The CPU
//! signals it with [`SharedEvent::signal`]; a command buffer signals or waits
//! on it through [`CommandBuffer::encode_signal_event`] /
//! [`CommandBuffer::encode_wait_for_event`]. (DESIGN.md §5: fences →
//! MTLSharedEvent.)

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use crate::sys;
use crate::{CommandBuffer, Device, Error, Object, Pool, Result};
use sys::obj_handle_t;

const STOP_VALUE: u64 = 1 << 62;

struct Events {
    stopping: bool,
    live: Vec<Weak<Object>>,
}

static EVENTS: Mutex<Events> = Mutex::new(Events {
    stopping: false,
    live: Vec::new(),
});

/// Advance live events so queued GPU waits can finish during shutdown.
pub fn wake_all_events() {
    let live = {
        let mut events = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
        events.stopping = true;
        std::mem::take(&mut events.live)
    };
    for event in live.into_iter().filter_map(|event| event.upgrade()) {
        let event = SharedEvent(event);
        if event.signaled_value() < STOP_VALUE {
            event.signal(STOP_VALUE);
        }
    }
}

/// A Metal event retained by its CPU owners and command buffers waiting on it.
#[derive(Clone, Debug)]
pub struct SharedEvent(Arc<Object>);

impl SharedEvent {
    /// Creates a shared event and registers it for shutdown.
    pub fn new(device: &Device) -> Result<Self> {
        let _pool = Pool::unless_native_sync();
        // SAFETY: `newSharedEvent` returns an owned (+1) object.
        let event = Object::adopt(unsafe { sys::MTLDevice_newSharedEvent(device.handle()) })
            .ok_or(Error("newSharedEvent".into()))?;
        let event = Self(Arc::new(event));
        let mut events = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
        if events.stopping {
            drop(events);
            event.signal(STOP_VALUE);
        } else {
            events.live.retain(|event| event.strong_count() != 0);
            events.live.push(Arc::downgrade(&event.0));
        }
        Ok(event)
    }

    pub fn handle(&self) -> obj_handle_t {
        self.0.handle()
    }

    /// Sets the event's value from the CPU (`setSignaledValue:`).
    pub fn signal(&self, value: u64) {
        // SAFETY: a live event.
        unsafe { sys::MTLSharedEvent_signalValue(self.0.handle(), value) };
    }

    /// The latest value the event has been signaled to (`signaledValue`).
    pub fn signaled_value(&self) -> u64 {
        // SAFETY: a live event.
        unsafe { sys::MTLSharedEvent_signaledValue(self.0.handle()) }
    }

    /// Blocks until the event reaches `value`; `timeout_ms` follows the unix
    /// side's `waitUntilSignaledValue:timeoutMS:` (0 = wait forever). Returns
    /// false on timeout.
    pub fn wait_until_signaled(&self, value: u64, timeout_ms: u64) -> bool {
        // SAFETY: a live event.
        unsafe { sys::MTLSharedEvent_waitUntilSignaledValue(self.0.handle(), value, timeout_ms) }
    }
}

/// A GPU-only Metal event (`newEvent`): command buffers of one device
/// signal and wait on it (`encodeSignalEvent:value:`,
/// `encodeWaitForEvent:value:`); the CPU can neither read nor set its
/// value, so nothing here offers to, and shutdown does not advance it (a
/// wait on it ends when its producer, committed before, runs).
#[derive(Clone, Debug)]
pub struct Event(Arc<Object>);

impl Event {
    pub fn new(device: &Device) -> Result<Self> {
        let _pool = Pool::unless_native_sync();
        // SAFETY: `newEvent` returns an owned (+1) object.
        let event = Object::adopt(unsafe { sys::MTLDevice_newEvent(device.handle()) })
            .ok_or(Error("newEvent".into()))?;
        Ok(Self(Arc::new(event)))
    }
}

/// An event command buffers signal and wait on: a [`SharedEvent`] or a
/// GPU-only [`Event`].
pub trait EncodedEvent {
    /// The Metal object, kept alive by the buffers that wait on it.
    fn object(&self) -> &Arc<Object>;

    fn handle(&self) -> obj_handle_t {
        self.object().handle()
    }
}

impl EncodedEvent for SharedEvent {
    fn object(&self) -> &Arc<Object> {
        &self.0
    }
}

impl EncodedEvent for Event {
    fn object(&self) -> &Arc<Object> {
        &self.0
    }
}

impl CommandBuffer {
    /// The GPU signals `value` on `event` when this command buffer reaches the
    /// encoder (`encodeSignalEvent:value:`).
    pub fn encode_signal_event<E: EncodedEvent + ?Sized>(&self, event: &E, value: u64) {
        crate::pass::check_direct(&self.batch, "CommandBuffer::encode_signal_event");
        // SAFETY: live command buffer and event.
        unsafe { sys::MTLCommandBuffer_encodeSignalEvent(self.raw_handle(), event.handle(), value) };
    }

    /// The GPU waits until `event` reaches `value` before continuing
    /// (`encodeWaitForEvent:value:`).
    pub fn encode_wait_for_event<E: EncodedEvent + ?Sized>(&self, event: &E, value: u64) {
        crate::pass::check_direct(&self.batch, "CommandBuffer::encode_wait_for_event");
        self.keep_wait_event(event);
        // SAFETY: live command buffer and event.
        unsafe { sys::MTLCommandBuffer_encodeWaitForEvent(self.raw_handle(), event.handle(), value) };
    }

    /// [`Self::encode_signal_event`]; with the bridge diet's events
    /// (`VICTORY_METAL_BRIDGE_DIET`) deferred instead: it goes out ahead of
    /// the next op a pass batch of this buffer queues, or with the other
    /// deferred ops in one call before the next direct use of the buffer.
    pub fn queue_signal_event<E: EncodedEvent + ?Sized>(&self, event: &E, value: u64) {
        if !self.defer_event(crate::pass::OpKind::SignalEvent, event, value) {
            self.encode_signal_event(event, value);
        }
    }

    /// [`Self::encode_wait_for_event`], deferred as [`Self::queue_signal_event`].
    pub fn queue_wait_for_event<E: EncodedEvent + ?Sized>(&self, event: &E, value: u64) {
        if !self.defer_event(crate::pass::OpKind::WaitEvent, event, value) {
            self.encode_wait_for_event(event, value);
        }
    }

    /// A signal then a wait on `event` at `value` (encoders after it wait
    /// for every encoder before), deferred as [`Self::queue_signal_event`].
    /// Unlike [`Self::encode_event_barrier`] it leaves the fence sequence alone.
    pub fn queue_signal_and_wait<E: EncodedEvent + ?Sized>(&self, event: &E, value: u64) {
        self.queue_signal_event(event, value);
        self.queue_wait_for_event(event, value);
    }

    /// Defers an event op when the diet's events are on, or (diet on or
    /// off) while a pass batch of this buffer holds ops: encoded now it
    /// would jump ahead of them, deferred it follows them (the next op the
    /// batch queues, or the next direct use after its flush takes it).
    /// The deferred op keeps `event` and the native buffer alive until it
    /// is out, whichever Rust owner (a `BlitEncoder` too) flushes it.
    fn defer_event<E: EncodedEvent + ?Sized>(&self, kind: crate::pass::OpKind, event: &E, value: u64) -> bool {
        // Ops are only queued with VM_EncodePasses: without it none are pending.
        if crate::pass::passes_export().is_none()
            || (self.batch.pending.load(Ordering::Relaxed) == 0 && !crate::bridge_diet::on(crate::bridge_diet::Part::Events))
        {
            return false;
        }
        self.keep_wait_event(event);
        let keep_event: crate::pass::Kept = Arc::<Object>::clone(event.object());
        let keep_buffer = || -> crate::pass::Kept { Arc::new(self.object.clone()) };
        self.batch.defer_event(self.raw_handle(), kind, event.handle(), value, keep_event, keep_buffer);
        crate::bridge_diet::count(crate::bridge_diet::Counter::EventsDeferred, 1);
        true
    }

    /// The buffer keeps an event it waits on alive until it is dropped.
    fn keep_wait_event<E: EncodedEvent + ?Sized>(&self, event: &E) {
        let mut waits = self.wait_events.lock().unwrap_or_else(|e| e.into_inner());
        if !waits.iter().any(|e| Arc::ptr_eq(e, event.object())) {
            waits.push(Arc::clone(event.object()));
        }
    }
}

impl<'a> crate::PassBatch<'_, 'a> {
    /// A signal/wait pair ordered with the passes it separates. The fence
    /// sequence advances at queue time, as it does for batched encoders.
    pub fn event_barrier<E: EncodedEvent + ?Sized>(&mut self, event: &'a E, value: u64) {
        if !self.is_batching() {
            self.command_buffer().encode_event_barrier(event, value);
            return;
        }
        self.signal_event(event, value);
        self.wait_for_event(event, value);
        self.command_buffer().close_fence_group(true);
    }

    /// [`CommandBuffer::encode_signal_event`], in order with the queued passes.
    pub fn signal_event<E: EncodedEvent + ?Sized>(&mut self, event: &'a E, value: u64) {
        if !self.queue.batching() {
            self.queue.target().encode_signal_event(event, value);
            return;
        }
        self.queue.push_event(crate::pass::OpKind::SignalEvent, event.handle(), value);
    }

    /// [`CommandBuffer::encode_wait_for_event`], in order with the queued passes.
    pub fn wait_for_event<E: EncodedEvent + ?Sized>(&mut self, event: &'a E, value: u64) {
        if !self.queue.batching() {
            self.queue.target().encode_wait_for_event(event, value);
            return;
        }
        self.queue.target().keep_wait_event(event);
        self.queue.push_event(crate::pass::OpKind::WaitEvent, event.handle(), value);
    }
}

/// Encoder types supported by the existing bridge fence commands.
#[derive(Clone, Copy)]
pub enum EncoderKind {
    Blit,
    Render,
}

/// Available pairs from completed command buffers. By default each queue
/// owns a pool. An explicit pool can also serve several queues.
#[derive(Clone, Debug, Default)]
pub struct FencePool(Arc<crate::pass::AvailableFences<Object>>);

impl FencePool {
    fn acquire(&self, device: &Device) -> Option<[Object; 2]> {
        if let Some(pair) = self.0.take(device.handle()) {
            crate::bridge_diet::count(crate::bridge_diet::Counter::FenceReused, 1);
            return Some(pair);
        }
        let _pool = Pool::unless_native_sync();
        let new = || {
            crate::bridge_diet::count(crate::bridge_diet::Counter::FenceNew, 1);
            Object::adopt(unsafe { sys::MTLDevice_newFence(device.handle()) })
        };
        Some([new()?, new()?])
    }
}

pub(crate) struct EncoderFences {
    objects: Option<[Object; 2]>,
    pool: FencePool,
    device: u64,
    completed: std::sync::atomic::AtomicBool,
    /// Set by `CommandBuffer::commit`: the GPU may run its encoders.
    committed: std::sync::atomic::AtomicBool,
    count: AtomicUsize,
    pub(crate) hazard: Option<Mutex<crate::intra_fence::hazard::HazardFences>>,
    sequence: Option<Mutex<crate::intra_fence::FenceSequence>>,
}

impl Drop for EncoderFences {
    fn drop(&mut self) {
        use crate::bridge_diet::{Counter, FenceDisposition, Part, count, fence_disposition};
        let completed = self.completed.load(Ordering::Acquire);
        let committed = self.committed.load(Ordering::Acquire);
        // VICTORY_METAL_BRIDGE_DIET: a buffer never committed ran nothing.
        let recycle = fence_disposition(completed, committed, crate::bridge_diet::on(Part::Fences)) == FenceDisposition::Recycle;
        // Counted per set the pool took or released, not per decision.
        let settled = |kept: bool| match (kept, completed) {
            (true, false) => count(Counter::FenceRecycledUncommitted, 1),
            (true, true) => {}
            (false, _) => count(Counter::FenceReleased, 1),
        };
        if let Some(pair) = self.objects.take() {
            settled(self.pool.0.finish(self.device, pair, recycle));
        }
        if let Some(hazard) = &mut self.hazard {
            let hazard = hazard.get_mut().unwrap_or_else(|e| e.into_inner());
            if hazard.owns_fences() {
                settled(recycle && hazard.recycle());
            }
        }
    }
}

impl EncoderFences {
    pub(crate) fn completed(&self) {
        self.completed.store(true, Ordering::Release);
    }

    pub(crate) fn committed(&self) {
        self.committed.store(true, Ordering::Release);
    }

    pub(crate) fn recorded(&self) {
        if let Some(hazard) = &self.hazard {
            hazard.lock().unwrap_or_else(|e| e.into_inner()).recorded();
        }
        if let Some(sequence) = &self.sequence {
            sequence.lock().unwrap_or_else(|e| e.into_inner()).recorded();
        }
        self.count.fetch_add(1, Ordering::Relaxed);
    }
}

impl CommandBuffer {
    /// Install a per-buffer fence chain before opening its first encoder.
    /// Callers must order dependencies on other command buffers separately.
    pub fn enable_intra_fences(&mut self, device: &Device) -> bool {
        self.enable_pooled_intra_fences(device, None)
    }

    pub fn enable_pooled_intra_fences(&mut self, device: &Device, pool: Option<&FencePool>) -> bool {
        assert_eq!(self.encoder_count(), 0);
        let pool = pool.unwrap_or(&self.queue_fences);
        self.fences = pool.acquire(device).map(|objects| {
            let hazard = crate::intra_fence::hazard::HazardFences::new(device);
            Arc::new(EncoderFences {
                objects: Some(objects), pool: pool.clone(), device: device.handle(),
                completed: Default::default(), committed: Default::default(), count: AtomicUsize::new(0),
                sequence: hazard.is_none().then(|| Mutex::new(crate::intra_fence::FenceSequence::new())),
                hazard,
            })
        });
        self.fences.is_some()
    }

    pub fn has_intra_fences(&self) -> bool {
        self.fences.is_some()
    }

    /// A barrier between encoders can be satisfied by the fence chain only
    /// when a producer encoder has already been recorded in this buffer.
    pub fn intra_fence_barrier(&self) -> bool {
        self.fences.as_ref().is_some_and(|fences| {
            !self.independent_fence_group_needs_join()
                && crate::intra_fence::use_fence(true, fences.count.load(Ordering::Relaxed))
        })
    }

    /// Select whether the next render encoder waits on its predecessor or
    /// the group's already updated anchor. Restore serial mode after encoding.
    pub fn set_fence_wait_prev(&self, wait_prev: bool) {
        if let Some(sequence) = self.fences.as_ref().and_then(|fences| fences.sequence.as_ref()) {
            sequence.lock().unwrap_or_else(|e| e.into_inner()).set_wait_prev(wait_prev);
        }
    }

    /// Close a group whose sole producer can be ordered by its fence.
    /// A multi-encoder group must use an event barrier instead.
    pub fn close_independent_fence_group(&self) {
        self.close_fence_group(false);
    }

    /// Join all preceding encoders before allowing a new independent group
    /// or a serial consumer. Keep the fence sequence in step with the event.
    pub fn encode_event_barrier<E: EncodedEvent + ?Sized>(&self, event: &E, value: u64) {
        crate::pass::check_direct(&self.batch, "CommandBuffer::encode_event_barrier");
        self.keep_wait_event(event);
        let encoded = crate::pass::passes_export().map_or(0, |encode| {
            // SAFETY: the command buffer and the registered event live through the call.
            unsafe { crate::pass::encode_event_pair(encode, self.raw_handle(), event.handle(), value) }
        });
        if encoded == 0 {
            unsafe { sys::MTLCommandBuffer_encodeSignalEvent(self.raw_handle(), event.handle(), value) };
        }
        if encoded < 2 {
            unsafe { sys::MTLCommandBuffer_encodeWaitForEvent(self.raw_handle(), event.handle(), value) };
        }
        self.close_fence_group(true);
    }

    fn close_fence_group(&self, event_joined: bool) {
        if let Some(sequence) = self.fences.as_ref().and_then(|fences| fences.sequence.as_ref()) {
            sequence.lock().unwrap_or_else(|e| e.into_inner()).close_group(event_joined);
        }
    }

    pub fn in_independent_fence_group(&self) -> bool {
        self.fences.as_ref().and_then(|fences| fences.sequence.as_ref()).is_some_and(|sequence| {
            sequence.lock().unwrap_or_else(|e| e.into_inner()).in_group()
        })
    }

    pub fn independent_fence_group_needs_join(&self) -> bool {
        self.fences.as_ref().and_then(|fences| fences.sequence.as_ref()).is_some_and(|sequence| {
            sequence.lock().unwrap_or_else(|e| e.into_inner()).needs_join()
        })
    }

    /// The direct pass already read its wait/update handles to build the
    /// chain. Advance the sequence only after Metal accepts that encoder.
    pub(crate) fn confirm_fenced_encoder(&self) {
        self.record_encoder();
        if let Some(fences) = &self.fences {
            fences.recorded();
        }
    }

    pub(crate) fn record_fence_set(&self) -> ([u64; crate::intra_fence::SLOTS], Option<u64>) {
        let plan = self.next_fence_set();
        self.confirm_fenced_encoder();
        plan
    }

    pub(crate) fn next_fence_set(&self) -> ([u64; crate::intra_fence::SLOTS], Option<u64>) {
        if let Some(h) = self.fences.as_ref().and_then(|f| f.hazard.as_ref())
            && let Some((waits, update)) = h.lock().unwrap_or_else(|e| e.into_inner()).planned_handles()
        {
            return (waits, Some(update));
        }
        let (wait, update) = self.next_encoder_fences();
        let mut waits = [0; crate::intra_fence::SLOTS];
        waits[0] = wait.unwrap_or(0);
        (waits, update)
    }

    /// Fence commands for the next encoder, before confirming it was created.
    pub(crate) fn next_encoder_fences(&self) -> (Option<obj_handle_t>, Option<obj_handle_t>) {
        let Some(fences) = &self.fences else { return (None, None) };
        let objects = fences.objects.as_ref().expect("live encoder fences");
        let (wait, update) = if let Some(sequence) = &fences.sequence {
            sequence.lock().unwrap_or_else(|e| e.into_inner()).next()
        } else {
            crate::intra_fence::fence_indices(fences.count.load(Ordering::Relaxed))
        };
        (wait.map(|i| objects[i].handle()), Some(objects[update].handle()))
    }

    /// # Safety
    /// The encoder must be live, belong to this buffer, and match `kind`.
    pub unsafe fn begin_fenced_encoder(&self, encoder: obj_handle_t, kind: EncoderKind) -> Option<obj_handle_t> {
        crate::pass::check_direct(&self.batch, "CommandBuffer::begin_fenced_encoder");
        let (waits, update) = self.record_fence_set();
        for wait in waits.into_iter().take_while(|w| *w != 0) {
            unsafe { kind.encode_fence(encoder, wait, false) };
        }
        update
    }

    /// # Safety
    /// Must end the matching encoder opened by `begin_fenced_encoder`, once.
    pub unsafe fn end_fenced_encoder(&self, encoder: obj_handle_t, kind: EncoderKind, update: Option<obj_handle_t>) {
        if let Some(update) = update {
            unsafe { kind.encode_fence(encoder, update, true) };
        }
        unsafe { sys::MTLCommandEncoder_endEncoding(encoder) };
    }
}

pub(crate) fn blit_fence(fence: obj_handle_t, update: bool) -> sys::wmtcmd_blit_fence_op {
    use sys::WMTBlitCommandType as T;
    sys::wmtcmd_blit_fence_op {
        type_: if update { T::WMTBlitCommandUpdateFence } else { T::WMTBlitCommandWaitForFence },
        reserved: [0; 3], next: crate::null_next(), fence,
    }
}

pub(crate) fn compute_fence(fence: obj_handle_t, update: bool) -> sys::wmtcmd_compute_fence_op {
    use sys::WMTComputeCommandType as T;
    sys::wmtcmd_compute_fence_op {
        type_: if update { T::WMTComputeCommandUpdateFence } else { T::WMTComputeCommandWaitForFence },
        reserved: [0; 3], next: crate::null_next(), fence,
    }
}

pub(crate) fn render_fence(fence: obj_handle_t, update: bool, wait: crate::intra_fence::RenderWait) -> sys::wmtcmd_render_fence_op {
    use sys::WMTRenderCommandType as T;
    sys::wmtcmd_render_fence_op {
        type_: if update { T::WMTRenderCommandUpdateFence } else { T::WMTRenderCommandWaitForFence },
        reserved: [0; 3], next: crate::null_next(), fence,
        stages: sys::WMTRenderStages(crate::intra_fence::render_stages(update, wait)),
    }
}

impl EncoderKind {
    unsafe fn encode_fence(self, encoder: obj_handle_t, fence: obj_handle_t, update: bool) {
        // SAFETY: command records match the encoder and live through the bridge call.
        unsafe {
            match self {
                Self::Blit => {
                    let command = blit_fence(fence, update);
                    sys::MTLBlitCommandEncoder_encodeCommands(encoder, (&raw const command).cast());
                }
                Self::Render => {
                    let command = render_fence(fence, update, crate::intra_fence::RenderWait::AllStages);
                    sys::MTLRenderCommandEncoder_encodeCommands(encoder, (&raw const command).cast());
                }
            }
        }
    }
}
