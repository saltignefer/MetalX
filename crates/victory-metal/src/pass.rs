//! One unix call per encoder pass (`native/victorymetal/src/pass.h`).
//!
//! A pass through the separate winemetal calls is an autorelease pool, the
//! encoder, an optional label, the command chain, `endEncoding` and the
//! pool's drain: five to seven Wine unix calls. `VM_Encode*Pass` does all of
//! it in one. A victorymetal.dll without them keeps the separate calls.
//!
//! `VM_EncodePasses` goes one step further: one call for a whole run of
//! passes and event signals/waits of a command buffer ([`OpQueue`], used by
//! `PassBatch`). Open-buffer submissions batch.

/// `struct vm_encode_pass_params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncodePassParams {
    pub cmdbuf: u64,
    /// Render: a `WMTRenderPassInfo *`; compute: 1 for a concurrent encoder.
    pub info: u64,
    /// The first record of the command chain, or 0.
    pub cmd_head: u64,
    /// UTF-8 label bytes, or 0.
    pub label: u64,
    pub label_length: u64,
    /// Out: the encoder, already ended; 0 when it could not be made.
    pub encoder: u64,
}

impl EncodePassParams {
    pub fn new(cmdbuf: u64, info: u64, cmd_head: u64, label: Option<&str>) -> Self {
        let (label, label_length) =
            label.map_or((0, 0), |label| (label.as_ptr() as u64, label.len() as u64));
        Self {
            cmdbuf,
            info,
            cmd_head,
            label,
            label_length,
            encoder: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassKind {
    Compute,
    Render,
    Blit,
}

impl PassKind {
    #[cfg(windows)]
    fn export(self) -> &'static [u8] {
        match self {
            Self::Compute => b"VM_EncodeComputePass\0",
            Self::Render => b"VM_EncodeRenderPass\0",
            Self::Blit => b"VM_EncodeBlitPass\0",
        }
    }
}

pub(crate) type EncodePass = unsafe extern "C" fn(*mut EncodePassParams) -> i32;

/// The one-call entry point for `kind`, when victorymetal.dll has it.
#[cfg(windows)]
pub(crate) fn encoder(kind: PassKind) -> Option<EncodePass> {
    use std::sync::OnceLock;
    static EXPORTS: [OnceLock<usize>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    let f = *EXPORTS[kind as usize].get_or_init(|| crate::sys::symbol(kind.export()) as usize);
    // SAFETY: pass.h's signature.
    (f != 0).then(|| unsafe { core::mem::transmute::<usize, EncodePass>(f) })
}

/// Wall time spent in the `VM_Encode*Pass` calls as the PE side sees them,
/// while the frame profile is on: the crossing plus the native work. Minus
/// the unix side's `encode_native_wall_ns` it is the crossing cost.
static ENCODE_CROSS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Reads and resets the PE-side pass call time (0 while the profile is off).
pub fn take_encode_cross_ns() -> u64 {
    ENCODE_CROSS_NS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// Runs one pass through `encode`: true when the encoder was made.
///
/// # Safety
/// `params` names a live command buffer; its chain, label and render pass
/// info stay valid for the call.
pub(crate) unsafe fn encode(encode: EncodePass, params: &mut EncodePassParams) -> bool {
    let start = crate::frame_profile::enabled().then(std::time::Instant::now);
    // SAFETY: the caller's contract.
    let made = unsafe { encode(params) != 0 && params.encoder != 0 };
    if let Some(start) = start {
        let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        ENCODE_CROSS_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    }
    made
}

// --- VM_EncodePasses (pass.h, design-native-arm64-encode N4) ---

/// Ops per `VM_EncodePasses` call: a full batch flushes on its own.
pub const MAX_BATCH_OPS: usize = 256;
/// Arena bytes (chains, payloads, labels, pass infos) past which a batch flushes.
pub const MAX_BATCH_BYTES: usize = 1 << 20;

/// `enum vm_encode_op_kind`.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind {
    Compute = 1,
    Render = 2,
    Blit = 3,
    SignalEvent = 4,
    WaitEvent = 5,
}

impl OpKind {
    fn from_raw(kind: u16) -> Option<Self> {
        Some(match kind {
            1 => Self::Compute,
            2 => Self::Render,
            3 => Self::Blit,
            4 => Self::SignalEvent,
            5 => Self::WaitEvent,
            _ => return None,
        })
    }
}

/// `VM_ENCODE_OP_CONCURRENT`: a compute op with `MTLDispatchTypeConcurrent`.
pub const OP_CONCURRENT: u16 = 0x1;

/// `enum WMTBarrierScope` (`winemetal.h`): `MTLBarrierScopeBuffers` and
/// `MTLBarrierScopeTextures`.
pub const BARRIER_SCOPE_BUFFERS: u8 = 1;
pub const BARRIER_SCOPE_TEXTURES: u8 = 2;

/// The scope of a compute `memoryBarrierWithScope:`: buffers alone for
/// `Compute::BufferBarrier` (`buffers_only`), else buffers and textures.
pub const fn compute_barrier_scope(buffers_only: bool) -> u8 {
    if buffers_only { BARRIER_SCOPE_BUFFERS } else { BARRIER_SCOPE_BUFFERS | BARRIER_SCOPE_TEXTURES }
}

/// `enum vm_encode_op_status`.
pub const OP_PENDING: u32 = 0;
pub const OP_DONE: u32 = 1;
/// The encoder was refused; a blit encoder with only the op's fence
/// commands stands in for it, so the intra-buffer fence chain holds.
pub const OP_STANDIN: u32 = 2;
pub const OP_FAILED: u32 = 3;

/// `struct vm_encode_op`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EncodeOp {
    pub kind: u16,
    pub flags: u16,
    /// Out: `OP_*`.
    pub status: u32,
    /// Render: a `WMTRenderPassInfo *`; events: the `MTLSharedEvent`; else 0.
    pub info: u64,
    /// The first record of the command chain (or 0); events: the value.
    pub cmd_head: u64,
    pub label: u64,
    pub label_length: u64,
}

/// `struct vm_encode_passes_params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EncodePassesParams {
    pub cmdbuf: u64,
    /// `EncodeOp[count]`.
    pub ops: u64,
    pub count: u32,
    pub flags: u32,
    /// Out: ops with status `OP_DONE`.
    pub done: u32,
    /// Out: ops with status `OP_STANDIN` or `OP_FAILED`.
    pub failed: u32,
}

pub(crate) type EncodePasses = unsafe extern "C" fn(*mut EncodePassesParams) -> u32;

/// `VM_EncodePasses`, when victorymetal.dll has it and the submission
/// coalesces into an open command buffer (which batches its passes).
#[cfg(windows)]
pub(crate) fn passes_encoder_for(open_buffer: bool) -> Option<EncodePasses> {
    open_buffer.then(passes_export).flatten()
}

/// An immediate signal/wait has no deferred borrows and can use this export
/// even when deferred pass batching is disabled.
#[cfg(windows)]
pub(crate) fn passes_export() -> Option<EncodePasses> {
    static F: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let f = *F.get_or_init(|| crate::sys::symbol(b"VM_EncodePasses\0") as usize);
    // SAFETY: pass.h's signature.
    (f != 0).then(|| unsafe { core::mem::transmute::<usize, EncodePasses>(f) })
}

/// Synchronously submits the two ordered event ops. The caller can replay
/// the unencoded suffix if the bridge declined the call.
pub(crate) unsafe fn encode_event_pair(encode: EncodePasses, cb: u64, event: u64, value: u64) -> usize {
    let mut ops = [OpKind::SignalEvent, OpKind::WaitEvent].map(|kind| EncodeOp {
        kind: kind as u16, info: event, cmd_head: value, ..Default::default()
    });
    let mut params = EncodePassesParams {
        cmdbuf: cb, ops: ops.as_mut_ptr() as u64, count: 2, ..Default::default()
    };
    // SAFETY: both handles are live, and this is a synchronous call.
    unsafe { timed_encode_passes(encode, &mut params) };
    ops.iter().take_while(|op| op.status == OP_DONE).count()
}

pub(crate) unsafe fn timed_encode_passes(encode: EncodePasses, params: &mut EncodePassesParams) {
    let start = crate::frame_profile::enabled().then(std::time::Instant::now);
    unsafe { encode(params) };
    if let Some(start) = start {
        let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        ENCODE_CROSS_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    }
}

/// A range in a buffer used for a blit. Distinct no-copy wrappers can
/// alias the same guest pages, so only offsets in one wrapper prove separation.
#[derive(Clone, Copy)]
pub struct BlitRange {
    pub buffer: u64,
    pub offset: u64,
    pub len: u64,
}

impl BlitRange {
    fn may_overlap(self, other: Self) -> bool {
        self.buffer != other.buffer || (self.offset < other.offset.saturating_add(other.len)
            && other.offset < self.offset.saturating_add(self.len))
    }
}

#[derive(Clone, Copy)]
pub enum BufferBlit {
    Copy { src: BlitRange, dst: BlitRange },
    /// The source is a fresh private staging range.
    Write(BlitRange),
    Barrier,
}

/// Consecutive independent copies/writes share one ordered blit encoder.
/// A trailing guest UAV barrier stays with its consumer.
pub fn buffer_blit_run(ops: impl Iterator<Item = BufferBlit>) -> usize {
    let mut accesses = Vec::<(Option<BlitRange>, BlitRange)>::new();
    let mut end = 0;
    for (index, op) in ops.enumerate() {
        let (read, write) = match op {
            BufferBlit::Copy { src, dst } => (Some(src), dst),
            BufferBlit::Write(dst) => (None, dst),
            BufferBlit::Barrier => continue,
        };
        if accesses.iter().any(|&(prior_read, prior_write)| write.may_overlap(prior_write)
            || prior_read.is_some_and(|r| write.may_overlap(r))
            || read.is_some_and(|r| r.may_overlap(prior_write))) { break; }
        accesses.push((read, write));
        end = index + 1;
        // Bound pairwise alias checks on very large guest clear streams.
        if accesses.len() == MAX_BATCH_OPS { break; }
    }
    end
}

/// Fence handles can only be checked out on the device that created them.
/// No Metal calls (including dropping surplus objects) run under this lock.
#[derive(Debug)]
pub(crate) struct AvailableFences<T>(std::sync::Mutex<Vec<(u64, [T; 2])>>);

impl<T> Default for AvailableFences<T> {
    fn default() -> Self { Self(std::sync::Mutex::new(Vec::new())) }
}

impl<T> AvailableFences<T> {
    pub(crate) fn take(&self, device: u64) -> Option<[T; 2]> {
        let mut pairs = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let index = pairs.iter().rposition(|(owner, _)| *owner == device)?;
        Some(pairs.swap_remove(index).1)
    }

    /// Keeps `pair` for reuse when `reusable` and the pool has room; false
    /// when it is released instead (after the lock).
    pub(crate) fn finish(&self, device: u64, pair: [T; 2], reusable: bool) -> bool {
        if reusable {
            let mut pairs = self.0.lock().unwrap_or_else(|e| e.into_inner());
            if pairs.len() < 64 {
                pairs.push((device, pair));
                return true;
            }
        }
        false
    }
}

/// A command record that starts with the C header (`struct wmtcmd_base`).
///
/// # Safety
/// `set_next` writes the header's `next` pointer, which the unix side follows.
pub(crate) unsafe trait ChainRecord: Copy {
    fn set_next(&mut self, next: *const Self);
}

/// Reuse the immediate pass's backing storage across calls. Taking it out
/// leaves an empty scratch for any reentrant encode on the same thread.
pub(crate) fn with_chain_scratch<T, R>(scratch: &std::cell::Cell<Vec<T>>, encode: impl FnOnce(&mut Vec<T>) -> R) -> R {
    let mut chain = scratch.take();
    let result = encode(&mut chain);
    if chain.capacity().saturating_mul(size_of::<T>()) <= MAX_BATCH_BYTES {
        chain.clear();
        scratch.set(chain);
    }
    result
}

/// Links `records` in place into one chain; its head, or null when empty.
pub(crate) fn link_chain<C: ChainRecord>(records: &mut [C]) -> *const C {
    let Some(last) = records.len().checked_sub(1) else { return core::ptr::null() };
    let base = records.as_mut_ptr();
    for i in 0..last {
        // SAFETY: both records are in `records`.
        unsafe { (*base.add(i)).set_next(base.add(i + 1)) };
    }
    // SAFETY: as above.
    unsafe { (*base.add(last)).set_next(core::ptr::null()) };
    base
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Block([u8; 16]);

const BLOCK: usize = size_of::<Block>();
const CHUNK_BYTES: usize = 64 << 10;
/// Chunks kept across [`ByteArena::clear`]; anything past is freed.
const RETAINED_BYTES: usize = 2 * MAX_BATCH_BYTES;

/// One heap allocation of the arena, only reached through its raw pointer
/// so earlier hand-outs stay valid while later ones are written.
struct Chunk {
    base: core::ptr::NonNull<Block>,
    blocks: usize,
}

impl Chunk {
    fn new(bytes: usize) -> Self {
        let blocks = bytes.div_ceil(BLOCK);
        let raw = Box::into_raw(vec![Block([0; BLOCK]); blocks].into_boxed_slice());
        Self { base: core::ptr::NonNull::new(raw.cast()).expect("Box is never null"), blocks }
    }

    fn bytes(&self) -> usize {
        self.blocks * BLOCK
    }
}

// SAFETY: a chunk is the only owner of its allocation; moving it to the
// encode thread moves that ownership with it.
unsafe impl Send for Chunk {}

impl Drop for Chunk {
    fn drop(&mut self) {
        // SAFETY: made by Box::into_raw in `new` with this length.
        drop(unsafe { Box::from_raw(core::ptr::slice_from_raw_parts_mut(self.base.as_ptr(), self.blocks)) });
    }
}

/// Owned storage the unix side reads during a batch's flush: command
/// chains, `setBytes` payloads, labels and render pass infos. Chunked and
/// 16-byte aligned; nothing handed out moves until [`Self::clear`], which
/// keeps the chunks for the next batch (no allocations in steady state).
#[derive(Default)]
pub(crate) struct ByteArena {
    chunks: Vec<Chunk>,
    /// The chunk being filled; the ones after it are spares.
    current: usize,
    offset: usize,
    used: usize,
}

thread_local! {
    // A submission flushes before leaving the buffer open. Its next batch
    // can reuse these empty chunks without keeping any command or resource.
    static PASS_ARENA: std::cell::Cell<ByteArena> = std::cell::Cell::default();
}

impl ByteArena {
    /// `len` bytes, 16-byte aligned, valid until [`Self::clear`].
    fn alloc(&mut self, len: usize) -> *mut u8 {
        let need = len.div_ceil(BLOCK) * BLOCK;
        if let Some(chunk) = self.chunks.get(self.current)
            && chunk.bytes() - self.offset >= need
        {
            // SAFETY: inside the chunk.
            let at = unsafe { chunk.base.as_ptr().cast::<u8>().add(self.offset) };
            self.offset += need;
            self.used += need;
            return at;
        }
        let next = if self.chunks.is_empty() { 0 } else { self.current + 1 };
        match (next..self.chunks.len()).find(|&i| self.chunks[i].bytes() >= need) {
            Some(spare) => self.chunks.swap(next, spare),
            None => self.chunks.insert(next, Chunk::new(need.max(CHUNK_BYTES))),
        }
        self.current = next;
        self.offset = need;
        self.used += need;
        self.chunks[next].base.as_ptr().cast()
    }

    /// A copy of `bytes`.
    pub(crate) fn push_bytes(&mut self, bytes: &[u8]) -> *const u8 {
        let at = self.alloc(bytes.len());
        // SAFETY: a fresh region of `bytes.len()` bytes.
        unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), at, bytes.len()) };
        at
    }

    /// Allocates an uninitialized, 16-byte aligned slice of `len` `T`s directly
    /// in the arena (never moves until [`Self::clear`]).
    pub(crate) fn alloc_uninit_slice<T: Copy>(&mut self, len: usize) -> *mut T {
        const { assert!(align_of::<T>() <= BLOCK) };
        self.alloc(len.checked_mul(size_of::<T>()).expect("arena slice overflow")).cast::<T>()
    }

    /// A copy of `items`.
    pub(crate) fn push_slice<T: Copy>(&mut self, items: &[T]) -> *mut T {
        const { assert!(align_of::<T>() <= BLOCK) };
        let at = self.alloc(size_of_val(items)).cast::<T>();
        // SAFETY: a fresh, aligned region of `items.len()` values.
        unsafe { core::ptr::copy_nonoverlapping(items.as_ptr(), at, items.len()) };
        at
    }

    pub(crate) fn push_value<T: Copy>(&mut self, value: T) -> *mut T {
        self.push_slice(core::slice::from_ref(&value))
    }

    /// Bytes handed out since the last clear (rounded to 16).
    pub(crate) fn len(&self) -> usize {
        self.used
    }

    /// Forgets every hand-out; keeps up to `RETAINED_BYTES` of chunks.
    pub(crate) fn clear(&mut self) {
        let mut kept = 0;
        self.chunks.retain(|chunk| {
            kept += chunk.bytes();
            kept <= RETAINED_BYTES
        });
        self.current = 0;
        self.offset = 0;
        self.used = 0;
    }

    #[cfg(test)]
    fn chunk_count(&self) -> usize {
        self.chunks.len()
    }
}

/// What a batch needs from its command buffer (`CommandBuffer`; a stand-in
/// in the tests).
pub(crate) trait BatchTarget {
    fn raw_handle(&self) -> u64;
    /// The buffer's batch bookkeeping, shared with the encode thread.
    fn batch_state(&self) -> &std::sync::Arc<BatchState>;
    /// The intra-buffer fences (wait, update) of the next encoder, counted as
    /// recorded now: the native stand-in encodes the update even when the
    /// encoder is refused, so advancing at queue time is exact.
    fn queue_encoder(&self) -> ([u64; crate::intra_fence::SLOTS], Option<u64>);
}

/// Batch bookkeeping of one command buffer.
#[derive(Default)]
pub(crate) struct BatchState {
    /// Ops queued and not yet handed to `VM_EncodePasses` or the encode
    /// thread (the ordering guard, [`check_direct`]).
    pub(crate) pending: std::sync::atomic::AtomicU32,
    /// A missing fence stand-in or event can leave GPU waits unsatisfied:
    /// the buffer must not be committed.
    pub(crate) invalid: std::sync::atomic::AtomicBool,
    /// With `VICTORY_METAL_ENCODE_THREAD`: the queue and the ticket of the
    /// last batch of this buffer handed to it (0: none).
    thread: std::sync::OnceLock<std::sync::Arc<crate::encode_thread::EncodeQueue>>,
    pub(crate) ticket: std::sync::atomic::AtomicU64,
    /// Failed ops of replayed batches the batch owner has not collected.
    pub(crate) failures: std::sync::atomic::AtomicU32,
    /// Whether the last op of the last replayed batch was encoded.
    last_done: std::sync::atomic::AtomicBool,
    /// Event ops deferred ([`Self::defer_event`]), and how many (read
    /// without the lock). The lock is held until the ops taken are encoded
    /// or queued, and the count drops to 0 only then: a direct entry point
    /// of another thread (`commit`) waits for them in [`check_direct`].
    deferred: std::sync::Mutex<DeferredEvents>,
    deferred_len: std::sync::atomic::AtomicU32,
}

/// What a deferred op keeps alive until it is encoded or dropped: its
/// event and the native command buffer, whichever Rust owner goes first.
pub(crate) type Kept = std::sync::Arc<dyn std::any::Any + Send + Sync>;

/// Event signals and waits of one command buffer not encoded yet: they go
/// ahead of the next op a batch of the buffer queues ([`OpQueue::push`]),
/// or out in one call before any direct use of it ([`check_direct`]).
#[derive(Default)]
pub(crate) struct DeferredEvents {
    cmdbuf: u64,
    ops: Vec<EncodeOp>,
    /// The command buffer and the events of `ops`, released after them.
    kept: Vec<Kept>,
}

impl BatchState {
    /// Returns once every batch of this buffer handed to the encode thread
    /// has been replayed (at once when none was).
    pub(crate) fn wait_encoded(&self) {
        self.wait_ticket(self.ticket.load(std::sync::atomic::Ordering::Acquire));
    }

    /// Returns once the batch of `ticket` (0: none) has been replayed.
    fn wait_ticket(&self, ticket: u64) {
        if ticket != 0
            && let Some(thread) = self.thread.get()
        {
            thread.wait(ticket);
        }
    }

    fn handed_off(&self, thread: &std::sync::Arc<crate::encode_thread::EncodeQueue>, ticket: u64) {
        self.thread.get_or_init(|| std::sync::Arc::clone(thread));
        self.ticket.store(ticket, std::sync::atomic::Ordering::Release);
        // Release: whoever reads 0 here reads the ticket stored above.
        self.pending.store(0, std::sync::atomic::Ordering::Release);
    }

    /// The deferred-ops lock, for a direct use that waited for the batch of
    /// `waited`, once no batch is ahead of it: `pending` 0 and the last
    /// ticket still `waited`, read under the lock. A batch that took deferred
    /// ops ([`OpQueue::take_deferred`]) stored its `pending` there, and a
    /// hand-off stores the ticket before `pending` drops to 0 (Release).
    /// Else nothing is taken: (`pending`, the last ticket) to wait for.
    fn lock_behind(&self, waited: u64) -> Result<std::sync::MutexGuard<'_, DeferredEvents>, (u32, u64)> {
        let deferred = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        let pending = self.pending.load(std::sync::atomic::Ordering::Acquire);
        let ticket = self.ticket.load(std::sync::atomic::Ordering::Acquire);
        if pending != 0 || ticket != waited {
            return Err((pending, ticket));
        }
        Ok(deferred)
    }

    /// Queues an event op (`event` the handle) of `cmdbuf` behind everything
    /// encoded or queued on it so far, a pass batch's queued ops included:
    /// they leave first ([`OpQueue::push`], [`check_direct`]). `event` and
    /// (the first time) `cmdbuf` keep the handles alive until the op is out.
    pub(crate) fn defer_event(&self, cmdbuf: u64, kind: OpKind, event: u64, value: u64, keep_event: Kept, keep_cmdbuf: impl FnOnce() -> Kept) {
        debug_assert!(matches!(kind, OpKind::SignalEvent | OpKind::WaitEvent));
        let mut deferred = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        if deferred.ops.is_empty() {
            deferred.kept.push(keep_cmdbuf());
        }
        deferred.cmdbuf = cmdbuf;
        deferred.ops.push(EncodeOp { kind: kind as u16, info: event, cmd_head: value, ..Default::default() });
        deferred.kept.push(keep_event);
        self.deferred_len.store(deferred.ops.len() as u32, std::sync::atomic::Ordering::Release);
    }

    /// Runs `out` on the deferred ops under their lock, then empties the
    /// queue. Until `out` returns the count stays non-zero, so a concurrent
    /// [`check_direct`] waits on the lock instead of passing them.
    fn drain_deferred(&self, out: impl FnOnce(u64, Vec<EncodeOp>)) {
        if self.deferred_len.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return;
        }
        self.drain_locked(self.deferred.lock().unwrap_or_else(|e| e.into_inner()), out);
    }

    /// [`Self::drain_deferred`] with the lock already held.
    fn drain_locked(&self, mut deferred: std::sync::MutexGuard<'_, DeferredEvents>, out: impl FnOnce(u64, Vec<EncodeOp>)) {
        let DeferredEvents { cmdbuf, ops, kept } = core::mem::take(&mut *deferred);
        if !ops.is_empty() {
            out(cmdbuf, ops);
        }
        self.deferred_len.store(0, std::sync::atomic::Ordering::Release);
        drop(deferred);
        drop(kept);
    }

    /// Encodes the deferred event ops in `encode` calls of at most
    /// [`MAX_BATCH_OPS`]; from the first op they did not encode on, the
    /// rest goes through `direct` in order. A gap (an op lost before one
    /// encoded) loses an ordering command: the buffer is invalid then.
    pub(crate) fn encode_deferred(&self, encode: Option<EncodePasses>, mut direct: impl FnMut(u64, &EncodeOp)) {
        self.drain_deferred(|cmdbuf, ops| self.encode_ops(encode, &mut direct, cmdbuf, ops));
    }

    /// [`Self::encode_deferred`] for a direct use that waited for the batch
    /// of `waited`, only once no batch is ahead ([`Self::lock_behind`]).
    fn encode_deferred_behind(&self, waited: u64, encode: Option<EncodePasses>, mut direct: impl FnMut(u64, &EncodeOp)) -> Result<(), (u32, u64)> {
        let deferred = self.lock_behind(waited)?;
        self.drain_locked(deferred, |cmdbuf, ops| self.encode_ops(encode, &mut direct, cmdbuf, ops));
        Ok(())
    }

    fn encode_ops(&self, encode: Option<EncodePasses>, direct: &mut impl FnMut(u64, &EncodeOp), cmdbuf: u64, mut ops: Vec<EncodeOp>) {
        let mut done = 0;
        if let Some(encode) = encode {
            for chunk in ops.chunks_mut(MAX_BATCH_OPS) {
                crate::bridge_diet::count(crate::bridge_diet::Counter::EventsFlushes, 1);
                let mut params = EncodePassesParams { cmdbuf, ops: chunk.as_mut_ptr() as u64, count: chunk.len() as u32, ..Default::default() };
                // SAFETY: the buffer and the events (kept with the ops) are live; a synchronous call.
                unsafe { timed_encode_passes(encode, &mut params) };
                let encoded = chunk.iter().take_while(|op| op.status == OP_DONE).count();
                if chunk[encoded..].iter().any(|op| op.status == OP_DONE) {
                    self.invalid.store(true, std::sync::atomic::Ordering::Release);
                    return;
                }
                done += encoded;
                if encoded < chunk.len() {
                    break;
                }
            }
        }
        for op in &ops[done..] {
            direct(cmdbuf, op);
        }
    }

    /// The outcome of a batch replayed on the encode thread.
    pub(crate) fn record(&self, settled: Settled) {
        use std::sync::atomic::Ordering;
        if settled.invalid {
            self.invalid.store(true, Ordering::Release);
        }
        self.failures.fetch_add(settled.failed, Ordering::AcqRel);
        self.last_done.store(settled.last_done, Ordering::Release);
    }
}

/// What one `VM_EncodePasses` call left behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settled {
    pub(crate) failed: u32,
    /// An op was lost without a stand-in ([`BatchState::invalid`]).
    pub(crate) invalid: bool,
    pub(crate) last_done: bool,
}

/// Reads the statuses of one call's `ops`; logs refused ops when `log`.
/// The labels are read from the arena, which must not be cleared yet.
pub(crate) fn settle(ops: &[EncodeOp], params: &EncodePassesParams, log: bool) -> Settled {
    let count = ops.len() as u32;
    // A failed unix call reports nothing done: every op is lost.
    let last_done = ops.last().is_some_and(|op| op.status == OP_DONE);
    let failed = count - params.done.min(count);
    let mut invalid = false;
    if failed != 0 {
        invalid = ops.iter().any(|op| !matches!(op.status, OP_DONE | OP_STANDIN));
        BATCHED_ENCODER_FAILURES.fetch_add(u64::from(failed), std::sync::atomic::Ordering::Relaxed);
        // A stand-in keeps the buffer valid, but its pass is still left out.
        note_refused();
        #[cfg(windows)]
        for op in ops.iter().filter(|op| log && op.status != OP_DONE) {
            let label = if op.label == 0 {
                ""
            } else {
                // SAFETY: a copy of a `&str` in the arena, not cleared yet.
                unsafe { core::str::from_utf8_unchecked(core::slice::from_raw_parts(op.label as *const u8, op.label_length as usize)) }
            };
            tracing::warn!(kind = ?OpKind::from_raw(op.kind), status = op.status, label, "batched encoder refused");
        }
    }
    #[cfg(not(windows))]
    let _ = log;
    Settled { failed, invalid, last_done }
}

static REFUSED: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Sets what runs, on the thread that learns of it, each time the bridge
/// refuses a pass (a batched op left `OP_STANDIN`/`OP_FAILED`, a failed
/// direct pass): what the pass would have written stays unwritten. The
/// first call wins.
pub fn on_refused(hook: fn()) {
    let _ = REFUSED.set(hook);
}

fn note_refused() {
    if let Some(hook) = REFUSED.get() {
        hook();
    }
}

static BATCH_ORDER_VIOLATIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BATCHED_ENCODER_FAILURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Reads and resets the direct encodes made while a batch still held ops
/// of the same command buffer (the proof gate wants 0).
pub fn take_batch_order_violations() -> u64 {
    BATCH_ORDER_VIOLATIONS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// Reads and resets the batched ops that came back `OP_STANDIN`/`OP_FAILED`.
pub fn take_batched_encoder_failures() -> u64 {
    BATCHED_ENCODER_FAILURES.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// The ordering guard of every direct entry point of a command buffer:
/// encoding while its batch still holds ops would put the direct work
/// before them. Counted (and logged once); a debug build stops here.
/// Batches already handed to the encode thread are waited for, then the
/// deferred event ops encoded ([`BatchState::defer_event`]).
pub(crate) fn check_direct(state: &BatchState, site: &'static str) {
    check_direct_with(state, site, out_deferred);
}

/// Encodes the deferred event ops of a direct use; with `behind`, only once
/// no batch is ahead ([`BatchState::lock_behind`]).
#[cfg(windows)]
fn out_deferred(state: &BatchState, behind: Option<u64>) -> Result<(), (u32, u64)> {
    let direct = |cmdbuf: u64, op: &EncodeOp| {
        // SAFETY: the buffer and the event (kept by it) are live.
        unsafe {
            if op.kind == OpKind::SignalEvent as u16 {
                crate::sys::MTLCommandBuffer_encodeSignalEvent(cmdbuf, op.info, op.cmd_head);
            } else {
                crate::sys::MTLCommandBuffer_encodeWaitForEvent(cmdbuf, op.info, op.cmd_head);
            }
        }
    };
    match behind {
        None => {
            state.encode_deferred(passes_export(), direct);
            Ok(())
        }
        Some(waited) => state.encode_deferred_behind(waited, passes_export(), direct),
    }
}

/// Without Metal nothing is encoded; the wait for batches ahead stays.
#[cfg(not(windows))]
fn out_deferred(state: &BatchState, behind: Option<u64>) -> Result<(), (u32, u64)> {
    behind.map_or(Ok(()), |waited| state.lock_behind(waited).map(drop))
}

/// [`check_direct`] with the deferred ops put out by `out` (see [`out_deferred`]).
///
/// After [`check_order`] saw `pending == 0` and waited for a ticket, a
/// batch of another thread may still take deferred ops (an earlier wait)
/// before this call, and an op deferred behind them (a later signal) must
/// not be encoded ahead of that batch. So `out` gets the ticket waited for
/// and takes the deferred ops only when, under their lock, `pending` is 0
/// and the ticket did not move ([`BatchState::lock_behind`]). Else it takes
/// nothing; this waits for that batch (`pending` back to 0, or its ticket
/// replayed) and tries again: every op deferred before this call goes out
/// behind every batch that took earlier ones.
///
/// With a batch already holding ops at entry (an order violation, counted)
/// it keeps the old single pass without waiting: that batch may be this
/// thread's own.
fn check_direct_with(state: &BatchState, site: &'static str, mut out: impl FnMut(&BatchState, Option<u64>) -> Result<(), (u32, u64)>) {
    let (queued, mut waited) = check_order(state, site);
    if queued != 0 {
        let _ = out(state, None);
        return;
    }
    while let Err((pending, ticket)) = out(state, Some(waited)) {
        if pending != 0 {
            std::thread::yield_now();
        } else {
            state.wait_ticket(ticket);
            waited = ticket;
        }
    }
}

/// [`check_direct`] without encoding the deferred event ops: a new batch
/// queues them ahead of its first op instead. Returns the ops queued at
/// entry and the ticket waited for.
fn check_order(state: &BatchState, site: &'static str) -> (u32, u64) {
    let queued = state.pending.load(std::sync::atomic::Ordering::Acquire);
    if queued != 0 {
        BATCH_ORDER_VIOLATIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(windows)]
        {
            static LOGGED: std::sync::Once = std::sync::Once::new();
            LOGGED.call_once(|| tracing::error!(site, queued, "direct encode while a pass batch holds ops"));
        }
        debug_assert!(queued == 0, "{site} while a pass batch holds {queued} ops");
    }
    let ticket = state.ticket.load(std::sync::atomic::Ordering::Acquire);
    state.wait_ticket(ticket);
    (queued, ticket)
}

/// The ops of one command buffer waiting for one `VM_EncodePasses` call,
/// and the arena their chains, payloads and labels live in until then.
/// Flushes itself at [`MAX_BATCH_OPS`] ops or past [`MAX_BATCH_BYTES`], and
/// on drop. Without `encode` the owner encodes pass by pass instead.
///
/// With the encode thread ([`crate::encode_thread`]) a flush hands the ops
/// and the arena to it. `flush`, `finish_last` and the drop wait for those
/// batches, so none outlives the queue or anything the queue borrows.
pub(crate) struct OpQueue<'t, T: BatchTarget> {
    target: &'t T,
    encode: Option<EncodePasses>,
    ops: Vec<EncodeOp>,
    arena: ByteArena,
    failures: u32,
    last_done: bool,
    thread: Option<std::sync::Arc<crate::encode_thread::EncodeQueue>>,
    /// Batches were handed off since the last [`Self::collect`].
    handed_off: bool,
    /// The last batch was handed off: its outcome is in the batch state.
    last_handed_off: bool,
    /// The deferred event ops were taken with room left for one more op
    /// ([`Self::take_deferred`]): the incoming op may write the arena, and
    /// nothing flushes until it is queued. A flush resets it (the arena it
    /// guarded is gone).
    room: bool,
}

impl<'t, T: BatchTarget> OpQueue<'t, T> {
    pub(crate) fn new(target: &'t T, encode: Option<EncodePasses>) -> Self {
        Self::with_thread(target, encode, encode.and_then(|_| crate::encode_thread::active()))
    }

    pub(crate) fn with_thread(
        target: &'t T,
        encode: Option<EncodePasses>,
        thread: Option<std::sync::Arc<crate::encode_thread::EncodeQueue>>,
    ) -> Self {
        // A batching queue takes the deferred event ops ahead of its first op.
        if encode.is_some() {
            check_order(target.batch_state(), "a second pass batch");
        } else {
            check_direct(target.batch_state(), "a second pass batch");
        }
        let arena = encode.map_or_else(ByteArena::default, |_| PASS_ARENA.with(std::cell::Cell::take));
        Self {
            target, encode, ops: Vec::new(), arena, failures: 0, last_done: true,
            thread: thread.filter(|_| encode.is_some()), handed_off: false, last_handed_off: false, room: false,
        }
    }

    pub(crate) fn target(&self) -> &'t T {
        self.target
    }

    /// Whether ops are queued (else the owner encodes directly).
    pub(crate) fn batching(&self) -> bool {
        self.encode.is_some()
    }

    pub(crate) fn len(&self) -> usize {
        self.ops.len()
    }

    /// The arena of the op being built. The deferred event ops go into the
    /// batch first: the flush that makes room for them clears or hands off
    /// the arena, which must happen before the op writes its payloads.
    pub(crate) fn arena(&mut self) -> &mut ByteArena {
        if self.batching() {
            self.take_deferred();
        }
        &mut self.arena
    }

    pub(crate) fn queue_encoder(&self) -> ([u64; crate::intra_fence::SLOTS], Option<u64>) {
        self.target.queue_encoder()
    }

    /// A direct (unbatched) pass of the owner that failed.
    pub(crate) fn note_failure(&mut self) {
        self.failures += 1;
        note_refused();
    }

    /// Whether `VICTORY_METAL_COMPUTE_ENCODE_V3` direct-to-arena compute chain
    /// encoding is enabled (`1`, `on`, `true`; off by default).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn compute_encode_v3_direct_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("VICTORY_METAL_COMPUTE_ENCODE_V3")
                .ok()
                .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
        })
    }

    /// Queues a pass by writing `count` chain records directly into the arena
    /// (`VICTORY_METAL_COMPUTE_ENCODE_V3`: eliminates the intermediate `Vec`
    /// copy). `fill` may allocate payload bytes from the passed [`ByteArena`]
    /// without invalidating the record pointer (chunks never move).
    ///
    /// # Safety
    ///
    /// When `count > 0`, `fill` must initialize all `count` contiguous `C`
    /// records starting at the provided `*mut C` pointer before returning.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) unsafe fn push_pass_direct<C: ChainRecord>(
        &mut self,
        kind: OpKind,
        flags: u16,
        info: u64,
        count: usize,
        label: Option<&str>,
        fill: impl FnOnce(&mut ByteArena, *mut C),
    ) {
        self.take_deferred();
        let head = if count == 0 {
            0
        } else {
            let ptr = self.arena.alloc_uninit_slice::<C>(count);
            fill(&mut self.arena, ptr);
            // SAFETY: `fill` initialized all `count` contiguous records in a
            // fresh arena region that cannot move until `arena.clear()`.
            link_chain(unsafe { core::slice::from_raw_parts_mut(ptr, count) }) as u64
        };
        self.push(kind, flags, info, head, label);
    }

    /// Queues a pass: `chain` is copied into the arena and linked there, so
    /// the caller's vector can be reused right away. The deferred event ops
    /// are taken before the copy (or before the caller's first
    /// [`Self::arena`] write): no flush runs between the pass's first arena
    /// byte and its op.
    pub(crate) fn push_pass<C: ChainRecord>(&mut self, kind: OpKind, flags: u16, info: u64, chain: &[C], label: Option<&str>) {
        self.take_deferred();
        let head = if chain.is_empty() {
            0
        } else {
            let copy = self.arena.push_slice(chain);
            // SAFETY: a fresh arena region holding `chain.len()` records.
            link_chain(unsafe { core::slice::from_raw_parts_mut(copy, chain.len()) }) as u64
        };
        self.push(kind, flags, info, head, label);
    }

    /// Queues an event signal or wait (`info` the event, `value` its value).
    pub(crate) fn push_event(&mut self, kind: OpKind, event: u64, value: u64) {
        debug_assert!(matches!(kind, OpKind::SignalEvent | OpKind::WaitEvent));
        self.take_deferred();
        self.push(kind, 0, event, value, None);
    }

    /// Moves the buffer's deferred event ops into the batch, ahead of the
    /// op being built, leaving room for that op. Once per op: from the
    /// first call until [`Self::push`] the arena holds the op's bytes, so
    /// no flush may run. Event ops another thread defers in that window
    /// follow the op (the next op or direct use takes them).
    fn take_deferred(&mut self) {
        debug_assert!(self.batching(), "ops queued without VM_EncodePasses");
        if self.room {
            return;
        }
        // Deferred event ops of the buffer come before anything queued after
        // them. Each leaves room for the op behind it; pending is set before
        // the deferred count drops, so no direct use slips in between. Their
        // kept handles may go then: the queue borrows the buffer, which
        // keeps its events (`wait_events`) and itself past the flush.
        let target = self.target;
        let state = target.batch_state();
        state.drain_deferred(|cmdbuf, deferred| {
            debug_assert_eq!(cmdbuf, target.raw_handle());
            for op in deferred {
                if self.ops.len() + 1 >= MAX_BATCH_OPS {
                    self.encode_queued();
                }
                self.ops.push(op);
            }
            state.pending.store(self.ops.len() as u32, std::sync::atomic::Ordering::Release);
        });
        // After the drain: its flushes reset the flag.
        self.room = true;
    }

    /// Queues the op [`Self::take_deferred`] made room for.
    fn push(&mut self, kind: OpKind, flags: u16, info: u64, cmd_head: u64, label: Option<&str>) {
        debug_assert!(self.room, "the deferred event ops are taken first");
        self.room = false;
        let (label, label_length) = match label {
            Some(label) if !label.is_empty() => (self.arena.push_bytes(label.as_bytes()) as u64, label.len() as u64),
            _ => (0, 0),
        };
        self.ops.push(EncodeOp { kind: kind as u16, flags, status: OP_PENDING, info, cmd_head, label, label_length });
        self.target.batch_state().pending.store(self.ops.len() as u32, std::sync::atomic::Ordering::Relaxed);
        if self.ops.len() >= MAX_BATCH_OPS || self.arena.len() > MAX_BATCH_BYTES {
            self.encode_queued();
        }
    }

    /// Encodes every queued op in one call. Returns how many ops failed
    /// (`OP_STANDIN`/`OP_FAILED`, or refused direct passes) since the last flush.
    pub(crate) fn flush(&mut self) -> u32 {
        self.encode_in_place();
        core::mem::take(&mut self.failures)
    }

    /// A caller publishing state for the last pass needs that pass's own
    /// result, including when adding it triggered an automatic flush.
    pub(crate) fn finish_last(&mut self) -> bool {
        self.encode_in_place();
        self.last_done
    }

    /// Encodes the queued ops in one call, or hands them to the encode thread.
    pub(crate) fn encode_queued(&mut self) {
        if self.ops.is_empty() {
            return;
        }
        self.room = false;
        if let Some(thread) = &self.thread {
            let encode = self.encode.expect("ops are only queued with VM_EncodePasses");
            let state = self.target.batch_state();
            let (ops, arena) = thread.spare();
            let job = crate::encode_thread::Job {
                encode,
                cmdbuf: self.target.raw_handle(),
                ops: core::mem::replace(&mut self.ops, ops),
                arena: core::mem::replace(&mut self.arena, arena),
                state: std::sync::Arc::clone(state),
            };
            match thread.submit(job) {
                Ok(ticket) => {
                    state.handed_off(thread, ticket);
                    self.handed_off = true;
                    self.last_handed_off = true;
                    return;
                }
                // Closed (shutdown): this and later batches encode here.
                Err(job) => {
                    self.ops = job.ops;
                    self.arena = job.arena;
                    self.thread = None;
                }
            }
        }
        self.encode_now();
    }

    /// The batches on the encode thread, then the queued ops on this thread:
    /// the result is needed now, so a hand-off would only add a wake-up.
    fn encode_in_place(&mut self) {
        self.collect();
        self.encode_now();
    }

    fn encode_now(&mut self) {
        if self.ops.is_empty() {
            return;
        }
        self.room = false;
        let encode = self.encode.expect("ops are only queued with VM_EncodePasses");
        let state = self.target.batch_state();
        // Earlier batches of this buffer may still be on the encode thread.
        state.wait_encoded();
        let count = self.ops.len() as u32;
        let mut params = EncodePassesParams {
            cmdbuf: self.target.raw_handle(),
            ops: self.ops.as_mut_ptr() as u64,
            count,
            ..Default::default()
        };
        // SAFETY: the arena and borrowed objects live through this call.
        unsafe { timed_encode_passes(encode, &mut params) };
        let settled = settle(&self.ops, &params, true);
        self.last_done = settled.last_done;
        self.last_handed_off = false;
        if settled.invalid {
            state.invalid.store(true, std::sync::atomic::Ordering::Release);
        }
        self.failures += settled.failed;
        self.ops.clear();
        self.arena.clear();
        // Release: a direct use reading 0 sees the encode done.
        state.pending.store(0, std::sync::atomic::Ordering::Release);
    }

    /// Waits for the batches handed to the encode thread and takes their
    /// failures and, when the last batch went there, its last op's status.
    fn collect(&mut self) {
        if !self.handed_off {
            return;
        }
        let state = self.target.batch_state();
        state.wait_encoded();
        self.failures += state.failures.swap(0, std::sync::atomic::Ordering::AcqRel);
        if self.last_handed_off {
            self.last_done = state.last_done.load(std::sync::atomic::Ordering::Acquire);
            self.last_handed_off = false;
        }
        self.handed_off = false;
    }
}

impl<T: BatchTarget> Drop for OpQueue<'_, T> {
    fn drop(&mut self) {
        // Nothing the batches borrow may go before they are encoded.
        self.encode_in_place();
        if self.encode.is_some() && !self.arena.chunks.is_empty() {
            self.arena.clear();
            let _ = PASS_ARENA.try_with(|spare| spare.set(core::mem::take(&mut self.arena)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{EncodePassParams, encode};
    use core::mem::offset_of;

    /// The scope bits are `winemetal.h`'s, which `winemetal_unix.c` casts to
    /// `MTLBarrierScope`: a buffer barrier never names textures, a full one
    /// names both.
    #[test]
    fn compute_barrier_scope_matches_winemetal() {
        let header = include_str!("../../../native/victorymetal/src/winemetal.h");
        assert!(header.contains("WMTBarrierScopeBuffers = 1,"));
        assert!(header.contains("WMTBarrierScopeTextures = 2,"));
        assert_eq!(super::compute_barrier_scope(true), 1);
        assert_eq!(super::compute_barrier_scope(true) & super::BARRIER_SCOPE_TEXTURES, 0);
        assert_eq!(super::compute_barrier_scope(false), 3);
    }

    /// Field for field the C struct of pass.h (its `_Static_assert`s check the same offsets).
    #[test]
    fn params_match_the_c_layout() {
        assert_eq!(size_of::<EncodePassParams>(), 48);
        assert_eq!(offset_of!(EncodePassParams, cmdbuf), 0);
        assert_eq!(offset_of!(EncodePassParams, info), 8);
        assert_eq!(offset_of!(EncodePassParams, cmd_head), 16);
        assert_eq!(offset_of!(EncodePassParams, label), 24);
        assert_eq!(offset_of!(EncodePassParams, label_length), 32);
        assert_eq!(offset_of!(EncodePassParams, encoder), 40);
        let header = include_str!("../../../native/victorymetal/src/pass.h");
        for line in [
            "sizeof(struct vm_encode_pass_params) == 48",
            "offsetof(struct vm_encode_pass_params, cmd_head) == 16",
            "offsetof(struct vm_encode_pass_params, label_length) == 32",
            "offsetof(struct vm_encode_pass_params, encoder) == 40",
        ] {
            assert!(header.contains(line), "pass.h asserts {line}");
        }
    }

    #[test]
    fn disjoint_buffer_writes_and_copies_cross_only_internal_barriers() {
        use super::{buffer_blit_run, BlitRange, BufferBlit::*};
        let range = |buffer, offset| BlitRange { buffer, offset, len: 4 };
        let write = Write(range(1, 0));
        let copy = Copy { src: range(1, 4), dst: range(1, 8) };
        assert_eq!(buffer_blit_run([write, Barrier, copy, Barrier].into_iter()), 3);
        for conflict in [
            Copy { src: range(1, 0), dst: range(1, 32) },
            Write(range(1, 4)),
            Write(range(1, 9)),
            Write(range(2, 64)), // another mapping of the same pages
        ] {
            assert_eq!(buffer_blit_run([write, Barrier, copy, Barrier, conflict].into_iter()), 3);
        }
    }

    #[test]
    fn a_label_is_passed_by_address_and_length() {
        let label = "dispatches=3 first_cs=abc";
        let params = EncodePassParams::new(0x10, 1, 0x20, Some(label));
        assert_eq!(
            (params.label, params.label_length),
            (label.as_ptr() as u64, label.len() as u64)
        );
        assert_eq!(EncodePassParams::new(0x10, 0, 0, None).label, 0);
    }

    #[test]
    fn pass_call_time_is_taken_and_reset() {
        super::ENCODE_CROSS_NS.store(1_500, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(super::take_encode_cross_ns(), 1_500);
        assert_eq!(super::take_encode_cross_ns(), 0);
    }

    /// The pass counts as encoded only when the bridge returned an encoder.
    #[test]
    fn a_pass_needs_the_encoder_back() {
        unsafe extern "C" fn made(params: *mut EncodePassParams) -> i32 {
            // SAFETY: the test passes a live value.
            unsafe { (*params).encoder = 0xE };
            1
        }
        unsafe extern "C" fn refused(_: *mut EncodePassParams) -> i32 {
            0
        }
        let mut params = EncodePassParams::new(0x10, 0, 0, None);
        // SAFETY: the stand-ins read nothing behind the handles.
        assert!(unsafe { encode(made, &mut params) });
        assert_eq!(params.encoder, 0xE);
        let mut params = EncodePassParams::new(0x10, 0, 0, None);
        assert!(!unsafe { encode(refused, &mut params) });
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;
    use core::mem::offset_of;
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const HEADER: &str = include_str!("../../../native/victorymetal/src/pass.h");
    const CMDBUF: u64 = 0xCB00;
    const FENCES: [u64; 2] = [0xF0, 0xF1];

    /// Field for field `struct vm_encode_op` / `struct vm_encode_passes_params`
    /// and the enum values of pass.h.
    #[test]
    fn batch_layout_matches_pass_h() {
        assert_eq!(size_of::<EncodeOp>(), 40);
        assert_eq!(offset_of!(EncodeOp, kind), 0);
        assert_eq!(offset_of!(EncodeOp, flags), 2);
        assert_eq!(offset_of!(EncodeOp, status), 4);
        assert_eq!(offset_of!(EncodeOp, info), 8);
        assert_eq!(offset_of!(EncodeOp, cmd_head), 16);
        assert_eq!(offset_of!(EncodeOp, label), 24);
        assert_eq!(offset_of!(EncodeOp, label_length), 32);
        assert_eq!(size_of::<EncodePassesParams>(), 32);
        assert_eq!(offset_of!(EncodePassesParams, ops), 8);
        assert_eq!(offset_of!(EncodePassesParams, count), 16);
        assert_eq!(offset_of!(EncodePassesParams, flags), 20);
        assert_eq!(offset_of!(EncodePassesParams, done), 24);
        assert_eq!(offset_of!(EncodePassesParams, failed), 28);
        for line in [
            "sizeof(struct vm_encode_op) == 40",
            "offsetof(struct vm_encode_op, status) == 4",
            "offsetof(struct vm_encode_op, info) == 8",
            "offsetof(struct vm_encode_op, label_length) == 32",
            "sizeof(struct vm_encode_passes_params) == 32",
            "offsetof(struct vm_encode_passes_params, count) == 16",
            "offsetof(struct vm_encode_passes_params, done) == 24",
            "#define VM_UNIX_ENCODE_PASSES 163",
            "#define VM_ENCODE_OP_CONCURRENT 0x1",
            "uint32_t VM_EncodePasses(struct vm_encode_passes_params *params);",
        ] {
            assert!(HEADER.contains(line), "pass.h has {line}");
        }
        assert_eq!(OP_CONCURRENT, 0x1);
        for (name, kind) in [
            ("COMPUTE", OpKind::Compute),
            ("RENDER", OpKind::Render),
            ("BLIT", OpKind::Blit),
            ("SIGNAL_EVENT", OpKind::SignalEvent),
            ("WAIT_EVENT", OpKind::WaitEvent),
        ] {
            let line = format!("VM_ENCODE_OP_{name} = {},", kind as u16);
            assert!(HEADER.contains(&line), "pass.h has {line}");
            assert_eq!(OpKind::from_raw(kind as u16), Some(kind));
        }
        assert_eq!(OpKind::from_raw(0), None);
        for (name, status) in [("PENDING", OP_PENDING), ("DONE", OP_DONE), ("STANDIN", OP_STANDIN), ("FAILED", OP_FAILED)] {
            let line = format!("VM_ENCODE_OP_{name} = {status},");
            assert!(HEADER.contains(&line), "pass.h has {line}");
        }
    }

    #[test]
    fn batching_queues_passes() {
        let target = FakeTarget::default();
        let mut queue = OpQueue::new(&target, None);
        assert!(!queue.batching());
        assert_eq!(queue.flush(), 0);
        queue.note_failure();
        assert_eq!(queue.flush(), 1, "direct failures show at the next flush");
        assert_eq!(queue.flush(), 0);
    }

    /// A record with the `wmtcmd_base` header: a fence wait/update, or a
    /// payload by address (as `setBytes`).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FakeCommand {
        type_: u16,
        reserved: [u16; 3],
        next: *const FakeCommand,
        payload: u64,
        length: u64,
    }

    const FAKE_WAIT: u16 = 100;
    const FAKE_UPDATE: u16 = 101;
    const FAKE_BYTES: u16 = 102;

    impl FakeCommand {
        fn new(type_: u16, payload: u64, length: u64) -> Self {
            Self { type_, reserved: [0; 3], next: core::ptr::null(), payload, length }
        }
    }

    // SAFETY: the header is at offset zero, as in the C records.
    unsafe impl ChainRecord for FakeCommand {
        fn set_next(&mut self, next: *const Self) {
            self.next = next;
        }
    }

    /// The command buffer side: the fence pair of `intra_fence` per encoder.
    #[derive(Default)]
    struct FakeTarget {
        state: std::sync::Arc<BatchState>,
        encoders: AtomicUsize,
        independent_pair: bool,
    }

    impl BatchTarget for FakeTarget {
        fn raw_handle(&self) -> u64 {
            CMDBUF
        }

        fn batch_state(&self) -> &std::sync::Arc<BatchState> {
            &self.state
        }

        fn queue_encoder(&self) -> ([u64; crate::intra_fence::SLOTS], Option<u64>) {
            let index = self.encoders.fetch_add(1, Ordering::Relaxed);
            let (wait, update) = crate::intra_fence::fence_indices(index);
            let mut waits = [0; crate::intra_fence::SLOTS];
            if self.independent_pair && index <= 2 {
                if index == 2 { waits[..2].copy_from_slice(&FENCES); }
                return (waits, Some(0xF0 + index as u64));
            }
            waits[0] = wait.map_or(0, |i| FENCES[i]);
            (waits, Some(FENCES[update]))
        }
    }

    impl FakeTarget {
        /// What `CommandBuffer::encode_pass` does first.
        fn encode_pass_direct(&self) {
            check_direct(&self.state, "CommandBuffer::encode_pass");
        }

        fn pending(&self) -> u32 {
            self.state.pending.load(Ordering::Relaxed)
        }

        fn invalid(&self) -> bool {
            self.state.invalid.load(Ordering::Acquire)
        }
    }

    /// One op as the stand-in bridge read it.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Seen {
        kind: OpKind,
        flags: u16,
        info: u64,
        /// Events: the value.
        value: u64,
        label: String,
        /// (record type, fence or payload bytes).
        chain: Vec<(u16, Vec<u8>)>,
    }

    impl Seen {
        fn fences(&self) -> (Option<u64>, Option<u64>) {
            let fence = |(type_, bytes): &(u16, Vec<u8>), want| {
                (*type_ == want).then(|| u64::from_le_bytes(bytes[..8].try_into().unwrap()))
            };
            (self.chain.first().and_then(|c| fence(c, FAKE_WAIT)), self.chain.last().and_then(|c| fence(c, FAKE_UPDATE)))
        }
    }

    thread_local! {
        static CALLS: RefCell<Vec<Vec<Seen>>> = const { RefCell::new(Vec::new()) };
    }

    fn take_calls() -> Vec<Vec<Seen>> {
        CALLS.with(|calls| core::mem::take(&mut *calls.borrow_mut()))
    }

    /// `VM_EncodePasses` without Metal: reads every op and its chain as the
    /// unix side would; an op labeled "refuse" comes back as a stand-in.
    unsafe extern "C" fn fake_encode_passes(params: *mut EncodePassesParams) -> u32 {
        // SAFETY: the queue passes live params, ops and chains.
        let params = unsafe { &mut *params };
        assert_eq!((params.cmdbuf, params.flags, params.done, params.failed), (CMDBUF, 0, 0, 0));
        // SAFETY: as above.
        let ops = unsafe { core::slice::from_raw_parts_mut(params.ops as *mut EncodeOp, params.count as usize) };
        let mut seen = Vec::new();
        for op in ops.iter_mut() {
            assert_eq!(op.status, OP_PENDING);
            let kind = OpKind::from_raw(op.kind).expect("a known kind");
            let label = if op.label == 0 {
                String::new()
            } else {
                // SAFETY: label bytes in the arena.
                String::from_utf8(unsafe { core::slice::from_raw_parts(op.label as *const u8, op.label_length as usize) }.to_vec()).unwrap()
            };
            let mut chain = Vec::new();
            let mut value = 0;
            if matches!(kind, OpKind::SignalEvent | OpKind::WaitEvent) {
                value = op.cmd_head;
            } else {
                let mut at = op.cmd_head as *const FakeCommand;
                while !at.is_null() {
                    // SAFETY: a linked chain in the arena.
                    let record = unsafe { &*at };
                    let bytes = if record.type_ == FAKE_BYTES {
                        // SAFETY: a payload copy in the arena.
                        unsafe { core::slice::from_raw_parts(record.payload as *const u8, record.length as usize) }.to_vec()
                    } else {
                        record.payload.to_le_bytes().to_vec()
                    };
                    chain.push((record.type_, bytes));
                    at = record.next;
                }
            }
            if label == "refuse" || label == "no stand-in" {
                op.status = if label == "refuse" { OP_STANDIN } else { OP_FAILED };
                params.failed += 1;
            } else {
                op.status = OP_DONE;
                params.done += 1;
            }
            seen.push(Seen { kind, flags: op.flags, info: op.info, value, label, chain });
        }
        CALLS.with(|calls| calls.borrow_mut().push(seen));
        params.done
    }

    /// The unix call itself failed: the thunk reports nothing done.
    unsafe extern "C" fn failed_call(_: *mut EncodePassesParams) -> u32 {
        0
    }

    #[test]
    fn immediate_chain_reuses_storage_without_aliasing_a_nested_encode() {
        let scratch = std::cell::Cell::new(Vec::<u64>::new());
        let first = with_chain_scratch(&scratch, |chain| {
            chain.push(7);
            with_chain_scratch(&scratch, |nested| {
                nested.push(8);
                assert_ne!(nested.as_ptr(), chain.as_ptr());
            });
            assert_eq!(chain, &[7]);
            chain.as_ptr()
        });
        with_chain_scratch(&scratch, |chain| {
            assert_eq!(chain.as_ptr(), first);
            assert!(chain.is_empty());
            chain.reserve(MAX_BATCH_BYTES / size_of::<u64>() + 1);
        });
        assert_eq!(scratch.take().capacity(), 0);
    }

    #[test]
    fn immediate_barrier_crosses_once_in_order_and_reports_the_pending_suffix() {
        assert_eq!(unsafe { encode_event_pair(fake_encode_passes, CMDBUF, 123, u64::MAX) }, 2);
        let calls = take_calls();
        assert_eq!(calls.len(), 1);
        let ops: Vec<_> = calls[0].iter().map(|op| (op.kind, op.info, op.value)).collect();
        assert_eq!(ops, [(OpKind::SignalEvent, 123, u64::MAX), (OpKind::WaitEvent, 123, u64::MAX)]);
        unsafe extern "C" fn signal_only(params: *mut EncodePassesParams) -> u32 {
            unsafe { (*((*params).ops as *mut EncodeOp)).status = OP_DONE; }
            1
        }
        assert_eq!(unsafe { encode_event_pair(signal_only, CMDBUF, 123, 9) }, 1);
        assert_eq!(unsafe { encode_event_pair(failed_call, CMDBUF, 123, 9) }, 0);
    }

    #[test]
    fn fence_pool_says_whether_it_kept_a_pair() {
        let pool = AvailableFences::default();
        assert!(!pool.finish(1, [0u8, 1], false), "not reusable: released");
        assert!(pool.finish(1, [2u8, 3], true), "kept");
        for _ in 1..64 { assert!(pool.finish(1, [4u8, 5], true)); }
        assert!(!pool.finish(1, [6u8, 7], true), "full: released");
        assert_eq!(pool.take(1), Some([4, 5]), "the newest pair goes out first");
    }

    /// Bridge diet: deferred event ops lead the next op a batching queue of
    /// the buffer takes, in the same call; none crosses on its own.
    #[test]
    fn deferred_events_lead_the_next_batched_op() {
        let target = FakeTarget::default();
        defer(&target.state, OpKind::WaitEvent, 0xE1, 3);
        defer(&target.state, OpKind::WaitEvent, 0xE2, 4);
        let mut queue = OpQueue::with_thread(&target, Some(fake_encode_passes), None);
        let mut scratch = Vec::new();
        queue_pass(&mut queue, &mut scratch, OpKind::Compute, 0, &[1; 64], Some("first"));
        assert!(take_calls().is_empty(), "nothing crosses before the flush");
        assert_eq!(target.pending(), 3);
        assert_eq!(queue.flush(), 0);
        // Deferred after a flush: ahead of the next op of the same queue.
        defer(&target.state, OpKind::SignalEvent, 0xE3, 5);
        queue.push_event(OpKind::WaitEvent, 0xE4, 6);
        assert_eq!(queue.flush(), 0);
        let calls: Vec<Vec<_>> = take_calls().iter()
            .map(|ops| ops.iter().map(|op| (op.kind, op.value, op.label.clone())).collect())
            .collect();
        assert_eq!(calls, [
            vec![(OpKind::WaitEvent, 3, String::new()), (OpKind::WaitEvent, 4, String::new()), (OpKind::Compute, 0, "first".into())],
            vec![(OpKind::SignalEvent, 5, String::new()), (OpKind::WaitEvent, 6, String::new())],
        ]);
        drop(queue);
        assert!(take_calls().is_empty());
        assert!(!target.invalid());
    }

    /// Deferred event ops with no batch to join cross in one call before the
    /// next direct use; what the call did not encode goes direct, in order.
    #[test]
    fn deferred_events_cross_once_before_direct_use() {
        let state = BatchState::default();
        let mut direct = Vec::new();
        state.encode_deferred(Some(fake_encode_passes), |_, _| panic!("nothing was deferred"));
        assert!(take_calls().is_empty(), "nothing deferred: no call");
        defer(&state, OpKind::SignalEvent, 0xE1, 1);
        defer(&state, OpKind::WaitEvent, 0xE1, 1);
        state.encode_deferred(Some(fake_encode_passes), |cb, op| direct.push((cb, op.kind, op.info, op.cmd_head)));
        let calls = take_calls();
        assert_eq!(calls.len(), 1);
        let ops: Vec<_> = calls[0].iter().map(|op| (op.kind, op.info, op.value)).collect();
        assert_eq!(ops, [(OpKind::SignalEvent, 0xE1, 1), (OpKind::WaitEvent, 0xE1, 1)]);
        assert!(direct.is_empty());
        state.encode_deferred(Some(fake_encode_passes), |_, _| panic!("taken once"));
        assert!(take_calls().is_empty());
        // The unix call failed: every op goes direct, in order.
        defer(&state, OpKind::WaitEvent, 0xE2, 5);
        defer(&state, OpKind::SignalEvent, 0xE3, 6);
        state.encode_deferred(Some(failed_call), |cb, op| direct.push((cb, op.kind, op.info, op.cmd_head)));
        // Without VM_EncodePasses: direct as well.
        defer(&state, OpKind::WaitEvent, 0xE4, 7);
        state.encode_deferred(None, |cb, op| direct.push((cb, op.kind, op.info, op.cmd_head)));
        assert_eq!(direct, [
            (CMDBUF, OpKind::WaitEvent as u16, 0xE2, 5),
            (CMDBUF, OpKind::SignalEvent as u16, 0xE3, 6),
            (CMDBUF, OpKind::WaitEvent as u16, 0xE4, 7),
        ]);
        assert!(!state.invalid.load(std::sync::atomic::Ordering::Acquire));
    }

    /// [`BatchState::defer_event`] as `CommandBuffer` calls it: the event
    /// and the buffer kept by stand-ins.
    fn defer(state: &BatchState, kind: OpKind, event: u64, value: u64) {
        state.defer_event(CMDBUF, kind, event, value, std::sync::Arc::new(event), || -> Kept { std::sync::Arc::new(CMDBUF) });
    }

    fn values(calls: &[Vec<Seen>]) -> Vec<u64> {
        calls.iter().flatten().map(|op| op.value).collect()
    }

    /// No call carries more than [`MAX_BATCH_OPS`] ops, on the direct flush
    /// and when a batch takes the deferred ops (room left for its own op).
    #[test]
    fn deferred_events_split_at_max_batch_ops() {
        for (n, direct_calls, batch_calls) in [(255, vec![255], vec![256]), (256, vec![256], vec![255, 2]), (257, vec![256, 1], vec![255, 3])] {
            let state = BatchState::default();
            for value in 0..n {
                defer(&state, OpKind::WaitEvent, 0xE0, value);
            }
            state.encode_deferred(Some(fake_encode_passes), |_, _| panic!("{n}: every op encoded"));
            let calls = take_calls();
            assert_eq!(calls.iter().map(Vec::len).collect::<Vec<_>>(), direct_calls, "{n} direct");
            assert_eq!(values(&calls), (0..n).collect::<Vec<_>>());
            assert_eq!(state.deferred_len.load(std::sync::atomic::Ordering::Acquire), 0);

            let target = FakeTarget::default();
            for value in 0..n {
                defer(&target.state, OpKind::WaitEvent, 0xE0, value);
            }
            let mut queue = OpQueue::with_thread(&target, Some(fake_encode_passes), None);
            queue.push_event(OpKind::SignalEvent, 0xE1, 1_000);
            assert_eq!(queue.flush(), 0);
            let calls = take_calls();
            assert_eq!(calls.iter().map(Vec::len).collect::<Vec<_>>(), batch_calls, "{n} batched");
            assert_eq!(values(&calls), (0..n).chain([1_000]).collect::<Vec<_>>());
            assert_eq!(target.pending(), 0);
            assert!(!target.invalid() && !state.invalid.load(std::sync::atomic::Ordering::Acquire));
        }
    }

    /// An op of a later call refused: it and everything after go direct.
    #[test]
    fn deferred_events_past_a_refused_chunk_go_direct() {
        unsafe extern "C" fn first_chunk_only(params: *mut EncodePassesParams) -> u32 {
            static CALLS: AtomicUsize = AtomicUsize::new(0);
            if CALLS.fetch_add(1, Ordering::Relaxed) != 0 { return 0; }
            // SAFETY: as in fake_encode_passes.
            unsafe { fake_encode_passes(params) }
        }
        let state = BatchState::default();
        for value in 0..MAX_BATCH_OPS as u64 + 2 {
            defer(&state, OpKind::WaitEvent, 0xE0, value);
        }
        let mut direct = Vec::new();
        state.encode_deferred(Some(first_chunk_only), |_, op| direct.push(op.cmd_head));
        assert_eq!(take_calls().iter().map(Vec::len).collect::<Vec<_>>(), [MAX_BATCH_OPS]);
        assert_eq!(direct, [MAX_BATCH_OPS as u64, MAX_BATCH_OPS as u64 + 1]);
        assert!(!state.invalid.load(Ordering::Acquire));
    }

    /// Deferred while a batch holds ops: out after them, never ahead.
    #[test]
    fn deferred_events_follow_the_ops_a_batch_holds() {
        let target = FakeTarget::default();
        let mut queue = OpQueue::with_thread(&target, Some(fake_encode_passes), None);
        queue.push_event(OpKind::SignalEvent, 0xE1, 1);
        assert_eq!(target.pending(), 1);
        defer(&target.state, OpKind::WaitEvent, 0xE2, 2);
        queue.push_event(OpKind::SignalEvent, 0xE1, 3);
        // Flushed with nothing behind: the next direct use takes it.
        defer(&target.state, OpKind::WaitEvent, 0xE2, 4);
        assert_eq!(queue.flush(), 0);
        let mut direct = Vec::new();
        target.state.encode_deferred(Some(fake_encode_passes), |_, op| direct.push(op.cmd_head));
        assert!(direct.is_empty());
        assert_eq!(values(&take_calls()), [1, 2, 3, 4]);
    }

    /// The event and the buffer stay alive until the deferred op is out.
    #[test]
    fn deferred_ops_keep_their_event_and_buffer() {
        let state = BatchState::default();
        let event = std::sync::Arc::new(0xE1u64);
        let buffer = std::sync::Arc::new(CMDBUF);
        let keep_buffer = || -> Kept { buffer.clone() };
        state.defer_event(CMDBUF, OpKind::SignalEvent, 0xE1, 1, event.clone(), keep_buffer);
        state.defer_event(CMDBUF, OpKind::WaitEvent, 0xE1, 1, event.clone(), keep_buffer);
        assert_eq!((std::sync::Arc::strong_count(&event), std::sync::Arc::strong_count(&buffer)), (3, 2), "the buffer once");
        state.encode_deferred(None, |_, _| {
            assert_eq!(std::sync::Arc::strong_count(&event), 3, "kept through the encode");
        });
        assert_eq!((std::sync::Arc::strong_count(&event), std::sync::Arc::strong_count(&buffer)), (1, 1));
    }

    /// A direct use on another thread (`commit`) waits until deferred ops
    /// taken by a flush are encoded: the count drops only after.
    #[test]
    fn a_concurrent_direct_use_waits_for_a_deferred_flush() {
        let state = std::sync::Arc::new(BatchState::default());
        defer(&state, OpKind::WaitEvent, 0xE1, 1);
        let encoded = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (inside, entered) = std::sync::mpsc::channel();
        let flusher = {
            let (state, encoded) = (state.clone(), encoded.clone());
            std::thread::spawn(move || state.drain_deferred(|_, ops| {
                assert_eq!(ops.len(), 1);
                assert_ne!(state.deferred_len.load(Ordering::Acquire), 0, "still counted while encoding");
                inside.send(()).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(50));
                encoded.store(true, Ordering::Release);
            }))
        };
        entered.recv().unwrap();
        state.encode_deferred(None, |_, _| panic!("taken by the flusher"));
        assert!(encoded.load(Ordering::Acquire), "the direct use waited for the flush");
        flusher.join().unwrap();
    }

    /// The race of a direct use (`commit`) and a batch of another thread:
    /// the guard saw no batch (`pending == 0`, no ticket), then the batch
    /// took the deferred wait before the guard's drain. The direct use
    /// waits until that batch is encoded (held here, flushed after a pause).
    #[test]
    fn a_direct_use_waits_for_a_held_batch_that_took_the_deferred_ops() {
        static ENCODED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        unsafe extern "C" fn marking(params: *mut EncodePassesParams) -> u32 {
            // SAFETY: as in fake_encode_passes.
            let done = unsafe { fake_encode_passes(params) };
            ENCODED.store(true, Ordering::Release);
            done
        }
        let target = &FakeTarget::default();
        defer(&target.state, OpKind::WaitEvent, 0xE1, 1);
        let (go, went) = std::sync::mpsc::channel();
        let (took, taken) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let producer = scope.spawn(move || {
                went.recv().unwrap();
                let mut queue = OpQueue::with_thread(target, Some(marking), None);
                queue.push_event(OpKind::SignalEvent, 0xE2, 2);
                assert_eq!(target.pending(), 2, "the deferred wait went into the batch");
                took.send(()).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(50));
                assert_eq!(queue.flush(), 0);
                values(&take_calls())
            });
            let mut first = true;
            check_direct_with(&target.state, "CommandBuffer::commit", |state, behind| {
                if core::mem::take(&mut first) {
                    // Paused past the guard: the batch takes the ops now.
                    go.send(()).unwrap();
                    taken.recv().unwrap();
                }
                state.encode_deferred_behind(behind.expect("no batch at entry"), None, |_, _| panic!("taken by the batch"))
            });
            assert!(ENCODED.load(Ordering::Acquire), "the direct use went on only after the batch was encoded");
            assert_eq!(producer.join().unwrap(), [1, 2]);
        });
        assert_eq!(target.pending(), 0);
    }

    /// As above, the batch handed to the encode thread right after taking
    /// the deferred wait: `pending` is 0 again but the ticket moved, and the
    /// direct use waits for that ticket.
    #[test]
    fn a_direct_use_waits_for_a_handed_off_batch_that_took_the_deferred_ops() {
        static REPLAYED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        unsafe extern "C" fn slow(params: *mut EncodePassesParams) -> u32 {
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: as in fake_encode_passes.
            let done = unsafe { fake_encode_passes(params) };
            REPLAYED.store(true, Ordering::Release);
            done
        }
        let thread = crate::encode_thread::EncodeQueue::spawn(2, None).unwrap();
        let target = &FakeTarget::default();
        defer(&target.state, OpKind::WaitEvent, 0xE1, 1);
        let (go, went) = std::sync::mpsc::channel();
        let (took, taken) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let encode_thread = std::sync::Arc::clone(&thread);
            let producer = scope.spawn(move || {
                went.recv().unwrap();
                let mut queue = OpQueue::with_thread(target, Some(slow), Some(encode_thread));
                queue.push_event(OpKind::SignalEvent, 0xE2, 2);
                queue.encode_queued();
                assert_eq!(target.pending(), 0, "handed off");
                took.send(()).unwrap();
                assert_eq!(queue.flush(), 0);
            });
            let mut first = true;
            check_direct_with(&target.state, "CommandBuffer::commit", |state, behind| {
                if core::mem::take(&mut first) {
                    go.send(()).unwrap();
                    taken.recv().unwrap();
                }
                state.encode_deferred_behind(behind.expect("no batch at entry"), None, |_, _| panic!("taken by the batch"))
            });
            assert!(REPLAYED.load(Ordering::Acquire), "the direct use waited for the handed-off ticket");
            producer.join().unwrap();
        });
        assert!(!target.invalid());
        thread.close();
    }

    /// The race of the review: the guard saw no batch, then a batch took the
    /// deferred wait and its thread deferred a signal behind it before the
    /// guard's drain. The direct use leaves the signal deferred until the
    /// batch holding the wait is encoded: the wait goes first, never after.
    #[test]
    fn a_direct_use_encodes_a_later_deferred_op_only_behind_the_batch_that_took_an_earlier_one() {
        static ORDER: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
        unsafe extern "C" fn recording(params: *mut EncodePassesParams) -> u32 {
            // SAFETY: as in fake_encode_passes.
            let done = unsafe { fake_encode_passes(params) };
            ORDER.lock().unwrap().extend(values(&take_calls()));
            done
        }
        let target = &FakeTarget::default();
        defer(&target.state, OpKind::WaitEvent, 0xE1, 1);
        let (go, went) = std::sync::mpsc::channel();
        let (took, taken) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let producer = scope.spawn(move || {
                went.recv().unwrap();
                let mut queue = OpQueue::with_thread(target, Some(recording), None);
                queue.push_event(OpKind::SignalEvent, 0xE2, 2);
                assert_eq!(target.pending(), 2, "the deferred wait went into the batch");
                defer(&target.state, OpKind::SignalEvent, 0xE3, 3);
                took.send(()).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(50));
                assert_eq!(queue.flush(), 0);
            });
            let mut first = true;
            check_direct_with(&target.state, "CommandBuffer::commit", |state, behind| {
                if core::mem::take(&mut first) {
                    go.send(()).unwrap();
                    taken.recv().unwrap();
                }
                state.encode_deferred_behind(behind.expect("no batch at entry"), None, |_, op| ORDER.lock().unwrap().push(op.cmd_head))
            });
            producer.join().unwrap();
        });
        assert_eq!(*ORDER.lock().unwrap(), [1, 2, 3], "the wait is encoded before the later signal");
        assert_eq!(target.state.deferred_len.load(Ordering::Acquire), 0);
        assert_eq!(target.pending(), 0);
        assert!(!target.invalid());
    }

    /// The deferred ops ahead of a pass fill the batch (255, 256, 257 of
    /// them): the flush that makes room runs before the pass writes the
    /// arena, so its chain, payload and label arrive byte for byte.
    #[test]
    fn a_pass_behind_a_full_batch_of_deferred_events_keeps_its_arena_bytes() {
        let payload: Vec<u8> = (0..200u8).collect();
        let label = Some("the pass label");
        let reference = {
            let target = FakeTarget::default();
            let mut queue = OpQueue::with_thread(&target, Some(fake_encode_passes), None);
            queue_pass(&mut queue, &mut Vec::new(), OpKind::Compute, 0, &payload, label);
            assert_eq!(queue.flush(), 0);
            take_calls().concat().pop().expect("the pass")
        };
        assert!(reference.chain.contains(&(FAKE_BYTES, payload.clone())));
        assert_eq!(reference.label, "the pass label");
        for (n, calls) in [(255, vec![256]), (256, vec![255, 2]), (257, vec![255, 3])] {
            let target = FakeTarget::default();
            for value in 0..n {
                defer(&target.state, OpKind::WaitEvent, 0xE0, value);
            }
            let mut queue = OpQueue::with_thread(&target, Some(fake_encode_passes), None);
            queue_pass(&mut queue, &mut Vec::new(), OpKind::Compute, 0, &payload, label);
            assert_eq!(queue.flush(), 0, "{n}");
            let seen = take_calls();
            assert_eq!(seen.iter().map(Vec::len).collect::<Vec<_>>(), calls, "{n}");
            let mut ops = seen.concat();
            assert_eq!(ops.pop().as_ref(), Some(&reference), "{n}: the pass's chain, payload and label");
            assert_eq!(ops.iter().map(|op| op.value).collect::<Vec<_>>(), (0..n).collect::<Vec<_>>(), "{n}");
            assert_eq!(target.pending(), 0);
            assert!(!target.invalid());
        }
    }

    #[test]
    fn fence_pool_reuses_completed_pairs_on_their_device_and_releases_all_owners() {
        use std::rc::Rc;
        let owners = Rc::new(());
        let pair = || [owners.clone(), owners.clone()];
        let pool = AvailableFences::default();
        pool.finish(1, pair(), false);
        assert_eq!(Rc::strong_count(&owners), 1);
        pool.finish(1, pair(), true);
        assert!(pool.take(2).is_none());
        let checked_out = pool.take(1).unwrap();
        assert!(pool.take(1).is_none());
        pool.finish(1, checked_out, true);
        for _ in 0..70 { pool.finish(2, pair(), true); }
        assert_eq!(Rc::strong_count(&owners), 1 + 64 * 2);
        drop(pool);
        assert_eq!(Rc::strong_count(&owners), 1);
    }

    /// What `PassBatch::compute` does: fences at queue time, the payload
    /// copied into the arena, the chain wait-first and update-last.
    fn queue_pass(
        queue: &mut OpQueue<'_, FakeTarget>,
        scratch: &mut Vec<FakeCommand>,
        kind: OpKind,
        flags: u16,
        payload: &[u8],
        label: Option<&str>,
    ) {
        let (waits, update) = queue.queue_encoder();
        scratch.clear();
        for wait in waits.into_iter().take_while(|w| *w != 0) {
            scratch.push(FakeCommand::new(FAKE_WAIT, wait, 0));
        }
        let at = queue.arena().push_bytes(payload);
        scratch.push(FakeCommand::new(FAKE_BYTES, at as u64, payload.len() as u64));
        if let Some(update) = update {
            scratch.push(FakeCommand::new(FAKE_UPDATE, update, 0));
        }
        queue.push_pass(kind, flags, 0xA0 + kind as u64, scratch, label);
    }

    #[test]
    fn ops_reach_the_bridge_in_queue_order() {
        let target = FakeTarget::default();
        let mut queue = OpQueue::new(&target, Some(fake_encode_passes));
        let mut scratch = Vec::new();
        let mut payload = [0u8; 64];
        let mut queued = 0;
        let mut queue_one = |queue: &mut OpQueue<'_, FakeTarget>, f: &mut dyn FnMut(&mut OpQueue<'_, FakeTarget>)| {
            f(queue);
            queued += 1;
            assert_eq!(target.pending(), queued);
        };
        payload.fill(1);
        queue_one(&mut queue, &mut |q| queue_pass(q, &mut scratch, OpKind::Compute, OP_CONCURRENT, &payload, Some("cs=abc")));
        payload.fill(2);
        queue_one(&mut queue, &mut |q| queue_pass(q, &mut scratch, OpKind::Render, 0, &payload, None));
        queue_one(&mut queue, &mut |q| q.push_event(OpKind::SignalEvent, 0xE1, 7));
        payload.fill(3);
        queue_one(&mut queue, &mut |q| queue_pass(q, &mut scratch, OpKind::Blit, 0, &payload, Some("")));
        queue_one(&mut queue, &mut |q| q.push_event(OpKind::WaitEvent, 0xE2, 8));
        payload.fill(4);
        queue_one(&mut queue, &mut |q| queue_pass(q, &mut scratch, OpKind::Compute, 0, &payload, Some("last")));
        assert!(take_calls().is_empty(), "nothing is encoded before the flush");
        assert_eq!(queue.flush(), 0);
        assert_eq!(target.pending(), 0);
        let calls = take_calls();
        assert_eq!(calls.len(), 1);
        let ops = &calls[0];
        let summary: Vec<_> = ops.iter().map(|op| (op.kind, op.flags, op.info, op.value, op.label.as_str())).collect();
        assert_eq!(summary, [
            (OpKind::Compute, OP_CONCURRENT, 0xA1, 0, "cs=abc"),
            (OpKind::Render, 0, 0xA2, 0, ""),
            (OpKind::SignalEvent, 0, 0xE1, 7, ""),
            (OpKind::Blit, 0, 0xA3, 0, ""),
            (OpKind::WaitEvent, 0, 0xE2, 8, ""),
            (OpKind::Compute, 0, 0xA1, 0, "last"),
        ]);
        // Each pass saw its own payload, not the scratch buffer's last contents.
        let payloads: Vec<u8> = ops
            .iter()
            .filter_map(|op| op.chain.iter().find(|(t, _)| *t == FAKE_BYTES))
            .map(|(_, bytes)| {
                assert!(bytes.iter().all(|&b| b == bytes[0]) && bytes.len() == 64);
                bytes[0]
            })
            .collect();
        assert_eq!(payloads, [1, 2, 3, 4]);
        assert!(ops.iter().filter(|op| matches!(op.kind, OpKind::SignalEvent | OpKind::WaitEvent)).all(|op| op.chain.is_empty()));
        drop(queue);
        assert!(take_calls().is_empty(), "an empty batch makes no call");
    }

    /// Fences advance at queue time, in queue order and across flushes:
    /// each pass waits on the fence the pass before it updates.
    #[test]
    fn fence_waits_pair_with_the_previous_update_across_flushes() {
        let target = FakeTarget::default();
        let mut queue = OpQueue::new(&target, Some(fake_encode_passes));
        let mut scratch = Vec::new();
        let kinds = [OpKind::Compute, OpKind::Blit, OpKind::Render];
        for i in 0..600u64 {
            if i % 5 == 4 {
                queue.push_event(if i % 2 == 0 { OpKind::SignalEvent } else { OpKind::WaitEvent }, 0xE0, i);
            } else {
                queue_pass(&mut queue, &mut scratch, kinds[i as usize % 3], 0, &i.to_le_bytes(), None);
            }
        }
        queue.flush();
        let calls = take_calls();
        assert_eq!(calls.iter().map(Vec::len).collect::<Vec<_>>(), [256, 256, 88]);
        let passes: Vec<&Seen> = calls.iter().flatten().filter(|op| !op.chain.is_empty()).collect();
        assert_eq!(passes.len(), 480);
        assert_eq!(target.encoders.load(Ordering::Relaxed), 480);
        let mut previous_update = None;
        for pass in passes {
            let (wait, update) = pass.fences();
            assert_eq!(wait, previous_update, "waits on the previous update");
            assert!(update.is_some(), "every pass updates");
            assert_ne!(wait, update);
            assert_eq!(pass.chain.len(), 2 + usize::from(wait.is_some()), "wait first, update last");
            previous_update = update;
        }
    }

    #[test]
    fn a_full_batch_flushes_itself() {
        let target = FakeTarget::default();
        let mut queue = OpQueue::new(&target, Some(fake_encode_passes));
        for i in 0..MAX_BATCH_OPS as u64 - 1 {
            queue.push_event(OpKind::SignalEvent, 0xE0, i);
        }
        assert!(take_calls().is_empty());
        assert_eq!(target.pending(), 255);
        queue.push_event(OpKind::SignalEvent, 0xE0, 255);
        let calls = take_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].len(), MAX_BATCH_OPS);
        assert_eq!(calls[0].iter().map(|op| op.value).collect::<Vec<_>>(), (0..256).collect::<Vec<_>>());
        assert_eq!((queue.len(), target.pending()), (0, 0));
        queue.push_event(OpKind::WaitEvent, 0xE0, 256);
        assert_eq!(target.pending(), 1);
        queue.flush();
        assert_eq!(take_calls().len(), 1);

        // Past MAX_BATCH_BYTES of arena the batch flushes before 256 ops.
        let mut scratch = Vec::new();
        let payload = [7u8; 8 << 10];
        let mut ops = 0;
        while take_calls().is_empty() {
            queue_pass(&mut queue, &mut scratch, OpKind::Compute, 0, &payload, None);
            ops += 1;
            assert!(ops < MAX_BATCH_OPS);
        }
        assert_eq!(ops, MAX_BATCH_BYTES / (payload.len() + 96) + 1);
        assert_eq!((queue.len(), queue.arena().len(), target.pending()), (0, 0, 0));
    }

    fn check_last_pass_status() {
        let target = FakeTarget::default();
        let mut queue = OpQueue::new(&target, Some(fake_encode_passes));
        let mut chain = Vec::new();
        queue_pass(&mut queue, &mut chain, OpKind::Compute, 0, b"a", Some("refuse"));
        queue_pass(&mut queue, &mut chain, OpKind::Render, 0, b"b", None);
        assert!(queue.finish_last(), "a failed predecessor cannot trigger replay of a successful draw");
        assert_eq!(queue.flush(), 1);
        for value in 1..MAX_BATCH_OPS {
            queue.push_event(OpKind::WaitEvent, 0xE0, value as u64);
        }
        queue_pass(&mut queue, &mut chain, OpKind::Blit, 0, b"c", Some("refuse"));
        assert_eq!(queue.len(), 0);
        assert!(!queue.finish_last());
        assert_eq!(queue.flush(), 1);
    }

    #[test]
    fn resumed_buffer_batches_both_producer_waits_before_the_consumer_payload() {
        let target = FakeTarget { independent_pair: true, ..Default::default() };
        let mut chain = Vec::new();
        for submission in 0..2 {
            let mut batch = OpQueue::new(&target, Some(fake_encode_passes));
            if submission == 0 {
                queue_pass(&mut batch, &mut chain, OpKind::Render, 0, b"HDR", None);
                queue_pass(&mut batch, &mut chain, OpKind::Blit, 0, b"copy", None);
            } else {
                queue_pass(&mut batch, &mut chain, OpKind::Compute, 0, b"histogram", None);
                batch.push_event(OpKind::SignalEvent, 42, 9);
                batch.push_event(OpKind::WaitEvent, 42, 9);
            }
            assert_eq!(batch.flush(), 0);
        }
        let calls = take_calls();
        assert_eq!(calls.iter().map(Vec::len).collect::<Vec<_>>(), [2, 3]);
        assert_eq!(calls[1][0].chain, vec![
            (FAKE_WAIT, FENCES[0].to_le_bytes().to_vec()),
            (FAKE_WAIT, FENCES[1].to_le_bytes().to_vec()),
            (FAKE_BYTES, b"histogram".to_vec()),
            (FAKE_UPDATE, 0xF2u64.to_le_bytes().to_vec()),
        ]);
        assert_eq!((calls[1][1].kind, calls[1][2].kind), (OpKind::SignalEvent, OpKind::WaitEvent));
        assert_eq!(target.pending(), 0);
    }

    #[test]
    fn drop_flushes_what_is_queued() {
        let target = FakeTarget::default();
        {
            let mut queue = OpQueue::new(&target, Some(fake_encode_passes));
            assert_eq!(queue.target().raw_handle(), CMDBUF);
            let mut scratch = Vec::new();
            queue_pass(&mut queue, &mut scratch, OpKind::Compute, 0, b"a", None);
            queue.push_event(OpKind::SignalEvent, 0xE0, 1);
            queue_pass(&mut queue, &mut scratch, OpKind::Blit, 0, b"b", None);
            assert!(take_calls().is_empty());
            assert_eq!(target.pending(), 3);
        }
        let calls = take_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].iter().map(|op| op.kind).collect::<Vec<_>>(), [OpKind::Compute, OpKind::SignalEvent, OpKind::Blit]);
        assert_eq!(target.pending(), 0);
    }

    /// The only test that makes order violations (the counter is global).
    #[test]
    fn direct_encode_while_pending_is_an_order_violation() {
        take_batch_order_violations();
        let target = FakeTarget::default();
        let mut queue = OpQueue::new(&target, Some(fake_encode_passes));
        target.encode_pass_direct();
        assert_eq!(take_batch_order_violations(), 0, "nothing queued yet");

        queue.push_event(OpKind::SignalEvent, 0xE0, 1);
        let direct = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| target.encode_pass_direct()));
        assert_eq!(direct.is_err(), cfg!(debug_assertions), "a debug build stops at the violation");
        assert_eq!(take_batch_order_violations(), 1);
        let second = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(OpQueue::new(&target, Some(fake_encode_passes)))));
        assert_eq!(second.is_err(), cfg!(debug_assertions));
        assert_eq!(take_batch_order_violations(), 1, "a second batch while the first holds ops");

        queue.flush();
        take_calls();
        target.encode_pass_direct();
        assert_eq!(take_batch_order_violations(), 0, "fine once flushed");
    }

    /// The only test that makes batched failures (the counter is global).
    #[test]
    fn refused_ops_are_counted_at_flush() {
        static HOOKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        on_refused(|| { HOOKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed); });
        let hooked = || HOOKED.swap(0, std::sync::atomic::Ordering::Relaxed);
        check_last_pass_status();
        take_calls();
        take_batched_encoder_failures();
        hooked();
        let target = FakeTarget::default();
        let mut queue = OpQueue::new(&target, Some(fake_encode_passes));
        let mut scratch = Vec::new();
        for label in ["a", "refuse", "c"] {
            queue_pass(&mut queue, &mut scratch, OpKind::Render, 0, b"x", Some(label));
        }
        assert_eq!(queue.flush(), 1);
        assert_eq!(take_batched_encoder_failures(), 1);
        assert!(!target.invalid(), "a stand-in preserves the GPU chain");
        assert_eq!(hooked(), 1, "the stand-in's pass is reported refused");
        assert_eq!(take_calls()[0].len(), 3);
        // The stand-in kept the fence chain going: the next pass waits on
        // the refused pass's update.
        queue_pass(&mut queue, &mut scratch, OpKind::Compute, 0, b"y", None);
        assert_eq!(queue.flush(), 0);
        let after = &take_calls()[0][0];
        assert_eq!(after.fences().0, Some(FENCES[0]), "encoder 3 waits on encoder 2's fence");

        queue_pass(&mut queue, &mut scratch, OpKind::Blit, 0, b"z", Some("no stand-in"));
        queue_pass(&mut queue, &mut scratch, OpKind::Render, 0, b"z", None);
        assert_eq!(queue.flush(), 1);
        assert!(target.invalid(), "a subsequent DONE op can wait on the lost fence");
        assert_eq!(take_batched_encoder_failures(), 1);
        assert_eq!(hooked(), 1);

        drop(queue);
        // The same on the encode thread: the outcome reaches the owner at
        // its flush, the lost op invalidates the buffer.
        let thread = crate::encode_thread::EncodeQueue::spawn(2, None).unwrap();
        let target = FakeTarget::default();
        let mut queue = OpQueue::with_thread(&target, Some(fake_encode_passes), Some(std::sync::Arc::clone(&thread)));
        queue_pass(&mut queue, &mut scratch, OpKind::Compute, 0, b"a", None);
        queue_pass(&mut queue, &mut scratch, OpKind::Blit, 0, b"z", Some("no stand-in"));
        queue.encode_queued();
        assert_eq!(target.pending(), 0, "handed to the thread");
        assert!(!queue.finish_last(), "the handed-off batch's last op was lost");
        assert_eq!(queue.flush(), 1);
        assert!(target.invalid());
        assert_eq!(take_batched_encoder_failures(), 1);
        assert_eq!(hooked(), 1, "reported from the encode thread");
        drop(queue);
        thread.close();

        let target = FakeTarget::default();
        let mut queue = OpQueue::new(&target, Some(failed_call));
        queue.push_event(OpKind::SignalEvent, 0xE0, 1);
        queue.push_event(OpKind::WaitEvent, 0xE0, 1);
        assert_eq!(queue.flush(), 2, "a failed call loses every op");
        assert_eq!(take_batched_encoder_failures(), 2);
        assert!(target.invalid(), "unencoded event waits must never reach the GPU");
        assert_eq!(target.pending(), 0);
    }

    #[test]
    fn link_chain_links_in_place_and_ends_the_chain() {
        assert!(link_chain::<FakeCommand>(&mut []).is_null());
        let mut records: Vec<FakeCommand> = (0..3).map(|i| FakeCommand::new(FAKE_WAIT, i, 0)).collect();
        records[2].next = records.as_ptr();
        let head = link_chain(&mut records);
        assert_eq!(head, records.as_ptr());
        assert_eq!(records[0].next, &raw const records[1]);
        assert_eq!(records[1].next, &raw const records[2]);
        assert!(records[2].next.is_null());
    }

    /// Nothing the arena hands out moves or is overwritten by later pushes,
    /// and a cleared arena serves the same pushes from the same chunks.
    #[test]
    fn arena_hand_outs_stay_put_across_1000_pushes() {
        let mut arena = ByteArena::default();
        let fill = |i: usize| (i % 251) as u8 + 1;
        let size = |i: usize| if i == 500 { 100 << 10 } else { (i * 37) % 4097 };
        let push_all = |arena: &mut ByteArena| -> Vec<(usize, usize)> {
            (0..1000)
                .map(|i| {
                    let bytes = vec![fill(i); size(i)];
                    (arena.push_bytes(&bytes) as usize, bytes.len())
                })
                .collect()
        };
        let regions = push_all(&mut arena);
        let value = arena.push_value(0x0123_4567_89AB_CDEFu64);
        let slice = arena.push_slice(&[1u32, 2, 3]);
        for (i, &(at, len)) in regions.iter().enumerate() {
            assert_eq!(at % 16, 0, "push {i} is 16-byte aligned");
            // SAFETY: the arena is not cleared yet.
            let bytes = unsafe { core::slice::from_raw_parts(at as *const u8, len) };
            assert!(bytes.iter().all(|&b| b == fill(i)), "push {i} kept its bytes");
        }
        // SAFETY: as above.
        unsafe {
            assert_eq!(*value, 0x0123_4567_89AB_CDEF);
            assert_eq!(core::slice::from_raw_parts(slice, 3), [1, 2, 3]);
        }
        let mut sorted: Vec<(usize, usize)> = regions.iter().copied().filter(|&(_, len)| len != 0).collect();
        sorted.sort_unstable();
        assert!(sorted.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "no two pushes overlap");
        let total: usize = regions.iter().map(|&(_, len)| len.div_ceil(16) * 16).sum();
        assert_eq!(arena.len(), total + 16 + 16);

        let chunks = arena.chunk_count();
        arena.clear();
        assert_eq!(arena.len(), 0);
        let again = push_all(&mut arena);
        assert_eq!(arena.chunk_count(), chunks, "steady state: no new chunks");
        assert_eq!(again.len(), 1000);
    }

    /// `OpQueue::push_pass_direct` writes chain records directly into the arena
    /// with the exact same `Seen` bridge output, `link_chain` pointer topology,
    /// and payload bytes as `OpQueue::push_pass` (including multi-chunk payloads
    /// and empty `count == 0` passes).
    #[test]
    fn push_pass_direct_matches_push_pass() {
        let payloads: Vec<Vec<u8>> = (0..128)
            .map(|i| vec![(i as u8).wrapping_mul(7) ^ 0x5a; (i % 19) * 64 + 8])
            .collect();

        // Reference path: `OpQueue::push_pass`
        let target_a = FakeTarget::default();
        let mut queue_a = OpQueue::new(&target_a, Some(fake_encode_passes));
        {
            let (waits, update) = queue_a.queue_encoder();
            let mut scratch = Vec::new();
            for wait in waits.into_iter().take_while(|w| *w != 0) {
                scratch.push(FakeCommand::new(FAKE_WAIT, wait, 0));
            }
            for p in &payloads {
                let at = queue_a.arena().push_bytes(p);
                scratch.push(FakeCommand::new(FAKE_BYTES, at as u64, p.len() as u64));
            }
            if let Some(update) = update {
                scratch.push(FakeCommand::new(FAKE_UPDATE, update, 0));
            }
            queue_a.push_pass(OpKind::Compute, OP_CONCURRENT, 0xA1, &scratch, Some("direct-cmp"));
            // Also test empty pass (`count == 0`).
            queue_a.push_pass::<FakeCommand>(OpKind::Compute, 0, 0xA2, &[], None);
            assert_eq!(queue_a.flush(), 0);
        }
        let calls_a = take_calls();

        // Direct path: real `OpQueue::push_pass_direct`
        let target_b = FakeTarget::default();
        let mut queue_b = OpQueue::new(&target_b, Some(fake_encode_passes));
        {
            let (waits, update) = queue_b.queue_encoder();
            let wait_count = waits.iter().take_while(|&&w| w != 0).count();
            let count = wait_count + payloads.len() + usize::from(update.is_some());
            // SAFETY: closure initializes all `count` contiguous `FakeCommand` records at `dst`.
            unsafe {
                queue_b.push_pass_direct::<FakeCommand>(
                    OpKind::Compute,
                    OP_CONCURRENT,
                    0xA1,
                    count,
                    Some("direct-cmp"),
                    |arena, dst| {
                        let mut idx = 0usize;
                        for &wait in &waits[..wait_count] {
                            dst.add(idx).write(FakeCommand::new(FAKE_WAIT, wait, 0));
                            idx += 1;
                        }
                        for p in &payloads {
                            let at = arena.push_bytes(p);
                            dst.add(idx).write(FakeCommand::new(FAKE_BYTES, at as u64, p.len() as u64));
                            idx += 1;
                        }
                        if let Some(update) = update {
                            dst.add(idx).write(FakeCommand::new(FAKE_UPDATE, update, 0));
                        }
                    },
                );
                queue_b.push_pass_direct::<FakeCommand>(OpKind::Compute, 0, 0xA2, 0, None, |_, _| {});
            }
            assert_eq!(queue_b.flush(), 0);
        }
        let calls_b = take_calls();

        assert_eq!(calls_a.len(), 1);
        assert_eq!(calls_a, calls_b, "push_pass_direct must emit identical ops, chains, and payloads to push_pass");
        assert_eq!(calls_b[0][0].chain.iter().filter(|(t, _)| *t == FAKE_BYTES).count(), payloads.len());
        assert!(calls_b[0][1].chain.is_empty());
    }
}
