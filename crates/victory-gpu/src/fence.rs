//! Fences: a 64-bit value and the events waiting for it.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::{self, E_NOTIMPL, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 4] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Events to set once the value reaches theirs (handles as integers),
    /// and when they were asked for (`crate::free_run::stamp`, 0 when off).
    waiters: Mutex<Vec<(u64, usize, u64)>>,
    /// Blocking waits (a null event) in progress; changed under `waiters`.
    #[cfg(windows)]
    blocked: std::sync::atomic::AtomicU32,
    #[cfg(windows)]
    gpu_signals: Mutex<Vec<u64>>,
    #[cfg(windows)]
    changed: std::sync::Condvar,
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        waiters: Mutex::new(Vec::new()),
        #[cfg(windows)]
        blocked: std::sync::atomic::AtomicU32::new(0),
        #[cfg(windows)]
        gpu_signals: Mutex::new(Vec::new()),
        #[cfg(windows)]
        changed: std::sync::Condvar::new(),
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    crate::free_run::threads::note_set(event);
    #[cfg(windows)]
    // SAFETY: the title passed an event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void)
    };
    #[cfg(not(windows))]
    let _ = event;
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}
pub(crate) extern "system" fn completed(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}
/// The title's `GetCompletedValue`: a poll below a signal parked on the open
/// command buffer commits that buffer (`VICTORY_METAL_CB_COALESCE_V2`).
extern "system" fn completed_by_title(this: This) -> u64 {
    let value = completed(this);
    #[cfg(windows)]
    if crate::backend::metal_cb_coalesce::parked_any() {
        crate::backend::metal_cb_coalesce::wake_for_fence(this as usize, value, crate::backend::metal_cb_coalesce::Waiter::Poll);
    }
    #[cfg(windows)]
    if crate::backend::metal_async_cb_keep::shadow_parked() {
        crate::backend::metal_async_cb_keep::shadow_waiter(this as usize, value);
    }
    value
}
/// Whether a CPU wait for `value` or below is registered on the fence: an
/// event, or a blocking wait. A signal parked on the open command buffer
/// then commits it (`VICTORY_METAL_CB_COALESCE_V2`): the parker asks after
/// it parked, a waiter asks for parked signals after it registered (under
/// the parked lock), so one of the two sees the other.
#[cfg(windows)]
pub(crate) fn awaited(this: This, value: u64) -> bool {
    let fence = fence(this);
    let waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    fence.blocked.load(Ordering::Relaxed) != 0 || waiters.iter().any(|&(wanted, _, _)| wanted <= value)
}
/// After registering a wait for `value`: a signal parked on the open command
/// buffer that reaches it commits that buffer now.
#[cfg(windows)]
fn wake_registered(this: This, value: u64) {
    if crate::backend::metal_cb_coalesce::mode() == crate::backend::metal_cb_coalesce::Mode::On {
        crate::backend::metal_cb_coalesce::wake_for_fence(this as usize, value - 1, crate::backend::metal_cb_coalesce::Waiter::Event);
    }
    if crate::backend::metal_async_cb_keep::shadow_parked() {
        crate::backend::metal_async_cb_keep::shadow_waiter(this as usize, value - 1);
    }
}
extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let fence = fence(this);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if fence.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    if event.is_null() {
        #[cfg(windows)]
        if crate::backend::metal::mode().renders() {
            fence.blocked.fetch_add(1, Ordering::Relaxed);
            drop(waiters);
            wake_registered(this, value);
            let _blocked = crate::free_run::Waiting::new(crate::free_run::Wait::Fence);
            let mut pending = fence.gpu_signals.lock().unwrap_or_else(|e| e.into_inner());
            let mut result = S_OK;
            while fence.value.load(Ordering::Acquire) < value {
                if !pending.iter().any(|&signal| signal >= value) {
                    result = E_NOTIMPL;
                    break;
                }
                pending = fence.changed.wait(pending).unwrap_or_else(|e| e.into_inner());
            }
            drop(pending);
            let _waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
            fence.blocked.fetch_sub(1, Ordering::Relaxed);
            return result;
        }
        // With submissions sent to the card and not waited for
        // (`crate::host::late`) the signal may be behind them: they are
        // settled, which sets it.
        #[cfg(windows)]
        if crate::host::late() {
            drop(waiters);
            crate::host::settle_for_fence();
            if fence.value.load(Ordering::Acquire) >= value {
                return S_OK;
            }
            tracing::warn!(value, "blocking fence wait not implemented");
            return E_NOTIMPL;
        }
        // shortcut: a null event means "block until reached"; nothing can
        // reach it while no GPU work runs, so fail instead of hanging.
        tracing::warn!(value, "blocking fence wait not implemented");
        return E_NOTIMPL;
    }
    waiters.push((value, event as usize, crate::free_run::stamp()));
    drop(waiters);
    #[cfg(windows)]
    wake_registered(this, value);
    S_OK
}
/// Moves the fence to `value` and sets the events that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    #[cfg(windows)]
    let _signals = fence.gpu_signals.lock().unwrap_or_else(|e| e.into_inner());
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    fence.value.store(value, Ordering::Release);
    #[cfg(windows)]
    fence.changed.notify_all();
    waiters.retain(|&(wanted, event, asked)| {
        let reached = wanted <= value;
        if reached {
            set_event(event);
            crate::free_run::waited_since(crate::free_run::Wait::FenceEvent, asked);
        }
        !reached
    });
}
/// Retains the guest object while a queued wait or signal can still use it.
#[cfg(windows)]
pub(crate) struct FenceRef(usize);

#[cfg(windows)]
impl FenceRef {
    pub(crate) fn new(this: This) -> Self {
        object::add_ref(this);
        Self(this as usize)
    }

    pub(crate) fn get(&self) -> This {
        self.0 as This
    }
}

#[cfg(windows)]
impl Drop for FenceRef {
    fn drop(&mut self) {
        release(self.get());
    }
}

/// Registered from the guest queue call until its GPU work completes.
#[cfg(windows)]
pub(crate) struct MetalSignal {
    fence: FenceRef,
    value: u64,
}

#[cfg(windows)]
impl MetalSignal {
    pub(crate) fn new(this: This, value: u64) -> Self {
        let signal = Self { fence: FenceRef::new(this), value };
        fence(this).gpu_signals.lock().unwrap_or_else(|e| e.into_inner()).push(value);
        signal
    }

    pub(crate) fn complete(self) {
        set(self.fence.get(), self.value);
    }

    /// Hands the signal to `send`, which may complete and drop it on another
    /// thread at once. When `send` parked it (true), asks [`awaited`] for its
    /// value under a reference of its own: the signal's may be gone by then.
    /// When it is not awaited, runs `not_awaited` under that same reference.
    pub(crate) fn send_then_awaited(self, send: impl FnOnce(Self) -> bool, not_awaited: impl FnOnce()) -> bool {
        let fence = FenceRef::new(self.fence.get());
        let value = self.value;
        let awaited = send(self) && awaited(fence.get(), value);
        if !awaited {
            not_awaited();
        }
        awaited
    }
}

#[cfg(windows)]
impl Drop for MetalSignal {
    fn drop(&mut self) {
        let fence = fence(self.fence.get());
        let mut pending = fence.gpu_signals.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(index) = pending.iter().position(|&v| v == self.value) {
            pending.swap_remove(index);
        }
        fence.changed.notify_all();
    }
}

pub(crate) extern "system" fn signal(this: This, value: u64) -> HRESULT {
    set(this, value);
    // A queue may have waited for it: what it held runs now.
    #[cfg(windows)]
    crate::queue::release_held(false);
    S_OK
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed_by_title as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn pending_metal_signal_retains_the_fence_and_sets_its_event() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut fence = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut fence), S_OK);
        // SAFETY: a fresh auto-reset event retained until the signal completes.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let signal = MetalSignal::new(fence, 7);
        assert_eq!(set_event_on_completion(fence, 7, event), S_OK);
        assert_eq!(release(fence), 1);
        assert_ne!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        signal.complete();
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        // SAFETY: the event has completed and we own its handle.
        unsafe { CloseHandle(event) };
    }

    #[cfg(windows)]
    #[test]
    fn a_parked_signal_completed_at_once_leaves_the_fence_alive_for_awaited() {
        let mut fence = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut fence), S_OK);
        let signal = MetalSignal::new(fence, 7);
        // The signal holds the only reference.
        assert_eq!(release(fence), 1);
        let awaited = signal.send_then_awaited(|signal| {
            // Another thread adopts and completes it right after the park.
            signal.complete();
            assert_eq!(completed(fence), 7);
            assert_eq!(object::add_ref(fence), 2);
            assert_eq!(release(fence), 1);
            true
        }, || {});
        assert!(!awaited);
    }

    #[cfg(windows)]
    #[test]
    fn a_signal_not_awaited_leaves_the_fence_alive_for_not_awaited() {
        for parked in [false, true] {
            let mut fence = std::ptr::null();
            assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut fence), S_OK);
            let signal = MetalSignal::new(fence, 7);
            // The signal holds the only reference.
            assert_eq!(release(fence), 1);
            let mut ran = false;
            let was_awaited = signal.send_then_awaited(|signal| {
                // Sent and completed at once: the signal's reference is gone.
                signal.complete();
                parked
            }, || {
                // The `shadow` model asks `awaited` here (`shadow_signal`).
                assert!(!awaited(fence, 7));
                assert_eq!(object::add_ref(fence), 2);
                assert_eq!(release(fence), 1);
                ran = true;
            });
            assert!(!was_awaited && ran);
        }
    }

    #[cfg(windows)]
    #[test]
    fn signals_set_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 1);
        // SAFETY: plain auto-reset event.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let signal = slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50);
        assert_eq!(wait(f, 5, event), S_OK);
        // SAFETY: a valid event.
        assert_ne!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(signal(f, 5), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, event), S_OK, "already reached");
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 9, std::ptr::null_mut()), E_NOTIMPL);
        // The title reads the value at the fence's address.
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        // SAFETY: the fence's value.
        assert_eq!(unsafe { *(at as *const u64) }, 5);
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }
}
