//! Timing wrappers over the title's Win32 waits and signals, bound only
//! with `VICTORY_FREE_RUN_THREADS=1` (`victory_gpu::free_run::threads`):
//! each forwards to the host function of the same name and adds its time
//! to the calling thread's split; a set or released handle remembers its
//! thread, so a long wait names the thread that ended it. Without the
//! switch this module is not in the registry and nothing is bound to it.
#![allow(non_snake_case)]

use std::ffi::c_void;
use std::time::Instant;

use victory_gpu::free_run::threads::{self as threads, Cat};
use windows_sys::Win32::System::Threading as host;

use crate::{HleModule, hle_export};

pub(crate) fn module() -> Option<HleModule> {
    threads::enabled().then(|| HleModule {
        name: "title waits",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports: vec![
            hle_export!(WaitForSingleObject),
            hle_export!(WaitForSingleObjectEx),
            hle_export!(WaitForMultipleObjects),
            hle_export!(Sleep),
            hle_export!(EnterCriticalSection),
            hle_export!(AcquireSRWLockExclusive),
            hle_export!(SetEvent),
            hle_export!(ReleaseSemaphore),
        ],
    })
}

const WAIT_OBJECT_0: u32 = 0;

// SAFETY (every function): the title's own arguments go to the host
// function of the same name.

extern "system" fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32 {
    let start = Instant::now();
    // SAFETY: see above.
    let result = unsafe { host::WaitForSingleObject(handle, ms) };
    threads::waited(Cat::Wait, start, (result == WAIT_OBJECT_0).then_some(handle as usize));
    result
}

extern "system" fn WaitForSingleObjectEx(handle: *mut c_void, ms: u32, alertable: i32) -> u32 {
    let start = Instant::now();
    // SAFETY: see above.
    let result = unsafe { host::WaitForSingleObjectEx(handle, ms, alertable) };
    threads::waited(Cat::Wait, start, (result == WAIT_OBJECT_0).then_some(handle as usize));
    result
}

extern "system" fn WaitForMultipleObjects(count: u32, handles: *const *mut c_void, all: i32, ms: u32) -> u32 {
    let start = Instant::now();
    // SAFETY: see above.
    let result = unsafe { host::WaitForMultipleObjects(count, handles, all, ms) };
    let ended = (all == 0 && !handles.is_null() && result < count)
        // SAFETY: the host returned the index of one of the `count` handles.
        .then(|| unsafe { *handles.add(result as usize) } as usize);
    threads::waited(Cat::Wait, start, ended);
    result
}

extern "system" fn Sleep(ms: u32) {
    let start = Instant::now();
    // SAFETY: see above.
    unsafe { host::Sleep(ms) };
    threads::waited(Cat::Sleep, start, None);
}

extern "system" fn EnterCriticalSection(section: *mut c_void) {
    let start = Instant::now();
    // SAFETY: see above.
    unsafe { host::EnterCriticalSection(section.cast()) };
    threads::waited(Cat::Crit, start, None);
}

extern "system" fn AcquireSRWLockExclusive(lock: *mut c_void) {
    let start = Instant::now();
    // SAFETY: see above.
    unsafe { host::AcquireSRWLockExclusive(lock.cast()) };
    threads::waited(Cat::Srw, start, None);
}

extern "system" fn SetEvent(handle: *mut c_void) -> i32 {
    threads::note_set(handle as usize);
    // SAFETY: see above.
    unsafe { host::SetEvent(handle) }
}

extern "system" fn ReleaseSemaphore(handle: *mut c_void, count: i32, previous: *mut i32) -> i32 {
    threads::note_set(handle as usize);
    // SAFETY: see above.
    unsafe { host::ReleaseSemaphore(handle, count, previous) }
}
