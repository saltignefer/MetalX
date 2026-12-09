//! `VM_ThreadCounts` (`native/victorymetal/src/winemetal_thunks.h`): a
//! thread's instructions and cycles per performance level, cumulative since
//! it started, read with one `proc_pidinfo` on the unix side. Any thread of
//! the process can be read by its macOS id; 0 reads the calling thread.
//! A bridge without the call (an older victorymetal.dll) gives `None`.

/// `VM_THREAD_COUNTS_LEVELS`.
pub const LEVELS: usize = 4;

/// `struct vm_thread_counts_params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ThreadCountsParams {
    pub thread_id: u64,
    pub levels: u32,
    pub error: i32,
    pub instructions: [u64; LEVELS],
    pub cycles: [u64; LEVELS],
    pub user_ns: u64,
    pub system_ns: u64,
}

const _: () = assert!(core::mem::size_of::<ThreadCountsParams>() == 96);

/// The bridge call: fills the params, 1 on success, 0 without the call.
pub type Query = unsafe extern "C" fn(*mut ThreadCountsParams) -> i32;

/// One reading, cumulative over the thread's life.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// The macOS thread id (`pthread_threadid_np`).
    pub tid: u64,
    pub instructions: u64,
    pub cycles: u64,
    /// On the performance cluster (level 0).
    pub p_instructions: u64,
    pub p_cycles: u64,
    /// CPU time, user and system, all levels.
    pub user_ns: u64,
    pub system_ns: u64,
}

impl Counts {
    /// `None` for a failed read (no levels).
    pub fn from_params(p: &ThreadCountsParams) -> Option<Self> {
        let n = (p.levels as usize).min(LEVELS);
        (n > 0).then(|| Self {
            tid: p.thread_id,
            instructions: p.instructions[..n].iter().sum(),
            cycles: p.cycles[..n].iter().sum(),
            p_instructions: p.instructions[0],
            p_cycles: p.cycles[0],
            user_ns: p.user_ns,
            system_ns: p.system_ns,
        })
    }
}

/// One call through `query` for thread `tid` (0: the calling thread);
/// `None` without the call or when the read failed.
pub fn call(query: Option<Query>, tid: u64) -> Option<Counts> {
    let f = query?;
    let mut params = ThreadCountsParams { thread_id: tid, ..ThreadCountsParams::default() };
    // SAFETY: a writable struct of the C layout.
    if unsafe { f(&mut params) } == 0 {
        return None;
    }
    Counts::from_params(&params)
}

#[cfg(windows)]
mod imp {
    use std::sync::OnceLock;

    use super::{Counts, Query, call};

    fn export() -> Option<Query> {
        static F: OnceLock<usize> = OnceLock::new();
        let f = *F.get_or_init(|| crate::sys::symbol(b"VM_ThreadCounts\0") as usize);
        // SAFETY: winemetal_thunks.h's signature.
        (f != 0).then(|| unsafe { core::mem::transmute::<usize, Query>(f) })
    }

    /// Thread `tid`'s counters (0: the calling thread).
    pub fn read(tid: u64) -> Option<Counts> {
        call(export(), tid)
    }
}

#[cfg(windows)]
pub use imp::read;

/// Off Windows there is no bridge.
#[cfg(not(windows))]
pub fn read(_tid: u64) -> Option<Counts> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn two_levels(p: *mut ThreadCountsParams) -> i32 {
        // SAFETY: the caller passes a valid struct.
        let p = unsafe { &mut *p };
        if p.thread_id == 0 {
            p.thread_id = 42;
        }
        p.levels = 2;
        p.instructions = [700, 300, 0, 0];
        p.cycles = [500, 400, 0, 0];
        p.user_ns = 3_000;
        p.system_ns = 1_000;
        1
    }

    unsafe extern "C" fn failed(p: *mut ThreadCountsParams) -> i32 {
        // SAFETY: as above.
        unsafe { (*p).error = 3 };
        1
    }

    unsafe extern "C" fn missing(_: *mut ThreadCountsParams) -> i32 {
        0
    }

    #[test]
    fn counts_sum_the_levels_and_keep_the_performance_cluster() {
        assert_eq!(call(Some(two_levels), 0),
            Some(Counts { tid: 42, instructions: 1000, cycles: 900, p_instructions: 700, p_cycles: 500,
                user_ns: 3_000, system_ns: 1_000 }));
        assert_eq!(call(Some(two_levels), 7).map(|c| c.tid), Some(7));
        assert_eq!(call(Some(failed), 0), None);
        assert_eq!(call(Some(missing), 0), None);
        assert_eq!(call(None, 0), None);
    }
}
