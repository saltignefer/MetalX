//! One Objective-C reference shared by every Rust clone of an [`Object`].
//!
//! Each `retain` or `release` the PE side sends is a Wine unix call (one
//! Rosetta round trip). Clones of wrappers on hot paths (heap buffers per
//! draw, vertex windows, indirect arguments) used to retain on clone and
//! release on drop. Now they bump an `Arc`, and only the last drop sends the
//! one `release` for the +1 the object came with.
//!
//! [`Object`]: crate::Object

use std::sync::{Arc, OnceLock};

/// The +1 reference and what never changes about the object.
struct Reference {
    handle: u64,
    release: unsafe fn(u64),
    /// `gpuResourceID` is fixed when a texture or sampler state is made.
    gpu_resource_id: OnceLock<u64>,
    recommended_working_set: OnceLock<u64>,
}

impl Drop for Reference {
    fn drop(&mut self) {
        // SAFETY: `handle` holds the +1 reference this value took over, and
        // nothing can use it after the last `Shared` goes.
        unsafe { (self.release)(self.handle) };
    }
}

/// A shared +1 reference: `Clone` is a Rust reference count.
#[derive(Clone)]
pub(crate) struct Shared(Arc<Reference>);

impl Shared {
    /// Takes over a +1 reference; `release` runs once, after the last clone drops.
    pub(crate) fn new(handle: u64, release: unsafe fn(u64)) -> Self {
        Self(Arc::new(Reference {
            handle,
            release,
            gpu_resource_id: OnceLock::new(),
            recommended_working_set: OnceLock::new(),
        }))
    }

    /// [`Shared::new`] with the `gpuResourceID` the creating call already
    /// returned, so [`Shared::gpu_resource_id`] never asks; 0 = ask later.
    pub(crate) fn with_gpu_resource_id(handle: u64, release: unsafe fn(u64), id: u64) -> Self {
        let shared = Self::new(handle, release);
        if id != 0 {
            let _ = shared.0.gpu_resource_id.set(id);
        }
        shared
    }

    #[cfg(windows)]
    pub(crate) fn has_other_references(&self) -> bool {
        Arc::strong_count(&self.0) > 1
    }

    pub(crate) fn recommended_working_set(&self, query: impl FnOnce(u64) -> u64) -> u64 {
        *self.0.recommended_working_set.get_or_init(|| query(self.0.handle))
    }

    pub(crate) fn handle(&self) -> u64 {
        self.0.handle
    }

    /// The `gpuResourceID`, asked of `query` once for all clones.
    pub(crate) fn gpu_resource_id(&self, query: impl FnOnce(u64) -> u64) -> u64 {
        *self.0.gpu_resource_id.get_or_init(|| query(self.0.handle))
    }
}

#[cfg(test)]
mod tests {
    use super::Shared;
    use std::sync::Mutex;

    static RELEASED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

    unsafe fn release(handle: u64) {
        RELEASED.lock().unwrap().push(handle);
    }

    fn released(handle: u64) -> usize {
        RELEASED
            .lock()
            .unwrap()
            .iter()
            .filter(|&&h| h == handle)
            .count()
    }

    /// A thousand clones and drops send no release; the last drop sends one.
    #[test]
    fn clones_share_one_release_after_the_last_drop() {
        let object = Shared::new(0xA11CE, release);
        let clones: Vec<_> = (0..1000).map(|_| object.clone()).collect();
        assert!(clones.iter().all(|clone| clone.handle() == 0xA11CE));
        drop(clones);
        assert_eq!(released(0xA11CE), 0);
        drop(object);
        assert_eq!(released(0xA11CE), 1);
    }

    #[test]
    fn recommended_working_set_is_cached_across_device_clones() {
        let device = Shared::new(0xD3, release);
        let clone = device.clone();
        assert_eq!(device.recommended_working_set(|_| 48 << 30), 48 << 30);
        assert_eq!(clone.recommended_working_set(|_| panic!("repeat device query")), 48 << 30);
    }

    /// An ID seeded at creation is never asked of the bridge; 0 leaves it to the first ask.
    #[test]
    fn a_seeded_gpu_resource_id_needs_no_query() {
        let seeded = Shared::with_gpu_resource_id(0x5EED, release, 0x77);
        assert_eq!(seeded.clone().gpu_resource_id(|_| panic!("seeded ID queried")), 0x77);
        let unseeded = Shared::with_gpu_resource_id(0x5EEE, release, 0);
        assert_eq!(unseeded.gpu_resource_id(|handle| handle + 1), 0x5EEF);
    }

    /// The bridge is asked for the resource ID once, by whichever clone asks first.
    #[test]
    fn gpu_resource_id_is_queried_once_for_all_clones() {
        let object = Shared::new(0xB0B, release);
        let other = object.clone();
        let mut queries = 0;
        assert_eq!(
            object.gpu_resource_id(|handle| {
                queries += 1;
                handle + 1
            }),
            0xB0C
        );
        assert_eq!(
            other.gpu_resource_id(|_| {
                queries += 1;
                0
            }),
            0xB0C
        );
        assert_eq!(
            object.gpu_resource_id(|_| {
                queries += 1;
                0
            }),
            0xB0C
        );
        assert_eq!(queries, 1);
    }
}
