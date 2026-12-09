//! Disk-backed Metal pipeline archives. Paths here are absolute macOS paths:
//! the Wine unix bridge passes them to Foundation as UTF-8.

use std::ffi::{CStr, CString};
use std::io;
use std::ptr;
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, Instant};

use crate::render::RenderPipeline;
use crate::{ComputePipeline, Device, Error, Object, Pool, Result, error_text, sys};

mod generations;
mod policy;
use generations::{Collector, Generations};
pub use policy::{linked_geometry_archive_supported, render_archive_supported};
pub(crate) use policy::{Uncapped, capped_attempt};

/// Atomically move a complete archive into place without replacing an existing file.
pub fn publish_exclusive(host_staging: &str, host_destination: &str) -> io::Result<()> {
    let staging = archive_path(host_staging).map_err(io::Error::other)?;
    let destination = archive_path(host_destination).map_err(io::Error::other)?;
    let export = sys::symbol(b"VM_PublishArchiveExclusive\0");
    if export.is_null() {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "Metal bridge lacks exclusive archive publication"));
    }
    // SAFETY: the export has the declared ABI and the path strings outlive the call.
    let publish: unsafe extern "C" fn(*const std::ffi::c_char, *const std::ffi::c_char) -> i32 =
        unsafe { std::mem::transmute(export) };
    // SAFETY: the strings are NUL-terminated and live.
    match unsafe { publish(staging.as_ptr(), destination.as_ptr()) } {
        0 => Ok(()),
        1 => Err(io::ErrorKind::AlreadyExists.into()),
        i32::MIN => Err(io::Error::other("Metal archive publication bridge call failed")),
        error => Err(io::Error::other(format!("Exclusive Metal archive rename failed (macOS errno {})", -error))),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderArchiveStatus {
    Hit,
    /// Compiled and added to the current collector.
    Collected,
    Uncached,
}

#[derive(Clone, Copy)]
pub(crate) enum RenderArchiveAttempt<'a> {
    Disabled,
    Lookup(&'a [sys::obj_handle_t]),
    Collect(sys::obj_handle_t),
}

impl RenderArchiveAttempt<'_> {
    pub(crate) fn compile(
        device: &Device,
        archive: Option<&mut RenderBinaryArchive>,
        mut build: impl FnMut(RenderArchiveAttempt<'_>) -> Result<(RenderPipeline, bool)>,
    ) -> Result<(RenderPipeline, RenderArchiveStatus)> {
        let Some(archive) = archive else {
            return build(RenderArchiveAttempt::Disabled).map(|(pso, _)| (pso, RenderArchiveStatus::Uncached));
        };
        let local: Vec<_> = archive.generations.sealed.iter().map(Object::handle).collect();
        // Retain any foreign sealed objects during the synchronous lookup,
        // including while another shard publishes a new generation.
        let mut shared = None;
        let fallback = || {
            shared = archive.lookup_group.as_ref().map(|group| group.snapshot());
            shared.as_ref().map_or_else(Vec::new, |archives| archives.iter().map(Object::handle).collect())
        };
        if let Some(found) = generations::lookup_batches(&local, fallback, |handles| {
            let start = Instant::now();
            let lookup = build(RenderArchiveAttempt::Lookup(handles));
            archive.lookup_time += start.elapsed();
            lookup.ok().map(|(pso, hit)| {
                let status = if hit { RenderArchiveStatus::Hit } else { RenderArchiveStatus::Uncached };
                (pso, status)
            })
        }) {
            return Ok(found);
        }
        let Some(collector) = archive.collector(device) else {
            return build(RenderArchiveAttempt::Disabled).map(|(pso, _)| (pso, RenderArchiveStatus::Uncached));
        };
        let (pso, collected) = build(RenderArchiveAttempt::Collect(collector.archive.handle()))?;
        collector.dirty |= collected;
        let status = if collected { RenderArchiveStatus::Collected } else { RenderArchiveStatus::Uncached };
        Ok((pso, status))
    }
}

/// Sealed render generations can be read by every shard. Collectors never
/// enter this snapshot, and readers retain the snapshot across a lookup.
#[derive(Default)]
pub struct RenderArchiveLookup {
    sealed: RwLock<Arc<Vec<Object>>>,
    loader: OnceLock<Box<dyn Fn() + Send + Sync>>,
    loaded: OnceLock<()>,
}

impl RenderArchiveLookup {
    /// The assigned shard is opened by its caller. Only a miss needs the
    /// other shards, including those which have never compiled a PSO.
    pub fn set_lazy_loader(&self, load: impl Fn() + Send + Sync + 'static) {
        let _ = self.loader.set(Box::new(load));
    }

    fn publish(&self, objects: &[Object]) {
        let mut sealed = self.sealed.write().unwrap_or_else(|e| e.into_inner());
        Arc::make_mut(&mut sealed).extend_from_slice(objects);
    }

    fn snapshot(&self) -> Arc<Vec<Object>> {
        self.loaded.get_or_init(|| {
            if let Some(load) = self.loader.get() { load(); }
        });
        self.sealed.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// Lookup archives stay read-only. Metal's render packer needs a fresh collector for each save.
pub struct RenderBinaryArchive {
    generations: Generations<Object>,
    collection_enabled: bool,
    lookup_group: Option<Arc<RenderArchiveLookup>>,
    lookup_time: Duration,
}

impl RenderBinaryArchive {
    pub fn new(collection_enabled: bool) -> Result<Self> {
        require_archive_support()?;
        Ok(Self {
            generations: Generations { sealed: Vec::new(), collect: None },
            collection_enabled,
            lookup_group: None,
            lookup_time: Duration::ZERO,
        })
    }

    pub fn share_lookup(&mut self, group: Arc<RenderArchiveLookup>) {
        group.publish(&self.generations.sealed);
        self.lookup_group = Some(group);
    }

    pub fn load_sealed(&mut self, device: &Device, host_path: &str) -> Result<()> {
        let _pool = Pool::new();
        let object = create(device, Some(&archive_path(host_path)?))?;
        if let Some(group) = &self.lookup_group { group.publish(std::slice::from_ref(&object)); }
        self.generations.sealed.push(object);
        Ok(())
    }

    pub fn take_lookup_time(&mut self) -> Duration {
        std::mem::take(&mut self.lookup_time)
    }

    pub fn has_collected(&self) -> bool {
        self.generations.has_collected()
    }

    pub fn stop_collecting(&mut self) {
        self.collection_enabled = false;
        self.generations.reset_empty();
    }

    fn collector(&mut self, device: &Device) -> Option<&mut Collector<Object>> {
        if !self.collection_enabled {
            return None;
        }
        if self.generations.collect.is_none() {
            self.generations.collect = Some(Collector { archive: create(device, None).ok()?, dirty: false });
        }
        self.generations.collect.as_mut()
    }

    /// Serialize the collector once to staging and promote it after publication.
    /// The next miss that needs collection creates a fresh archive.
    pub fn seal_and_save_to(
        &mut self,
        host_path: &str,
        publish: impl FnOnce() -> Result<bool>,
    ) -> Result<bool> {
        let sealed = self.generations.seal(|collector| {
            serialize(collector, &archive_path(host_path)?)?;
            publish()
        })?;
        if sealed && let Some(group) = &self.lookup_group {
            group.publish(&self.generations.sealed[self.generations.sealed.len()-1..]);
        }
        Ok(sealed)
    }
}

pub struct BinaryArchive {
    object: Object,
    path: CString,
    loaded: bool,
    lookup_time: Duration,
}

impl BinaryArchive {
    /// Load a cache from disk, starting empty if it is missing or unreadable.
    pub fn open(device: &Device, host_path: &str) -> Result<Self> {
        let path = archive_path(host_path)?;
        require_archive_support()?;

        let _pool = Pool::new();
        let (object, loaded) = match create(device, Some(&path)) {
            Ok(object) => (object, true),
            Err(_) => (create(device, None)?, false),
        };
        Ok(Self {
            object,
            path,
            loaded,
            lookup_time: Duration::ZERO,
        })
    }

    pub fn loaded_from_disk(&self) -> bool {
        self.loaded
    }

    pub fn reset_empty(&mut self, device: &Device) -> Result<()> {
        let _pool = Pool::new();
        self.object = create(device, None)?;
        self.loaded = false;
        self.lookup_time = Duration::ZERO;
        Ok(())
    }

    /// Time spent on Metal's archive lookup calls, including misses.
    pub fn take_lookup_time(&mut self) -> Duration {
        std::mem::take(&mut self.lookup_time)
    }

    /// Returns the compute pipeline and whether Metal found it in the loaded archive.
    pub fn compute_pipeline(
        &mut self,
        device: &Device,
        library: &Object,
        function: &str,
        hints: crate::msc::ComputePipelineHints,
    ) -> Result<(ComputePipeline, bool)> {
        let _pool = Pool::new();
        let name = CString::new(function).map_err(|_| Error("function name has a NUL".into()))?;
        // SAFETY: the library and C string are live for the duration of the call.
        let function = Object::adopt(unsafe { sys::MTLLibrary_newFunction(library.handle(), name.as_ptr()) })
            .ok_or_else(|| Error(format!("no function {function:?} in the library")))?;
        let handles = [self.object.handle()];
        let info = |lookup: bool| sys::WMTComputePipelineInfo {
            compute_function: function.handle(),
            binary_archives_for_lookup: sys::WMTConstMemoryPointer { ptr: handles.as_ptr().cast() },
            binary_archive_for_serialization: if lookup { 0 } else { handles[0] },
            num_binary_archives_for_lookup: u8::from(lookup),
            fail_on_binary_archive_miss: lookup,
            support_indirect_command_buffers: false,
            tgsize_is_multiple_of_sgwidth: hints.tgsize_is_multiple_of_sgwidth,
            immutable_buffers: hints.immutable_buffers,
        };
        let lookup_time = std::cell::Cell::new(Duration::ZERO);
        let timed = |lookup: bool, start: Instant| {
            if lookup {
                lookup_time.set(lookup_time.get() + start.elapsed());
            }
        };
        let made = policy::compute_pipeline(
            self.loaded,
            hints.max_total_threads != 0,
            |lookup| {
                let start = Instant::now();
                let made = crate::new_capped_compute_pipeline(device, &info(lookup), hints.max_total_threads);
                timed(lookup, start);
                made
            },
            |lookup| {
                let start = Instant::now();
                let made = make_compute(device, &info(lookup));
                timed(lookup, start);
                made
            },
        );
        self.lookup_time += lookup_time.get();
        made
    }

    /// Persist collected PSOs to the path used to open the cache.
    pub fn save(&mut self) -> Result<()> {
        serialize(&self.object, &self.path)
    }

    /// Serialize to a staging path so the caller can atomically replace the cache.
    pub fn save_to(&mut self, host_path: &str) -> Result<()> {
        serialize(&self.object, &archive_path(host_path)?)
    }
}

fn require_archive_support() -> Result<()> {
    if sys::symbol(b"MTLDevice_newBinaryArchive\0").is_null()
        || sys::symbol(b"MTLBinaryArchive_serialize\0").is_null()
    {
        return Err(Error("victorymetal has no Metal binary archive support".into()));
    }
    Ok(())
}

fn serialize(archive: &Object, path: &CStr) -> Result<()> {
    let _pool = Pool::new();
    let mut error = 0;
    // SAFETY: both the owned archive and the UTF-8 C string are live.
    unsafe { sys::MTLBinaryArchive_serialize(archive.handle(), path.as_ptr(), &mut error) };
    if error == 0 {
        Ok(())
    } else {
        Err(error_text(error, "serialize Metal binary archive"))
    }
}

fn archive_path(host_path: &str) -> Result<CString> {
    if !host_path.starts_with('/') {
        return Err(Error("Metal archive needs an absolute macOS path".into()));
    }
    CString::new(host_path).map_err(|_| Error("Metal archive path contains a NUL".into()))
}

/// Selector 29: the compute pipeline of `info` without the threadgroup cap.
fn make_compute(device: &Device, info: &sys::WMTComputePipelineInfo) -> Result<ComputePipeline> {
    let mut error = 0;
    // SAFETY: the caller keeps the descriptor, function and archive handles live.
    let pipeline = unsafe { sys::MTLDevice_newComputePipelineState(device.handle(), info, &mut error) };
    let pipeline = Object::adopt(pipeline).ok_or_else(|| error_text(error, "newComputePipelineState"))?;
    drop(Object::adopt(error));
    Ok(ComputePipeline(pipeline))
}

fn create(device: &Device, path: Option<&CStr>) -> Result<Object> {
    let mut error = 0;
    let path = path.map_or(ptr::null(), CStr::as_ptr);
    // SAFETY: device and optional path are live. The bridge retains both
    // returned objects for the caller.
    let archive = unsafe { sys::MTLDevice_newBinaryArchive(device.handle(), path, &mut error) };
    let archive = Object::adopt(archive);
    match archive {
        Some(archive) if error == 0 => Ok(archive),
        _ => Err(error_text(error, "open Metal binary archive")),
    }
}
