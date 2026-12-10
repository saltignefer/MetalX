use super::arena::Allocation;
use super::batch::{self, BATCH_KERNEL, Call, Job, Run, SiteStats};
use super::{EMPTY_HEAD_SLOTS, IndirectKind, IndirectSubmission, Layout, OPTIONS_BYTES, RECORD_BYTES, SOURCE, THREADS, WIDE_X, groups, mesh_groups, record_offsets, tag_direct, tag_empty_head, tag_mesh_zero_axis, tag_particle, tag_ray_resolve};
use crate::{Buffer, Compute, ComputePipeline, Device, Error, Object, Result, sys};
use std::{ops::Range, ptr::NonNull, sync::Arc};

pub struct IndirectSource<'a> {
    pub kind: IndirectKind,
    pub records: (&'a Buffer, u64),
    pub stride: u32,
    pub max_count: u32,
    pub count: Option<(&'a Buffer, u64)>,
}

/// What the translation of one command buffer's indirect records counted (`indirect.metal`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndirectCounts {
    /// Records whose grid was bounded.
    pub clamped: u32,
    /// Live mesh records with work, and the mesh groups they launch.
    pub mesh_records: u32,
    pub mesh_groups: u32,
    /// The thread groups of live dispatch records.
    pub dispatch_groups: u32,
    /// Live draw records with work, and the instances they draw.
    pub draw_records: u32,
    pub draw_instances: u32,
    /// Every dispatch record encoded (live or past its count) by whether
    /// its grid launches a group: the empty ones still cost a launch.
    /// Ray-resolve dispatches ([`IndirectBatch::tag_ray_resolve`]) apart.
    pub dispatch_records: u32,
    pub dispatch_empty: u32,
    pub resolve_records: u32,
    pub resolve_empty: u32,
    /// Dispatch records of probed encoders ([`IndirectBatch::tag_particle`])
    /// again, non-empty and empty, and the groups the non-empty ones launch.
    pub particle_records: u32,
    pub particle_empty: u32,
    pub particle_groups: u32,
    /// Records tagged [`IndirectBatch::tag_direct`] whose grid was bounded:
    /// ones a direct dispatch would have run differently.
    pub direct_bounded: u32,
    /// Ray-resolve records again: the groups the non-empty ones launch and
    /// the records whose grid was bounded.
    pub resolve_groups: u32,
    pub resolve_clamped: u32,
    /// Live draw records (not rectangles, meshes or dispatches): the most
    /// instances one asked for, and the most vertices (or indices) times
    /// instances, saturated at `u32::MAX`. Maxima, not sums.
    pub draw_instances_max: u32,
    pub draw_drawn_max: u32,
    /// Live mesh records as the title wrote them: `(x, 0, 0)` with `x > 0`
    /// (y or z zero), and y or z past 1.
    pub mesh_zero_axis: u32,
    pub mesh_3d: u32,
    /// Live draw records past 2^20 instances or 2^26 vertices times
    /// instances, which draw nothing (also in `clamped`).
    pub draw_dropped: u32,
}

/// The words of [`IndirectCounts`] in the counter buffer (`0..21`), followed by
/// [`EMPTY_HEAD_SLOTS`] per-submission head-empty counters (`21..149`) used only
/// when `VICTORY_METAL_BARRIER_ACCESS_CENSUS=1`.
const COUNT_WORDS: usize = 21;
const TOTAL_COUNT_WORDS: usize = COUNT_WORDS + EMPTY_HEAD_SLOTS;

pub struct ClampCounter {
    buffer: Buffer,
    mapped: NonNull<u32>,
    /// Per-submission shader head hashes (`16 hex` as `u64`) interned into
    /// slots `0..EMPTY_HEAD_SLOTS` when `VICTORY_METAL_BARRIER_ACCESS_CENSUS=1`.
    /// Empty (no allocation) when off.
    head_hashes: Vec<u64>,
}

// The pointer refers to storage owned by the retained Metal buffer. The
// completion worker and encoder transfer ownership through the flight queue.
unsafe impl Send for ClampCounter {}

impl ClampCounter {
    pub fn new(device: &Device) -> Result<Self> {
        let mut info = sys::WMTBufferInfo {
            length: 4 * TOTAL_COUNT_WORDS as u64,
            options: sys::WMTResourceOptions::WMTResourceStorageModeShared,
            memory: sys::WMTMemoryPointer { ptr: std::ptr::null_mut() },
            gpu_address: 0,
        };
        // SAFETY: the live device fills in the mapping of this shared buffer.
        let object = Object::adopt_allocation(unsafe { sys::MTLDevice_newBuffer(device.handle(), &mut info) }, 0)
            .ok_or(Error("Metal indirect clamp counter allocation failed".into()))?;
        let mapped = NonNull::new(info.memory.ptr.cast::<u32>())
            .ok_or(Error("Metal indirect clamp counter is not mapped".into()))?;
        // SAFETY: the new buffer is unsubmitted and holds TOTAL_COUNT_WORDS u32s.
        unsafe { std::ptr::write_bytes(mapped.as_ptr(), 0, TOTAL_COUNT_WORDS) };
        Ok(Self {
            buffer: Buffer { object, gpu_address: info.gpu_address, len: info.length, cpu_address: None, guest: false, guest_window: None, span_live: None, options: info.options, pool: false },
            mapped,
            head_hashes: Vec::new(),
        })
    }

    /// Interns `head_hash` into a per-submission empty-dispatch counter slot
    /// (`0..EMPTY_HEAD_SLOTS`). Returns `None` once all slots are full.
    pub fn intern_empty_head(&mut self, head_hash: u64) -> Option<u8> {
        if let Some(pos) = self.head_hashes.iter().position(|&h| h == head_hash) {
            return Some(pos as u8);
        }
        if self.head_hashes.len() >= EMPTY_HEAD_SLOTS {
            return None;
        }
        let slot = self.head_hashes.len() as u8;
        self.head_hashes.push(head_hash);
        Some(slot)
    }

    /// Reads and resets the per-head empty-dispatch counters interned for this
    /// command buffer, appending `(head_hash, empty_count)` for non-zero entries.
    /// Does nothing when no heads were interned.
    ///
    /// # Safety
    /// Every command using this buffer must have finished before calling this.
    pub unsafe fn take_head_empty(&mut self, out: &mut Vec<(u64, u32)>) {
        if self.head_hashes.is_empty() {
            return;
        }
        for (idx, head_hash) in self.head_hashes.drain(..).enumerate() {
            // SAFETY: `idx < EMPTY_HEAD_SLOTS`, so `COUNT_WORDS + idx < TOTAL_COUNT_WORDS`.
            let count = unsafe { self.mapped.as_ptr().add(COUNT_WORDS + idx).replace(0) };
            if count != 0 {
                out.push((head_hash, count));
            }
        }
    }

    /// Resets the counters and returns what they counted.
    ///
    /// # Safety
    /// Every command using this buffer must have finished before calling this.
    pub unsafe fn take(&mut self) -> IndirectCounts {
        // SAFETY: the caller guarantees the GPU no longer accesses the buffer, which holds
        // COUNT_WORDS u32s.
        let w: [u32; COUNT_WORDS] = std::array::from_fn(|n| unsafe { self.mapped.as_ptr().add(n).replace(0) });
        IndirectCounts {
            clamped: w[0],
            mesh_records: w[1],
            mesh_groups: w[2],
            dispatch_groups: w[3],
            draw_records: w[4],
            draw_instances: w[5],
            dispatch_records: w[6],
            dispatch_empty: w[7],
            resolve_records: w[8],
            resolve_empty: w[9],
            particle_records: w[10],
            particle_empty: w[11],
            particle_groups: w[12],
            direct_bounded: w[13],
            resolve_groups: w[14],
            resolve_clamped: w[15],
            draw_instances_max: w[16],
            draw_drawn_max: w[17],
            mesh_zero_axis: w[18],
            mesh_3d: w[19],
            draw_dropped: w[20],
        }
    }
}

pub struct IndirectTranslator {
    pipeline: ComputePipeline,
    max_mesh_groups: u32,
    wide_x: u32,
    /// `VICTORY_METAL_MESH_ZERO_AXIS` ([`IndirectTranslator::mesh_zero_axis`]).
    mesh_zero_axis: bool,
    /// `translate_indirect_batch`.
    batch: Option<ComputePipeline>,
}

/// How a site's translations are encoded ([`IndirectTranslator::plan_site`]):
/// empty with batching off, so the site encodes as before.
#[derive(Default)]
pub struct IndirectSitePlan {
    runs: Vec<Run>,
    /// A `Run::Batch`'s table in `bytes` and its thread count, in run order.
    tables: Vec<(Range<usize>, u32)>,
    bytes: Vec<u8>,
    stats: SiteStats,
}

impl IndirectSitePlan {
    /// What the planned site costs (all zero with batching off).
    pub fn stats(&self) -> SiteStats {
        self.stats
    }
}

impl IndirectTranslator {
    pub fn new(device: &Device) -> Result<Self> {
        let pipeline = device.compute_pipeline_msl(SOURCE, "translate_indirect")?;
        // The API appends GPU families in order, with Apple1 = 1001.
        // SAFETY: the device remains live throughout the queries.
        let family = [10, 9].into_iter().find(|family| unsafe {
            sys::MTLDevice_supportsFamily(device.handle(), sys::WMTGPUFamily(1000 + family))
        }).unwrap_or(8);
        let batch = batch::batch_source(SOURCE)
            .ok_or(Error("indirect batch kernel: unexpected translate_indirect signature".into()))
            .and_then(|source| device.compute_pipeline_msl(&source, BATCH_KERNEL))
            .inspect(|_| tracing::info!("Metal indirect batch translation on"))
            .inspect_err(|error| tracing::warn!(%error, "Metal indirect batch translation unavailable"))
            .ok();
        Ok(Self { pipeline, max_mesh_groups: mesh_groups(family), wide_x: WIDE_X, mesh_zero_axis: false, batch })
    }

    /// Runs a mesh record `(x, 0, 0)` with `x > 0` as `(x, 1, 1)`, as a
    /// direct `DispatchMeshX` draws, instead of launching no group.
    pub fn mesh_zero_axis(mut self, on: bool) -> Self {
        self.mesh_zero_axis = on;
        self
    }

    pub fn prepare<'a>(
        &self,
        device: &Device,
        submission: &mut IndirectSubmission<'_>,
        completed: impl FnOnce() -> u64,
        source: IndirectSource<'a>,
        previous: Option<&IndirectBatch<'a>>,
        count_work: bool,
    ) -> Result<IndirectBatch<'a>> {
        let layout = Layout::new(source.kind).ok_or(Error("invalid indirect draw kind".into()))?;
        let (records, offset) = source.records;
        let bytes = layout.input_bytes(source.stride, source.max_count);
        let valid = |buffer: &Buffer, offset: u64, bytes| {
            offset.is_multiple_of(4)
                && offset
                    .checked_add(bytes)
                    .is_some_and(|end| end <= buffer.len)
        };
        if source.max_count == 0
            || !bytes.is_some_and(|bytes| valid(records, offset, bytes))
            || source
                .count
                .is_some_and(|(buffer, offset)| !valid(buffer, offset, 4))
        {
            return Err(Error("invalid indirect argument window or stride".into()));
        }
        let mut options = layout.options(source.stride, source.max_count, source.count.is_some(), self.max_mesh_groups, self.wide_x, count_work);
        if self.mesh_zero_axis {
            tag_mesh_zero_axis(&mut options);
        }
        // The render planner translates these adjacent sources at the same
        // point in the GPU stream. Share immutable results for matching
        // uncounted rectangles. Compute dispatches read at their own position.
        let shared = previous.filter(|batch| {
            matches!(source.kind, IndirectKind::Rectangles(_))
                && source.count.is_none()
                && records.handle() == batch.source.records.0.handle()
                && offset == batch.source.records.1
                && options == batch.options
        });
        let output = if let Some(batch) = shared {
            Allocation { buffer: Arc::clone(&batch.output.buffer), offset: batch.output.offset }
        } else {
            submission.allocate(source.max_count, completed, |len| device.private_buffer(len))?
        };
        Ok(IndirectBatch {
            source,
            options,
            output,
            shared: shared.is_some(),
        })
    }

    /// Append all translations for an encoder that precedes the consuming pass.
    /// Argument producers that use GPU-address writes must be ordered by the caller.
    pub fn append_steps<'a>(
        &'a self,
        batch: &'a IndirectBatch<'a>,
        counter: &'a ClampCounter,
        steps: &mut Vec<Compute<'a>>,
    ) {
        if batch.shared {
            return;
        }
        let (records, offset) = batch.source.records;
        let (count, count_offset) = batch.source.count.unwrap_or((records, 0));
        steps.extend([
            Compute::Pipeline {
                pipeline: &self.pipeline,
                threads_per_group: [THREADS, 1, 1],
            },
            Compute::Buffer {
                buffer: records,
                offset,
                index: 0,
            },
            Compute::Buffer {
                buffer: count,
                offset: count_offset,
                index: 1,
            },
            Compute::Buffer {
                buffer: &batch.output.buffer,
                offset: batch.output.offset,
                index: 2,
            },
            Compute::Bytes {
                bytes: &batch.options,
                index: 3,
            },
            Compute::Buffer { buffer: &counter.buffer, offset: 0, index: 4 },
            Compute::Dispatch {
                groups: groups(batch.source.max_count),
            },
        ]);
    }

    /// Groups a site's translations (the batches one render pass or one
    /// hoisted block translates at one point; see `indirect/batch.rs` for
    /// why their order and grouping do not matter). Empty with batching off.
    pub fn plan_site(&self, batches: &[Option<IndirectBatch<'_>>]) -> IndirectSitePlan {
        if self.batch.is_none() {
            return IndirectSitePlan::default();
        }
        let calls: Vec<Option<Call>> = batches.iter().map(|batch| batch.as_ref().filter(|batch| !batch.shared).map(|batch| Call {
            output: batch.output.buffer.handle(),
            max_count: batch.source.max_count,
            addressed: batch.source.records.0.gpu_address != 0
                && batch.source.count.is_none_or(|(count, _)| count.gpu_address != 0),
        })).collect();
        let (runs, stats) = batch::plan_runs(&calls);
        let mut bytes = Vec::new();
        let tables = runs.iter().filter_map(|run| match run {
            Run::Batch(members) => Some(members),
            Run::Single(_) => None,
        }).map(|members| {
            let start = bytes.len();
            let threads = batch::encode_table(members.iter().map(|&n| {
                let batch = batches[n].as_ref().expect("planned call");
                let (records, offset) = batch.source.records;
                Job {
                    src: records.gpu_address + offset,
                    count: batch.source.count.map_or(0, |(count, offset)| count.gpu_address + offset),
                    dst: (batch.output.offset / RECORD_BYTES) as u32,
                    max_count: batch.source.max_count,
                    options: &batch.options,
                }
            }), &mut bytes);
            (start..bytes.len(), threads)
        }).collect();
        IndirectSitePlan { runs, tables, bytes, stats }
    }

    /// Appends a site's translations: [`Self::append_steps`] for each batch
    /// with batching off, else one dispatch a group of `plan`.
    pub fn append_site<'a>(
        &'a self,
        batches: &'a [Option<IndirectBatch<'a>>],
        plan: &'a IndirectSitePlan,
        counter: &'a ClampCounter,
        steps: &mut Vec<Compute<'a>>,
    ) -> SiteStats {
        let Some(pipeline) = self.batch.as_ref().filter(|_| !plan.runs.is_empty()) else {
            let translated = batches.iter().flatten().filter(|batch| !batch.shared);
            for batch in batches.iter().flatten() {
                self.append_steps(batch, counter, steps);
            }
            return SiteStats::singles(translated.map(|batch| batch.source.max_count));
        };
        let mut tables = plan.tables.iter();
        let mut used: Vec<sys::obj_handle_t> = Vec::new();
        for run in &plan.runs {
            let members = match run {
                Run::Single(n) => {
                    self.append_steps(batches[*n].as_ref().expect("planned call"), counter, steps);
                    continue;
                }
                Run::Batch(members) => members,
            };
            let (table, threads) = tables.next().expect("a table a batch");
            // Sources are read through their GPU addresses: make them resident.
            used.clear();
            for &n in members {
                let source = &batches[n].as_ref().expect("planned call").source;
                for buffer in [Some(source.records.0), source.count.map(|(count, _)| count)].into_iter().flatten() {
                    if !used.contains(&buffer.handle()) {
                        used.push(buffer.handle());
                        steps.push(Compute::UseBuffer { buffer });
                    }
                }
            }
            let output = &batches[members[0]].as_ref().expect("planned call").output.buffer;
            steps.extend([
                Compute::Pipeline { pipeline, threads_per_group: [THREADS, 1, 1] },
                Compute::Buffer { buffer: output, offset: 0, index: 2 },
                Compute::Bytes { bytes: &plan.bytes[table.clone()], index: 3 },
                Compute::Buffer { buffer: &counter.buffer, offset: 0, index: 4 },
                Compute::Dispatch { groups: batch::groups(*threads) },
            ]);
        }
        plan.stats
    }
}

pub struct IndirectBatch<'a> {
    source: IndirectSource<'a>,
    options: [u8; OPTIONS_BYTES],
    output: Allocation<Buffer>,
    shared: bool,
}

impl IndirectBatch<'_> {
    /// A compute dispatch's own translation ([`IndirectTranslator::append_steps`]).
    pub fn dispatch_stats(&self) -> SiteStats {
        if self.shared { SiteStats::default() } else { SiteStats::dispatch(self.source.max_count) }
    }

    /// Counts this dispatch's records as a ray-resolve dispatch's
    /// ([`IndirectCounts::resolve_records`]) when work is counted. Before
    /// its translation is encoded.
    pub fn tag_ray_resolve(&mut self) {
        tag_ray_resolve(&mut self.options);
    }

    /// Counts this dispatch's records again as a probed encoder's
    /// ([`IndirectCounts::particle_records`]) when work is counted. Before
    /// its translation is encoded.
    pub fn tag_particle(&mut self) {
        tag_particle(&mut self.options);
    }

    /// Counts this dispatch's records in [`IndirectCounts::direct_bounded`]
    /// when the translation bounds their grid. Before its translation is
    /// encoded.
    pub fn tag_direct(&mut self) {
        tag_direct(&mut self.options);
    }

    /// Tags this dispatch's empty records for `VICTORY_METAL_BARRIER_ACCESS_CENSUS=1`
    /// (`clamps[21 + slot]`). Before its translation is encoded.
    pub fn tag_empty_head(&mut self, slot: u8) {
        tag_empty_head(&mut self.options, slot);
    }

    /// Inactive records have a zero workload so the CPU can encode the maximum count.
    pub fn records(&self) -> impl Iterator<Item = IndirectRecord<'_>> {
        (0..self.source.max_count).map(|index| {
            let (args_offset, info_offset, grid_offset) = record_offsets(self.output.offset, index);
            IndirectRecord {
                buffer: &self.output.buffer,
                args_offset,
                info_offset,
                grid_offset,
            }
        })
    }
}

pub struct IndirectRecord<'a> {
    pub buffer: &'a Buffer,
    pub args_offset: u64,
    pub info_offset: u64,
    pub grid_offset: u64,
}
