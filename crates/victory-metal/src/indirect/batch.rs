//! One dispatch for the indirect translations of a site.
//!
//! A site is the set of translations the render planner puts at one point
//! of the GPU stream: those of a render pass's indirect draws, in the
//! compute encoder before the pass, and those hoisted to the end of a title
//! compute encoder. Invariant: no title work sits between the translations
//! of a site, only other translations, and a translation writes only its
//! own arena records and the clamp counter. So the title memory a site reads
//! (records, counts) has the same bytes for every translation of the site,
//! whatever their order or grouping, and one dispatch that translates every
//! record of the site writes the same records as one dispatch per call.
//! A compute dispatch's own translation sits right before it, after the
//! dispatches before it in the same serial encoder, any of which may write
//! its arguments: it is never batched.

use super::{OPTIONS_BYTES, THREADS};

/// Table head: the job count, the thread count, two unused words.
const TABLE_HEAD: usize = 16;
/// A job: source and count GPU addresses, the first output record in the
/// bound arena chunk, the first thread, then the call's `Options` verbatim
/// (`BatchJob` in [`batch_source`]; 8-byte aligned for the addresses).
const JOB_BYTES: usize = (24 + OPTIONS_BYTES).next_multiple_of(8);
/// The table goes by `setBytes`, at most 4 KiB.
const TABLE_BYTES: usize = 4096;
pub(super) const TABLE_JOBS: usize = (TABLE_BYTES - TABLE_HEAD) / JOB_BYTES;
pub(super) const BATCH_KERNEL: &str = "translate_indirect_batch";

/// A translated call as the planner sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Call {
    /// The arena chunk its records go to: one group binds one chunk.
    pub output: u64,
    pub max_count: u32,
    /// Its source and count buffers have GPU addresses.
    pub addressed: bool,
}

/// The translations of one site, in dispatch order.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Run {
    /// The call's own `translate_indirect` dispatch, as with batching off.
    Single(usize),
    /// One `translate_indirect_batch` dispatch for these calls.
    Batch(Vec<usize>),
}

/// What the translations of a frame cost, for `MetalFrameProfile`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SiteStats {
    /// Translation dispatches encoded.
    pub helpers: u64,
    /// Calls translated (rectangles that share a previous output are not).
    pub calls: u64,
    /// Records translated (the sum of their `max_count`).
    pub records: u64,
    /// Batch dispatches, and the calls they translate.
    pub batched_runs: u64,
    pub batched_calls: u64,
    /// A compute dispatch's translation: title work before it in its
    /// encoder may write its arguments.
    pub break_dispatch: u64,
    /// A site's group closed because its records go to another arena chunk.
    pub break_chunk: u64,
    /// A site's group closed because its table was full.
    pub break_table: u64,
    /// A call kept its own dispatch: a source without a GPU address.
    pub break_address: u64,
}

impl SiteStats {
    /// A call with its own dispatch, outside any site.
    pub(super) fn dispatch(max_count: u32) -> Self {
        Self { helpers: 1, calls: 1, records: max_count.into(), break_dispatch: 1, ..Self::default() }
    }

    /// Calls each with its own dispatch: batching off.
    pub(super) fn singles(calls: impl Iterator<Item = u32>) -> Self {
        let mut stats = Self::default();
        for max_count in calls {
            stats.helpers += 1;
            stats.calls += 1;
            stats.records += u64::from(max_count);
        }
        stats
    }
}

/// Groups a site's calls (`None`: nothing to translate). Order within a site
/// does not matter (module invariant); a group shares one output chunk and
/// one table, and a group of one keeps the legacy dispatch.
pub(super) fn plan_runs(calls: &[Option<Call>]) -> (Vec<Run>, SiteStats) {
    let mut runs = Vec::new();
    let mut stats = SiteStats::default();
    let mut open: Vec<usize> = Vec::new();
    let mut open_output = 0;
    let close = |open: &mut Vec<usize>, runs: &mut Vec<Run>, stats: &mut SiteStats| {
        match open.len() {
            0 => return,
            1 => runs.push(Run::Single(open[0])),
            n => {
                stats.batched_runs += 1;
                stats.batched_calls += n as u64;
                runs.push(Run::Batch(std::mem::take(open)));
            }
        }
        open.clear();
        stats.helpers += 1;
    };
    for (index, call) in calls.iter().enumerate() {
        let Some(call) = call else { continue };
        stats.calls += 1;
        stats.records += u64::from(call.max_count);
        if !call.addressed {
            stats.break_address += 1;
            stats.helpers += 1;
            runs.push(Run::Single(index));
            continue;
        }
        if !open.is_empty() && call.output != open_output {
            stats.break_chunk += 1;
            close(&mut open, &mut runs, &mut stats);
        } else if open.len() == TABLE_JOBS {
            stats.break_table += 1;
            close(&mut open, &mut runs, &mut stats);
        }
        open_output = call.output;
        open.push(index);
    }
    close(&mut open, &mut runs, &mut stats);
    (runs, stats)
}

/// One job of a group's table.
pub(super) struct Job<'a> {
    pub src: u64,
    pub count: u64,
    /// First output record in the bound chunk.
    pub dst: u32,
    pub max_count: u32,
    pub options: &'a [u8; OPTIONS_BYTES],
}

/// Appends a group's table to `out` and returns its thread count.
pub(super) fn encode_table<'a>(jobs: impl ExactSizeIterator<Item = Job<'a>>, out: &mut Vec<u8>) -> u32 {
    let head = out.len();
    let len = jobs.len();
    out.resize(head + TABLE_HEAD + len * JOB_BYTES, 0);
    let mut first = 0u32;
    for (n, job) in jobs.enumerate() {
        let at = head + TABLE_HEAD + n * JOB_BYTES;
        out[at..at + 8].copy_from_slice(&job.src.to_le_bytes());
        out[at + 8..at + 16].copy_from_slice(&job.count.to_le_bytes());
        out[at + 16..at + 20].copy_from_slice(&job.dst.to_le_bytes());
        out[at + 20..at + 24].copy_from_slice(&first.to_le_bytes());
        out[at + 24..at + 24 + OPTIONS_BYTES].copy_from_slice(job.options);
        first += job.max_count;
    }
    out[head..head + 4].copy_from_slice(&(len as u32).to_le_bytes());
    out[head + 4..head + 8].copy_from_slice(&first.to_le_bytes());
    first
}

pub(super) fn groups(threads: u32) -> [u64; 3] {
    [u64::from(threads).div_ceil(THREADS), 1, 1]
}

/// The `translate_indirect_batch` kernel built from `legacy`
/// (`indirect.metal`): its structs, then a kernel that finds a thread's job,
/// declares the legacy kernel's parameters from it under the same names and
/// types, and runs the legacy body verbatim. The two kernels cannot drift:
/// `None` when the legacy signature is not the five buffers and a thread id.
pub(super) fn batch_source(legacy: &str) -> Option<String> {
    let start = legacy.find("kernel void translate_indirect(")?;
    let open = start + legacy[start..].find('(')?;
    let close = matching(legacy, open, '(', ')')?;
    let body_open = close + legacy[close..].find('{')?;
    let body_close = matching(legacy, body_open, '{', '}')?;
    let mut params: [Option<(&str, &str)>; 6] = [None; 6];
    for param in legacy[open + 1..close].split(',') {
        let (decl, attribute) = param.split_once("[[")?;
        let decl = decl.trim();
        let name_at = decl.rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))? + 1;
        let (ty, name) = decl.split_at(name_at);
        let slot = match attribute.split_once("]]")?.0.trim() {
            "buffer(0)" => 0,
            "buffer(1)" => 1,
            "buffer(2)" => 2,
            "buffer(3)" => 3,
            "buffer(4)" => 4,
            "thread_position_in_grid" => 5,
            _ => return None,
        };
        if name.is_empty() || params[slot].replace((ty.trim_end(), name)).is_some() {
            return None;
        }
    }
    let [Some(src), Some(count), Some(dst), Some(opts), Some(counter), Some(id)] = params else { return None };
    let ty = |(ty, _): (&str, &str)| if ty.ends_with(['*', '&']) { ty.to_owned() } else { format!("{ty} ") };
    let (src_ty, count_ty, counter_ty) = (ty(src), ty(count), ty(counter));
    let (dst_ty, opts_ty, id_ty) = (ty(dst), ty(opts), ty(id));
    let (src, count, dst, opts, counter, id) = (src.1, count.1, dst.1, opts.1, counter.1, id.1);
    let body = &legacy[body_open + 1..body_close];
    Some(format!(
        "{prefix}// Generated by indirect/batch.rs (`batch_source`): one thread per
// record of every job in the table, through translate_indirect's body.
struct BatchJob {{
    ulong src, count;
    uint dst, first;
    Options opts;
}};

kernel void {BATCH_KERNEL}(constant uint *batch_table_ [[buffer(3)]],
                                     device Record *batch_records_ [[buffer(2)]],
                                     {counter_ty}batch_counter_ [[buffer(4)]],
                                     uint batch_thread_ [[thread_position_in_grid]]) {{
    uint batch_jobs_ = batch_table_[0];
    if (batch_jobs_ == 0) return;
    constant BatchJob *batch_list_ = reinterpret_cast<constant BatchJob *>(batch_table_ + {head_words});
    uint batch_lo_ = 0, batch_hi_ = batch_jobs_;
    while (batch_hi_ - batch_lo_ > 1) {{
        uint batch_mid_ = (batch_lo_ + batch_hi_) / 2;
        if (batch_list_[batch_mid_].first <= batch_thread_) batch_lo_ = batch_mid_; else batch_hi_ = batch_mid_;
    }}
    constant BatchJob &batch_job_ = batch_list_[batch_lo_];
    {src_ty}{src} = reinterpret_cast<{src_ty}>(batch_job_.src);
    {count_ty}{count} = reinterpret_cast<{count_ty}>(batch_job_.count);
    {dst_ty}{dst} = batch_records_ + batch_job_.dst;
    {opts_ty}{opts} = batch_job_.opts;
    {counter_ty}{counter} = batch_counter_;
    {id_ty}{id} = batch_thread_ - batch_job_.first;
    {{{body}}}
}}
",
        prefix = &legacy[..start],
        head_words = TABLE_HEAD / 4,
    ))
}

/// The index of the bracket closing the one at `open`.
fn matching(text: &str, open: usize, left: char, right: char) -> Option<usize> {
    let mut depth = 0usize;
    for (at, c) in text[open..].char_indices() {
        if c == left {
            depth += 1;
        } else if c == right {
            depth -= 1;
            if depth == 0 {
                return Some(open + at);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::{IndirectIndex, IndirectKind, Layout, SOURCE, WIDE_X, mesh_groups};
    use super::*;
    use crate::msc::GeometryConfig;

    #[test]
    fn job_table_fits_set_bytes() {
        assert_eq!(JOB_BYTES, 96);
        assert_eq!(TABLE_JOBS, 42);
        assert!(TABLE_HEAD + TABLE_JOBS * JOB_BYTES <= TABLE_BYTES);
        assert!(TABLE_HEAD + (TABLE_JOBS + 1) * JOB_BYTES > TABLE_BYTES);
    }

    fn call(output: u64, max_count: u32) -> Option<Call> {
        Some(Call { output, max_count, addressed: true })
    }

    #[test]
    fn a_site_is_one_batch_and_a_lone_call_keeps_its_dispatch() {
        let (runs, stats) = plan_runs(&[call(1, 1), None, call(1, 65), call(1, 3)]);
        assert_eq!(runs, [Run::Batch(vec![0, 2, 3])]);
        assert_eq!(stats, SiteStats { helpers: 1, calls: 3, records: 69, batched_runs: 1, batched_calls: 3, ..SiteStats::default() });
        let (runs, stats) = plan_runs(&[None, call(1, 4)]);
        assert_eq!(runs, [Run::Single(1)]);
        assert_eq!(stats, SiteStats::singles([4].into_iter()));
        assert_eq!(plan_runs(&[None, None]), (vec![], SiteStats::default()));
    }

    #[test]
    fn groups_break_on_chunk_table_and_missing_address() {
        let mut calls = vec![call(1, 1), call(1, 1), call(2, 1)];
        calls.push(Some(Call { output: 2, max_count: 2, addressed: false }));
        calls.push(call(2, 1));
        let (runs, stats) = plan_runs(&calls);
        assert_eq!(runs, [Run::Batch(vec![0, 1]), Run::Single(3), Run::Batch(vec![2, 4])]);
        assert_eq!((stats.helpers, stats.break_chunk, stats.break_address, stats.break_table), (3, 1, 1, 0));
        assert_eq!((stats.calls, stats.records, stats.batched_calls), (5, 6, 4));

        let full: Vec<_> = (0..=TABLE_JOBS).map(|_| call(7, 1)).collect();
        let (runs, stats) = plan_runs(&full);
        assert_eq!(runs, [Run::Batch((0..TABLE_JOBS).collect()), Run::Single(TABLE_JOBS)]);
        assert_eq!((stats.helpers, stats.break_table, stats.batched_runs), (2, 1, 1));
    }

    /// CPU mirror of the kernel's job search.
    fn table_job(table: &[u8], thread: u32) -> Option<(usize, u32)> {
        let word = |at: usize| u32::from_le_bytes(table[at..at + 4].try_into().unwrap());
        let jobs = word(0) as usize;
        if jobs == 0 {
            return None;
        }
        let first = |job: usize| word(TABLE_HEAD + job * JOB_BYTES + 20);
        let (mut lo, mut hi) = (0, jobs);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if first(mid) <= thread { lo = mid } else { hi = mid }
        }
        Some((lo, thread - first(lo)))
    }

    fn job_options(table: &[u8], job: usize) -> [u8; OPTIONS_BYTES] {
        let at = TABLE_HEAD + job * JOB_BYTES + 24;
        table[at..at + OPTIONS_BYTES].try_into().unwrap()
    }

    /// CPU mirror of translate_indirect's body for one record: the 16 words
    /// it writes, or `None` when the thread returns before writing.
    fn reference_record(options: &[u8; OPTIONS_BYTES], src: &[u32], count: u32, id: u32) -> Option<[u32; 16]> {
        let word = |n: usize| u32::from_le_bytes(options[n * 4..n * 4 + 4].try_into().unwrap());
        let (kind, words, stride, max_count, has_count, index_capacity, object_stride) =
            (word(0), word(1), word(2), word(3), word(4), word(5), word(6));
        let (max_axis, max_groups, wide_x, count_work) = (word(13), word(14), word(15), word(16));
        if id >= max_count {
            return None;
        }
        let mut out = [0u32; 16];
        let live = if has_count != 0 { max_count.min(count) } else { max_count };
        if id < live {
            for i in 0..words as usize {
                out[i] = src[(id * stride) as usize + i];
            }
            if kind == 3 && count_work & 16 != 0 && out[0] > 0 && (out[1] == 0 || out[2] == 0) {
                out[1] = out[1].max(1);
                out[2] = out[2].max(1);
            }
            if max_groups != 0 {
                let original = [out[0], out[1], out[2]];
                let mut grid = original.map(|axis| axis.min(max_axis));
                if original[0] <= wide_x {
                    grid[0] = original[0];
                }
                if !grid.contains(&0) {
                    let mut remaining = max_groups;
                    for axis in &mut grid {
                        *axis = (*axis).min(remaining);
                        remaining /= *axis;
                    }
                }
                if grid != original && grid.contains(&0) {
                    grid = [0; 3];
                }
                out[..3].copy_from_slice(&grid);
            }
        }
        if (6..=9).contains(&kind) {
            let strip = kind & 1 != 0;
            let per = if strip { 2 } else { 4 };
            let (count, first) = (out[0], out[2]);
            let units = if first % per != 0 { 0 } else if strip { (count / 2).saturating_sub(1) } else { count / 4 };
            if kind >= 8 {
                out[4] = out[3];
                out[3] = 0;
            }
            let quads = index_capacity / 6;
            out[0] = units.min(quads) * 6;
            out[2] = (first / per).min(quads) * 6;
        }
        if kind == 1 || kind >= 5 {
            let first = out[2];
            out[0] = if first < index_capacity { out[0].min(index_capacity - first) } else { 0 };
        }
        if object_stride == 0 && kind != 2 && kind != 3 && id < live
            && (out[1] > 1 << 20 || u64::from(out[0]) * u64::from(out[1]) > 1 << 26)
        {
            out[0] = 0;
            out[1] = 0;
        }
        if object_stride != 0 {
            let n = (out[0] / 3) * 3;
            let instances = out[1];
            let groups = n.div_ceil(object_stride);
            let bad = n == 0 || instances == 0 || n > 1 << 24 || instances > 65535
                || u64::from(n) * u64::from(instances) > 1 << 26 || groups > 65535
                || u64::from(groups) * u64::from(instances) > 1 << 20;
            let (n, instances) = if bad { (0, 0) } else {
                out[12..15].copy_from_slice(&[groups, instances, 1]);
                (n, instances)
            };
            out[0] = n;
            out[1] = instances;
            for i in 0..6 {
                out[6 + i] = word(7 + i);
            }
        }
        Some(out)
    }

    /// A mixed group (dispatch, mesh, counted indexed, rectangles) writes the
    /// same records through the table as each call through its own options.
    #[test]
    fn batched_records_match_one_dispatch_per_call() {
        let index = IndirectIndex { capacity: 300, index_type: 1, gpu_address: 0x4000 };
        let config = GeometryConfig { vertex_output_size: 256, max_input_primitives: 32, max_payload_size: 16384 };
        // (kind, stride in bytes, max_count, count buffer, records)
        let calls: [(IndirectKind, u32, u32, Option<u32>, Vec<u32>); 5] = [
            (IndirectKind::Dispatch, 12, 3, None, vec![8, 4, 1, 70_000, 2, 1, u32::MAX, u32::MAX, 3]),
            (IndirectKind::DrawMesh, 16, 2, Some(1), vec![32, 32, 32, 0, 5, 5, 5, 0]),
            (IndirectKind::DrawIndexed(index), 20, 65, Some(64), (0..65 * 5).map(|n| n * 7 % 400).collect()),
            (IndirectKind::Rectangles(config), 16, 2, None, vec![129, 3, 6, 2, 0, 9, 0, 0]),
            (IndirectKind::DrawMesh, 12, 1, None, vec![1, 1, 1]),
        ];
        let options: Vec<[u8; OPTIONS_BYTES]> = calls.iter().enumerate().map(|(n, (kind, stride, max_count, count, _))| {
            Layout::new(*kind).unwrap().options(*stride, *max_count, count.is_some(), mesh_groups(9), WIDE_X, n % 2 == 0)
        }).collect();
        let mut table = vec![0xAA; 3];
        let threads = encode_table(calls.iter().zip(&options).enumerate().map(|(n, ((_, _, max_count, _, _), options))| Job {
            src: 0x1000 * (n as u64 + 1),
            count: if calls[n].3.is_some() { 0x9000 + n as u64 } else { 0 },
            dst: 7 * n as u32,
            max_count: *max_count,
            options,
        }), &mut table);
        let table = &table[3..];
        assert_eq!(threads, 3 + 2 + 65 + 2 + 1);
        assert_eq!(u32::from_le_bytes(table[4..8].try_into().unwrap()), threads);
        let mut seen = vec![vec![false; 65]; calls.len()];
        for thread in 0..groups(threads)[0] as u32 * THREADS as u32 {
            let (job, id) = table_job(table, thread).unwrap();
            let (_, _, max_count, count, records) = &calls[job];
            let decoded = job_options(table, job);
            assert_eq!(decoded, options[job]);
            let batched = reference_record(&decoded, records, count.unwrap_or(0), id);
            assert_eq!(batched.is_some(), thread < threads, "thread {thread}");
            if let Some(record) = batched {
                assert!(!std::mem::replace(&mut seen[job][id as usize], true));
                assert_eq!(Some(record), reference_record(&options[job], records, count.unwrap_or(0), id));
                let at = TABLE_HEAD + job * JOB_BYTES;
                assert_eq!(u32::from_le_bytes(table[at + 16..at + 20].try_into().unwrap()), 7 * job as u32);
                assert!(id < *max_count);
            }
        }
        for (job, (_, _, max_count, _, _)) in calls.iter().enumerate() {
            assert!(seen[job][..*max_count as usize].iter().all(|seen| *seen), "job {job}");
        }
        // Spot checks of the mirror itself: clamps, count and index limits.
        assert_eq!(reference_record(&options[0], &calls[0].4, 0, 2).unwrap()[..3], [65535, 256, 1]);
        assert_eq!(reference_record(&options[1], &calls[1].4, 1, 1).unwrap()[..3], [0; 3]);
        assert_eq!(reference_record(&options[1], &calls[1].4, 1, 0).unwrap()[..3], [32, 32, 32]);
        assert_eq!(reference_record(&options[2], &calls[2].4, 64, 64).unwrap(), [0; 16]);
    }

    /// Quad lists and strips point into the list the CPU expanded from the
    /// start of the view (or vertex 0); a first index between quads draws
    /// nothing, and the list bounds every record.
    #[test]
    fn expanded_records_point_into_the_cpu_list() {
        let quads = Layout::new(IndirectKind::Expanded { capacity: 12, strip: false, indexed: true }).unwrap();
        let options = quads.options(20, 4, false, mesh_groups(9), WIDE_X, false);
        assert_eq!(options[..28], [6u32, 5, 5, 4, 0, 12, 0].map(u32::to_le_bytes).concat());
        let records = [4, 3, 0, 0, 0, 8, 1, 4, 7, 2, 4, 1, 2, 0, 0, u32::MAX, 1, u32::MAX, 0, 0];
        // The DOF tile grid: one quad per instance.
        assert_eq!(reference_record(&options, &records, 0, 0).unwrap()[..5], [6, 3, 0, 0, 0]);
        // Two quads from index 4: twelve indices from 6, bounded by the list.
        assert_eq!(reference_record(&options, &records, 0, 1).unwrap()[..5], [6, 1, 6, 7, 2]);
        assert_eq!(reference_record(&options, &records, 0, 2).unwrap()[..5], [0, 1, 0, 0, 0]);
        assert_eq!(reference_record(&options, &records, 0, 3).unwrap()[..5], [0, 1, 12, 0, 0]);

        let strip = Layout::new(IndirectKind::Expanded { capacity: 42, strip: true, indexed: false }).unwrap();
        let options = strip.options(16, 2, false, mesh_groups(9), WIDE_X, false);
        assert_eq!(options[..8], [9u32, 4].map(u32::to_le_bytes).concat());
        let records = [6, 2, 8, 5, 3, 1, 0, 0];
        assert_eq!(reference_record(&options, &records, 0, 0).unwrap()[..5], [12, 2, 24, 0, 5]);
        assert_eq!(reference_record(&options, &records, 0, 1).unwrap()[..5], [0, 1, 0, 0, 0]);
    }

    #[test]
    fn empty_table_has_no_job() {
        let mut table = Vec::new();
        assert_eq!(encode_table(std::iter::empty(), &mut table), 0);
        assert_eq!(table_job(&table, 0), None);
    }

    /// The batch kernel runs translate_indirect's body verbatim under the
    /// legacy parameter names (prints the source for `xcrun metal` with
    /// `--nocapture`).
    #[test]
    fn batch_kernel_reuses_the_legacy_body() {
        let source = batch_source(SOURCE).unwrap();
        let open = SOURCE.find("[[thread_position_in_grid]]) {").unwrap();
        let body = &SOURCE[SOURCE[open..].find('{').unwrap() + open + 1..SOURCE.trim_end().len() - 1];
        assert!(source.contains(body));
        assert!(source.starts_with(&SOURCE[..SOURCE.find("kernel void").unwrap()]));
        for line in [
            "device const uint *src = reinterpret_cast<device const uint *>(batch_job_.src);",
            "device const uint *count = reinterpret_cast<device const uint *>(batch_job_.count);",
            "device Record *dst = batch_records_ + batch_job_.dst;",
            "constant Options &opts = batch_job_.opts;",
            "device atomic_uint *clamps = batch_counter_;",
            "uint id = batch_thread_ - batch_job_.first;",
        ] {
            assert!(source.contains(line), "{line}");
        }
        assert_eq!(source.matches("kernel void").count(), 1);
        println!("---- BEGIN translate_indirect_batch MSL ----\n{source}---- END translate_indirect_batch MSL ----");
    }

    #[test]
    fn batch_kernel_follows_renamed_legacy_parameters() {
        let renamed = SOURCE.replace("*clamps", "*counts").replace("(clamps,", "(counts,");
        let source = batch_source(&renamed).unwrap();
        assert!(source.contains("device atomic_uint *counts = batch_counter_;"));
        assert!(source.contains("atomic_fetch_add_explicit(counts, 1u"));
        let missing = SOURCE.replace("device atomic_uint *clamps [[buffer(4)]],\n", "");
        assert_eq!(batch_source(&missing), None);
        assert_eq!(batch_source("kernel void other() {}"), None);
    }
}
