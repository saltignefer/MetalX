//! Buffer copies at any byte alignment, as compute passes. Metal's blit
//! copy needs offsets and a length that are multiples of 4; this kernel
//! does not. When the source and destination overlap, the copy goes
//! through a scratch buffer in two passes, so the result is a memmove.

/// Threads per group of `copy_bytes`.
pub const THREADS: u64 = 64;
/// Bytes one thread copies (`BYTES_PER_THREAD` in byte_copy.metal).
pub const BYTES_PER_THREAD: u64 = 16;
/// The longest copy this path takes: byte indices in the kernel are 32-bit.
pub const MAX_LEN: u64 = 1 << 31;
/// Buffers are bound at this alignment. The rest of each offset goes to the
/// kernel as a skip.
const BIND_ALIGN: u64 = 16;
/// The most groups along x. The rest of the grid goes along y.
const GROUPS_X: u64 = 65_535;

/// The memory a pass reads or writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Src,
    Dst,
    Scratch,
}

/// One dispatch of `copy_bytes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pass {
    /// Where the pass reads, and the offset its buffer is bound at.
    pub read: (Place, u64),
    pub write: (Place, u64),
    /// The kernel's `ByteCopy`: source skip, destination skip, length.
    pub params: [u8; 16],
    pub groups: [u64; 3],
}

impl Pass {
    fn new(read: (Place, u64), write: (Place, u64), len: u64) -> Self {
        let bind = |(place, offset): (Place, u64)| ((place, offset - offset % BIND_ALIGN), (offset % BIND_ALIGN) as u32);
        let ((read, src_skip), (write, dst_skip)) = (bind(read), bind(write));
        let mut params = [0; 16];
        for (i, word) in [src_skip, dst_skip, len as u32, 0].into_iter().enumerate() {
            params[i * 4..][..4].copy_from_slice(&word.to_le_bytes());
        }
        Self { read, write, params, groups: groups(len) }
    }

    fn word(&self, index: usize) -> u64 {
        u64::from(u32::from_le_bytes(self.params[index * 4..][..4].try_into().expect("4 bytes")))
    }

    /// The byte the pass starts reading at, past its binding.
    pub fn src_skip(&self) -> u64 {
        self.word(0)
    }

    pub fn dst_skip(&self) -> u64 {
        self.word(1)
    }

    pub fn bytes(&self) -> u64 {
        self.word(2)
    }
}

fn groups(len: u64) -> [u64; 3] {
    let total = len.div_ceil(BYTES_PER_THREAD).div_ceil(THREADS).max(1);
    let x = total.min(GROUPS_X);
    [x, total.div_ceil(x), 1]
}

/// The passes of one copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    passes: [Option<Pass>; 2],
}

impl Plan {
    /// A copy of `len` bytes from `src` to `dst` (offsets in their buffers).
    /// `scratch`: the offset of `len` free bytes in a scratch buffer, for
    /// ranges that overlap. `None` when `len` is 0 or too long.
    pub fn new(src: u64, dst: u64, len: u64, scratch: Option<u64>) -> Option<Self> {
        if len == 0 || len > MAX_LEN {
            return None;
        }
        let passes = match scratch {
            None => [Some(Pass::new((Place::Src, src), (Place::Dst, dst), len)), None],
            Some(at) => [
                Some(Pass::new((Place::Src, src), (Place::Scratch, at), len)),
                Some(Pass::new((Place::Scratch, at), (Place::Dst, dst), len)),
            ],
        };
        Some(Self { passes })
    }

    /// In order. A memory barrier goes between two passes.
    pub fn passes(&self) -> impl Iterator<Item = &Pass> {
        self.passes.iter().flatten()
    }
}

#[cfg(windows)]
pub use encode::ByteCopier;

#[cfg(windows)]
mod encode {
    use super::{Place, Plan, THREADS};
    use crate::{Buffer, Compute, ComputePipeline, Device, Result};

    const SOURCE: &str = include_str!("byte_copy.metal");

    pub struct ByteCopier {
        pipeline: ComputePipeline,
    }

    impl ByteCopier {
        pub fn new(device: &Device) -> Result<Self> {
            Ok(Self { pipeline: device.compute_pipeline_msl(SOURCE, "copy_bytes")? })
        }

        /// The compute steps of `plan`. False: it needs a scratch buffer and
        /// none was given.
        pub fn append_steps<'a>(
            &'a self,
            plan: &'a Plan,
            src: &'a Buffer,
            dst: &'a Buffer,
            scratch: Option<&'a Buffer>,
            steps: &mut Vec<Compute<'a>>,
        ) -> bool {
            let buffer = |place| match place {
                Place::Src => Some(src),
                Place::Dst => Some(dst),
                Place::Scratch => scratch,
            };
            let start = steps.len();
            steps.push(Compute::Pipeline { pipeline: &self.pipeline, threads_per_group: [THREADS, 1, 1] });
            for (n, pass) in plan.passes().enumerate() {
                let (Some(read), Some(write)) = (buffer(pass.read.0), buffer(pass.write.0)) else {
                    steps.truncate(start);
                    return false;
                };
                if n != 0 {
                    steps.push(Compute::Barrier);
                }
                steps.extend([
                    Compute::Buffer { buffer: read, offset: pass.read.1, index: 0 },
                    Compute::Buffer { buffer: write, offset: pass.write.1, index: 1 },
                    Compute::Bytes { bytes: &pass.params, index: 2 },
                    Compute::Dispatch { groups: pass.groups },
                ]);
            }
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Title memory both windows map, and the scratch buffer.
    struct Memory {
        title: Vec<u8>,
        scratch: Vec<u8>,
    }

    impl Memory {
        fn new(len: usize) -> Self {
            Self { title: (0..len).map(|i| (i * 7 + 3) as u8).collect(), scratch: vec![0xEE; len] }
        }

        fn place(&mut self, place: Place) -> &mut Vec<u8> {
            if place == Place::Scratch { &mut self.scratch } else { &mut self.title }
        }
    }

    /// `copy_bytes` for one pass, thread by thread as byte_copy.metal has it.
    /// A pass never reads bytes it writes, so the thread order is free.
    fn run(pass: &Pass, memory: &mut Memory) {
        let grid_x = pass.groups[0] * THREADS;
        let (src_skip, dst_skip, len) = (pass.src_skip(), pass.dst_skip(), pass.bytes());
        for y in 0..pass.groups[1] {
            for x in (0..grid_x).rev() {
                let first = (y * grid_x + x) * BYTES_PER_THREAD;
                if first >= len { continue; }
                for i in first..(first + BYTES_PER_THREAD).min(len) {
                    let byte = memory.place(pass.read.0)[(pass.read.1 + src_skip + i) as usize];
                    memory.place(pass.write.0)[(pass.write.1 + dst_skip + i) as usize] = byte;
                }
            }
        }
    }

    fn check(src: usize, dst: usize, len: usize) {
        let overlap = src.abs_diff(dst) < len;
        let scratch = overlap.then_some(0);
        let plan = Plan::new(src as u64, dst as u64, len as u64, scratch).expect("a plan");
        let mut memory = Memory::new(4096);
        let mut expected = memory.title.clone();
        expected.copy_within(src..src + len, dst);
        for pass in plan.passes() {
            assert_eq!(pass.read.1 % BIND_ALIGN, 0);
            assert_eq!(pass.write.1 % BIND_ALIGN, 0);
            assert!(pass.src_skip() < BIND_ALIGN && pass.dst_skip() < BIND_ALIGN);
            assert_eq!(pass.bytes(), len as u64);
            assert!(pass.groups[0] * pass.groups[1] * THREADS * BYTES_PER_THREAD >= len as u64);
            // No pass reads what it writes, in the same memory.
            let span = |(place, at): (Place, u64), skip: u64| (place != Place::Scratch, at + skip, at + skip + len as u64);
            let (read, write) = (span(pass.read, pass.src_skip()), span(pass.write, pass.dst_skip()));
            assert!(read.0 != write.0 || read.2 <= write.1 || write.2 <= read.1, "pass {pass:?} reads what it writes");
            run(pass, &mut memory);
        }
        assert_eq!(plan.passes().count(), if overlap { 2 } else { 1 });
        assert_eq!(memory.title, expected, "src {src} dst {dst} len {len}");
    }

    #[test]
    fn copies_at_every_byte_shift() {
        for len in [1, 3, 4, 15, 16, 17, 63, 1000, 1027] {
            for src_shift in 0..4 {
                for dst_shift in 0..4 {
                    check(64 + src_shift, 2048 + dst_shift, len);
                    check(2048 + src_shift, 64 + dst_shift, len);
                }
            }
        }
    }

    #[test]
    fn overlapping_copies_by_one_byte_either_way_are_memmoves() {
        for len in [2, 4, 5, 16, 17, 1000, 1027] {
            for shift in 0..4 {
                let src = 512 + shift;
                check(src, src + 1, len);
                check(src, src - 1, len);
            }
        }
    }

    #[test]
    fn a_large_grid_spills_into_y() {
        let groups = groups(MAX_LEN);
        assert!(groups[0] <= GROUPS_X);
        assert!(groups[0] * groups[1] * THREADS * BYTES_PER_THREAD >= MAX_LEN);
        assert_eq!(Plan::new(0, 1, 0, None), None);
        assert_eq!(Plan::new(0, 1, MAX_LEN + 1, None), None);
    }
}
