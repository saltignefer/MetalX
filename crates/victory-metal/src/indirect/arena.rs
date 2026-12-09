use std::sync::Arc;

use super::RECORD_BYTES;

const CHUNK_BYTES: u64 = 128 << 10;
// Metal indirect arguments require 4-byte alignment. Align each batch base
// to 256 bytes while keeping the 64-byte stride shared with indirect.metal.
const ALIGNMENT: u64 = 256;

struct Chunk<B> {
    buffer: Arc<B>,
    capacity: u64,
    retire_serial: u64,
}

pub(super) struct Allocation<B> {
    pub(super) buffer: Arc<B>,
    pub(super) offset: u64,
}

pub struct Arena<B> {
    chunks: Vec<Chunk<B>>,
}

impl<B> Default for Arena<B> {
    fn default() -> Self {
        Self { chunks: Vec::new() }
    }
}

impl<B> Arena<B> {
    pub fn begin(&mut self) -> Submission<'_, B> {
        Submission {
            chunks: &mut self.chunks,
            used: 0,
            cursor: 0,
        }
    }
}

/// Allocations for a single command buffer. Dropping an uncommitted
/// submission leaves its chunks available for reuse.
pub struct Submission<'a, B> {
    // The used prefix belongs to this command buffer, with the active chunk last.
    chunks: &'a mut Vec<Chunk<B>>,
    used: usize,
    cursor: u64,
}

impl<B> Submission<'_, B> {
    pub(super) fn allocate<E>(
        &mut self,
        max_count: u32,
        completed: impl FnOnce() -> u64,
        create: impl FnOnce(u64) -> Result<B, E>,
    ) -> Result<Allocation<B>, E> {
        self.allocate_bytes(u64::from(max_count) * RECORD_BYTES, completed, create)
    }

    /// `bytes` of scratch the GPU may use until this command buffer completes:
    /// the buffer and the offset in it.
    pub fn scratch<E>(
        &mut self,
        bytes: u64,
        completed: impl FnOnce() -> u64,
        create: impl FnOnce(u64) -> Result<B, E>,
    ) -> Result<(Arc<B>, u64), E> {
        self.allocate_bytes(bytes, completed, create).map(|allocation| (allocation.buffer, allocation.offset))
    }

    fn allocate_bytes<E>(
        &mut self,
        bytes: u64,
        completed: impl FnOnce() -> u64,
        create: impl FnOnce(u64) -> Result<B, E>,
    ) -> Result<Allocation<B>, E> {
        let offset = self.cursor.next_multiple_of(ALIGNMENT);
        if let Some(chunk) = self.chunks[..self.used].last()
            && offset + bytes <= chunk.capacity
        {
            self.cursor = offset + bytes;
            return Ok(Allocation {
                buffer: Arc::clone(&chunk.buffer),
                offset,
            });
        }

        let completed = completed();
        let available = self.chunks[self.used..]
            .iter()
            .enumerate()
            .filter(|(_, chunk)| chunk.retire_serial <= completed && chunk.capacity >= bytes)
            .min_by_key(|(_, chunk)| chunk.capacity)
            .map(|(index, _)| self.used + index);
        let index = match available {
            Some(index) => index,
            None => {
                let capacity = bytes.max(CHUNK_BYTES).next_multiple_of(CHUNK_BYTES);
                let buffer = Arc::new(create(capacity)?);
                self.chunks.push(Chunk {
                    buffer,
                    capacity,
                    retire_serial: 0,
                });
                self.chunks.len() - 1
            }
        };
        self.chunks.swap(self.used, index);
        let buffer = Arc::clone(&self.chunks[self.used].buffer);
        self.used += 1;
        self.cursor = bytes;
        Ok(Allocation { buffer, offset: 0 })
    }

    pub fn submitted(self, serial: u64) {
        for chunk in &mut self.chunks[..self.used] {
            chunk.retire_serial = serial;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new_buffer(capacity: u64) -> Result<u64, ()> {
        Ok(capacity)
    }

    fn reuse_buffer(_: u64) -> Result<u64, ()> {
        panic!("expected a pooled buffer")
    }

    #[test]
    fn batches_bump_to_aligned_nonoverlapping_offsets() {
        let mut arena = Arena::default();
        let mut submission = arena.begin();
        let a = submission.allocate(1, || 0, new_buffer).unwrap();
        let b = submission.allocate(5, || 0, reuse_buffer).unwrap();
        let c = submission.allocate(1, || 0, reuse_buffer).unwrap();
        assert!(Arc::ptr_eq(&a.buffer, &b.buffer));
        assert!(Arc::ptr_eq(&a.buffer, &c.buffer));
        assert_eq!([a.offset, b.offset, c.offset], [0, 256, 768]);
    }

    #[test]
    fn byte_scratch_shares_the_submission_chunks_and_retires_with_them() {
        let mut arena = Arena::default();
        let mut submission = arena.begin();
        let a = submission.allocate(1, || 0, new_buffer).unwrap();
        let (buffer, offset) = submission.scratch(5, || 0, reuse_buffer).unwrap();
        assert!(Arc::ptr_eq(&a.buffer, &buffer));
        assert_eq!(offset, 256);
        submission.submitted(3);
        let mut submission = arena.begin();
        // Still in use by submission 3.
        let (other, _) = submission.scratch(5, || 2, new_buffer).unwrap();
        assert!(!Arc::ptr_eq(&other, &buffer));
    }

    #[test]
    fn full_chunk_spills_to_a_new_buffer() {
        let mut arena = Arena::default();
        let mut submission = arena.begin();
        let a = submission.allocate(2044, || 0, new_buffer).unwrap();
        let b = submission.allocate(4, || 0, reuse_buffer).unwrap();
        let c = submission.allocate(1, || 0, new_buffer).unwrap();
        assert!(Arc::ptr_eq(&a.buffer, &b.buffer));
        assert!(!Arc::ptr_eq(&a.buffer, &c.buffer));
        assert_eq!([*a.buffer, b.offset, c.offset], [131_072, 130_816, 0]);
    }

    #[test]
    fn oversized_batch_fits_one_buffer_and_can_be_reused() {
        let mut arena = Arena::default();
        let mut submission = arena.begin();
        let a = submission.allocate(2049, || 0, new_buffer).unwrap();
        assert_eq!(a.offset, 0);
        assert!(*a.buffer >= 2049 * 64);
        submission.submitted(5);

        let mut submission = arena.begin();
        let b = submission.allocate(2049, || 5, reuse_buffer).unwrap();
        assert!(Arc::ptr_eq(&a.buffer, &b.buffer));
        assert_eq!(b.offset, 0);
    }

    #[test]
    fn all_chunks_wait_for_their_own_submission_to_complete() {
        let mut arena = Arena::default();
        let mut submission = arena.begin();
        let a = submission.allocate(2048, || 0, new_buffer).unwrap();
        let b = submission.allocate(2048, || 0, new_buffer).unwrap();
        submission.submitted(7);

        let mut submission = arena.begin();
        let c = submission.allocate(2048, || 6, new_buffer).unwrap();
        assert!(!Arc::ptr_eq(&c.buffer, &a.buffer));
        assert!(!Arc::ptr_eq(&c.buffer, &b.buffer));
        submission.submitted(8);

        let mut submission = arena.begin();
        let first = submission.allocate(2048, || 7, reuse_buffer).unwrap();
        let second = submission.allocate(2048, || 7, reuse_buffer).unwrap();
        assert!(!Arc::ptr_eq(&first.buffer, &second.buffer));
        for reused in [first, second] {
            assert!(
                Arc::ptr_eq(&reused.buffer, &a.buffer) || Arc::ptr_eq(&reused.buffer, &b.buffer)
            );
            assert_eq!(reused.offset, 0);
        }
        let d = submission.allocate(2048, || 7, new_buffer).unwrap();
        assert!(!Arc::ptr_eq(&c.buffer, &d.buffer));
    }

    #[test]
    fn abandoned_submission_can_reuse_chunks_after_failed_growth() {
        let mut arena = Arena::default();
        let a = {
            let mut submission = arena.begin();
            let a = submission.allocate(2048, || 0, new_buffer).unwrap();
            assert!(matches!(
                submission.allocate(1, || 0, |_| Err("allocation failed")),
                Err("allocation failed")
            ));
            a
        };
        let mut submission = arena.begin();
        let b = submission.allocate(1, || 0, reuse_buffer).unwrap();
        assert!(Arc::ptr_eq(&a.buffer, &b.buffer));
        assert_eq!(b.offset, 0);
    }
}
