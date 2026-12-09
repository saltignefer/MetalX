//! Loom model of the `range` gate (L6a, Loopy's `held_sync_range`). Run with
//! `RUSTFLAGS="--cfg loom" cargo test -p victory-gpu --lib loom_tests`
//! in a separate target dir.
//!
//! One title thread queues an item that reads page A, notes the mapping it
//! was queued under and then is encoded (reads the mapping again); the
//! mapping thread remaps A when `skip_or` lets it. The item must read the
//! mapping it was queued under (`NoReorderedRead`).

use loom::sync::Arc;
use loom::sync::atomic::{AtomicU64, Ordering};
use loom::thread;

use super::*;

const A: usize = 0x1000_0000;
const PAGE: usize = 64 << 10;

/// `held_sync_range_bug_split_check`: the check and the mapping are one step.
#[test]
fn an_item_reads_the_mapping_it_was_queued_under() {
    let mut builder = loom::model::Builder::new();
    if builder.preemption_bound.is_none() {
        builder.preemption_bound = Some(3);
    }
    builder.check(|| {
        let sync = Arc::new(RangeSync::new());
        let epoch = Arc::new(AtomicU64::new(0));
        let mapper = {
            let (sync, epoch) = (Arc::clone(&sync), Arc::clone(&epoch));
            thread::spawn(move || {
                let _ = sync.skip_or(&[(A, PAGE)], || epoch.fetch_add(1, Ordering::SeqCst));
            })
        };
        let id = sync.register(pending_va([Packet::Memory(A, 8)]));
        let queued_under = epoch.load(Ordering::SeqCst);
        let read = epoch.load(Ordering::SeqCst);
        sync.release(id);
        assert_eq!(read, queued_under, "the item read a mapping changed after it was queued");
        mapper.join().unwrap();
    });
}

/// The submit thread moves a queued item into its line while a mapping of
/// its page decides. The item is in the mailbox or in the line, never in
/// neither: the mapping must not skip.
#[test]
fn a_mapping_never_misses_an_item_moving_to_its_line() {
    loom::model(|| {
        let sync = Arc::new(RangeSync::new());
        let id = sync.register(pending_va([Packet::Memory(A, 8)]));
        let submit = {
            let sync = Arc::clone(&sync);
            thread::spawn(move || sync.line_takes(id, 7))
        };
        assert!(sync.skip_or(&[(A, PAGE)], || ()).is_err(), "the mapping skipped while the item moved to its line");
        submit.join().unwrap();
    });
}

/// Three threads: the title queued an item reading A; the submit thread
/// moves it to its line, encodes it (reads the mapping) and marks the line
/// idle; the mapping thread remaps A when `skip_or` lets it.
#[test]
fn a_queued_item_is_encoded_under_the_mapping_it_was_queued_under() {
    loom::model(|| {
        let sync = Arc::new(RangeSync::new());
        let epoch = Arc::new(AtomicU64::new(0));
        let id = sync.register(pending_va([Packet::Memory(A, 8)]));
        let queued_under = epoch.load(Ordering::SeqCst);
        let submit = {
            let (sync, epoch) = (Arc::clone(&sync), Arc::clone(&epoch));
            thread::spawn(move || {
                sync.line_takes(id, 7);
                let read = epoch.load(Ordering::SeqCst);
                sync.line_idle(7);
                read
            })
        };
        let mapper = {
            let (sync, epoch) = (Arc::clone(&sync), Arc::clone(&epoch));
            thread::spawn(move || {
                let _ = sync.skip_or(&[(A, PAGE)], || epoch.fetch_add(1, Ordering::SeqCst));
            })
        };
        let read = submit.join().unwrap();
        mapper.join().unwrap();
        assert_eq!(read, queued_under, "the item was encoded under a mapping changed after it was queued");
    });
}
