//! Loom models of `PerTextureGen` (#5866). Run with
//! `RUSTFLAGS="--cfg loom" cargo test -p victory-gpu --lib loom_tests`
//! in a separate target dir; `LOOM_LOG=info` prints the iteration count.
//!
//! Model bounds: at most 3 threads besides the main one, 4 shards (`SHARDS`
//! under `cfg(loom)`), at most 2 preemptions per execution (the #5866
//! overlap needs 1). `LOOM_MAX_PREEMPTIONS` overrides the bound.

use loom::sync::Arc;
use loom::thread;

use super::*;

fn model(f: impl Fn() + Sync + Send + 'static) {
    let mut builder = loom::model::Builder::new();
    if builder.preemption_bound.is_none() {
        builder.preemption_bound = Some(2);
    }
    builder.check(f);
}

fn spawn_bulk(table: &Arc<PerTextureGen>) -> thread::JoinHandle<u64> {
    let table = Arc::clone(table);
    thread::spawn(move || table.bulk_invalidate())
}

/// A snapshot that reports a settled `bulk_gen` past the first bulk
/// invalidation must see the shards that invalidation cleared. Two
/// overlapping `bulk_invalidate` calls used to move `bulk_gen` 2 -> 3 -> 4
/// before either cleared a shard, so `snapshot` accepted 4 with the stale seq.
#[test]
fn overlapping_bulk_invalidations_never_expose_a_settled_gen_mid_clear() {
    model(|| {
        let table = Arc::new(PerTextureGen::new());
        let key = 0usize;
        let before = table.bump(key);

        let clearers = [spawn_bulk(&table), spawn_bulk(&table)];
        let reader = {
            let table = Arc::clone(&table);
            thread::spawn(move || table.snapshot(key))
        };
        let stamp = reader.join().unwrap();

        assert_eq!(
            stamp.bulk & 1,
            0,
            "snapshot returned an odd bulk_gen: {stamp:?}"
        );
        let expected = if stamp.bulk > 2 { 0 } else { before };
        assert_eq!(
            stamp.seq, expected,
            "snapshot at bulk_gen {} saw a seq the first clear removes",
            stamp.bulk
        );
        for clearer in clearers {
            clearer.join().unwrap();
        }
    });
}

/// Each `bulk_invalidate` returns the even value that ends its own clear.
#[test]
fn overlapping_bulk_invalidations_each_return_an_even_gen() {
    model(|| {
        let table = Arc::new(PerTextureGen::new());
        let clearers = [spawn_bulk(&table), spawn_bulk(&table)];
        let mut ends = clearers.map(|t| t.join().unwrap());
        ends.sort_unstable();
        assert_eq!(ends, [4, 6]);
        assert_eq!(table.bulk_gen.load(Ordering::SeqCst), 6);
    });
}

/// A stamp taken before a bump of its key or before a bulk invalidation
/// ended never holds once both writers are done, and a current one does.
#[test]
fn stamp_stops_holding_after_a_bump_or_a_bulk_invalidation() {
    model(|| {
        let table = Arc::new(PerTextureGen::new());
        let key = 0usize;
        let first = table.bump(key);

        let bumper = {
            let table = Arc::clone(&table);
            thread::spawn(move || table.bump(key))
        };
        let clearer = spawn_bulk(&table);
        let stamp = table.snapshot(key);

        let bumped = bumper.join().unwrap();
        clearer.join().unwrap();
        // Once both writers are done, a stamp holds iff it equals a fresh one.
        let now = table.snapshot(key);
        assert_eq!(
            table.holds(key, stamp),
            stamp == now,
            "stamp {stamp:?} against the settled table {now:?}"
        );
        if table.holds(key, stamp) {
            assert_eq!(
                stamp.bulk, 4,
                "a stamp from before the bulk invalidation held: {stamp:?}"
            );
            assert_ne!(
                stamp.seq, first,
                "a stamp from before the bump held: {stamp:?}"
            );
            assert!(stamp.seq == bumped || stamp.seq == 0, "{stamp:?}");
        }
    });
}
