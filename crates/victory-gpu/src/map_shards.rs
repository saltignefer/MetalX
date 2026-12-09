//! Title memory mapping shards ([`crate::watch`]): a range remap locks only
//! the shards its addresses fall in, striped every 16 MiB over 4 GiB. One
//! global mapping lock refused every reader anywhere (run 140f: 347 363
//! refused guest wraps in 76 frames). Readers and range writers take the
//! global gate shared, then their shards in ascending order; whole-memory
//! changes and batches still take the gate alone.

pub(crate) const SHARDS: usize = 256;
pub(crate) const SHARD_BITS: u32 = 24;

/// Ascending lock order even when the address range wraps around the array.
pub(crate) fn mapping_shards(at: usize, len: usize) -> impl Iterator<Item = usize> {
    let first = at >> SHARD_BITS;
    let last = at.saturating_add(len.saturating_sub(1)) >> SHARD_BITS;
    let span = if len == 0 { 0 } else { (last - first + 1).min(SHARDS) };
    let lo = first % SHARDS;
    let hi = lo + span;
    (0..hi.saturating_sub(SHARDS)).chain(lo..hi.min(SHARDS))
}

/// A set of shards.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct ShardSet([u64; SHARDS / 64]);

impl ShardSet {
    pub(crate) fn of(ranges: &[(usize, usize)]) -> Self {
        let mut set = Self::default();
        for &(at, len) in ranges {
            for i in mapping_shards(at, len) { set.insert(i); }
        }
        set
    }

    fn insert(&mut self, i: usize) {
        self.0[i / 64] |= 1 << (i % 64);
    }

    fn contains(&self, i: usize) -> bool {
        self.0[i / 64] >> (i % 64) & 1 != 0
    }

    pub(crate) fn covers(&self, at: usize, len: usize) -> bool {
        mapping_shards(at, len).all(|i| self.contains(i))
    }

    /// Take each wanted shard that `take` grants now, in ascending (writer)
    /// order, into `guards`, skipping those held by a writer instead of
    /// failing them all. Returns the shards taken.
    pub(crate) fn hold<G>(&self, mut take: impl FnMut(usize) -> Option<G>, guards: &mut impl Extend<G>) -> Self {
        let mut held = Self::default();
        for i in (0..SHARDS).filter(|&i| self.contains(i)) {
            if let Some(guard) = take(i) {
                guards.extend([guard]);
                held.insert(i);
            }
        }
        held
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_readings_hold_free_shards_and_skip_contended_ones() {
        use std::sync::RwLock;
        let size = 1usize << SHARD_BITS;
        let ranges = [(3 * size, 1), (5 * size - 1, 2), (200 * size, size)];
        let wanted = ShardSet::of(&ranges);
        assert!(wanted.covers(3 * size, 1) && wanted.covers(4 * size, size) && wanted.covers(200 * size, 1));
        assert!(!wanted.covers(6 * size, 1));
        let locks: Vec<RwLock<()>> = (0..SHARDS).map(|_| RwLock::new(())).collect();
        let writer = locks[4].write().unwrap();
        let mut order = Vec::new();
        let mut guards = Vec::new();
        let held = wanted.hold(|i| {
            order.push(i);
            locks[i].try_read().ok()
        }, &mut guards);
        assert_eq!(order, vec![3, 4, 5, 200], "ascending, once per shard");
        assert_eq!(guards.len(), 3);
        assert!(held.covers(3 * size, 1) && held.covers(200 * size, size));
        assert!(!held.covers(5 * size - 1, 2), "a range with a contended shard is deferred");
        assert!(locks[200].try_write().is_err(), "a held shard excludes its writer");
        drop(guards);
        drop(writer);
        assert!(locks[200].try_write().is_ok());
    }
}
