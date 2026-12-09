pub(crate) fn foreign_handles<T: Copy + Eq>(local: &[T], shared: impl IntoIterator<Item = T>) -> Vec<T> {
    shared.into_iter().filter(|handle| !local.contains(handle)).collect()
}

/// Try the assigned shard first. Only a miss needs the other sealed
/// shards; the bridge encodes an archive count in a single byte.
pub(crate) fn lookup_batches<T: Copy + Eq, R>(
    local: &[T],
    shared: impl FnOnce() -> Vec<T>,
    mut lookup: impl FnMut(&[T]) -> Option<R>,
) -> Option<R> {
    let limit = usize::from(u8::MAX);
    if let Some(found) = local.chunks(limit).find_map(&mut lookup) {
        return Some(found);
    }
    let fallback = foreign_handles(local, shared());
    fallback.chunks(limit).find_map(lookup)
}

pub(crate) struct Generations<T> {
    pub(crate) sealed: Vec<T>,
    pub(crate) collect: Option<Collector<T>>,
}

pub(crate) struct Collector<T> {
    pub(crate) archive: T,
    pub(crate) dirty: bool,
}

impl<T> Generations<T> {
    pub(crate) fn has_collected(&self) -> bool {
        self.collect
            .as_ref()
            .is_some_and(|collector| collector.dirty)
    }

    pub(crate) fn reset_empty(&mut self) {
        self.collect = None;
    }

    pub(crate) fn seal<E>(&mut self, save: impl FnOnce(&T) -> Result<bool, E>) -> Result<bool, E> {
        if !self.has_collected() {
            return Ok(false);
        }
        let collector = self.collect.take().unwrap();
        let published = save(&collector.archive)?;
        if published {
            self.sealed.push(collector.archive);
        }
        Ok(published)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_fallback_includes_all_eight_shards_except_local() {
        let local = [3, 13];
        let shared = (0..8).flat_map(|shard| [shard, shard + 10]);
        let foreign = foreign_handles(&local, shared);
        assert_eq!(foreign.len(), 14);
        for shard in 0..8 {
            assert!(local.contains(&shard) || foreign.contains(&shard));
            assert!(local.contains(&(shard + 10)) || foreign.contains(&(shard + 10)));
        }
        assert!(!foreign.contains(&3));
    }

    #[test]
    fn lookup_batches_try_all_shards_on_miss_and_skip_fallback_on_hit() {
        let local = [0, 8];
        let shared = || (0..280).collect::<Vec<_>>();
        let mut calls = Vec::new();
        let found = lookup_batches(&local, shared, |batch| {
            assert!(batch.len() <= usize::from(u8::MAX));
            calls.push(batch.to_vec());
            batch.contains(&279).then_some(279)
        });
        assert_eq!(found, Some(279));
        assert_eq!(calls[0], local);
        assert_eq!(calls.len(), 3);
        assert_eq!(calls.iter().flatten().count(), 280);
        assert_eq!(lookup_batches(&local, || panic!("local hit must not load fallback"), |batch| {
            batch.contains(&8).then_some(8)
        }), Some(8));
    }

    #[test]
    fn seals_each_dirty_collector_once() {
        let mut archives = Generations {
            sealed: vec![1],
            collect: Some(Collector {
                archive: 2,
                dirty: false,
            }),
        };
        assert!(
            !archives
                .seal::<()>(|_| panic!("serialize an empty collector"))
                .unwrap()
        );
        archives.collect.as_mut().unwrap().dirty = true;
        assert!(
            archives
                .seal::<()>(|archive| {
                    assert_eq!(*archive, 2);
                    Ok(true)
                })
                .unwrap()
        );
        assert!(
            !archives
                .seal::<()>(|_| panic!("serialize a sealed archive"))
                .unwrap()
        );
        assert_eq!(archives.sealed, [1, 2]);
    }

    #[test]
    fn failed_seal_and_reset_preserve_lookup_archives() {
        let mut archives = Generations {
            sealed: vec![1, 2],
            collect: Some(Collector {
                archive: 3,
                dirty: true,
            }),
        };
        assert_eq!(archives.seal(|_| Err("save failed")), Err("save failed"));
        assert!(
            !archives
                .seal::<()>(|_| panic!("retry a consumed collector"))
                .unwrap()
        );
        assert_eq!(archives.sealed, [1, 2]);

        archives.collect = Some(Collector {
            archive: 4,
            dirty: true,
        });
        archives.reset_empty();
        assert!(
            !archives
                .seal::<()>(|_| panic!("serialize a discarded collector"))
                .unwrap()
        );
        archives.collect = Some(Collector {
            archive: 5,
            dirty: true,
        });
        assert!(!archives.seal::<()>(|_| Ok(false)).unwrap());
        assert_eq!(archives.sealed, [1, 2]);
        archives.collect = Some(Collector {
            archive: 6,
            dirty: true,
        });
        assert!(archives.seal::<()>(|_| Ok(true)).unwrap());
        assert_eq!(archives.sealed, [1, 2, 6]);
    }
}
