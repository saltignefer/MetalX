//! When a DirectStorage queue runs what the title enqueued, and how a
//! destination's page list is followed while it is written. Kept apart from
//! `dstorage` (Windows only) so its tests run everywhere. From AnyXboxX
//! (`third_party/victory`, `dstorage.rs` `half_submits`, `queue`,
//! `into_destination`).

use std::ffi::OsStr;

/// Whether a queue submits itself once half of it is enqueued
/// (`VICTORY_DSTORAGE_HALF=1`; off by default), as DirectStorage for the PC
/// does and as ours did. The title's batches (up to 4,095 requests, in
/// queues of 4,159) hold more than half now and then, and it maps the pages
/// they go to and fills in their page lists in its own Submit, after it has
/// enqueued them all: the batch's mapping list first (which writes the page
/// lists), then the status entry, then the Submit. With the switch, 2,079
/// requests three or four times a load ran on lists of page 0 or of the
/// pages the addresses had shown before (AnyXboxX's measurement): their data
/// went into whatever those pages belonged to by then. Holding back only the
/// physical-page reads (`held_reads`) left the reads into addresses, which
/// the same Submit maps, running early.
pub(crate) fn half_submits(switch: Option<&OsStr>) -> bool {
    switch.is_some_and(|v| v == "1")
}

/// What a full queue holds, for [`submits_itself`].
pub(crate) struct Held {
    /// Enqueued, not submitted.
    pub(crate) unsubmitted: usize,
    /// Physical-page reads a half-full submit held back.
    pub(crate) held: usize,
    /// Submitted and waiting, or running.
    pub(crate) reads: usize,
    pub(crate) running: usize,
    /// A fence signal is being run.
    pub(crate) signaling: bool,
}

/// Whether a full queue must submit what it holds itself: an Enqueue that
/// waits for room cannot return to the title to call Submit, so a queue full
/// of commands nobody submitted would wait for good. Held-back physical-page
/// reads are let go at once (as before); commands never submitted once
/// nothing else is under way that could make room.
pub(crate) fn submits_itself(held: &Held) -> bool {
    held.held > 0
        || (held.unsubmitted > 0 && held.reads == 0 && held.running == 0 && !held.signaling)
}

/// How many times a destination is written when its page list keeps
/// changing under the write.
pub(crate) const LIST_PASSES: usize = 3;

/// Writes a destination through the pages its list names, and again
/// through the pages it names afterwards, if that changed and they are all
/// known (`usable`): the title sees its destination through those pages, so
/// if the list names others by the time the data is written, they get it as
/// well. At most [`LIST_PASSES`] writes. (By the title's protocol a
/// submitted request's list stays as it is; a list filled in late, by a
/// Submit after a half-full auto-submit, did not.)
pub(crate) fn write_while_list_changes<L: PartialEq, E>(
    mut pages: L,
    mut reread: impl FnMut() -> L,
    usable: impl Fn(&L) -> bool,
    mut write: impl FnMut(&L) -> Result<(), E>,
    mut changed: impl FnMut(&L, &L),
) -> Result<(), E> {
    for _ in 0..LIST_PASSES {
        write(&pages)?;
        let now = reread();
        if now == pages || !usable(&now) {
            break;
        }
        changed(&pages, &now);
        pages = now;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_full_queues_wait_for_the_submit_unless_asked() {
        assert!(!half_submits(None));
        assert!(!half_submits(Some(OsStr::new("0"))));
        assert!(!half_submits(Some(OsStr::new(""))));
        assert!(half_submits(Some(OsStr::new("1"))));
    }

    fn held(
        unsubmitted: usize,
        held: usize,
        reads: usize,
        running: usize,
        signaling: bool,
    ) -> Held {
        Held {
            unsubmitted,
            held,
            reads,
            running,
            signaling,
        }
    }

    #[test]
    fn a_full_queue_submits_itself_only_when_nothing_else_makes_room() {
        // Nothing under way: only a submit makes room.
        assert!(submits_itself(&held(5, 0, 0, 0, false)));
        // Reads waiting or running, or a signal: they finish and make room.
        assert!(!submits_itself(&held(5, 0, 1, 0, false)));
        assert!(!submits_itself(&held(5, 0, 0, 1, false)));
        assert!(!submits_itself(&held(5, 0, 0, 0, true)));
        // Held-back page reads go at once, whatever runs.
        assert!(submits_itself(&held(0, 2, 3, 1, true)));
        // Full of submitted work only: wait for it.
        assert!(!submits_itself(&held(0, 0, 4, 0, false)));
        assert!(!submits_itself(&held(0, 0, 0, 0, false)));
    }

    #[test]
    fn a_list_that_changes_during_the_write_is_written_again() {
        // The list changes once, during the first write.
        let lists = [vec![1, 2], vec![3, 4], vec![3, 4]];
        let mut reads = lists[1..].iter().cloned();
        let (mut written, mut seen) = (Vec::new(), Vec::new());
        let result: Result<(), ()> = write_while_list_changes(
            lists[0].clone(),
            || reads.next().unwrap(),
            |_| true,
            |pages| {
                written.push(pages.clone());
                Ok(())
            },
            |old, new| seen.push((old.clone(), new.clone())),
        );
        assert_eq!(result, Ok(()));
        assert_eq!(written, [vec![1, 2], vec![3, 4]]);
        assert_eq!(seen, [(vec![1, 2], vec![3, 4])]);
    }

    #[test]
    fn a_list_that_settles_is_written_once_and_a_restless_one_at_most_thrice() {
        let mut writes = 0;
        let once: Result<(), ()> = write_while_list_changes(
            7,
            || 7,
            |_| true,
            |_| {
                writes += 1;
                Ok(())
            },
            |_, _| {},
        );
        assert_eq!((once, writes), (Ok(()), 1));

        let mut next = 0;
        let mut written = Vec::new();
        let restless: Result<(), ()> = write_while_list_changes(
            0,
            || {
                next += 1;
                next
            },
            |_| true,
            |&pages| {
                written.push(pages);
                Ok(())
            },
            |_, _| {},
        );
        assert_eq!(restless, Ok(()));
        assert_eq!(written, [0, 1, 2]);
    }

    #[test]
    fn a_list_now_naming_unknown_pages_or_a_failed_write_ends_it() {
        let mut written = Vec::new();
        let unknown: Result<(), ()> = write_while_list_changes(
            1,
            || 0,
            |&p| p != 0,
            |&p| {
                written.push(p);
                Ok(())
            },
            |_, _| {},
        );
        assert_eq!(
            (unknown, written),
            (Ok(()), vec![1]),
            "page 0: not followed"
        );

        let mut rereads = 0;
        let failed = write_while_list_changes(
            1,
            || {
                rereads += 1;
                2
            },
            |_| true,
            |_| Err("host"),
            |_, _| {},
        );
        assert_eq!((failed, rereads), (Err("host"), 0));
    }
}
