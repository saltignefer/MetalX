//! Plans the GPU's page-mapping copies (`xmem::map_aliases`) as groups of
//! pages that can change under one taking of the page records, without the
//! locks. From cocainebunnylaboratories/cblvictoryvi dab3f08 (isuru): the
//! destinations of one call usually advance together, so the run of them is
//! kept as a range of page numbers and only the scattered ones go into a set
//! (a synthetic 4,096-page call: 116.7 -> 4.7 us of planning). Kept apart
//! from `xmem` (Windows only) so its tests run everywhere.

use std::collections::HashSet;
use std::ops::Range;

/// Pages changed under the locks at once.
pub(crate) const GROUP: usize = 64;

/// Expands `ranges` (`(to, from, len)`, `from` 0 unmaps, as
/// `xmem::map_alias` takes them) into pages of `page` bytes, in order, and
/// hands `visit` one group at a time: each page's address and the address
/// whose page it is to show (`None`: unmapped). A group holds at most
/// [`GROUP`] pages, never one destination twice, and never a source that an
/// earlier page of the group changes: the sources of a group can be looked
/// up before any page of it changes, and its pages changed in any order.
/// Only addresses are planned here, nothing is looked up.
pub(crate) fn alias_groups(
    ranges: &[(u64, u64, u64)],
    page: usize,
    mut visit: impl FnMut(&[(usize, Option<usize>)]),
) {
    let mut group: Vec<(usize, Option<usize>)> = Vec::with_capacity(GROUP);
    // Destinations generally advance together. Track that run as a range
    // of page numbers and keep just the scattered destinations in the set.
    let mut consecutive: Range<usize> = 0..0;
    let mut scattered: HashSet<usize> = HashSet::new();
    for &(to, from, len) in ranges {
        for offset in (0..len as usize).step_by(page) {
            let dest = to as usize + offset;
            let source = (from != 0).then_some(from as usize + offset);
            let number = dest / page;
            let touched = |n: usize| {
                consecutive.contains(&n) || (!scattered.is_empty() && scattered.contains(&n))
            };
            if group.len() == GROUP
                || touched(number)
                || source.is_some_and(|at| touched(at / page))
            {
                visit(&group);
                group.clear();
                scattered.clear();
            }
            if group.is_empty() {
                consecutive = number..number + 1;
            } else if consecutive.end == number {
                consecutive.end += 1;
            } else {
                scattered.insert(number);
            }
            group.push((dest, source));
        }
    }
    if !group.is_empty() {
        visit(&group);
    }
}

/// Whether every non-empty range starts on a page at both ends (`from` 0
/// is an unmap): a page stride then keeps every page aligned. Anything else
/// goes to `xmem::map_alias` range by range, which reports it.
pub(crate) fn aligned(ranges: &[(u64, u64, u64)], page: usize) -> bool {
    let page = page as u64;
    ranges
        .iter()
        .all(|&(to, from, len)| len == 0 || (to % page == 0 && from % page == 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: usize = 64 << 10;

    fn expanded(ranges: &[(u64, u64, u64)]) -> Vec<(usize, Option<usize>)> {
        ranges
            .iter()
            .flat_map(|&(to, from, len)| {
                (0..len as usize)
                    .step_by(PAGE)
                    .map(move |k| (to as usize + k, (from != 0).then_some(from as usize + k)))
            })
            .collect()
    }

    #[test]
    fn alias_groups_split_at_capacity_and_at_dependencies() {
        let page = PAGE as u64;
        // A gap, a duplicate destination, repeated read-only sources, an
        // unmap used as a later source, a zero length, and a partial page.
        let ranges = [
            (100 * page, 500 * page, (GROUP as u64 + 1) * page),
            (200 * page, 0, 1),
            (180 * page, 500 * page, page),
            (180 * page, 700 * page, page),
            (181 * page, 180 * page, page),
            (190 * page, 500 * page, page),
            (191 * page, 500 * page, page),
            (193 * page, 0, page),
            (192 * page, 193 * page, page),
            (1, 1, 0),
        ];
        let mut groups = Vec::new();
        alias_groups(&ranges, PAGE, |group| groups.push(group.to_vec()));
        assert_eq!(
            groups.iter().map(Vec::len).collect::<Vec<_>>(),
            [GROUP, 3, 1, 4, 1]
        );
        assert!(groups.into_iter().flatten().eq(expanded(&ranges)));
    }

    #[test]
    fn a_group_never_changes_a_page_twice_nor_reads_one_it_changed() {
        let page = PAGE as u64;
        // Scattered destinations (one constant pool page shown at many
        // addresses, as the title's tiled-heap mappings do), then one of them
        // used as a source, then one changed again.
        let mut ranges: Vec<(u64, u64, u64)> = (0..10)
            .map(|k| ((1000 + 7 * k) * page, 50 * page, page))
            .collect();
        ranges.push((2000 * page, 1007 * page, page));
        ranges.push((1014 * page, 0, page));
        let mut groups = Vec::new();
        alias_groups(&ranges, PAGE, |group| groups.push(group.to_vec()));
        for group in &groups {
            let dests: HashSet<usize> = group.iter().map(|&(to, _)| to / PAGE).collect();
            assert_eq!(dests.len(), group.len(), "a destination twice in a group");
            for (i, &(_, from)) in group.iter().enumerate() {
                if let Some(from) = from {
                    assert!(
                        !group[..i].iter().any(|&(to, _)| to / PAGE == from / PAGE),
                        "a source an earlier page of its group changes"
                    );
                }
            }
        }
        assert_eq!(groups.iter().map(Vec::len).collect::<Vec<_>>(), [10, 2]);
        assert!(groups.into_iter().flatten().eq(expanded(&ranges)));
    }

    #[test]
    fn a_long_run_is_cut_at_the_group_size_only() {
        let page = PAGE as u64;
        let ranges = [(0x100 * page, 0x9000 * page, 4096 * page)];
        let mut sizes = Vec::new();
        alias_groups(&ranges, PAGE, |group| sizes.push(group.len()));
        assert_eq!(sizes, vec![GROUP; 4096 / GROUP]);
        let mut none = 0;
        alias_groups(&[], PAGE, |_| none += 1);
        alias_groups(&[(page, page, 0)], PAGE, |_| none += 1);
        assert_eq!(none, 0, "nothing to map, no group");
    }

    #[test]
    fn unaligned_ranges_are_left_to_the_page_by_page_mapper() {
        let page = PAGE as u64;
        assert!(aligned(
            &[(page, 2 * page, page), (3 * page, 0, page), (1, 1, 0)],
            PAGE
        ));
        assert!(!aligned(&[(page + 4096, 2 * page, page)], PAGE));
        assert!(!aligned(&[(page, 2 * page + 1, page)], PAGE));
        assert!(aligned(&[], PAGE));
    }
}
