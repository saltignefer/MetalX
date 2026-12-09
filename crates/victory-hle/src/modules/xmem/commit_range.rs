/// A fixed commit can return the page-rounded address. Its notification must
/// still cover the requested bytes, including the end of the last page.
pub(super) fn allocation_range(requested: usize, allocated: usize, size: usize, commit: bool) -> (usize, usize) {
    (if commit && requested != 0 { requested } else { allocated }, size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_loader::writelog::{self, Source};

    #[test]
    fn unaligned_commit_notifies_the_trailing_64k_block() {
        let requested = 0x1234_fff0;
        let allocated = 0x1234_f000;
        let (start, size) = allocation_range(requested, allocated, 32, true);
        writelog::note(start, size, Source::XMemVirtualAlloc);
        let notes = writelog::near(0x1235_0000, 0x1236_0000, 16);
        assert!(notes.iter().any(|line| line.contains("XMemVirtualAlloc 0x1234fff0+0x20")));
        assert_eq!(allocation_range(0, allocated, 32, true), (allocated, 32));
        assert_eq!(allocation_range(requested, allocated, 32, false), (allocated, 32));
    }
}
