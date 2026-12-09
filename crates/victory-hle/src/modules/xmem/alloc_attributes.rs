//! Allocation routing for XALLOC_ATTRIBUTES.

pub(super) const ALLOC_32BIT: u64 = 1 << 33;
pub(super) const ALIGNMENT_SHIFT: u64 = 24;
const MEMORY_TYPE_SHIFT: u64 = 29;
const PAGE_SIZE_SHIFT: u64 = 14;

pub(super) fn virtual_block(attributes: u64) -> bool {
    attributes >> MEMORY_TYPE_SHIFT & 0xf != 0 || attributes & ALLOC_32BIT != 0
}

/// The reservation granularity, or an unsupported alignment above 2 MiB.
pub(super) fn virtual_alignment(attributes: u64) -> Option<usize> {
    let alignment = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f);
    match alignment {
        0..=0x10000 if !pages_2m(attributes) => Some(0x10000),
        0..=0x200000 => Some(0x200000),
        _ => None,
    }
}

pub(super) fn pages_2m(attributes: u64) -> bool {
    attributes >> PAGE_SIZE_SHIFT & 3 == 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_and_page_size_are_honoured() {
        assert_eq!(virtual_alignment(4 << ALIGNMENT_SHIFT), Some(0x10000));
        assert_eq!(virtual_alignment(19 << ALIGNMENT_SHIFT), Some(0x200000));
        assert_eq!(virtual_alignment(22 << ALIGNMENT_SHIFT), None);
        assert_eq!(virtual_alignment(2 << PAGE_SIZE_SHIFT), Some(0x200000));
        assert!(pages_2m(2 << PAGE_SIZE_SHIFT));
        assert!(!pages_2m(1 << PAGE_SIZE_SHIFT));
    }

    #[test]
    fn graphics_and_physical_types_use_virtual_memory() {
        assert!(!virtual_block(4 << 24));
        assert!(virtual_block(ALLOC_32BIT));
        for kind in 1..=15 {
            assert!(virtual_block(kind << 29 | 4 << 24));
        }
    }
}
