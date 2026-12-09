//! The view-heap references of a shader that the CPU can resolve from root
//! state ([`HeapAccess`]), the analysis they are read from ([`analyze`]), and
//! their entries on disk beside the Metal pipeline cache under
//! `VICTORY_METAL_FAST_SHADER_HIT=1` ([`cached`]): a shader whose entry is
//! there is not parsed, built into IR, structured or tracked again.

use std::path::Path;

use victory_shader::resource::{Resources, RootIndexedView};
use victory_shader::{Container, NativeProgram};

/// View-heap references that the CPU can resolve using root state alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HeapAccess {
    pub(crate) tables: Vec<(u8, u32)>,
    pub(crate) indexed: Vec<victory_shader::resource::RootIndexedView>,
}

/// Why [`HeapAccess::resolve`] lists no heap accesses (`heap_unresolved`):
/// the first rule of its walk that fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unresolved {
    /// A buffer descriptor built around an address read out of a table or
    /// the resource heap.
    BuiltFromHeap,
    /// A descriptor loaded by a scalar or vector load the tracker has no
    /// address for.
    LoadUntraced,
    /// A descriptor loaded out of the resource heap (SM 6.6 dynamic
    /// resources) at an index the code computes.
    ResourceHeapLoad,
    /// A table descriptor at a computed index, chosen by control flow or
    /// per lane rather than one direct scalar load.
    TableDynamicChoice,
    /// A table descriptor fetched per lane at a fixed offset.
    TableFetched,
    /// The table descriptors at a computed index are not the ones the
    /// translation evaluates from a root constant (`root_indexed_views`).
    IndexedMismatch,
    /// Descriptor dwords of the resource heap read as data.
    ResourceHeapData,
    /// Table dwords read as data at a computed index.
    TableDataDynamic,
}

impl Unresolved {
    /// Its census name (`metal_ccs_census`).
    #[cfg(test)]
    pub(crate) fn key(self) -> &'static str {
        match self {
            Self::BuiltFromHeap => "built_from_heap",
            Self::LoadUntraced => "load_untraced",
            Self::ResourceHeapLoad => "resource_heap_load",
            Self::TableDynamicChoice => "table_dynamic_choice",
            Self::TableFetched => "table_fetched",
            Self::IndexedMismatch => "indexed_mismatch",
            Self::ResourceHeapData => "resource_heap_data",
            Self::TableDataDynamic => "table_data_dynamic",
        }
    }
}

impl HeapAccess {
    pub(crate) fn from_resources(layout: &[victory_shader::RootParam], resources: &victory_shader::resource::Resources) -> Option<Self> {
        Self::resolve(layout, resources).ok()
    }

    /// [`Self::from_resources`] with the reason it lists nothing.
    pub(crate) fn resolve(layout: &[victory_shader::RootParam], resources: &victory_shader::resource::Resources) -> Result<Self, Unresolved> {
        Self::walk(layout, resources, |_| false).map(|(access, _)| access)
    }

    /// `VICTORY_METAL_CCS_HEAP_RESOLVE` (W12-180): [`Self::resolve`]'s walk,
    /// except that a resource descriptor loaded out of the resource heap
    /// whose instruction `image_read` says only reads an image (a load,
    /// sample or gather; no store, atomic or ray node test) is left out
    /// rather than failing it ([`Unresolved::ResourceHeapLoad`]). Every other
    /// rule fails as there, the scalar loads of the left-out descriptors are
    /// not read as data, and the count of left-out descriptors comes back
    /// beside the access: what the CPU cannot name is then image reads of
    /// heap textures alone, which the hazard planner takes as reads of any
    /// texture (R1).
    pub(crate) fn residue(
        layout: &[victory_shader::RootParam], resources: &victory_shader::resource::Resources, image_read: impl Fn(victory_shader::resource::Site) -> bool,
    ) -> Result<(Self, u32), Unresolved> {
        Self::walk(layout, resources, image_read)
    }

    fn walk(
        layout: &[victory_shader::RootParam], resources: &victory_shader::resource::Resources, image_read: impl Fn(victory_shader::resource::Site) -> bool,
    ) -> Result<(Self, u32), Unresolved> {
        use victory_shader::RootType;
        use victory_shader::resource::{Role, Source};
        let mut tables = Vec::new();
        let mut known_loads = Vec::new();
        let mut indexed_count = 0;
        let mut residue = 0;
        for descriptor in resources.descriptors.iter().filter(|d| d.role == Role::Resource) {
            let mut left_out = false;
            for source in descriptor.source.leaves() {
                if let Source::Built { address, .. } = source
                    && layout.get(address.param).is_some_and(|p| matches!(p.root, RootType::Table | RootType::ResourceHeap))
                {
                    return Err(Unresolved::BuiltFromHeap);
                }
                let (Source::Loaded { load, first } | Source::Fetched { load, first }) = source else { continue };
                let address = resources.scalar.iter().find(|(site, _)| site == load).ok_or(Unresolved::LoadUntraced)?.1;
                let Some(root) = layout.get(address.param) else { continue };
                match root.root {
                    RootType::ResourceHeap if image_read(descriptor.site) => {
                        left_out = true;
                        known_loads.push(*load);
                        continue;
                    }
                    RootType::ResourceHeap => return Err(Unresolved::ResourceHeapLoad),
                    RootType::Table => {}
                    _ => continue,
                }
                if address.dynamic.is_some() {
                    // Only direct scalar loads are eligible for the emitter's
                    // root-constant index proof (not choices or per-lane loads).
                    if !matches!(descriptor.source, Source::Loaded { .. }) {
                        return Err(Unresolved::TableDynamicChoice);
                    }
                    indexed_count += 1;
                } else if matches!(source, Source::Loaded { .. }) {
                    tables.push((root.slot, address.offset.wrapping_add(u32::from(*first) * 4)));
                } else {
                    return Err(Unresolved::TableFetched);
                }
                known_loads.push(*load);
            }
            residue += u32::from(left_out);
        }
        if indexed_count != resources.root_indexed_views.len() {
            return Err(Unresolved::IndexedMismatch);
        }
        // Also account for descriptor dwords read as data. A dynamic table
        // address without a proven root index must retain all heap stages.
        for (site, address) in &resources.scalar {
            let Some(root) = layout.get(address.param) else { continue };
            match root.root {
                // The loads of the descriptors [`Self::residue`] left out.
                RootType::ResourceHeap if known_loads.contains(site) => {}
                RootType::ResourceHeap => return Err(Unresolved::ResourceHeapData),
                RootType::Table if !known_loads.contains(site) => {
                    if address.dynamic.is_some() { return Err(Unresolved::TableDataDynamic); }
                    tables.push((root.slot, address.offset));
                }
                _ => {}
            }
        }
        tables.sort_unstable();
        tables.dedup();
        Ok((Self { tables, indexed: resources.root_indexed_views.clone() }, residue))
    }
}

/// What a program's heap access is read from: the program in host form
/// (heap placed when tracking needed it), its IR and its resources.
pub(crate) struct Analysis {
    pub(crate) native: NativeProgram,
    pub(crate) ir: victory_shader::ir::Program,
    pub(crate) resources: Resources,
}

impl Analysis {
    pub(crate) fn heap_access(&self) -> Option<HeapAccess> {
        HeapAccess::from_resources(&self.native.layout, &self.resources)
    }

    /// `VICTORY_METAL_CCS_HEAP_RESOLVE`: how many resource-heap descriptors
    /// only image reads take ([`HeapAccess::residue`]), for a program whose
    /// heap access does not resolve; `None` when anything else keeps it
    /// unresolved (or nothing does).
    pub(crate) fn heap_residue(&self) -> Option<u32> {
        heap_residue(&self.ir, &self.native.layout, &self.resources)
    }
}

/// [`Analysis::heap_residue`] of a program's IR, layout and resources.
pub(crate) fn heap_residue(ir: &victory_shader::ir::Program, layout: &[victory_shader::RootParam], resources: &Resources) -> Option<u32> {
    match HeapAccess::residue(layout, resources, |site| image_read(ir, site)) {
        Ok((_, residue)) if residue > 0 => Some(residue),
        _ => None,
    }
}

/// Whether the instruction at `site` only reads an image: a MIMG load,
/// sample, gather or resource query that decodes, and no store, atomic or
/// ray node test (`image_bvh*`, whose nodes are buffer bytes).
pub(crate) fn image_read(ir: &victory_shader::ir::Program, (block, index): victory_shader::resource::Site) -> bool {
    let Some(inst) = ir.blocks.get(block).and_then(|b| b.insts.get(index)) else { return false };
    let Some(name) = inst.machine.name() else { return false };
    inst.machine.encoding == victory_shader::gfx10::Encoding::Mimg && image_read_name(name)
}

/// The name half of [`image_read`].
fn image_read_name(name: &str) -> bool {
    name.starts_with("image_") && !name.starts_with("image_bvh") && !name.contains("store") && !name.contains("atomic")
}

/// The analysis of `program`, the one `container` holds. The native
/// used-resource list alone is insufficient: ResourceHeap accesses have no
/// entry there, and a Table descriptor can have a GPU-computed offset.
pub(crate) fn analyze(program: &NativeProgram, container: &[u8]) -> Option<Analysis> {
    use victory_shader::{resource, structure};
    let mut native = program.clone();
    let container = Container::parse(container).ok()?;
    victory_shader::emit::host_form(&container, &mut native);
    let ir = victory_shader::spill::build(&native).ok()?;
    let lanes = structure::structure(&ir).ok()?;
    let resources = match resource::track(&ir, &native.layout, native.stage, Some(&lanes)) {
        Ok(resources) => resources,
        Err(_) if victory_shader::pieces::place_heap(&mut native, &ir) => {
            resource::track(&ir, &native.layout, native.stage, Some(&lanes)).ok()?
        }
        Err(_) => return None,
    };
    Some(Analysis { native, ir, resources })
}

/// The heap access of `program` (the one `container` holds), as its entry
/// keeps it ([`cached`]): made here, so this file's key covers it.
pub(crate) fn of_program(program: &NativeProgram, container: &[u8]) -> Option<HeapAccess> {
    analyze(program, container)?.heap_access()
}

/// The heap access of `container` from its entry in `dir`, or made by
/// `analyze` ([`of_program`]) and kept there (`None` too: a program with no
/// CPU-resolvable access is one).
pub(crate) fn cached(
    dir: Option<&Path>,
    container: &[u8],
    analyze: impl FnOnce() -> Option<HeapAccess>,
) -> Option<HeapAccess> {
    use crate::pipeline::frontend::MAX_ENTRY_BYTES;
    static CACHE: crate::rectangle_cache::CacheStats = crate::rectangle_cache::CacheStats::new();
    let path = dir.map(|dir| dir.join(format!("heap-access-{}.bin", key(container).to_hex())));
    CACHE
        .get_or_build_bounded(path.as_deref(), MAX_ENTRY_BYTES, decode, encode, || {
            Ok::<_, std::convert::Infallible>(analyze())
        })
        .unwrap_or_else(|never| match never {})
}

/// Raise when the entry format changes. Any edit of this file (the analysis
/// and [`HeapAccess::from_resources`]) moves the key too ([`key`]).
const HEAP_ACCESS_VERSION: &[u8] = b"heap access v1";

/// The entry key: [`HEAP_ACCESS_VERSION`], this file's source (the analysis,
/// [`of_program`] and [`HeapAccess::from_resources`]) and
/// `frontend::entry_key`'s container key and `VICTORY_HEAP_VIEW`.
fn key(container: &[u8]) -> blake3::Hash {
    static SOURCE: std::sync::OnceLock<blake3::Hash> = std::sync::OnceLock::new();
    let source = SOURCE.get_or_init(|| blake3::hash(include_str!("metal_heap_access.rs").as_bytes()));
    let heap_view = std::env::var_os("VICTORY_HEAP_VIEW");
    crate::pipeline::frontend::entry_key(HEAP_ACCESS_VERSION, source, container, heap_view.as_deref())
}

/// Little-endian fields after a BLAKE3 of them.
fn encode(access: &Option<HeapAccess>) -> Vec<u8> {
    let mut body = Vec::new();
    match access {
        None => body.push(0),
        Some(access) => {
            body.push(1);
            body.extend((access.tables.len() as u32).to_le_bytes());
            for &(slot, offset) in &access.tables {
                body.push(slot);
                body.extend(offset.to_le_bytes());
            }
            body.extend((access.indexed.len() as u32).to_le_bytes());
            for view in &access.indexed {
                body.extend([view.table_slot, view.constant_slot]);
                body.extend(view.constant_dword.to_le_bytes());
                body.extend(view.byte_offset.to_le_bytes());
                body.push(view.shift);
            }
        }
    }
    [blake3::hash(&body).as_bytes().as_slice(), &body].concat()
}

fn decode(bytes: &[u8]) -> Option<Option<HeapAccess>> {
    struct Reader<'a>(&'a [u8]);
    impl Reader<'_> {
        fn byte(&mut self) -> Option<u8> {
            let (&b, rest) = self.0.split_first()?;
            self.0 = rest;
            Some(b)
        }
        fn word(&mut self) -> Option<u32> {
            let (word, rest) = self.0.split_first_chunk::<4>()?;
            self.0 = rest;
            Some(u32::from_le_bytes(*word))
        }
    }
    let (checksum, body) = bytes.split_first_chunk::<32>()?;
    if blake3::hash(body).as_bytes() != checksum {
        return None;
    }
    let mut r = Reader(body);
    let access = match r.byte()? {
        0 => None,
        1 => {
            let count = r.word()? as usize;
            let mut tables = Vec::with_capacity(count.min(256));
            for _ in 0..count {
                tables.push((r.byte()?, r.word()?));
            }
            let count = r.word()? as usize;
            let mut indexed = Vec::with_capacity(count.min(256));
            for _ in 0..count {
                indexed.push(RootIndexedView {
                    table_slot: r.byte()?,
                    constant_slot: r.byte()?,
                    constant_dword: r.word()?,
                    byte_offset: r.word()?,
                    shift: r.byte()?,
                });
            }
            Some(HeapAccess { tables, indexed })
        }
        _ => return None,
    };
    r.0.is_empty().then_some(access)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(n: u8) -> RootIndexedView {
        RootIndexedView {
            table_slot: n,
            constant_slot: n + 1,
            constant_dword: u32::from(n) * 3,
            byte_offset: 0xdead_0000 | u32::from(n),
            shift: n % 32,
        }
    }

    #[test]
    fn entries_round_trip_every_field_and_reject_damage() {
        let some = Some(HeapAccess { tables: vec![(0, 64), (3, u32::MAX)], indexed: vec![view(1), view(31)] });
        for access in [None, some.clone(), Some(HeapAccess { tables: Vec::new(), indexed: Vec::new() })] {
            assert_eq!(decode(&encode(&access)), Some(access));
        }
        let bytes = encode(&some);
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        let mut flipped = bytes.clone();
        flipped[40] ^= 1;
        assert_eq!(decode(&flipped), None);
        assert_eq!(decode(&[]), None);
    }

    /// W12-180: the `660814153af43185` shape. Table loads at fixed offsets
    /// (a texture, a UAV) and one `image_sample_l` whose descriptor is
    /// loaded from the resource heap at an index read from a constant
    /// buffer. Only the residue walk lists it, and only while that heap
    /// descriptor's every instruction reads an image.
    #[test]
    fn residue_leaves_out_heap_descriptors_only_image_reads_take() {
        use victory_shader::resource::{Address, Descriptor, Role, Source};
        use victory_shader::{RootParam, RootType, ir::Value};
        let root = |kind, slot| RootParam { root: kind, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: slot, slot };
        let layout = [root(RootType::Table, 0), root(RootType::Table, 1), root(RootType::ResourceHeap, 2)];
        // (0,0): Table#1+0x120 (UAV); (0,1): Table#0+0xa60 (CBV); (0,2): the
        // heap descriptor at a computed index; (0,3..6) their instructions.
        let resources = Resources {
            scalar: vec![
                ((0, 0), Address { param: 1, offset: 0x120, dynamic: None }),
                ((0, 1), Address { param: 0, offset: 0xa60, dynamic: None }),
                ((0, 2), Address { param: 2, offset: 0, dynamic: Some(Value(9)) }),
            ],
            descriptors: vec![
                Descriptor { site: (0, 3), role: Role::Resource, source: Source::Loaded { load: (0, 0), first: 0 } },
                Descriptor { site: (0, 4), role: Role::Resource, source: Source::Loaded { load: (0, 1), first: 0 } },
                Descriptor { site: (0, 5), role: Role::Resource, source: Source::Loaded { load: (0, 2), first: 0 } },
            ],
            ..Resources::default()
        };
        let image = |site: (usize, usize)| site == (0, 5);
        assert_eq!(HeapAccess::resolve(&layout, &resources), Err(Unresolved::ResourceHeapLoad));
        let (access, residue) = HeapAccess::residue(&layout, &resources, image).unwrap();
        assert_eq!((access.tables, residue), (vec![(0, 0xa60), (1, 0x120)], 1));
        // Not an image read (a buffer load through it, say): as `resolve`.
        assert_eq!(HeapAccess::residue(&layout, &resources, |_| false), Err(Unresolved::ResourceHeapLoad));
        // The same heap load feeding a second, non-image instruction.
        let mut shared = resources.clone();
        shared.descriptors.push(Descriptor { site: (0, 6), role: Role::Resource, source: Source::Loaded { load: (0, 2), first: 0 } });
        assert_eq!(HeapAccess::residue(&layout, &shared, image), Err(Unresolved::ResourceHeapLoad));
        // Heap dwords read as data at another load stay unresolved.
        let mut data = resources.clone();
        data.scalar.push(((0, 7), Address { param: 2, offset: 64, dynamic: None }));
        assert_eq!(HeapAccess::residue(&layout, &data, image), Err(Unresolved::ResourceHeapData));
        // A buffer descriptor built from a heap address: never left out.
        let mut built = resources.clone();
        built.descriptors[2].source = Source::Built { address: Address { param: 2, offset: 0, dynamic: None }, bits: 0, words: [0; 2] };
        assert_eq!(HeapAccess::residue(&layout, &built, |_| true), Err(Unresolved::BuiltFromHeap));
        // A dynamic table index with no root proof is still refused.
        let mut dynamic = resources.clone();
        dynamic.scalar[0].1.dynamic = Some(Value(3));
        assert_eq!(HeapAccess::residue(&layout, &dynamic, image), Err(Unresolved::IndexedMismatch));
        // An untraced heap load is refused before any residue.
        let mut untraced = resources.clone();
        untraced.scalar.remove(2);
        assert_eq!(HeapAccess::residue(&layout, &untraced, image), Err(Unresolved::LoadUntraced));
        // A resolvable program leaves nothing out.
        let mut resolved = resources.clone();
        resolved.descriptors.pop();
        resolved.scalar.pop();
        assert_eq!(HeapAccess::residue(&layout, &resolved, image).map(|(_, n)| n), Ok(0));
        assert_eq!(HeapAccess::resolve(&layout, &resolved).map(|a| a.tables), Ok(vec![(0, 0xa60), (1, 0x120)]));
    }

    #[test]
    fn image_reads_exclude_stores_atomics_and_node_tests() {
        for read in ["image_sample_l", "image_sample_lz", "image_load", "image_gather4_lz", "image_load_mip", "image_get_resinfo"] {
            assert!(image_read_name(read), "{read}");
        }
        for not in ["image_store", "image_store_mip", "image_atomic_add", "image_bvh_intersect_ray", "image_bvh64_intersect_ray",
            "buffer_load_dword", "s_buffer_load_dword", ""] {
            assert!(!image_read_name(not), "{not}");
        }
    }

    #[test]
    fn a_disk_hit_replays_the_access_without_analyzing() {
        let dir = tempfile::tempdir().unwrap();
        let container = b"heap access test container".as_slice();
        let made = Some(HeapAccess { tables: vec![(2, 8)], indexed: vec![view(4)] });
        assert_eq!(cached(Some(dir.path()), container, || made.clone()), made);
        assert_eq!(cached(Some(dir.path()), container, || panic!("analyzed a disk hit")), made);
        // A program with no resolvable access is an entry too.
        let other = b"another container".as_slice();
        assert_eq!(cached(Some(dir.path()), other, || None), None);
        assert_eq!(cached(Some(dir.path()), other, || panic!("analyzed a disk hit")), None);
        // No cache folder: analyzed each time.
        assert_eq!(cached(None, container, || None), None);
    }
}
