//! Static facts about a compute program that order its dispatches by exact
//! data hazards (`VICTORY_METAL_PARTICLE_CONCURRENT`, W6-A,
//! [`super::metal_ccs_hazards`]).
//!
//! Read from the program's console code and its traced resources
//! ([`victory_shader::resource::track`]); nothing here enters the
//! translation, so the DXIL and the shader cache key do not change. The
//! analysis lives in this crate for that reason: every source file of
//! `victory-shader` is hashed into the cache key.
//!
//! - [`AccessSummary::writes_texture`]: the program has an image store or an
//!   image atomic (or code that does not decode). Rule R1 drops read-only
//!   texture views out of the hazard set when no dispatch in a wave writes a
//!   texture.
//! - [`AccessSummary::bindings`]: what the shader does through each table
//!   binding, from its own instructions and never from the descriptor kind
//!   (Metal builds the same raw buffer entry for an SRV and a UAV, so a store
//!   through a slot holding an SRV writes): [`BindingAccess::Read`] when
//!   every access only loads, [`BindingAccess::Atomic`] when every access is
//!   a no-return integer atomic in {add, sub, smin, smax, umin, umax, and,
//!   or, xor}, one operation per field, and [`BindingAccess::Write`]
//!   otherwise. Rule R2 lets two dispatches whose overlap lies only on
//!   atomic bindings with the same field map commute: integer atomics
//!   associate and commute, and no lane observes an old value.
//! - [`AccessSummary::roots`]: the same for each root view (a root SRV or
//!   UAV the title binds by address), for `VICTORY_METAL_PARTICLE_ROOT_KINDS`
//!   ([`super::metal_ccs_hazards::root_kinds_enabled`]). A root view's
//!   atomics never name a field (the built descriptor's stride, swizzle and
//!   thread-id bits are not read here), so only one operation over the
//!   whole root view ([`CommutativeMap::Uniform`]) commutes.
//! - [`AccessSummary::unnamed_image_write`] and
//!   [`AccessSummary::unnamed_image_read`]: an image access no view-heap
//!   slot names, for `VICTORY_METAL_CCS_PRECISE_HAZARDS`, which otherwise
//!   orders textures by each slot's binding access and its view's levels
//!   and slices.


use victory_shader::gfx10::{Encoding, Fields, NULL, Operand};
use victory_shader::ir::Program;
use victory_shader::resource::{Address, BvhNodes, CODE, Resources, Role, Source};
use victory_shader::{ResourceType, RootParam, RootType, UsedResource};
use crate::backend::metal_ccs_slot_access_fast::SlotIndex;

/// A no-return 32-bit integer atomic operation (`buffer_atomic_<op>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum AtomicOp {
    Add,
    Sub,
    SMin,
    SMax,
    UMin,
    UMax,
    And,
    Or,
    Xor,
}

impl AtomicOp {
    #[cfg(test)]
    pub(crate) const ALL: [Self; 9] =
        [Self::Add, Self::Sub, Self::SMin, Self::SMax, Self::UMin, Self::UMax, Self::And, Self::Or, Self::Xor];

    /// The operation of a MUBUF atomic by its name; `None` for every other
    /// instruction, including `_x2`, float, exchange, `inc`, `dec` and
    /// `csub` atomics, which do not commute or are not 32-bit integer ops.
    pub(crate) fn of_buffer(name: &str) -> Option<Self> {
        Some(match name.strip_prefix("buffer_atomic_")? {
            "add" => Self::Add,
            "sub" => Self::Sub,
            "smin" => Self::SMin,
            "smax" => Self::SMax,
            "umin" => Self::UMin,
            "umax" => Self::UMax,
            "and" => Self::And,
            "or" => Self::Or,
            "xor" => Self::Xor,
            _ => return None,
        })
    }

    /// The new value of a dword holding `old` after the operation with `x`.
    #[cfg(test)]
    pub(crate) fn apply(self, old: u32, x: u32) -> u32 {
        match self {
            Self::Add => old.wrapping_add(x),
            Self::Sub => old.wrapping_sub(x),
            Self::SMin => (old as i32).min(x as i32) as u32,
            Self::SMax => (old as i32).max(x as i32) as u32,
            Self::UMin => old.min(x),
            Self::UMax => old.max(x),
            Self::And => old & x,
            Self::Or => old | x,
            Self::Xor => old ^ x,
        }
    }
}

/// Which operation each dword of a commutative-only binding takes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CommutativeMap {
    /// One operation on every dword the binding's atomics touch, wherever
    /// they land: the binding commutes with any other of the same operation.
    Uniform(AtomicOp),
    /// Several operations, each on its own field: byte `at` of every
    /// element of `period` bytes (`None`: bytes from the view's start), in
    /// ascending order, each a multiple of 4 and below the period. A period
    /// is a power of two: the shader's byte address wraps at 2^32, and only
    /// a period dividing 2^32 keeps each byte on its field across the wrap.
    Fields { period: Option<u32>, fields: Vec<(u32, AtomicOp)> },
}

/// A [`CommutativeMap`] by one shared copy (W12-190): a pointer that hazard
/// accesses copy and drop without reference counts, two handles equal
/// exactly when their maps are. A uniform map (one operation, what title
/// root atomics take) is one of nine static copies: no lock, no allocation.
/// A field map is interned for the life of the process, once per distinct
/// map, as a summary is made (never per dispatch).
#[derive(Clone, Copy)]
pub(crate) struct MapRef(&'static CommutativeMap);

/// [`MapRef`]'s uniform maps, in [`AtomicOp`] order.
static UNIFORM: [CommutativeMap; 9] = {
    use AtomicOp::*;
    use CommutativeMap::Uniform;
    [Uniform(Add), Uniform(Sub), Uniform(SMin), Uniform(SMax), Uniform(UMin), Uniform(UMax), Uniform(And), Uniform(Or), Uniform(Xor)]
};

impl MapRef {
    /// The shared copy of `map`: a static one for a uniform map, else the
    /// interned one. Summaries make maps once per shader; a game names a
    /// few distinct field maps, kept until exit.
    pub(crate) fn new(map: CommutativeMap) -> Self {
        if let CommutativeMap::Uniform(op) = map {
            return Self(&UNIFORM[op as usize]);
        }
        static MAPS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<&'static CommutativeMap>>> =
            std::sync::OnceLock::new();
        let mut maps = MAPS.get_or_init(Default::default).lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match maps.get(&map) {
            Some(&interned) => Self(interned),
            None => {
                let interned: &'static CommutativeMap = Box::leak(Box::new(map));
                maps.insert(interned);
                Self(interned)
            }
        }
    }
}

impl std::ops::Deref for MapRef {
    type Target = CommutativeMap;

    fn deref(&self) -> &CommutativeMap {
        self.0
    }
}

impl PartialEq for MapRef {
    /// Shared: the same map is the same pointer.
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for MapRef {}

impl std::fmt::Debug for MapRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

/// What a shader does through one binding (or one view-heap slot).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum BindingAccess {
    /// Loads only.
    Read,
    /// Commutative atomics only, as the map says.
    Atomic(MapRef),
    /// A store, another atomic, a mix, or an access that does not decode.
    Write,
}

impl BindingAccess {
    /// What a slot reached by every one of `accesses` takes: a write when
    /// any of them writes or reads and atomics mix, an atomic only when one
    /// binding alone reaches the slot. `Write` for none (no fact at all).
    pub(crate) fn combine<'a>(accesses: impl IntoIterator<Item = &'a BindingAccess>) -> BindingAccess {
        Self::combine_in(accesses, false)
    }

    /// [`Self::combine`]; with `same_atomics` (`VICTORY_METAL_CCS_EXTENDED`,
    /// E3) bindings that all take commutative atomics with one and the same
    /// map stay that atomic. They reach one slot, so one view and one view
    /// start: each lane's no-return atomic lands on the dword the shared map
    /// names, with the same operation, whichever binding it went through.
    /// Any other mix (a load or a store beside the atomics, two maps) is a
    /// write.
    pub(crate) fn combine_in<'a>(accesses: impl IntoIterator<Item = &'a BindingAccess>, same_atomics: bool) -> BindingAccess {
        let mut accesses = accesses.into_iter();
        let Some(first) = accesses.next() else { return BindingAccess::Write };
        let mut combined = first.clone();
        for next in accesses {
            combined = match (&combined, next) {
                (BindingAccess::Read, BindingAccess::Read) => BindingAccess::Read,
                (BindingAccess::Atomic(a), BindingAccess::Atomic(b)) if same_atomics && a == b => BindingAccess::Atomic(*a),
                _ => BindingAccess::Write,
            };
        }
        combined
    }
}

/// A descriptor at a constant byte offset of a root descriptor table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct TableBinding {
    /// Root parameter index of the table.
    pub(crate) slot: u8,
    /// Byte offset of the descriptor in the table.
    pub(crate) offset: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AccessSummary {
    pub(crate) writes_texture: bool,
    /// Every table binding a resource access of the program goes through,
    /// in binding order.
    pub(crate) bindings: Vec<(TableBinding, BindingAccess)>,
    /// A store or an atomic goes through a view-heap descriptor no listed
    /// binding names (a computed table offset), or through a listed binding
    /// (whose unsigned twin the exact slot list names apart): a slot
    /// reached only that way may be written.
    pub(crate) unlisted_write: bool,
    /// A store or an atomic goes through memory no root parameter or heap
    /// slot names (a global or scalar store by address, a descriptor built
    /// in the code or loaded from title memory): the planner cannot list it.
    pub(crate) raw_write: bool,
    /// A store or an atomic, an image's included, goes through a
    /// descriptor that is neither a [`TableBinding`] nor a root view at a
    /// fixed address (a computed or per-lane table offset, the resource
    /// heap, a descriptor built in the code or loaded from memory), or
    /// through no traced descriptor at all. Without it every byte the
    /// program may store to is behind a listed binding, a root view or an
    /// unsigned twin of a binding, whatever it reads besides
    /// (`VICTORY_METAL_RT_RESOLVE_EXACT`'s binding slots,
    /// [`write_binding_slots`]).
    pub(crate) unnamed_write: bool,
    /// An image store or atomic (or a MIMG instruction that does not
    /// decode) through a descriptor that is not a [`TableBinding`] (a
    /// computed or per-lane table offset, the resource heap, a root view, a
    /// descriptor built in the code or loaded from memory), or through no
    /// traced descriptor: the texture it writes is not one the exact slot
    /// list names as written. `VICTORY_METAL_CCS_PRECISE_HAZARDS` then
    /// takes the program as writing any texture.
    pub(crate) unnamed_image_write: bool,
    /// A MIMG read (a load, sample, gather or node test) through a
    /// descriptor no view-heap slot names (the resource heap, a descriptor
    /// built in the code or loaded from memory), or through no traced
    /// descriptor: `VICTORY_METAL_CCS_PRECISE_HAZARDS` then takes the
    /// program as reading any texture.
    pub(crate) unnamed_image_read: bool,
    /// A buffer access (anything but an image load, sample or gather: a
    /// MUBUF, MTBUF, scalar, flat or global access, a ray node test, or an
    /// instruction that does not decode) whose bytes no listed binding and
    /// no root view at a fixed address name: a computed or per-lane table
    /// offset, the resource heap, a descriptor built in the code or loaded
    /// from memory, an address no root parameter names, or no traced
    /// descriptor or address at all. Without it the program reaches buffer
    /// bytes only through listed bindings (and their unsigned twins) and
    /// root views, whatever images it reads besides
    /// (`VICTORY_METAL_CCS_EXTENDED`, [`binding_slots`]).
    pub(crate) unnamed_buffer: bool,
    /// What the program does through each root view, by root parameter
    /// index (`RootParam::slot`), in index order: every instruction whose
    /// descriptor is built around the root's address, and every scalar or
    /// global access by an address from the root. A root view no
    /// instruction reaches is absent. A program with a buffer access whose
    /// descriptor and address both did not trace (it may load any root
    /// view's bytes) takes no root view as an atomic.
    pub(crate) roots: Vec<(u8, BindingAccess)>,
    /// The listed bindings ([`Self::bindings`], each a
    /// [`BindingAccess::Write`]) every instruction reaches with a plain dword
    /// store ([`plain_store`]) alone: no load, no atomic, no format, byte,
    /// short or d16 store, no instruction that does not decode. A store
    /// through one reads none of its bytes (`VICTORY_METAL_RT_RESOLVE_BATCH`,
    /// [`ResolveSlots::store_only`]).
    pub(crate) store_only: Vec<TableBinding>,
    /// `VICTORY_METAL_CCS_HEAP_RESOLVE` (W12-180): for a program whose heap
    /// access does not resolve from root state, the number of resource-heap
    /// descriptors that only image reads take, when they alone keep it
    /// unresolved (`metal_heap_access::heap_residue`); `None` otherwise.
    /// Filled where the analysis makes the summary, not by [`summarize`].
    pub(crate) heap_residue: Option<u32>,
}

impl AccessSummary {
    /// What the program does through root view `slot`, `None` when the
    /// summary saw no access through it.
    pub(crate) fn root(&self, slot: u8) -> Option<&BindingAccess> {
        self.roots.iter().find(|(s, _)| *s == slot).map(|(_, access)| access)
    }

    /// What a slot only reached through bindings the summary does not list
    /// may take.
    pub(crate) fn unlisted(&self) -> BindingAccess {
        if self.unlisted_write { BindingAccess::Write } else { BindingAccess::Read }
    }
}

/// What a dispatch's shader does through each view-heap slot of its bound
/// tables, made at recording from its [`AccessSummary`].
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct SlotAccess {
    /// The title view heap the slots index (`DeferredSlot::heap`).
    pub(crate) heap: usize,
    /// The slot of each listed binding, as the shader computes it.
    pub(crate) slots: Vec<(u32, BindingAccess)>,
    /// [`AccessSummary::unlisted`].
    pub(crate) unlisted: BindingAccess,
    /// [`AccessSummary::raw_write`].
    pub(crate) raw_write: bool,
    /// `VICTORY_METAL_CCS_SLOT_ACCESS_FAST`: [`Self::slots`] sorted and
    /// combined, built with them where the recording makes the access
    /// (empty off). Made from `slots` alone: not compared, not printed.
    pub(crate) index: SlotIndex,
}

impl std::fmt::Debug for SlotAccess {
    /// As derived before [`Self::index`].
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotAccess")
            .field("heap", &self.heap)
            .field("slots", &self.slots)
            .field("unlisted", &self.unlisted)
            .field("raw_write", &self.raw_write)
            .finish()
    }
}

impl SlotAccess {
    /// What the shader does through `slot` of the view heap. `reached`: how
    /// often the exact slot list names it (each listed binding once, and
    /// unlisted uses besides); `None` for a slot the exact list does not
    /// account for, which any unlisted use may reach too.
    #[cfg(test)]
    pub(crate) fn of(&self, slot: u32, reached: Option<usize>) -> BindingAccess {
        self.of_in(slot, reached, false)
    }

    /// [`Self::of`], combining the uses by [`BindingAccess::combine_in`]
    /// (`same_atomics`: `VICTORY_METAL_CCS_EXTENDED`).
    pub(crate) fn of_in(&self, slot: u32, reached: Option<usize>, same_atomics: bool) -> BindingAccess {
        if let Some(access) = self.index.of_in(slot, reached, same_atomics, &self.unlisted, || self.of_in_scan(slot, reached, same_atomics)) {
            return access;
        }
        self.of_in_scan(slot, reached, same_atomics)
    }

    /// [`Self::of_in`] by a scan of [`Self::slots`] (off).
    pub(crate) fn of_in_scan(&self, slot: u32, reached: Option<usize>, same_atomics: bool) -> BindingAccess {
        let listed: Vec<&BindingAccess> = self.slots.iter().filter(|(s, _)| *s == slot).map(|(_, a)| a).collect();
        let unlisted = listed.is_empty() || reached.is_none_or(|n| n > listed.len());
        BindingAccess::combine_in(listed.into_iter().chain(unlisted.then_some(&self.unlisted)), same_atomics)
    }
}

/// Where one MUBUF atomic lands within its binding: a constant byte from
/// the view's start, or a field of elements of a constant stride.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Field {
    /// The element stride, or `None` for a byte from the view's start.
    At { period: Option<u32>, at: u32 },
    /// Computed per lane.
    Dynamic,
}

/// What the instructions seen so far do through one binding.
enum Uses {
    Read,
    Atomics(Vec<(Field, AtomicOp)>),
    Write,
}

impl Uses {
    fn add(&mut self, next: Uses) {
        *self = match (std::mem::replace(self, Uses::Write), next) {
            (Uses::Read, Uses::Read) => Uses::Read,
            (Uses::Atomics(mut a), Uses::Atomics(b)) => {
                a.extend(b);
                Uses::Atomics(a)
            }
            _ => Uses::Write,
        };
    }

    fn access(self) -> BindingAccess {
        match self {
            Uses::Read => BindingAccess::Read,
            Uses::Atomics(atomics) => commutative_map(&atomics).map_or(BindingAccess::Write, |map| BindingAccess::Atomic(MapRef::new(map))),
            Uses::Write => BindingAccess::Write,
        }
    }
}

/// Adds `next` to what the program does through `binding`.
fn note<K: Ord>(uses: &mut std::collections::BTreeMap<K, Uses>, binding: K, next: Uses) {
    match uses.entry(binding) {
        std::collections::btree_map::Entry::Occupied(mut entry) => entry.get_mut().add(next),
        std::collections::btree_map::Entry::Vacant(entry) => {
            entry.insert(next);
        }
    }
}

/// Whether a memory instruction may write what it addresses: its name has
/// a store or an atomic, or does not decode. Loads (including those that
/// fill LDS), samples, gathers and queries only read.
fn writes_memory(encoding: Encoding, name: Option<&str>) -> bool {
    matches!(encoding, Encoding::Mubuf | Encoding::Mtbuf | Encoding::Mimg | Encoding::Smem | Encoding::Flat | Encoding::Global)
        && name.is_none_or(|n| n.contains("store") || n.contains("atomic"))
}

/// Whether a memory instruction is a plain MUBUF dword store
/// (`buffer_store_dword`, `_dwordx2`, `_dwordx3`, `_dwordx4`): it writes
/// whole dwords of what it addresses and reads none of them. A format,
/// byte, short or d16 store (which a translation may take as a
/// read-modify-write), an atomic, a load and an instruction that does not
/// decode are not.
fn plain_store(encoding: Encoding, name: Option<&str>) -> bool {
    encoding == Encoding::Mubuf
        && name.and_then(|n| n.strip_prefix("buffer_store_dword")).is_some_and(|rest| matches!(rest, "" | "x2" | "x3" | "x4"))
}

/// Whether an instruction of `encoding` may access buffer memory (not an
/// image): what a buffer, scalar, flat or global instruction addresses.
fn buffer_access(encoding: Encoding) -> bool {
    matches!(encoding, Encoding::Mubuf | Encoding::Mtbuf | Encoding::Smem | Encoding::Flat | Encoding::Global)
}

/// Whether `inst` stores to an image (`image_store*`, `image_atomic*`), or
/// is a MIMG instruction whose name does not decode.
fn image_write(encoding: Encoding, name: Option<&str>) -> bool {
    encoding == Encoding::Mimg && writes_memory(encoding, name)
}

/// Whether `inst` may load or store buffer bytes ([`traced_buffer_access`])
/// and, if scalar, is a load, store or atomic: `s_memtime`, `s_dcache_inv`
/// and the like touch no memory. A name that does not decode may.
fn touches_bytes(encoding: Encoding, name: Option<&str>) -> bool {
    traced_buffer_access(encoding, name)
        && (encoding != Encoding::Smem || name.is_none_or(|n| n.contains("load") || n.contains("store") || n.contains("atomic")))
}

/// Whether `inst` only reads an image (a load, sample or gather): a MIMG
/// instruction that decodes, stores nothing and is no ray node test
/// (`image_bvh*`, which reads node bytes from a buffer).
fn image_read(encoding: Encoding, name: Option<&str>) -> bool {
    encoding == Encoding::Mimg && name.is_some_and(|n| !n.starts_with("image_bvh")) && !writes_memory(encoding, name)
}

/// The value of an inline-constant operand code (128-192: 0 to 64, 193-208:
/// -1 to -16), as the hardware adds it to an address.
fn inline_integer(code: u8) -> Option<u32> {
    match code {
        128..=192 => Some(u32::from(code - 128)),
        193..=208 => Some((-(i32::from(code) - 192)) as u32),
        _ => None,
    }
}

/// The used-resource entry a descriptor loaded from dword `dword` of the
/// table in `rp` falls in, as the lowering finds it (`used_kind`).
fn used_entry<'a>(used: &'a [UsedResource], rp: &RootParam, dword: u32) -> Option<&'a UsedResource> {
    used.iter()
        .filter(|u| u.root == RootType::Table && u.user_data == rp.user_data && u.table_offset_dwords <= dword)
        .max_by_key(|u| u.table_offset_dwords)
}

/// The table binding of a descriptor source: a descriptor loaded at a
/// constant byte of a root table. `None` for any other source.
fn table_binding(layout: &[RootParam], resources: &Resources, source: &Source) -> Option<(TableBinding, RootParam)> {
    let Source::Loaded { load, first } = source else { return None };
    let address = resources.scalar.iter().find(|(site, _)| site == load)?.1;
    let rp = *layout.get(address.param)?;
    if rp.root != RootType::Table || address.dynamic.is_some() {
        return None;
    }
    let offset = address.offset.checked_add(u32::from(*first) * 4)?;
    offset.is_multiple_of(32).then_some((TableBinding { slot: rp.slot, offset }, rp))
}

/// Where a descriptor source that is not a [`table_binding`] comes from.
enum Elsewhere {
    /// A root descriptor: the planner lists it by the root layout.
    Root,
    /// A view-heap descriptor at a computed (or unaligned) table offset.
    Heap,
    /// Memory the planner does not list (built in the code, loaded from
    /// title memory or a root constant buffer, chosen per lane).
    Raw,
}

fn elsewhere(layout: &[RootParam], resources: &Resources, source: &Source) -> Elsewhere {
    let root_of = |param: usize| layout.get(param).map(|rp| rp.root);
    match source {
        Source::Built { address, .. } if address.dynamic.is_none() && root_of(address.param) == Some(RootType::Descriptor) => Elsewhere::Root,
        Source::Loaded { load, .. } | Source::Fetched { load, .. } => {
            match resources.scalar.iter().find(|(site, _)| site == load).and_then(|(_, address)| root_of(address.param)) {
                Some(RootType::Table) => Elsewhere::Heap,
                _ => Elsewhere::Raw,
            }
        }
        _ => Elsewhere::Raw,
    }
}

/// The root parameter index of a root view whose address `source` builds
/// its descriptor around (`None`: any other source).
fn root_binding(layout: &[RootParam], source: &Source) -> Option<u8> {
    let Source::Built { address, .. } = source else { return None };
    layout.get(address.param).filter(|rp| rp.root == RootType::Descriptor).map(|rp| rp.slot)
}

/// Where a no-return MUBUF atomic through `binding` lands, as the lowering
/// forms its address (`buffer`): the immediate offset plus a constant
/// `soffset`, by element (`idxen`) of the used-resource stride, plus the
/// lane's own byte with `offen`.
fn atomic_field(fields: &Fields, rp: &RootParam, binding: TableBinding, used: &[UsedResource]) -> Field {
    let Fields::Buffer { soffset, offset, offen, idxen, .. } = fields else { return Field::Dynamic };
    if *offen {
        return Field::Dynamic;
    }
    let soffset = match *soffset {
        Operand::Scalar { code: NULL, .. } => Some(0),
        Operand::Const(code) => inline_integer(code),
        _ => None,
    };
    let Some(at) = soffset.and_then(|s| s.checked_add(u32::from(*offset))) else { return Field::Dynamic };
    if !*idxen {
        return Field::At { period: None, at };
    }
    // Lowering turns an element index into bytes by the used-resource
    // stride when it is a multiple of 4 (a stride of 1 makes the index the
    // byte itself). The byte `index * stride + soffset + offset` wraps at
    // 2^32 (a negative inline soffset is a wrap), so `at % stride` names the
    // field only for a stride dividing 2^32: with a stride of 12, element 1
    // at soffset -4 and element 0 at offset 8 both land on byte 8.
    let Some(u) = used_entry(used, rp, binding.offset / 4) else { return Field::Dynamic };
    if u.kind == ResourceType::Cbv || u.stride < 4 || !u.stride.is_power_of_two() {
        return Field::Dynamic;
    }
    Field::At { period: Some(u.stride), at: at % u.stride }
}

/// The map of a binding whose every access is one of `atomics`.
fn commutative_map(atomics: &[(Field, AtomicOp)]) -> Option<CommutativeMap> {
    let (_, first) = *atomics.first()?;
    if atomics.iter().all(|&(_, op)| op == first) {
        return Some(CommutativeMap::Uniform(first));
    }
    let mut period = None;
    let mut fields: Vec<(u32, AtomicOp)> = Vec::new();
    for (n, &(field, op)) in atomics.iter().enumerate() {
        let Field::At { period: p, at } = field else { return None };
        if n == 0 {
            period = p;
        } else if p != period {
            return None;
        }
        if !at.is_multiple_of(4) || p.is_some_and(|p| !p.is_power_of_two()) {
            return None;
        }
        match fields.iter().find(|(f, _)| *f == at) {
            Some(&(_, other)) if other != op => return None,
            Some(_) => {}
            None => fields.push((at, op)),
        }
    }
    fields.sort_unstable();
    Some(CommutativeMap::Fields { period, fields })
}

/// Whether an instruction of `encoding` named `name` may access buffer
/// memory through an address or a descriptor the summary has to trace: what
/// [`buffer_access`] takes, less the MUBUF cache invalidations
/// (`buffer_gl0_inv`, `buffer_gl1_inv`), which name no descriptor and lower
/// to no Metal data access.
fn traced_buffer_access(encoding: Encoding, name: Option<&str>) -> bool {
    buffer_access(encoding) && !matches!(name, Some("buffer_gl0_inv" | "buffer_gl1_inv"))
}

/// Whether a scalar or global access by `address` reaches title bytes no
/// root parameter names ([`MEMORY`](victory_shader::resource::MEMORY): an
/// address the code computes, loads or takes from a root constant); the
/// program's own code ([`CODE`]) is not title memory.
fn unknown_address(layout: &[RootParam], address: &Address) -> bool {
    address.param != CODE && layout.get(address.param).is_none()
}

/// `VICTORY_METAL_PARTICLE_ROOT_KINDS` for the caller outside the backend
/// ([`super::metal_ccs_hazards::root_kinds_enabled`]): whether
/// [`summarize`] has to fill [`AccessSummary::roots`].
pub(crate) fn root_kinds_enabled() -> bool {
    super::metal_ccs_hazards::root_kinds_enabled()
}

/// `VICTORY_METAL_CCS_EXTENDED` for the caller outside the backend
/// ([`super::metal_ccs_hazards::ccs_extended_enabled`]): whether recording
/// makes [`binding_slots`] for a compute program with no exact slot list.
pub(crate) fn ccs_extended_enabled() -> bool {
    super::metal_ccs_hazards::ccs_extended_enabled()
}

/// `VICTORY_METAL_CCS_CONST_WINDOW` for the caller outside the backend
/// ([`super::metal_ccs_hazards::const_window_records`]): whether recording
/// makes [`binding_slots`] for a compute program with no exact slot list.
pub(crate) fn const_window_enabled() -> bool {
    super::metal_ccs_hazards::const_window_records()
}

/// `VICTORY_METAL_4E7B_SPLIT_READS` for the caller outside the backend
/// ([`super::metal_ccs_hazards::split_reads_records`]): whether recording
/// makes binding slots ([`split_binding_slots`]) for a compute program with
/// no exact slot list.
pub(crate) fn split_reads_enabled() -> bool {
    super::metal_ccs_hazards::split_reads_records()
}

/// `VICTORY_METAL_CCS_HEAP_RESOLVE` for the caller outside the backend
/// ([`super::metal_ccs_hazards::heap_resolve_records`]): whether recording
/// makes [`binding_slots`] for a compute program with no exact slot list.
pub(crate) fn heap_resolve_enabled() -> bool {
    super::metal_ccs_hazards::heap_resolve_records()
}

/// `VICTORY_METAL_CCS_HEAP_RESOLVE_V2` for the caller outside the backend
/// (`metal_ccs_hazards::heap_resolve_v2_records`): whether recording makes
/// [`split_binding_slots`] for a compute program with no exact slot list.
pub(crate) fn heap_resolve_v2_enabled() -> bool {
    super::metal_ccs_hazards::heap_resolve_v2_records()
}

/// `VICTORY_METAL_4E7B_SPLIT_READS`: the binding slots of a program with no
/// exact slot list. Every buffer access's slots ([`binding_slots`]) when no
/// buffer access is unnamed; else every store's ([`write_binding_slots`]),
/// the unnamed accesses being reads the planner takes as reads of any bytes.
/// A list of stores alone is made only for a program with an
/// [`AccessSummary::unnamed_buffer`], which the planner never takes for
/// every buffer access (`metal_ccs_hazards::reads_listed`).
pub(crate) fn split_binding_slots(summary: &AccessSummary, twins: &[u32], slot_of: impl FnMut(TableBinding) -> Option<u32>) -> Option<Vec<u32>> {
    if summary.unnamed_buffer { write_binding_slots(summary, twins, slot_of) } else { binding_slots(summary, twins, slot_of) }
}

/// `VICTORY_METAL_RT_RESOLVE_BATCH` for the caller outside the backend
/// (`metal_ccs_hazards::RtResolveBatch`): whether recording makes a
/// ray-resolve program's [`resolve_slots`] (`MetalCmd::resolve_slots`).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn rt_resolve_batch_enabled() -> bool {
    super::metal_ccs_hazards::RtResolveBatch::get() != super::metal_ccs_hazards::RtResolveBatch::Off
}

/// The program's [`AccessSummary`] (`layout` and `used` as the program
/// is translated, after `host_form`). `roots_on`: fill
/// [`AccessSummary::roots`] ([`root_kinds_enabled`]); without it the
/// root-only scans are skipped and `roots` stays empty.
pub(crate) fn summarize(p: &Program, layout: &[RootParam], used: &[UsedResource], resources: &Resources, roots_on: bool) -> AccessSummary {
    let mut writes_texture = false;
    let (mut unlisted_write, mut raw_write, mut unnamed_write) = (false, false, false);
    let (mut unnamed_image_write, mut unnamed_image_read) = (false, false);
    let mut unnamed_buffer = false;
    let mut uses = std::collections::BTreeMap::<TableBinding, Uses>::new();
    let mut roots = std::collections::BTreeMap::<u8, Uses>::new();
    // Bindings some instruction reaches with anything but a plain store.
    let mut not_store_only = std::collections::BTreeSet::<TableBinding>::new();
    // Some access may reach bytes no binding or root lists (a buffer access
    // neither descriptor nor address traced, an address into title memory
    // no root names, a descriptor built from such memory): it may read a
    // root view's bytes, so no root view is taken as an atomic.
    let mut untraced = false;
    for (block, code) in p.blocks.iter().enumerate() {
        for (index, inst) in code.insts.iter().enumerate() {
            let encoding = inst.machine.encoding;
            let name = inst.machine.name();
            let writes = writes_memory(encoding, name);
            writes_texture |= image_write(encoding, name);
            // Only an image load, sample or gather reads no buffer bytes.
            let image_read = image_read(encoding, name);
            // Scalar and global accesses by an address: one into title
            // memory no root parameter names is a buffer access no binding
            // lists (a root view's address is the layout's to list).
            let mut at_address = false;
            for (_, address) in resources.scalar.iter().filter(|(site, _)| *site == (block, index)) {
                at_address = true;
                unnamed_buffer |= unknown_address(layout, address);
            }
            // Scalar and global accesses by an address from a root view.
            let mut addressed = false;
            if roots_on {
                for (_, address) in resources.scalar.iter().filter(|(site, _)| *site == (block, index)) {
                    addressed = true;
                    untraced |= unknown_address(layout, address);
                    if let Some(rp) = layout.get(address.param).filter(|rp| rp.root == RootType::Descriptor) {
                        note(&mut roots, rp.slot, if writes { Uses::Write } else { Uses::Read });
                    }
                }
            }
            let mut described = false;
            for descriptor in resources.descriptors.iter().filter(|d| d.site == (block, index) && d.role == Role::Resource) {
                described = true;
                // A commutative atomic: a MUBUF no-return integer atomic of
                // one table descriptor, with no LDS or tfe form.
                let commutative = match (&inst.fields, name.and_then(AtomicOp::of_buffer)) {
                    (Fields::Buffer { cache, lds: false, tfe: false, format: None, .. }, Some(op))
                        if encoding == Encoding::Mubuf && !cache.glc => Some(op),
                    _ => None,
                };
                let atomic = commutative.and_then(|op| {
                    table_binding(layout, resources, &descriptor.source).map(|(binding, rp)| (binding, rp, op))
                });
                if let Some((binding, rp, op)) = atomic {
                    let field = atomic_field(&inst.fields, &rp, binding, used);
                    note(&mut uses, binding, Uses::Atomics(vec![(field, op)]));
                    not_store_only.insert(binding);
                    continue;
                }
                // The same atomic through one root view at a fixed offset
                // (what `elsewhere` takes for `Root`, which marks nothing):
                // no field.
                let fixed_root = match &descriptor.source {
                    Source::Built { address, .. } if roots_on && address.dynamic.is_none() => root_binding(layout, &descriptor.source),
                    _ => None,
                };
                if let Some((op, slot)) = commutative.zip(fixed_root) {
                    note(&mut roots, slot, Uses::Atomics(vec![(Field::Dynamic, op)]));
                    continue;
                }
                // Anything else: a load reads each binding it may name, and a
                // store, a returning, float or wide atomic, or a choice of
                // descriptors written through writes each.
                for leaf in descriptor.source.leaves() {
                    unnamed_buffer |= !image_read && table_binding(layout, resources, leaf).is_none()
                        && !matches!(elsewhere(layout, resources, leaf), Elsewhere::Root);
                    // Image stores too: an unnamed one may be a view over buffer bytes.
                    unnamed_write |= writes && table_binding(layout, resources, leaf).is_none()
                        && !matches!(elsewhere(layout, resources, leaf), Elsewhere::Root);
                    // Textures by slot (`VICTORY_METAL_CCS_PRECISE_HAZARDS`):
                    // a write is named only through a listed binding, whose
                    // slot access says it writes. A read through a computed
                    // table offset reads a slot of the exact list, which
                    // probes it; any other descriptor names no slot.
                    if encoding == Encoding::Mimg && table_binding(layout, resources, leaf).is_none() {
                        if writes {
                            unnamed_image_write = true;
                        } else if !matches!(elsewhere(layout, resources, leaf), Elsewhere::Heap) {
                            unnamed_image_read = true;
                        }
                    }
                    let root = if roots_on { root_binding(layout, leaf) } else { None };
                    if let Some(slot) = root {
                        note(&mut roots, slot, if writes { Uses::Write } else { Uses::Read });
                    }
                    match table_binding(layout, resources, leaf) {
                        Some((binding, _)) => {
                            note(&mut uses, binding, if writes { Uses::Write } else { Uses::Read });
                            if !plain_store(encoding, name) {
                                not_store_only.insert(binding);
                            }
                        }
                        None if roots_on && root.is_none() && matches!(elsewhere(layout, resources, leaf), Elsewhere::Raw) => {
                            // Title bytes no binding lists, read or written.
                            untraced = true;
                            raw_write |= writes && encoding != Encoding::Mimg;
                        }
                        // Image stores write textures, which R1 orders by
                        // `writes_texture` whatever their descriptor.
                        None if writes && encoding != Encoding::Mimg => match elsewhere(layout, resources, leaf) {
                            Elsewhere::Root => {}
                            Elsewhere::Heap => unlisted_write = true,
                            Elsewhere::Raw => raw_write = true,
                        },
                        None => {}
                    }
                }
            }
            // A store by address, or one whose descriptor did not trace.
            raw_write |= writes && !described && encoding != Encoding::Mimg;
            unnamed_write |= writes && !described;
            if encoding == Encoding::Mimg && !described {
                if writes { unnamed_image_write = true } else { unnamed_image_read = true }
            }
            untraced |=traced_buffer_access(encoding, name) && !described && !addressed;
            unnamed_buffer |= !described && !at_address && (touches_bytes(encoding, name) || (encoding == Encoding::Mimg && !image_read));
        }
    }
    // A ray-tracing node test whose descriptor the code makes from numbers
    // reads title memory by address (`BvhNodes::Memory`), which may be a
    // root view's bytes; its MIMG instruction names no buffer descriptor.
    untraced |= roots_on && resources.bvh.iter().any(|(_, nodes)| matches!(nodes, BvhNodes::Memory { .. }));
    unnamed_buffer |= resources.bvh.iter().any(|(_, nodes)| matches!(nodes, BvhNodes::Memory { .. }));
    let bindings: Vec<_> = uses.into_iter().map(|(binding, uses)| (binding, uses.access())).collect();
    let store_only = bindings.iter()
        .filter(|(binding, access)| *access == BindingAccess::Write && !not_store_only.contains(binding))
        .map(|(binding, _)| *binding)
        .collect();
    // The exact slot list also names a binding's unsigned twin, which the
    // shader reaches in its place: a writing binding may write it.
    unlisted_write |= bindings.iter().any(|(_, access)| *access != BindingAccess::Read);
    let roots = roots.into_iter().map(|(slot, uses)| match uses.access() {
        BindingAccess::Atomic(_) if untraced => (slot, BindingAccess::Write),
        access => (slot, access),
    }).collect();
    AccessSummary {
        writes_texture, bindings, unlisted_write, raw_write, unnamed_write, unnamed_image_write, unnamed_image_read, unnamed_buffer, roots,
        store_only, heap_residue: None,
    }
}

/// `VICTORY_METAL_RT_RESOLVE_EXACT`: the view-heap slots a dispatch of a
/// program with no exact slot list (its heap reads do not resolve from root
/// state) may store through, each named once per binding that reaches it:
/// `twins`, the slots of the unsigned twins recording bound
/// (`USER_HALF_TWIN`), then the slot of every listed binding (`slot_of`,
/// `None` where it cannot be named, e.g. a table outside the view heap).
/// A read-only binding left unnamed adds nothing; `None` when some store
/// cannot be named: an [`AccessSummary::unnamed_write`] or
/// [`AccessSummary::raw_write`], or a binding that writes or takes atomics
/// at a slot `slot_of` cannot name.
pub(crate) fn write_binding_slots(summary: &AccessSummary, twins: &[u32], mut slot_of: impl FnMut(TableBinding) -> Option<u32>) -> Option<Vec<u32>> {
    if summary.unnamed_write || summary.raw_write {
        return None;
    }
    let mut slots = twins.to_vec();
    for (binding, access) in &summary.bindings {
        match (slot_of(*binding), access) {
            (Some(slot), _) => slots.push(slot),
            (None, BindingAccess::Read) => {}
            (None, BindingAccess::Atomic(_) | BindingAccess::Write) => return None,
        }
    }
    Some(slots)
}

/// `VICTORY_METAL_CCS_EXTENDED` (E2): the view-heap slots a dispatch of a
/// program with no exact slot list (its heap reads do not resolve from root
/// state) reaches buffer bytes through, for the hazard planner's full
/// access list (`metal_ccs_hazards::collect`, `SlotList::Bindings`):
/// `twins`, then the slot of every listed binding, read, written or atomic
/// (`slot_of`). The program's other heap accesses are image reads alone,
/// which the planner takes as reads of any texture (R1). `None` when some
/// buffer access cannot be named that way: an
/// [`AccessSummary::unnamed_buffer`], [`AccessSummary::unnamed_write`] or
/// [`AccessSummary::raw_write`], or any binding at a slot `slot_of` cannot
/// name.
pub(crate) fn binding_slots(summary: &AccessSummary, twins: &[u32], mut slot_of: impl FnMut(TableBinding) -> Option<u32>) -> Option<Vec<u32>> {
    if summary.unnamed_buffer || summary.unnamed_write || summary.raw_write {
        return None;
    }
    let mut slots = twins.to_vec();
    for (binding, _) in &summary.bindings {
        slots.push(slot_of(*binding)?);
    }
    Some(slots)
}

/// `VICTORY_METAL_RT_RESOLVE_BATCH` (W12-104b): a ray-resolve dispatch's
/// full slot list for the [`RT_RESOLVE_BATCH_HEAD`] hazard planner
/// (`MetalCmd::resolve_slots`, read only by `metal_ccs_hazards::collect_planned`).
///
/// [`RT_RESOLVE_BATCH_HEAD`]: super::metal_submit_plan::RT_RESOLVE_BATCH_HEAD
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ResolveSlots {
    /// [`binding_slots`]: the twins, then every listed binding's slot.
    pub(crate) slots: Vec<u32>,
    /// The slots only [`AccessSummary::store_only`] bindings reach: no
    /// other binding and no twin (whose use the summary does not list) names
    /// them. Sorted, each once.
    pub(crate) store_only: Vec<u32>,
}

/// [`ResolveSlots`] of `summary`, `None` where [`binding_slots`] is.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn resolve_slots(summary: &AccessSummary, twins: &[u32], mut slot_of: impl FnMut(TableBinding) -> Option<u32>) -> Option<ResolveSlots> {
    let slots = binding_slots(summary, twins, &mut slot_of)?;
    let mut other = twins.to_vec();
    let mut store_only = Vec::new();
    for (binding, _) in &summary.bindings {
        let slot = slot_of(*binding)?;
        if summary.store_only.contains(binding) { store_only.push(slot) } else { other.push(slot) }
    }
    store_only.retain(|slot| !other.contains(slot));
    store_only.sort_unstable();
    store_only.dedup();
    Some(ResolveSlots { slots, store_only })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use victory_shader::resource::{Descriptor, MEMORY};
    use victory_shader::{gfx10, ir};
    use AtomicOp::*;

    pub(in crate::backend) const NO_OFFSET: u32 = 0x80; // soffset 0 (inline constant 0)
    const MINUS_4: u32 = 0xc4; // soffset -4 (inline constant 196)

    /// A MUBUF instruction: opcode `op`, immediate `offset`, `glc`,
    /// `idxen`, `offen`; `soffset` as an operand code.
    pub(in crate::backend) fn mubuf(op: u32, offset: u32, glc: bool, idxen: bool, offen: bool, soffset: u32) -> [u32; 2] {
        let w0 = 0xE000_0000 | op << 18 | u32::from(glc) << 14 | u32::from(idxen) << 13 | u32::from(offen) << 12 | offset;
        [w0, soffset << 24 | 9]
    }

    const ADD: u32 = 0x32;
    const SUB: u32 = 0x33;
    const SMIN: u32 = 0x35;
    const UMIN: u32 = 0x36;
    const SMAX: u32 = 0x37;
    const UMAX: u32 = 0x38;
    const AND: u32 = 0x39;
    const OR: u32 = 0x3a;
    const XOR: u32 = 0x3b;
    const FMIN: u32 = 0x3f;
    const ADD_X2: u32 = 0x52;
    pub(in crate::backend) const LOAD_DWORD: u32 = 0x0c;
    pub(in crate::backend) const STORE_DWORD: u32 = 0x1c;

    /// One block of `insts` (pairs of dwords) and `s_endpgm`; each
    /// instruction reads the descriptor at table byte `offsets[n]` of table
    /// root parameter 1, whose used-resource entry has `stride`.
    fn program(insts: &[[u32; 2]], offsets: &[u32], stride: u32) -> (ir::Program, Vec<RootParam>, Vec<UsedResource>, Resources) {
        let code: Vec<u8> = insts.iter().flatten().copied().chain([0xbf81_0000]).flat_map(u32::to_le_bytes).collect();
        let insts: Vec<ir::Inst> = gfx10::decode(&code).unwrap().into_iter().map(|machine| ir::Inst {
            fields: machine.fields(false), machine, reads: Vec::new(), writes: Vec::new(),
        }).collect();
        let n = insts.len() - 1;
        let program = ir::Program {
            wave64: true, vgprs: 16, inputs: Vec::new(),
            blocks: vec![ir::Block { offset: 0, preds: Vec::new(), phis: Vec::new(), insts, exit: ir::Exit::End }],
        };
        let root = |kind, slot| RootParam { root: kind, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: slot, slot };
        let layout = vec![root(RootType::Constants, 0), root(RootType::Table, 1)];
        let used = vec![UsedResource {
            kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride,
            dwords: 8, user_data: 1, slot: 1,
        }];
        // Descriptor loads live past the end of the block: sites (0, n + k).
        let resources = Resources {
            scalar: offsets.iter().enumerate()
                .map(|(k, &offset)| ((0, n + 1 + k), Address { param: 1, offset, dynamic: None })).collect(),
            descriptors: (0..offsets.len()).map(|k| Descriptor {
                site: (0, k), role: Role::Resource, source: Source::Loaded { load: (0, n + 1 + k), first: 0 },
            }).collect(),
            ..Resources::default()
        };
        assert_eq!(n, offsets.len());
        (program, layout, used, resources)
    }

    pub(in crate::backend) fn summary(insts: &[[u32; 2]], offsets: &[u32], stride: u32) -> AccessSummary {
        let (p, layout, used, resources) = program(insts, offsets, stride);
        summarize(&p, &layout, &used, &resources, true)
    }

    /// The commutative-only bindings of `s` and their maps.
    fn commutative(s: &AccessSummary) -> Vec<(TableBinding, MapRef)> {
        s.bindings.iter().filter_map(|(binding, access)| match access {
            BindingAccess::Atomic(map) => Some((*binding, *map)),
            _ => None,
        }).collect()
    }

    fn binding(offset: u32) -> TableBinding {
        TableBinding { slot: 1, offset }
    }

    #[test]
    fn encodings_decode_to_the_names_the_rules_read() {
        let (p, ..) = program(&[
            mubuf(ADD, 0, false, true, false, NO_OFFSET), mubuf(SMIN, 4, false, true, false, NO_OFFSET),
            mubuf(SMAX, 12, true, true, false, NO_OFFSET), mubuf(FMIN, 0, false, false, false, NO_OFFSET),
            mubuf(ADD_X2, 0, false, false, false, NO_OFFSET), mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET),
            mubuf(STORE_DWORD, 0, false, false, false, NO_OFFSET),
        ], &[0; 7], 32);
        let names: Vec<_> = p.blocks[0].insts.iter().map(ir::Inst::name).collect();
        assert_eq!(names, [
            "buffer_atomic_add", "buffer_atomic_smin", "buffer_atomic_smax", "buffer_atomic_fmin",
            "buffer_atomic_add_x2", "buffer_load_dword", "buffer_store_dword", "s_endpgm",
        ]);
        let Fields::Buffer { cache, idxen, offset, .. } = &p.blocks[0].insts[2].fields else { panic!() };
        assert!(cache.glc && *idxen && *offset == 12);
        for (op, name) in AtomicOp::ALL.iter().zip(["add", "sub", "smin", "smax", "umin", "umax", "and", "or", "xor"]) {
            assert_eq!(AtomicOp::of_buffer(&format!("buffer_atomic_{name}")), Some(*op));
        }
        for refused in ["buffer_atomic_swap", "buffer_atomic_cmpswap", "buffer_atomic_inc", "buffer_atomic_dec",
            "buffer_atomic_csub", "buffer_atomic_fmin", "buffer_atomic_fmax", "buffer_atomic_fcmpswap",
            "buffer_atomic_add_x2", "buffer_atomic_smin_x2", "buffer_load_dword", "s_buffer_atomic_add"] {
            assert_eq!(AtomicOp::of_buffer(refused), None, "{refused}");
        }
    }

    #[test]
    fn update_particles_bounds_are_one_commutative_field_map() {
        // CS_UpdateParticles (`66081415`): smin at +0/+4/+8 and smax at
        // +12..+24 of one binding, add on another, none with glc, idxen.
        let insts = [
            mubuf(ADD, 0, false, true, false, NO_OFFSET),
            mubuf(SMIN, 0, false, true, false, NO_OFFSET), mubuf(SMIN, 4, false, true, false, NO_OFFSET),
            mubuf(SMIN, 8, false, true, false, NO_OFFSET), mubuf(SMAX, 12, false, true, false, NO_OFFSET),
            mubuf(SMAX, 16, false, true, false, NO_OFFSET), mubuf(SMAX, 20, false, true, false, NO_OFFSET),
            mubuf(SMAX, 24, false, true, false, NO_OFFSET),
        ];
        let s = summary(&insts, &[32, 64, 64, 64, 64, 64, 64, 64], 32);
        assert!(!s.writes_texture);
        assert_eq!(commutative(&s).len(), 2);
        assert_eq!((commutative(&s)[0].0, &*commutative(&s)[0].1), (binding(32), &CommutativeMap::Uniform(Add)));
        assert_eq!((commutative(&s)[1].0, &*commutative(&s)[1].1), (binding(64), &CommutativeMap::Fields {
            period: Some(32),
            fields: vec![(0, SMin), (4, SMin), (8, SMin), (12, SMax), (16, SMax), (20, SMax), (24, SMax)],
        }));
    }

    #[test]
    fn every_commutative_op_alone_is_uniform_wherever_it_lands() {
        for (code, op) in [(ADD, Add), (SUB, Sub), (SMIN, SMin), (SMAX, SMax), (UMIN, UMin), (UMAX, UMax), (AND, And), (OR, Or), (XOR, Xor)] {
            // Lane bytes (offen) and a dynamic soffset are fine for one op.
            let s = summary(&[mubuf(code, 0, false, false, true, NO_OFFSET), mubuf(code, 8, false, true, false, 4)], &[0, 0], 16);
            assert_eq!(commutative(&s).len(), 1, "{op:?}");
            assert_eq!(*commutative(&s)[0].1, CommutativeMap::Uniform(op));
        }
    }

    #[test]
    fn returning_float_wide_and_mixed_accesses_refuse_the_binding() {
        let atomic = mubuf(SMIN, 0, false, true, false, NO_OFFSET);
        let other = mubuf(SMAX, 4, false, true, false, NO_OFFSET);
        for (refusal, alone) in [
            (mubuf(SMIN, 0, true, true, false, NO_OFFSET), false),         // glc: returns the old value
            (mubuf(FMIN, 0, false, true, false, NO_OFFSET), false),        // float atomic
            (mubuf(ADD_X2, 0, false, true, false, NO_OFFSET), false),      // 64-bit
            (mubuf(LOAD_DWORD, 0, false, true, false, NO_OFFSET), false),  // load + atomic
            (mubuf(STORE_DWORD, 0, false, true, false, NO_OFFSET), false), // store + atomic
            (mubuf(SMAX, 0, false, true, false, NO_OFFSET), true),         // two ops on one field
        ] {
            let s = summary(&[atomic, other, refusal], &[0, 0, 0], 32);
            assert!(commutative(&s).is_empty(), "{refusal:x?}");
            // The same access through another binding leaves this one alone
            // (and is commutative itself only as a plain atomic).
            let s = summary(&[atomic, other, refusal], &[0, 0, 32], 32);
            let expected = if alone { vec![binding(0), binding(32)] } else { vec![binding(0)] };
            assert_eq!(commutative(&s).iter().map(|(b, _)| *b).collect::<Vec<_>>(), expected, "{refusal:x?}");
        }
    }

    #[test]
    fn field_maps_need_constant_fields_of_one_kind() {
        // Two ops whose fields are computed per lane (offen) or by a
        // dynamic soffset cannot be told apart.
        let s = summary(&[mubuf(SMIN, 0, false, false, true, NO_OFFSET), mubuf(SMAX, 4, false, false, false, NO_OFFSET)], &[0, 0], 32);
        assert!(commutative(&s).is_empty());
        let s = summary(&[mubuf(SMIN, 0, false, true, false, 4), mubuf(SMAX, 4, false, true, false, NO_OFFSET)], &[0, 0], 32);
        assert!(commutative(&s).is_empty());
        // Element fields and raw bytes do not mix.
        let s = summary(&[mubuf(SMIN, 0, false, true, false, NO_OFFSET), mubuf(SMAX, 4, false, false, false, NO_OFFSET)], &[0, 0], 32);
        assert!(commutative(&s).is_empty());
        // Offsets past the stride fold onto their field: +32 is field 0.
        let s = summary(&[mubuf(SMIN, 0, false, true, false, NO_OFFSET), mubuf(SMAX, 32, false, true, false, NO_OFFSET)], &[0, 0], 32);
        assert!(commutative(&s).is_empty());
        let s = summary(&[mubuf(SMIN, 36, false, true, false, NO_OFFSET), mubuf(SMAX, 8, false, true, false, NO_OFFSET)], &[0, 0], 32);
        assert_eq!(*commutative(&s)[0].1, CommutativeMap::Fields { period: Some(32), fields: vec![(4, SMin), (8, SMax)] });
        // A stride the lowering does not turn into bytes, or no stride.
        for stride in [0, 1, 6, 12, 24, 48] {
            let s = summary(&[mubuf(SMIN, 0, false, true, false, NO_OFFSET), mubuf(SMAX, 4, false, true, false, NO_OFFSET)], &[0, 0], stride);
            assert!(commutative(&s).is_empty(), "{stride}");
        }
        // Raw bytes from the view's start, with an inline soffset.
        let s = summary(&[mubuf(SMIN, 0, false, false, false, 0x84), mubuf(SMAX, 0, false, false, false, NO_OFFSET)], &[0, 0], 0);
        assert_eq!(*commutative(&s)[0].1, CommutativeMap::Fields { period: None, fields: vec![(0, SMax), (4, SMin)] });
    }

    #[test]
    fn image_stores_and_atomics_write_textures_image_reads_do_not() {
        for (word, writes) in [(0xf000_0000u32, false), (0xf020_0000, true), (0xf044_0000, true)] {
            let code = [word, 0, 0xbf81_0000].map(u32::to_le_bytes).concat();
            let insts = gfx10::decode(&code).unwrap().into_iter().map(|machine| ir::Inst {
                fields: machine.fields(false), machine, reads: Vec::new(), writes: Vec::new(),
            }).collect();
            let p = ir::Program {
                wave64: true, vgprs: 16, inputs: Vec::new(),
                blocks: vec![ir::Block { offset: 0, preds: Vec::new(), phis: Vec::new(), insts, exit: ir::Exit::End }],
            };
            assert_eq!(summarize(&p, &[], &[], &Resources::default(), true).writes_texture, writes, "{word:#x}");
        }
        assert!(image_write(Encoding::Mimg, None));
        assert!(!image_write(Encoding::Mubuf, Some("buffer_store_dword")));
    }

    #[test]
    fn inline_constants_decode_as_the_hardware_adds_them() {
        assert_eq!(inline_integer(128), Some(0));
        assert_eq!(inline_integer(192), Some(64));
        assert_eq!(inline_integer(193), Some(u32::MAX));
        assert_eq!(inline_integer(208), Some(-16i32 as u32));
        assert_eq!(inline_integer(240), None);
    }

    #[test]
    fn a_stride_that_does_not_divide_the_address_wrap_has_no_fields() {
        // Stride 12: element 1 at soffset -4 lands on byte 8 (0xfffffffc %
        // 12 would call it field 0), as does element 0 at offset 8: smin and
        // smax would meet on one dword.
        let insts = [mubuf(SMIN, 0, false, true, false, MINUS_4), mubuf(SMAX, 8, false, true, false, NO_OFFSET)];
        let s = summary(&insts, &[0, 0], 12);
        assert!(commutative(&s).is_empty());
        assert_eq!(s.bindings, [(binding(0), BindingAccess::Write)]);
        // Stride 32 divides 2^32: soffset -4 is field 28 of the element
        // before, and UpdateParticles' bounds keep their map.
        let s = summary(&insts, &[0, 0], 32);
        assert_eq!(*commutative(&s)[0].1, CommutativeMap::Fields { period: Some(32), fields: vec![(8, SMax), (28, SMin)] });
        let bounds = [
            mubuf(SMIN, 0, false, true, false, NO_OFFSET), mubuf(SMIN, 4, false, true, false, NO_OFFSET),
            mubuf(SMIN, 8, false, true, false, NO_OFFSET), mubuf(SMAX, 12, false, true, false, NO_OFFSET),
            mubuf(SMAX, 16, false, true, false, NO_OFFSET), mubuf(SMAX, 20, false, true, false, NO_OFFSET),
            mubuf(SMAX, 24, false, true, false, NO_OFFSET),
        ];
        let s = summary(&bounds, &[0; 7], 32);
        assert_eq!(*commutative(&s)[0].1, CommutativeMap::Fields {
            period: Some(32),
            fields: vec![(0, SMin), (4, SMin), (8, SMin), (12, SMax), (16, SMax), (20, SMax), (24, SMax)],
        });
        // A field map given a period of 12 by hand is refused as well.
        assert_eq!(commutative_map(&[(Field::At { period: Some(12), at: 0 }, SMin), (Field::At { period: Some(12), at: 8 }, SMax)]), None);
    }

    #[test]
    fn each_binding_takes_what_the_shader_does_through_it() {
        // A load, a store, a commutative atomic, and a load with an atomic.
        let s = summary(&[
            mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET), mubuf(STORE_DWORD, 0, false, false, false, NO_OFFSET),
            mubuf(ADD, 0, false, false, false, NO_OFFSET), mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET),
            mubuf(ADD, 0, false, false, false, NO_OFFSET),
        ], &[0, 32, 64, 96, 96], 0);
        assert_eq!(s.bindings, [
            (binding(0), BindingAccess::Read), (binding(32), BindingAccess::Write),
            (binding(64), BindingAccess::Atomic(MapRef::new(CommutativeMap::Uniform(Add)))), (binding(96), BindingAccess::Write),
        ]);
        assert!(!s.raw_write);
        // A slot a listed write binding reaches may be its twin: unlisted
        // slots of a writing program are written, of a reading one read.
        assert!(s.unlisted_write);
        assert_eq!(summary(&[mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET)], &[0], 0).unlisted(), BindingAccess::Read);
    }

    /// `program` with every descriptor built around root view parameter 2
    /// (root slot 2) at byte `offset`, `dynamic` with a per-lane term, and
    /// no scalar access.
    fn rooted(insts: &[[u32; 2]], offset: u32, dynamic: bool) -> (ir::Program, Vec<RootParam>, Vec<UsedResource>, Resources) {
        let (p, mut layout, used, mut resources) = program(insts, &vec![0; insts.len()], 0);
        layout.push(RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 2, slot: 2 });
        let address = Address { param: 2, offset, dynamic: dynamic.then_some(ir::Value(7)) };
        for descriptor in &mut resources.descriptors {
            descriptor.source = Source::Built { address, bits: 0, words: [0, 0] };
        }
        resources.scalar.clear();
        (p, layout, used, resources)
    }

    fn root_summary(insts: &[[u32; 2]], offset: u32, dynamic: bool) -> AccessSummary {
        let (p, layout, used, resources) = rooted(insts, offset, dynamic);
        summarize(&p, &layout, &used, &resources, true)
    }

    #[test]
    fn root_views_take_what_the_shader_does_through_them() {
        // One no-return op, wherever it lands: uniform; nothing else changes.
        for code in [ADD, SMIN, OR] {
            let s = root_summary(&[mubuf(code, 0, false, false, true, NO_OFFSET), mubuf(code, 8, false, true, false, 4)], 16, false);
            let BindingAccess::Atomic(map) = s.root(2).unwrap() else { panic!("{code:#x}: {:?}", s.roots) };
            assert!(matches!(**map, CommutativeMap::Uniform(_)));
            assert!(s.bindings.is_empty() && !s.raw_write && !s.unlisted_write);
        }
        // Two ops: a root view names no field, so a write.
        let s = root_summary(&[mubuf(SMIN, 0, false, false, false, NO_OFFSET), mubuf(SMAX, 12, false, false, false, NO_OFFSET)], 0, false);
        assert_eq!(s.roots, [(2, BindingAccess::Write)]);
        // A returning atomic, a wide one, a store, a load beside an atomic.
        for insts in [
            vec![mubuf(ADD, 0, true, false, false, NO_OFFSET)],
            vec![mubuf(ADD_X2, 0, false, false, false, NO_OFFSET)],
            vec![mubuf(STORE_DWORD, 0, false, false, false, NO_OFFSET)],
            vec![mubuf(ADD, 0, false, false, false, NO_OFFSET), mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET)],
        ] {
            assert_eq!(root_summary(&insts, 0, false).roots, [(2, BindingAccess::Write)], "{insts:x?}");
        }
        // Loads only: a read. No access: absent.
        assert_eq!(root_summary(&[mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET)], 0, false).roots, [(2, BindingAccess::Read)]);
        assert_eq!(summary(&[mubuf(ADD, 0, false, false, false, NO_OFFSET)], &[0], 0).root(2), None);
    }

    #[test]
    fn a_root_atomic_at_a_dynamic_address_stays_raw_and_written() {
        // `elsewhere` takes it for raw memory; the root's own fact is a write.
        let s = root_summary(&[mubuf(ADD, 0, false, false, false, NO_OFFSET)], 0, true);
        assert!(s.raw_write);
        assert_eq!(s.roots, [(2, BindingAccess::Write)]);
        // A dynamic load reads.
        let s = root_summary(&[mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET)], 0, true);
        assert!(!s.raw_write);
        assert_eq!(s.roots, [(2, BindingAccess::Read)]);
    }

    #[test]
    fn scalar_and_global_reads_by_a_root_address_read_the_root() {
        // An atomic through the root, and a scalar access by the root's
        // address at another site: a load there mixes in a read (a write).
        let (p, layout, used, mut resources) = rooted(&[mubuf(ADD, 0, false, false, false, NO_OFFSET), mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET)], 0, false);
        resources.descriptors.truncate(1);
        resources.scalar.push(((0, 1), Address { param: 2, offset: 4, dynamic: None }));
        assert_eq!(summarize(&p, &layout, &used, &resources, true).roots, [(2, BindingAccess::Write)]);
        // The same scalar access by a table address leaves the root atomic.
        resources.scalar[0].1.param = 1;
        assert!(matches!(summarize(&p, &layout, &used, &resources, true).root(2), Some(BindingAccess::Atomic(_))));
        // A load neither its descriptor nor its address traced may read the
        // root's bytes: no atomic. Table bindings keep their atomics.
        resources.scalar.clear();
        let s = summarize(&p, &layout, &used, &resources, true);
        assert!(!s.raw_write);
        assert_eq!(s.roots, [(2, BindingAccess::Write)]);
    }

    #[test]
    fn reads_of_untraced_title_memory_fence_every_root_atomic() {
        let atomic = mubuf(ADD, 0, false, false, false, NO_OFFSET);
        let load = mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET);
        let memory = Address { param: MEMORY, offset: 0, dynamic: None };
        // A scalar or global load by an address no root names.
        let (p, layout, used, mut resources) = rooted(&[atomic, load], 0, false);
        resources.descriptors.truncate(1);
        resources.scalar.push(((0, 1), memory));
        let s = summarize(&p, &layout, &used, &resources, true);
        assert!(!s.raw_write);
        assert_eq!(s.roots, [(2, BindingAccess::Write)]);
        // A load through a descriptor built around such an address, loaded
        // from such memory, or fixed in the code: raw leaves.
        for source in [
            Source::Built { address: memory, bits: 0, words: [0, 0] },
            Source::Loaded { load: (0, 9), first: 0 },
            Source::Constant(vec![0; 4]),
        ] {
            let (p, layout, used, mut resources) = rooted(&[atomic, load], 0, false);
            resources.descriptors[1].source = source.clone();
            resources.scalar.push(((0, 9), memory));
            let s = summarize(&p, &layout, &used, &resources, true);
            assert!(!s.raw_write, "{source:?}");
            assert_eq!(s.roots, [(2, BindingAccess::Write)], "{source:?}");
        }
        // The same load through a table descriptor keeps the root atomic.
        let (p, layout, used, mut resources) = rooted(&[atomic, load], 0, false);
        resources.descriptors[1].source = Source::Loaded { load: (0, 9), first: 0 };
        resources.scalar.push(((0, 9), Address { param: 1, offset: 0, dynamic: None }));
        let s = summarize(&p, &layout, &used, &resources, true);
        assert!(matches!(s.root(2), Some(BindingAccess::Atomic(map)) if matches!(**map, CommutativeMap::Uniform(Add))));
    }

    #[test]
    fn a_raw_bvh_read_fences_every_root_atomic() {
        let atomic = mubuf(ADD, 0, false, false, false, NO_OFFSET);
        // A node test over title memory by address: the root may be read.
        let (p, layout, used, mut resources) = rooted(&[atomic], 0, false);
        resources.bvh.push(((0, 9), BvhNodes::Memory { word1: 0, word3: victory_shader::bvh::DESCRIPTOR_TYPE << 28 }));
        let s = summarize(&p, &layout, &used, &resources, true);
        assert!(!s.raw_write);
        assert_eq!(s.roots, [(2, BindingAccess::Write)]);
        // Over a host buffer from a table: the root stays atomic.
        resources.bvh[0].1 = BvhNodes::Resource;
        let s = summarize(&p, &layout, &used, &resources, true);
        assert!(matches!(s.root(2), Some(BindingAccess::Atomic(map)) if matches!(**map, CommutativeMap::Uniform(Add))));
    }

    #[test]
    fn a_cache_invalidation_leaves_root_atomics() {
        // `buffer_gl0_inv`, `buffer_gl1_inv`: MUBUF with no descriptor and
        // no data access.
        for inv in [[0xE1C4_0000, 0], [0xE1C8_0000, 0]] {
            let (p, layout, used, mut resources) = rooted(&[mubuf(ADD, 0, false, false, false, NO_OFFSET), inv], 0, false);
            resources.descriptors.truncate(1);
            let s = summarize(&p, &layout, &used, &resources, true);
            assert!(!s.raw_write, "{inv:x?}");
            assert!(matches!(s.root(2), Some(BindingAccess::Atomic(map)) if matches!(**map, CommutativeMap::Uniform(Add))), "{inv:x?}: {:?}", s.roots);
        }
    }

    #[test]
    fn without_root_kinds_roots_are_not_summarized() {
        for dynamic in [false, true] {
            let (p, layout, used, mut resources) =
                rooted(&[mubuf(ADD, 0, false, false, false, NO_OFFSET), mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET)], 0, dynamic);
            resources.descriptors.truncate(1);
            resources.scalar.push(((0, 1), Address { param: 2, offset: 4, dynamic: None }));
            let on = summarize(&p, &layout, &used, &resources, true);
            assert!(!on.roots.is_empty());
            assert_eq!(summarize(&p, &layout, &used, &resources, false), AccessSummary { roots: Vec::new(), ..on });
        }
    }

    #[test]
    fn a_store_whose_descriptor_did_not_trace_is_raw() {
        let (p, layout, used, mut resources) = program(&[mubuf(STORE_DWORD, 0, false, false, false, NO_OFFSET)], &[0], 0);
        resources.descriptors.clear();
        let s = summarize(&p, &layout, &used, &resources, true);
        assert!(s.raw_write && s.bindings.is_empty());
        // A load the same way is not.
        let (p, layout, used, mut resources) = program(&[mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET)], &[0], 0);
        resources.descriptors.clear();
        assert!(!summarize(&p, &layout, &used, &resources, true).raw_write);
    }

    /// A summary whose one descriptor load (of `insts`, at table byte 32)
    /// is at a per-lane table offset (`heap` false) or from the resource
    /// heap (`heap` true): what the heap analysis cannot name.
    fn unresolved(insts: &[[u32; 2]], heap: bool) -> AccessSummary {
        let (p, mut layout, used, mut resources) = program(insts, &[32], 0);
        if heap {
            layout.push(RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 3, slot: 3 });
            resources.scalar[0].1.param = 2;
        } else {
            resources.scalar[0].1.dynamic = Some(ir::Value(7));
        }
        summarize(&p, &layout, &used, &resources, true)
    }

    /// W9-12: a ray-resolve program reads its materials through the heap
    /// by index; what it stores to must still be named.
    #[test]
    fn stores_through_descriptors_no_binding_names_are_unnamed() {
        let store = mubuf(STORE_DWORD, 0, false, false, false, NO_OFFSET);
        let load = mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET);
        // A table binding at a constant offset, a root view at a fixed address.
        assert!(!summary(&[store], &[32], 0).unnamed_write);
        assert!(!summary(&[mubuf(ADD, 0, false, false, false, NO_OFFSET)], &[32], 0).unnamed_write);
        assert!(!root_summary(&[store], 0, false).unnamed_write);
        // Reads through what the heap analysis cannot name: no store.
        for heap in [false, true] {
            let s = unresolved(&[load], heap);
            assert!(!s.unnamed_write && !s.raw_write, "{heap}");
            assert!(s.bindings.is_empty());
        }
        // A store there: unnamed. Per lane in the table, it is no raw write
        // (the planner's exact list still bounds it), but no binding names it.
        let s = unresolved(&[store], false);
        assert!(s.unnamed_write && s.unlisted_write && !s.raw_write);
        assert!(unresolved(&[store], true).unnamed_write);
        // A root view at a per-lane address, a descriptor that did not trace.
        assert!(root_summary(&[store], 0, true).unnamed_write);
        let (p, layout, used, mut resources) = program(&[store], &[0], 0);
        resources.descriptors.clear();
        assert!(summarize(&p, &layout, &used, &resources, true).unnamed_write);
        // Without root kinds the same.
        let (p, layout, used, mut resources) = program(&[store], &[32], 0);
        resources.scalar[0].1.dynamic = Some(ir::Value(7));
        assert!(summarize(&p, &layout, &used, &resources, false).unnamed_write);
    }

    /// `image_load` and `image_store` (MIMG, two dwords).
    const IMAGE_LOAD: [u32; 2] = [0xf000_0000, 0];
    const IMAGE_STORE: [u32; 2] = [0xf020_0000, 0];

    /// `VICTORY_METAL_CCS_PRECISE_HAZARDS`: an image access names its
    /// texture only through a listed binding (a write) or a slot of the
    /// exact list (a read); anything else takes any texture.
    #[test]
    fn image_accesses_name_their_textures_only_through_listed_slots() {
        // A table binding at a constant offset: the binding says what it does.
        let s = summary(&[IMAGE_STORE], &[32], 0);
        assert!(s.writes_texture && !s.unnamed_image_write && !s.unnamed_image_read);
        assert_eq!(s.bindings, [(binding(32), BindingAccess::Write)]);
        let s = summary(&[IMAGE_LOAD], &[32], 0);
        assert!(!s.writes_texture && !s.unnamed_image_write && !s.unnamed_image_read);
        assert_eq!(s.bindings, [(binding(32), BindingAccess::Read)]);
        // A store at a per-lane table offset or through the resource heap:
        // no listed binding says which texture it writes.
        for heap in [false, true] {
            let s = unresolved(&[IMAGE_STORE], heap);
            assert!(s.writes_texture && s.unnamed_image_write && !s.unnamed_image_read, "{heap}");
        }
        // A read at a computed table offset reads a slot the exact list
        // probes; one through the resource heap names no slot.
        assert!(!unresolved(&[IMAGE_LOAD], false).unnamed_image_read);
        assert!(unresolved(&[IMAGE_LOAD], true).unnamed_image_read);
        // No traced descriptor at all: unnamed either way.
        for (inst, write) in [(IMAGE_STORE, true), (IMAGE_LOAD, false)] {
            let (p, layout, used, mut resources) = program(&[inst], &[0], 0);
            resources.descriptors.clear();
            let s = summarize(&p, &layout, &used, &resources, true);
            assert_eq!((s.unnamed_image_write, s.unnamed_image_read), (write, !write), "{inst:x?}");
        }
        // Buffer accesses never set the image facts.
        let s = unresolved(&[mubuf(STORE_DWORD, 0, false, false, false, NO_OFFSET)], true);
        assert!(!s.unnamed_image_write && !s.unnamed_image_read);
    }

    #[test]
    fn binding_slots_name_every_store_or_none() {
        let store = mubuf(STORE_DWORD, 0, false, false, false, NO_OFFSET);
        let load = mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET);
        let s = summary(&[store, load], &[32, 64], 0);
        let slot_of = |binding: TableBinding| Some(100 + binding.offset / 32);
        // Twins first, then each binding, read or written.
        assert_eq!(write_binding_slots(&s, &[7], slot_of), Some(vec![7, 101, 102]));
        // A read-only binding left unnamed adds nothing.
        assert_eq!(write_binding_slots(&s, &[], |b| (b.offset == 32).then_some(101)), Some(vec![101]));
        // A written binding left unnamed: none.
        assert_eq!(write_binding_slots(&s, &[], |b| (b.offset == 64).then_some(102)), None);
        let atomic = summary(&[mubuf(ADD, 0, false, false, false, NO_OFFSET)], &[32], 0);
        assert_eq!(write_binding_slots(&atomic, &[], |_| None), None);
        assert_eq!(write_binding_slots(&atomic, &[], slot_of), Some(vec![101]));
        // Unnamed or raw stores: none, whatever the bindings.
        assert_eq!(write_binding_slots(&unresolved(&[store], false), &[], slot_of), None);
        assert_eq!(write_binding_slots(&unresolved(&[store], true), &[], slot_of), None);
        // Heap reads by index beside a named store: the store's slot.
        let (p, mut layout, used, mut resources) = program(&[store, load], &[32, 64], 0);
        layout.push(RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 3, slot: 3 });
        resources.scalar[1].1.param = 2;
        let mixed = summarize(&p, &layout, &used, &resources, true);
        assert!(!mixed.unnamed_write && !mixed.raw_write);
        assert_eq!(write_binding_slots(&mixed, &[], slot_of), Some(vec![101]));
    }

    /// `VICTORY_METAL_4E7B_SPLIT_READS`: every binding's slot (E2) with no
    /// unnamed buffer access; beside one, every store's slot alone.
    #[test]
    fn split_binding_slots_list_stores_alone_only_beside_an_unnamed_buffer_access() {
        let store = mubuf(STORE_DWORD, 0, false, false, false, NO_OFFSET);
        let load = mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET);
        let slot_of = |binding: TableBinding| Some(100 + binding.offset / 32);
        let s = summary(&[store, load], &[32, 64], 0);
        assert!(!s.unnamed_buffer);
        assert_eq!(split_binding_slots(&s, &[7], slot_of), Some(vec![7, 101, 102]));
        // A read binding left unnamed: no list, which the planner would take for every access.
        assert_eq!(split_binding_slots(&s, &[], |b| (b.offset == 32).then_some(101)), None);
        let (p, mut layout, used, mut resources) = program(&[store, load], &[32, 64], 0);
        layout.push(RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 3, slot: 3 });
        resources.scalar[1].1.param = 2;
        let mixed = summarize(&p, &layout, &used, &resources, true);
        assert!(mixed.unnamed_buffer);
        assert_eq!(split_binding_slots(&mixed, &[], slot_of), Some(vec![101]));
        assert_eq!(split_binding_slots(&unresolved(&[store], true), &[], slot_of), None);
    }

    /// W12-104b P1-1: a binding is store-only when every instruction that
    /// reaches it is a plain dword store; [`resolve_slots`] keeps a slot
    /// store-only only when no twin or other binding names it.
    #[test]
    fn store_only_bindings_take_plain_dword_stores_alone() {
        let store = mubuf(STORE_DWORD, 0, false, false, false, NO_OFFSET);
        let load = mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET);
        assert_eq!(summary(&[store, store], &[32, 32], 0).store_only, [binding(32)]);
        // A load beside the store, a returning (glc) or float atomic, a
        // commutative atomic beside a store: never store-only.
        for insts in [
            vec![load, store],
            vec![mubuf(ADD, 0, true, false, false, NO_OFFSET)],
            vec![mubuf(FMIN, 0, false, false, false, NO_OFFSET)],
            vec![mubuf(ADD, 0, false, false, false, NO_OFFSET), store],
        ] {
            let s = summary(&insts, &vec![32; insts.len()], 0);
            assert!(s.bindings.iter().all(|(_, access)| *access != BindingAccess::Read), "{insts:x?}");
            assert!(s.store_only.is_empty(), "{insts:x?}: {:?}", s.bindings);
        }
        let s = summary(&[store, load], &[32, 64], 0);
        assert_eq!(s.store_only, [binding(32)]);
        let slot_of = |binding: TableBinding| Some(100 + binding.offset / 32);
        assert_eq!(resolve_slots(&s, &[7], slot_of), Some(ResolveSlots { slots: vec![7, 101, 102], store_only: vec![101] }));
        // A twin of the slot, or another binding on it: not store-only.
        assert_eq!(resolve_slots(&s, &[101], slot_of).map(|r| r.store_only), Some(Vec::new()));
        assert_eq!(resolve_slots(&s, &[], |_| Some(5)).map(|r| r.store_only), Some(Vec::new()));
        assert_eq!(resolve_slots(&s, &[], |b| (b.offset == 32).then_some(101)), None);
        for name in ["buffer_store_dword", "buffer_store_dwordx2", "buffer_store_dwordx3", "buffer_store_dwordx4"] {
            assert!(plain_store(Encoding::Mubuf, Some(name)), "{name}");
        }
        for name in ["buffer_store_byte", "buffer_store_short", "buffer_store_format_x", "buffer_store_dword_d16",
            "buffer_store_lds_dword", "buffer_atomic_add", "buffer_load_dword", "buffer_store_dwordx8"] {
            assert!(!plain_store(Encoding::Mubuf, Some(name)), "{name}");
        }
        assert!(!plain_store(Encoding::Mubuf, None));
        assert!(!plain_store(Encoding::Mtbuf, Some("buffer_store_dword")));
        assert!(!plain_store(Encoding::Global, Some("buffer_store_dword")));
    }

    #[test]
    fn slots_combine_every_binding_that_reaches_them() {
        let atomic = BindingAccess::Atomic(MapRef::new(CommutativeMap::Uniform(Add)));
        let slots = SlotAccess {
            heap: 1,
            slots: vec![(3, BindingAccess::Read), (3, BindingAccess::Read), (5, atomic.clone()), (6, atomic.clone()), (6, atomic.clone())],
            unlisted: BindingAccess::Read,
            raw_write: false,
            index: Default::default(),
        };
        assert_eq!(slots.of(3, Some(2)), BindingAccess::Read);
        assert_eq!(slots.of(5, Some(1)), atomic);
        // An atomic slot another (unlisted) use reaches, or two atomic
        // bindings on one slot, take a write.
        assert_eq!(slots.of(5, Some(2)), BindingAccess::Write);
        assert_eq!(slots.of(6, Some(2)), BindingAccess::Write);
        assert_eq!(slots.of(5, None), BindingAccess::Write);
        assert_eq!(slots.of(9, Some(1)), BindingAccess::Read);
        assert_eq!(SlotAccess { unlisted: BindingAccess::Write, ..slots }.of(9, Some(1)), BindingAccess::Write);
        assert_eq!(BindingAccess::combine(std::iter::empty()), BindingAccess::Write);
    }

    /// `VICTORY_METAL_CCS_EXTENDED` (E2): which programs reach buffer bytes
    /// only through listed bindings and root views, whatever images they
    /// read through the heap.
    #[test]
    fn unnamed_buffer_marks_every_buffer_access_no_binding_names() {
        let load = mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET);
        let store = mubuf(STORE_DWORD, 0, false, false, false, NO_OFFSET);
        // Through a listed binding: named, read, written or atomic.
        for inst in [load, store, mubuf(ADD, 0, false, false, false, NO_OFFSET), IMAGE_LOAD, IMAGE_STORE] {
            assert!(!summary(&[inst], &[32], 0).unnamed_buffer, "{inst:x?}");
        }
        // Image reads at a per-lane table offset or through the resource
        // heap: no buffer bytes.
        for heap in [false, true] {
            assert!(!unresolved(&[IMAGE_LOAD], heap).unnamed_buffer, "{heap}");
            // A buffer load or store there is unnamed.
            assert!(unresolved(&[load], heap).unnamed_buffer, "{heap}");
            assert!(unresolved(&[store], heap).unnamed_buffer, "{heap}");
        }
        // A buffer access with no traced descriptor or address; an image
        // read with none is any texture, not buffer bytes.
        for (inst, unnamed) in [(load, true), (store, true), (IMAGE_LOAD, false)] {
            let (p, layout, used, mut resources) = program(&[inst], &[0], 0);
            resources.descriptors.clear();
            resources.scalar.clear();
            assert_eq!(summarize(&p, &layout, &used, &resources, true).unnamed_buffer, unnamed, "{inst:x?}");
            assert_eq!(summarize(&p, &layout, &used, &resources, false).unnamed_buffer, unnamed, "{inst:x?}");
        }
        // An access by an address into title memory no root names.
        let (p, layout, used, mut resources) = program(&[load], &[0], 0);
        resources.descriptors.clear();
        resources.scalar = vec![((0, 0), Address { param: MEMORY, offset: 0, dynamic: None })];
        assert!(summarize(&p, &layout, &used, &resources, false).unnamed_buffer);
    }

    /// E2: the binding slots of a full collect name every binding, read or
    /// written, or none at all.
    #[test]
    fn binding_slots_name_every_binding_or_none() {
        let store = mubuf(STORE_DWORD, 0, false, false, false, NO_OFFSET);
        let load = mubuf(LOAD_DWORD, 0, false, false, false, NO_OFFSET);
        let slot_of = |binding: TableBinding| Some(100 + binding.offset / 32);
        let s = summary(&[store, load], &[32, 64], 0);
        assert_eq!(binding_slots(&s, &[7], slot_of), Some(vec![7, 101, 102]));
        // A read-only binding left unnamed: its reads would not be listed.
        assert_eq!(binding_slots(&s, &[], |b| (b.offset == 32).then_some(101)), None);
        assert_eq!(write_binding_slots(&s, &[], |b| (b.offset == 32).then_some(101)), Some(vec![101]));
        // Heap image reads beside named buffer accesses: the bindings.
        let (p, mut layout, used, mut resources) = program(&[store, IMAGE_LOAD], &[32, 64], 0);
        layout.push(RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 3, slot: 3 });
        resources.scalar[1].1.param = 2;
        let images = summarize(&p, &layout, &used, &resources, true);
        assert!(!images.unnamed_buffer && images.unnamed_image_read);
        assert_eq!(binding_slots(&images, &[], slot_of), Some(vec![101]));
        // A heap buffer load beside them: none (the write set still names the store).
        let (p, mut layout, used, mut resources) = program(&[store, load], &[32, 64], 0);
        layout.push(RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 3, slot: 3 });
        resources.scalar[1].1.param = 2;
        let mixed = summarize(&p, &layout, &used, &resources, true);
        assert!(mixed.unnamed_buffer);
        assert_eq!(binding_slots(&mixed, &[], slot_of), None);
        assert_eq!(write_binding_slots(&mixed, &[], slot_of), Some(vec![101]));
        // Unnamed stores: none.
        assert_eq!(binding_slots(&unresolved(&[store], false), &[], slot_of), None);
    }

    #[test]
    fn same_map_atomics_combine_only_when_asked() {
        let add = BindingAccess::Atomic(MapRef::new(CommutativeMap::Uniform(Add)));
        let or = BindingAccess::Atomic(MapRef::new(CommutativeMap::Uniform(Or)));
        assert_eq!(BindingAccess::combine([&add, &add]), BindingAccess::Write);
        assert_eq!(BindingAccess::combine_in([&add, &add], true), add);
        assert_eq!(BindingAccess::combine_in([&add, &add, &add], true), add);
        assert_eq!(BindingAccess::combine_in([&add, &or], true), BindingAccess::Write);
        assert_eq!(BindingAccess::combine_in([&add, &BindingAccess::Read], true), BindingAccess::Write);
        assert_eq!(BindingAccess::combine_in([&BindingAccess::Read, &add], true), BindingAccess::Write);
        assert_eq!(BindingAccess::combine_in([&add, &BindingAccess::Write], true), BindingAccess::Write);
        assert_eq!(BindingAccess::combine_in([&BindingAccess::Read, &BindingAccess::Read], true), BindingAccess::Read);
    }
}
