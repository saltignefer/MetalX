//! `VICTORY_RT_AS_VIEW_ADDR` (`0 | census | 1`, unset `0`): the address a
//! shader reads for the view at a table dword (`USER_VIEW_ADDRESS`) when that
//! view is a ray-tracing acceleration structure shader resource view.
//!
//! Off, only buffer views have an address, so an acceleration structure view
//! reads 0 and the lifted ray query finds no `VRT1` stub there: every ray
//! misses. Under `1` such a view reads the structure's `Location`, the title
//! address its image was written at ([`crate::rt`] C3: at `Dest`), which is
//! the address space buffer views read in (`GetGPUVirtualAddress` is the
//! title memory address). `census` changes nothing; it and `1` log what the
//! table holds where the address read 0, once per (shader, slot, dword), for
//! the first [`CENSUS_LINES`] of them.

use crate::descriptor::View;
use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

/// The switch's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Census,
    On,
}

impl Mode {
    /// Unset, empty and `0` are off; `Err` carries a value it does not know.
    pub(crate) fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim) {
            None | Some("" | "0") => Ok(Self::Off),
            Some("census") => Ok(Self::Census),
            Some("1") => Ok(Self::On),
            Some(other) => Err(other.to_owned()),
        }
    }
}

/// The run's mode, read once (a value it does not know: off, with a warning).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        Mode::parse(victory_flags::flag_var!("VICTORY_RT_AS_VIEW_ADDR").as_deref()).unwrap_or_else(|value| {
            tracing::warn!(value, "VICTORY_RT_AS_VIEW_ADDR not understood (0, census, 1): off");
            Mode::Off
        })
    })
}

/// `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`.
const AS_DIMENSION: u32 = 11;

/// The SRV description words of a shader resource view (host layout:
/// format, dimension, component mapping, padding, then the union).
fn srv_words(view: &View) -> Option<&[u32]> {
    match view {
        View::Shader(_, Some(desc)) => Some(desc),
        View::Placed(false, _, desc) => Some(&desc[..10]),
        _ => None,
    }
}

/// Whether `view` is an acceleration structure shader resource view (any
/// `Location`, 0 included).
pub(crate) fn is_structure(view: &View) -> bool {
    srv_words(view).is_some_and(|words| words[1] == AS_DIMENSION)
}

/// An acceleration structure view's `Location`: the union's first 8 bytes,
/// words 4 and 5 (none: another view, or a null structure).
pub(crate) fn as_location(view: &View) -> Option<u64> {
    let words = srv_words(view)?;
    let at = u64::from(words[4]) | u64::from(words[5]) << 32;
    (words[1] == AS_DIMENSION && at != 0).then_some(at)
}

/// The address a shader reads for `view`: under [`Mode::On`] an acceleration
/// structure's `Location`, else what `buffer` finds (the buffer view's first
/// element; 0 for none).
pub(crate) fn view_address(view: Option<&View>, mode: Mode, buffer: impl FnOnce(&View) -> Option<u64>) -> u64 {
    let Some(view) = view else { return 0 };
    if mode == Mode::On
        && let Some(at) = as_location(view)
    {
        return at;
    }
    buffer(view).unwrap_or(0)
}

/// How a heap slot's view-table entry reads the host's descriptor state:
/// the functions of `descriptor::host` in the backend, stubs in tests.
pub(crate) struct EntryReads<A, S, K> {
    /// The buffer view's first element (`buffer_range`).
    pub(crate) address: A,
    /// Bytes per element (`view_stride`).
    pub(crate) stride: S,
    /// Integer format bits (`view_kind`).
    pub(crate) kind: K,
}

/// A heap slot's view-table entry, which shaders read at a heap index they
/// compute: the address (`SLOT_VIEW_ADDRESSES`) and the stride and kind
/// word (`SLOT_STRIDES`).
///
/// An empty SRV or UAV slot that is not a buffer is a null texture
/// (`VIEW_NULL_TEXTURE`, address 0). Under [`Mode::On`] an acceleration
/// structure view is not: its address is its `Location`, as at a table
/// dword ([`view_address`]), and its word is that of a buffer view (0 for
/// one: no stride, no integer format). The lifted ray query only reads the
/// address; it walks the structure from there either way.
pub(crate) fn table_entry<A, S, K>(view: Option<&View>, mode: Mode, reads: EntryReads<A, S, K>) -> (u64, u32)
where
    A: FnOnce(&View) -> Option<u64>,
    S: FnOnce(&View) -> Option<u32>,
    K: FnOnce(&View) -> u32,
{
    let Some(view) = view else {
        return (0, 0);
    };
    if mode == Mode::On
        && let Some(at) = as_location(view)
    {
        return (at, (reads.stride)(view).unwrap_or(0) | (reads.kind)(view));
    }
    if matches!(view, View::Shader(0, desc) | View::Unordered(0, _, desc)
        if desc.as_ref().is_none_or(|d| d[1] != 1))
    {
        return (0, victory_shader::emit::VIEW_NULL_TEXTURE | (reads.kind)(view));
    }
    let address = (reads.address)(view).unwrap_or(0);
    (address, (reads.stride)(view).unwrap_or(0) | (reads.kind)(view))
}

/// What the table holds at a view address that read 0, for the census line.
pub(crate) fn describe(view: Option<&View>) -> String {
    let words = |w: &[u32]| {
        format!(
            "desc0={:#x} dimension={} location={:#x}",
            w[0],
            w[1],
            u64::from(w[4]) | u64::from(w[5]) << 32
        )
    };
    match view {
        None => "missing".to_owned(),
        Some(View::Shader(resource, desc)) => format!(
            "shader resource={resource:#x} empty={} {}",
            *resource == 0,
            desc.as_ref().map_or_else(|| "desc=none".to_owned(), |d| words(d))
        ),
        Some(View::Placed(unordered, resource, desc)) => format!(
            "placed unordered={unordered} resource0={} {} address={:#x}",
            resource[0],
            words(&desc[..10]),
            u64::from(desc[10]) | u64::from(desc[11]) << 32
        ),
        Some(View::Constant(..)) => "constant".to_owned(),
        Some(View::Unordered(..)) => "unordered".to_owned(),
        Some(View::Sampler(_)) => "sampler".to_owned(),
        Some(View::ConsoleSampler(_)) => "console-sampler".to_owned(),
    }
}

/// Census lines a run logs at most.
pub(crate) const CENSUS_LINES: usize = 64;

/// The places already logged: (shader, slot, dword) of a table, or
/// ([`HEAP_PATH`], 0, `Location`) of a heap slot.
#[derive(Default)]
pub(crate) struct Census {
    seen: HashSet<(String, u8, u64)>,
}

/// The census key of the heap table path.
const HEAP_PATH: &str = "path=heap";

impl Census {
    /// Whether this place is logged: the first time it is seen, while fewer
    /// than [`CENSUS_LINES`] are.
    pub(crate) fn first(&mut self, shader: &str, slot: u8, dword: u64) -> bool {
        if self.seen.len() >= CENSUS_LINES {
            return false;
        }
        self.seen.insert((shader.to_owned(), slot, dword))
    }
}

/// Whether the run's census logs this place ([`Census::first`]).
#[cfg_attr(not(windows), allow(dead_code))]
fn first_time(shader: &str, slot: u8, key: u64) -> bool {
    static CENSUS: Mutex<Option<Census>> = Mutex::new(None);
    let mut census = CENSUS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    census.get_or_insert_with(Census::default).first(shader, slot, key)
}

/// Logs a view address that read 0 (`address`: what the shader gets).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn note_zero(shader: &str, slot: u8, dword: u32, view: Option<&View>, address: u64) {
    if !first_time(shader, slot, u64::from(dword)) {
        return;
    }
    tracing::info!(
        "[vm-rt-as-view] shader={shader} slot={slot} dword={dword} view={} address={address:#x}",
        describe(view)
    );
}

/// Logs an acceleration structure view whose heap table entry
/// ([`table_entry`]) reads 0, once per `Location`, within the same
/// [`CENSUS_LINES`].
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn note_zero_heap(view: &View, address: u64) {
    let location = srv_words(view).map_or(0, |w| u64::from(w[4]) | u64::from(w[5]) << 32);
    if !first_time(HEAP_PATH, 0, location) {
        return;
    }
    tracing::info!("[vm-rt-as-view] {HEAP_PATH} view={} address={address:#x}", describe(Some(view)));
}

/// Frames between two TLAS census passes ([`tlas_census_turn`]).
pub(crate) const TLAS_CENSUS_EVERY: u64 = 60;
/// `[vm-rt-tlas-census]` lines a run logs at most.
pub(crate) const TLAS_CENSUS_LINES: u64 = 64;

/// Whether a TLAS census pass is due at `frame` after the one at `last`
/// (`u64::MAX`: none yet).
fn tlas_census_due(last: u64, frame: u64) -> bool {
    last == u64::MAX || frame >= last.saturating_add(TLAS_CENSUS_EVERY)
}

/// Lines the TLAS census logged, and the frame of its last pass.
#[cfg_attr(not(windows), allow(dead_code))]
static TLAS_LINES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg_attr(not(windows), allow(dead_code))]
static TLAS_LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Whether this caller runs the TLAS census pass of `frame` (one caller per
/// [`TLAS_CENSUS_EVERY`] frames, while fewer than [`TLAS_CENSUS_LINES`]
/// lines are logged). Callers check [`mode`] first: off, nothing runs.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn tlas_census_turn(frame: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if TLAS_LINES.load(Relaxed) >= TLAS_CENSUS_LINES {
        return false;
    }
    let last = TLAS_LAST.load(Relaxed);
    tlas_census_due(last, frame) && TLAS_LAST.compare_exchange(last, frame, Relaxed, Relaxed).is_ok()
}

/// Logs a TLAS census line, within [`TLAS_CENSUS_LINES`].
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn tlas_census_log(line: &str) {
    if TLAS_LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < TLAS_CENSUS_LINES {
        tracing::info!("[vm-rt-tlas-census] {line}");
    }
}

/// What the host holds for one top level at a census pass: the stub at its
/// `Dest` against the slot table and the bound view heap.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TlasRow {
    /// 1..=8.
    pub(crate) slot: u8,
    /// The registry's address of the slot (the structure's `Dest`).
    pub(crate) dest: u64,
    /// The dword at `Dest + STUB` (none: not readable).
    pub(crate) magic: Option<u32>,
    /// The stub there (none: no `VRT1`, or not readable).
    pub(crate) stub: Option<crate::rt::Stub>,
    /// The registry's resource id of the slot.
    pub(crate) registry_rid: u64,
    /// The resource id in the slot table's header (CPU view of the table).
    pub(crate) header_rid: u64,
    /// The slot header's GPU address, what the heap entry should name.
    pub(crate) header_va: u64,
    /// `gpu_va` of heap entry `rt_start + slot` of the bound view heap
    /// (none: no Metal heap for it yet).
    pub(crate) heap_entry: Option<u64>,
    /// The root pointer at `Dest + HEADER_ROOT` (a lifted program reads
    /// `ROOT_POINTER` there; none: not readable).
    pub(crate) root: Option<u32>,
    /// The registry's entry at `Dest` (none: the registry does not know it).
    pub(crate) state: Option<AsState>,
}

/// What the registry knows of a top level: whether it holds a build, and
/// whether its stub has reached title memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AsState {
    pub(crate) built: bool,
    pub(crate) elements: u32,
    pub(crate) generation: u32,
    pub(crate) stub_visible: bool,
    pub(crate) stub_lost: bool,
}

impl TlasRow {
    /// What disagrees, `ok` when nothing does.
    pub(crate) fn verdict(&self) -> String {
        let mut bad = Vec::new();
        if self.magic != Some(crate::rt::MAGIC) {
            bad.push("magic");
        }
        match self.stub {
            Some(s) => {
                if s.slot != u32::from(self.slot) {
                    bad.push("stub_slot");
                }
                if s.resource_id != self.registry_rid {
                    bad.push("stub_rid");
                }
            }
            None => bad.push("stub"),
        }
        if self.header_rid != self.registry_rid {
            bad.push("header_rid");
        }
        if self.heap_entry != Some(self.header_va) {
            bad.push("heap_entry");
        }
        // The lifter takes a base aligned to 256 and its root at ROOT_POINTER.
        if self.dest & 0xff != 0 {
            bad.push("unaligned");
        }
        if self.root != Some(crate::rt::ROOT_POINTER) {
            bad.push("root");
        }
        match self.state {
            None => bad.push("unregistered"),
            Some(s) => {
                if !s.built {
                    bad.push("unbuilt");
                }
                if s.elements == 0 {
                    bad.push("empty");
                }
                if s.stub_lost {
                    bad.push("stub_lost");
                }
                // The stub trails the registry by the blits not yet run: a
                // lag shows here, a lasting mismatch in two passes in a row.
                if self.stub.is_some_and(|stub| stub.generation != s.generation) {
                    bad.push("generation");
                }
            }
        }
        if bad.is_empty() { "ok".to_owned() } else { bad.join(",") }
    }

    /// The census line (after the tag).
    pub(crate) fn line(&self, frame: u64, heap: u64, rt_base: Option<u32>) -> String {
        let stub = self.stub.map_or_else(
            || "stub=none".to_owned(),
            |s| {
                format!(
                    "stub_slot={} stub_rid={:#x} generation={} instances={}",
                    s.slot, s.resource_id, s.generation, s.instances
                )
            },
        );
        let state = self.state.map_or_else(
            || "registry=none".to_owned(),
            |s| {
                format!(
                    "built={} elements={} reg_generation={} stub_visible={} stub_lost={}",
                    s.built, s.elements, s.generation, s.stub_visible, s.stub_lost
                )
            },
        );
        format!(
            "frame={frame} heap={heap:#x} rt_base={} slot={} dest={:#x} magic={} {stub} root={} {state} registry_rid={:#x} header_rid={:#x} header_va={:#x} heap_entry={} verdict={}",
            rt_base.map_or_else(|| "none".to_owned(), |b| b.to_string()),
            self.slot,
            self.dest,
            self.magic.map_or_else(|| "unreadable".to_owned(), |m| format!("{m:#x}")),
            self.root.map_or_else(|| "unreadable".to_owned(), |r| format!("{r:#x}")),
            self.registry_rid,
            self.header_rid,
            self.header_va,
            self.heap_entry.map_or_else(|| "none".to_owned(), |e| format!("{e:#x}")),
            self.verdict()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HIGH: u64 = 0x0000_00ab_cdef_1240;

    fn as_desc() -> [u32; 10] {
        let mut d = [0u32; 10];
        d[1] = AS_DIMENSION;
        d[2] = 0x1688;
        (d[4], d[5]) = (HIGH as u32, (HIGH >> 32) as u32);
        d
    }

    fn placed(desc10: [u32; 10], address: u64) -> View {
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&desc10);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        let mut resource = [0u32; 14];
        resource[0] = 1;
        View::Placed(false, resource, desc)
    }

    #[test]
    fn parse_takes_0_census_1_and_refuses_the_rest() {
        for v in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert_eq!(Mode::parse(v), Ok(Mode::Off), "{v:?}");
        }
        assert_eq!(Mode::parse(Some("census")), Ok(Mode::Census));
        assert_eq!(Mode::parse(Some("1")), Ok(Mode::On));
        assert_eq!(Mode::parse(Some("on")), Err("on".to_owned()));
    }

    #[test]
    fn off_and_census_keep_the_buffer_address() {
        let views = [View::Shader(0, Some(as_desc())), placed(as_desc(), 0x5000)];
        for view in &views {
            for mode in [Mode::Off, Mode::Census] {
                assert_eq!(view_address(Some(view), mode, |_| None), 0);
                assert_eq!(view_address(Some(view), mode, |_| Some(0x7000)), 0x7000);
            }
        }
        assert_eq!(view_address(None, Mode::On, |_| Some(1)), 0);
    }

    #[test]
    fn on_reads_the_whole_location_of_a_structure() {
        let views = [View::Shader(0, Some(as_desc())), placed(as_desc(), 0x5000)];
        for view in &views {
            assert_eq!(view_address(Some(view), Mode::On, |_| None), HIGH);
            assert_eq!(view_address(Some(view), Mode::On, |_| Some(0x5000)), HIGH);
        }
        const { assert!(HIGH >> 32 != 0) };
    }

    #[test]
    fn on_leaves_other_views_alone() {
        let mut buffer = as_desc();
        buffer[1] = 1;
        let mut texture = as_desc();
        texture[1] = 4;
        let mut null_as = as_desc();
        (null_as[4], null_as[5]) = (0, 0);
        let mut unordered = placed(as_desc(), 0x5000);
        if let View::Placed(u, ..) = &mut unordered {
            *u = true;
        }
        let views = [
            View::Shader(0x1000, Some(buffer)),
            View::Shader(0x1000, Some(texture)),
            View::Shader(0x1000, None),
            View::Shader(0, Some(null_as)),
            placed(buffer, 0x5000),
            placed(texture, 0x5000),
            unordered,
            View::Unordered(0x1000, 0, Some(as_desc())),
            View::Constant(HIGH, 256),
        ];
        for view in &views {
            for found in [None, Some(0x9000)] {
                assert_eq!(view_address(Some(view), Mode::On, |_| found), found.unwrap_or(0), "{view:?}");
            }
        }
    }

    /// Stub reads: every view a buffer at 0x7000 of stride 16, kind 0x8000_0000.
    fn entry(view: Option<&View>, mode: Mode) -> (u64, u32) {
        let reads = EntryReads { address: |_: &View| Some(0x7000), stride: |_: &View| Some(16), kind: |_: &View| 1 << 31 };
        table_entry(view, mode, reads)
    }

    #[test]
    fn table_entry_off_and_census_keep_the_null_texture_of_a_structure() {
        use victory_shader::emit::VIEW_NULL_TEXTURE;
        for mode in [Mode::Off, Mode::Census] {
            assert_eq!(entry(Some(&View::Shader(0, Some(as_desc()))), mode), (0, VIEW_NULL_TEXTURE | 1 << 31));
            assert_eq!(entry(Some(&placed(as_desc(), 0x5000)), mode), (0x7000, 16 | 1 << 31));
        }
    }

    #[test]
    fn table_entry_on_gives_a_structure_its_location_and_a_buffer_word() {
        for view in [View::Shader(0, Some(as_desc())), placed(as_desc(), 0x5000)] {
            assert_eq!(entry(Some(&view), Mode::On), (HIGH, 16 | 1 << 31), "{view:?}");
            assert!(is_structure(&view));
        }
        let reads = EntryReads { address: |_: &View| None, stride: |_: &View| None, kind: |_: &View| 0 };
        assert_eq!(table_entry(Some(&View::Shader(0, Some(as_desc()))), Mode::On, reads), (HIGH, 0));
    }

    #[test]
    fn table_entry_leaves_other_views_alone_in_every_mode() {
        use victory_shader::emit::VIEW_NULL_TEXTURE;
        let mut buffer = as_desc();
        buffer[1] = 1;
        let mut texture = as_desc();
        texture[1] = 4;
        let mut null_as = as_desc();
        (null_as[4], null_as[5]) = (0, 0);
        let null = (0, VIEW_NULL_TEXTURE | 1 << 31);
        let found = (0x7000, 16 | 1 << 31);
        let cases = [
            (View::Shader(0x1000, Some(buffer)), found),
            (View::Shader(0, Some(buffer)), found),
            (View::Shader(0x1000, Some(texture)), found),
            (View::Shader(0, Some(texture)), null),
            (View::Shader(0, None), null),
            (View::Shader(0, Some(null_as)), null),
            (View::Unordered(0, 0, Some(as_desc())), null),
            (View::Unordered(0x1000, 0, Some(as_desc())), found),
            (placed(buffer, 0x5000), found),
            (placed(null_as, 0x5000), found),
            (View::Constant(HIGH, 256), found),
        ];
        for mode in [Mode::Off, Mode::Census, Mode::On] {
            assert_eq!(entry(None, mode), (0, 0));
            for (view, want) in &cases {
                assert_eq!(entry(Some(view), mode), *want, "{mode:?} {view:?}");
            }
        }
        assert!(is_structure(&View::Shader(0, Some(null_as))));
        assert!(!is_structure(&View::Shader(0, Some(buffer))));
        assert!(!is_structure(&View::Unordered(0, 0, Some(as_desc()))));
    }

    #[test]
    fn census_keys_heap_slots_by_location_beside_table_places() {
        let mut census = Census::default();
        assert!(census.first(HEAP_PATH, 0, HIGH));
        assert!(!census.first(HEAP_PATH, 0, HIGH));
        assert!(census.first(HEAP_PATH, 0, 0));
        assert!(census.first("aa", 0, HIGH));
    }

    #[test]
    fn tlas_census_runs_every_60_frames() {
        assert!(tlas_census_due(u64::MAX, 0));
        assert!(!tlas_census_due(10, 69));
        assert!(tlas_census_due(10, 70));
        assert!(!tlas_census_due(u64::MAX - 1, 5));
    }

    #[test]
    fn tlas_row_names_what_disagrees() {
        let stub = crate::rt::Stub { slot: 2, resource_id: 0xa1, generation: 3, instances: 4, elements: 0 };
        let good = TlasRow {
            slot: 2,
            dest: 0x1_0000,
            magic: Some(crate::rt::MAGIC),
            stub: Some(stub),
            registry_rid: 0xa1,
            header_rid: 0xa1,
            header_va: 0x8000_0040,
            heap_entry: Some(0x8000_0040),
            root: Some(crate::rt::ROOT_POINTER),
            state: Some(AsState { built: true, elements: 4, generation: 3, stub_visible: true, stub_lost: false }),
        };
        assert_eq!(good.verdict(), "ok");
        assert_eq!(
            good.line(120, 0x55, Some(7)),
            "frame=120 heap=0x55 rt_base=7 slot=2 dest=0x10000 magic=0x31545256 stub_slot=2 stub_rid=0xa1 generation=3 instances=4 root=0x25 built=true elements=4 reg_generation=3 stub_visible=true stub_lost=false registry_rid=0xa1 header_rid=0xa1 header_va=0x80000040 heap_entry=0x80000040 verdict=ok"
        );
        let state = good.state.unwrap();
        let unbuilt = TlasRow {
            dest: 0x1_0040,
            root: Some(0),
            state: Some(AsState { built: false, elements: 0, generation: 4, stub_lost: true, ..state }),
            ..good
        };
        assert_eq!(unbuilt.verdict(), "unaligned,root,unbuilt,empty,stub_lost,generation");
        let unknown = TlasRow { root: None, state: None, ..good };
        assert_eq!(unknown.verdict(), "root,unregistered");
        assert!(unknown.line(0, 0, None).contains("root=unreadable registry=none"));
        let bad = TlasRow { magic: Some(0), stub: None, header_rid: 0xb2, heap_entry: Some(0), ..good };
        assert_eq!(bad.verdict(), "magic,stub,header_rid,heap_entry");
        let moved = TlasRow { stub: Some(crate::rt::Stub { slot: 3, resource_id: 0xb2, ..stub }), heap_entry: None, ..good };
        assert_eq!(moved.verdict(), "stub_slot,stub_rid,heap_entry");
        assert!(moved.line(0, 0, None).contains("rt_base=none") && moved.line(0, 0, None).contains("heap_entry=none"));
    }

    #[test]
    fn describe_names_what_the_table_holds() {
        assert_eq!(describe(None), "missing");
        assert_eq!(
            describe(Some(&View::Shader(0, Some(as_desc())))),
            "shader resource=0x0 empty=true desc0=0x0 dimension=11 location=0xabcdef1240"
        );
        assert_eq!(describe(Some(&View::Shader(0x10, None))), "shader resource=0x10 empty=false desc=none");
        assert_eq!(
            describe(Some(&placed(as_desc(), 0x5000))),
            "placed unordered=false resource0=1 desc0=0x0 dimension=11 location=0xabcdef1240 address=0x5000"
        );
        assert_eq!(describe(Some(&View::Constant(0, 0))), "constant");
    }

    #[test]
    fn census_logs_each_place_once_up_to_the_cap() {
        let mut census = Census::default();
        assert!(census.first("aa", 1, 8));
        assert!(!census.first("aa", 1, 8));
        assert!(census.first("aa", 1, 9));
        assert!(census.first("bb", 1, 8));
        for dword in 100..100 + CENSUS_LINES as u64 {
            census.first("cc", 2, dword);
        }
        assert_eq!(census.seen.len(), CENSUS_LINES);
        assert!(!census.first("dd", 3, 0));
    }
}
