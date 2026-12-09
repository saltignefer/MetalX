//! `VICTORY_METAL_TBDR_PLANE_CENSUS=1` (off by default; only counts): the
//! attachment planes draw passes load or store although no draw of the pass
//! writes them (Resy's `gpu-render-tbdr-design.md`, §2 Step 0, the bound on
//! trimming unwritten color planes). A plane is written when a draw of the
//! pass has a pixel shader and a nonzero write mask on its color slot, or
//! writes depth or stencil. One `[vm-tbdr-plane]` line per present:
//! `unwritten_load_mb` and `unwritten_store_mb` since the last one, then
//! their split into classes ([`Census`]): unwritten color (A), read-only
//! depth/stencil (B) and folded-clear stores (C).
//!
//! Off, nothing here runs: the pass reads the switch once, before it looks
//! at a plane.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlaneKind {
    Color,
    Depth,
    Stencil,
}

/// One attachment plane of a draw pass, as the pass encodes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plane {
    pub(crate) kind: PlaneKind,
    /// Modelled bytes of one load or store (raster extent × samples × bytes per sample).
    pub(crate) bytes: u64,
    pub(crate) load: bool,
    /// The pass clears it (load action `Clear`).
    pub(crate) cleared: bool,
    pub(crate) store: bool,
    /// A draw of the pass writes it.
    pub(crate) written: bool,
}

/// Bytes of the planes no draw of a pass writes. `load` and `store` are the
/// totals; the classes split them without overlap: `load` = `color_load` +
/// `ds_load`, `store` = `color_store` + `ds_store` + `cleared_store`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Census {
    pub(crate) load: u64,
    pub(crate) store: u64,
    /// Class A: color planes the pass loads or stores but does not clear.
    pub(crate) color_load: u64,
    pub(crate) color_store: u64,
    /// Class B: depth or stencil planes the draws only test.
    pub(crate) ds_load: u64,
    pub(crate) ds_store: u64,
    /// Class C: stores of cleared planes, which keep the clear.
    pub(crate) cleared_store: u64,
}

impl Census {
    fn fields(&self) -> [u64; 7] {
        [self.load, self.store, self.color_load, self.color_store, self.ds_load, self.ds_store, self.cleared_store]
    }

    fn from_fields([load, store, color_load, color_store, ds_load, ds_store, cleared_store]: [u64; 7]) -> Self {
        Self { load, store, color_load, color_store, ds_load, ds_store, cleared_store }
    }
}

pub(crate) fn unwritten(planes: &[Plane]) -> Census {
    let mut census = Census::default();
    for plane in planes.iter().filter(|plane| !plane.written) {
        let load = if plane.load { plane.bytes } else { 0 };
        let store = if plane.store { plane.bytes } else { 0 };
        census.load += load;
        census.store += store;
        // A cleared plane loads nothing (`Clear` is not `Load`).
        match plane.kind {
            _ if plane.cleared => census.cleared_store += store,
            PlaneKind::Color => (census.color_load, census.color_store) = (census.color_load + load, census.color_store + store),
            PlaneKind::Depth | PlaneKind::Stencil => (census.ds_load, census.ds_store) = (census.ds_load + load, census.ds_store + store),
        }
    }
    census
}

fn parse(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// Whether the census is on.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(victory_flags::flag_var!("VICTORY_METAL_TBDR_PLANE_CENSUS").as_deref());
        if on {
            tracing::info!("[vm-tbdr-plane] census on: draw-pass loads and stores of planes no draw writes (VICTORY_METAL_TBDR_PLANE_CENSUS)");
        }
        on
    })
}

/// [`Census::fields`] summed since the last present.
static BYTES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static PASSES: AtomicU64 = AtomicU64::new(0);

/// Counts one draw pass's planes.
pub(crate) fn note_pass(planes: &[Plane]) {
    for (sum, bytes) in BYTES.iter().zip(unwritten(planes).fields()) {
        sum.fetch_add(bytes, Ordering::Relaxed);
    }
    PASSES.fetch_add(1, Ordering::Relaxed);
}

fn mb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// The `[vm-tbdr-plane]` line. Fields only append: run tables read it by key
/// (`scripts/macos/analyze-run.py` matches the prefix up to `unwritten_store_mb`).
pub(crate) fn line(frame: u64, census: &Census, passes: u64) -> String {
    format!(
        "[vm-tbdr-plane] frame={frame} unwritten_load_mb={:.1} unwritten_store_mb={:.1} passes={passes} \
         unwritten_color_load_mb={:.1} unwritten_color_store_mb={:.1} readonly_ds_load_mb={:.1} readonly_ds_store_mb={:.1} \
         cleared_unwritten_store_mb={:.1}",
        mb(census.load), mb(census.store), mb(census.color_load), mb(census.color_store),
        mb(census.ds_load), mb(census.ds_store), mb(census.cleared_store),
    )
}

/// After a present: the lines of the passes counted since the last one.
pub(crate) fn log_present(frame: u64) {
    // VICTORY_METAL_TBDR_TRIM_COLOR: its own line whenever it is on.
    super::metal_tbdr_trim_color::log_present(frame);
    if !enabled() {
        return;
    }
    let passes = PASSES.swap(0, Ordering::Relaxed);
    let census = Census::from_fields(BYTES.each_ref().map(|sum| sum.swap(0, Ordering::Relaxed)));
    if passes != 0 {
        tracing::info!("{}", line(frame, &census, passes));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    fn plane(bytes: u64, load: bool, store: bool, written: bool) -> Plane {
        Plane { kind: PlaneKind::Color, bytes, load, cleared: false, store, written }
    }

    fn of(kind: PlaneKind, bytes: u64, load: bool, cleared: bool, store: bool) -> Plane {
        Plane { kind, bytes, load, cleared, store, written: false }
    }

    #[test]
    fn only_planes_no_draw_writes_count() {
        // A G-buffer pass whose one draw writes slot 0 and depth: the other planes it
        // loads and stores are the census; a cleared (not loaded) plane loads nothing.
        let planes = [
            plane(8 * MB, true, true, true),
            plane(6 * MB, true, true, false),
            plane(6 * MB, false, true, false),
            plane(3 * MB, true, false, false),
            plane(12 * MB, true, true, true),
        ];
        let census = unwritten(&planes);
        assert_eq!((census.load, census.store), (9 * MB, 12 * MB));
        assert_eq!(unwritten(&[plane(MB, true, true, true)]), Census::default());
        assert_eq!(unwritten(&[]), Census::default());
    }

    #[test]
    fn unwritten_planes_split_into_classes() {
        use PlaneKind::{Color, Depth, Stencil};
        // A: an unwritten color plane loaded and stored, one only stored.
        // B: depth and stencil the draws only test (load and store).
        // C: a cleared color plane and a cleared depth plane no draw writes.
        // Written planes of every kind stay out of the census.
        let planes = [
            of(Color, 6 * MB, true, false, true),
            of(Color, 2 * MB, false, false, true),
            of(Depth, 12 * MB, true, false, true),
            of(Stencil, 3 * MB, true, false, false),
            of(Color, 5 * MB, false, true, true),
            of(Depth, 7 * MB, false, true, true),
            Plane { written: true, ..of(Color, 100 * MB, true, false, true) },
            Plane { written: true, ..of(Depth, 100 * MB, true, true, true) },
        ];
        let census = unwritten(&planes);
        // The old totals: every unwritten load and store, whatever its class.
        assert_eq!((census.load, census.store), (21 * MB, 32 * MB));
        assert_eq!(census, Census {
            load: 21 * MB,
            store: 32 * MB,
            color_load: 6 * MB,
            color_store: 8 * MB,
            ds_load: 15 * MB,
            ds_store: 12 * MB,
            cleared_store: 12 * MB,
        });
        assert_eq!(census.load, census.color_load + census.ds_load);
        assert_eq!(census.store, census.color_store + census.ds_store + census.cleared_store);
        assert_eq!(Census::from_fields(census.fields()), census);
    }

    #[test]
    fn the_line_reads_by_key() {
        let census = Census {
            load: 9 * MB,
            store: 12 * MB + MB / 2,
            color_load: 4 * MB,
            color_store: 3 * MB,
            ds_load: 5 * MB,
            ds_store: 7 * MB,
            cleared_store: 2 * MB + MB / 2,
        };
        let line = line(42, &census, 3);
        // The old prefix stays as it was: older parsers read it unchanged.
        assert!(line.starts_with("[vm-tbdr-plane] frame=42 unwritten_load_mb=9.0 unwritten_store_mb=12.5 passes=3 "));
        assert_eq!(line, "[vm-tbdr-plane] frame=42 unwritten_load_mb=9.0 unwritten_store_mb=12.5 passes=3 \
            unwritten_color_load_mb=4.0 unwritten_color_store_mb=3.0 readonly_ds_load_mb=5.0 readonly_ds_store_mb=7.0 \
            cleared_unwritten_store_mb=2.5");
    }

    #[test]
    fn the_switch_is_one() {
        assert!(parse(Some("1")) && parse(Some(" 1 ")));
        assert!(!parse(None) && !parse(Some("0")) && !parse(Some("on")) && !parse(Some("")));
    }
}
