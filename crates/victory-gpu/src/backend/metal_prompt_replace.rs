//! E8 Stage 5b: Procedural vector button-prompt replacement + glyph census.
//!
//! Controlled by runtime-only switches (all default Off):
//! - `VICTORY_INPUT_PROMPTS_CENSUS=1`: logs one deduplicated line per newly
//!   encountered Plane 1 `(disc, ring, glyph)` UI prompt triple.
//! - `VICTORY_INPUT_PROMPTS_MAP=<path>`: external mapping file (strictly outside
//!   the repository, validated via [`super::out_policy::ensure_outside_repo`]
//!   before opening) mapping 64-bit glyph fingerprints to logical buttons.
//! - Active prompt family is read lock-free via `victory_core::input_prompt::active_prompt_family()`.
//!
//! Zero-overhead default Off: when `VICTORY_INPUT_PROMPTS_CENSUS` is off and
//! `active_prompt_family()` is `None` or `Some(Xbox)`, [`active`] performs only
//! relaxed atomic loads and returns `false` with zero allocations, zero guest
//! memory reads, and zero draw modifications.
//!
//! Asset policy (`docs/asset-policy.md`): ZERO game fingerprints, ZERO game
//! shader hashes, and ZERO game binary/font data exist anywhere in this module.

pub(crate) mod meshes;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read as _;
use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

use meshes::{DEFAULT_FRINGE_WIDTH, DEFAULT_GLYPH_EXTENT, GlyphStyle, build_prompt_mesh};

use super::metal_render_map::{InputElement, d3d12_input_class};
use super::metal_ui_draw_dump::{PlaneIdentity, TargetInfo};

pub(crate) const D3D_TOPOLOGY_TRIANGLELIST: u32 = 4;
pub(crate) const DXGI_FORMAT_R16_UINT: u32 = 57;
pub(crate) const UI_VERTEX_STRIDE: u32 = 16;
pub(crate) const SHAPE_ENTRY_BYTES: usize = 64;
pub(crate) const MAX_CBV_READ_BYTES: usize = 256 * SHAPE_ENTRY_BYTES;
pub(crate) const MAX_MAP_FILE_BYTES: u64 = 1024 * 1024;
pub(crate) const CENTER_TOLERANCE_PX: f32 = 1.0;
const MAX_CENSUS_ENTRIES: usize = 4096;

const DXGI_FORMAT_R32G32_FLOAT: i32 = 16;
const APPEND_ALIGNED_ELEMENT: u32 = 0xffff_ffff;

const CENSUS_UNREAD: u8 = 0;
const CENSUS_OFF: u8 = 1;
const CENSUS_ON: u8 = 2;

static CENSUS_STATE: AtomicU8 = AtomicU8::new(CENSUS_UNREAD);
static PROMPT_MAP: OnceLock<PromptMap> = OnceLock::new();
static CENSUS_SEEN: OnceLock<Mutex<HashSet<u64>>> = OnceLock::new();
static KNOWN_PLANE1: OnceLock<Mutex<Vec<PlaneIdentity>>> = OnceLock::new();

/// Input device family mirrored for cross-platform host testing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PromptFamily {
    Xbox,
    PlayStation,
    KeyboardMouse,
}

/// Logical gamepad button mapped from a 64-bit glyph fingerprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum LogicalButton {
    A,
    B,
    X,
    Y,
    Lb,
    Rb,
    Lt,
    Rt,
    Ls,
    Rs,
    View,
    Menu,
    DPadUp,
    DPadDown,
    DPadLeft,
    DPadRight,
}

impl LogicalButton {
    #[cfg(test)]
    pub(crate) const ALL: [Self; 16] = [
        Self::A,
        Self::B,
        Self::X,
        Self::Y,
        Self::Lb,
        Self::Rb,
        Self::Lt,
        Self::Rt,
        Self::Ls,
        Self::Rs,
        Self::View,
        Self::Menu,
        Self::DPadUp,
        Self::DPadDown,
        Self::DPadLeft,
        Self::DPadRight,
    ];

    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "a" => Some(Self::A),
            "b" => Some(Self::B),
            "x" => Some(Self::X),
            "y" => Some(Self::Y),
            "lb" => Some(Self::Lb),
            "rb" => Some(Self::Rb),
            "lt" => Some(Self::Lt),
            "rt" => Some(Self::Rt),
            "ls" => Some(Self::Ls),
            "rs" => Some(Self::Rs),
            "view" => Some(Self::View),
            "menu" => Some(Self::Menu),
            "dpadup" | "dpad_up" => Some(Self::DPadUp),
            "dpaddown" | "dpad_down" => Some(Self::DPadDown),
            "dpadleft" | "dpad_left" => Some(Self::DPadLeft),
            "dpadright" | "dpad_right" => Some(Self::DPadRight),
            _ => None,
        }
    }

    pub(crate) const fn short_name(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::X => "X",
            Self::Y => "Y",
            Self::Lb => "LB",
            Self::Rb => "RB",
            Self::Lt => "LT",
            Self::Rt => "RT",
            Self::Ls => "LS",
            Self::Rs => "RS",
            Self::View => "VIEW",
            Self::Menu => "MENU",
            Self::DPadUp => "UP",
            Self::DPadDown => "DN",
            Self::DPadLeft => "LT",
            Self::DPadRight => "RT",
        }
    }
}

/// 16-byte UI vector vertex: `COLOR0` (4B), `COLOR1` (4B), `POSITION` (`float2`, 8B).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct UiVertex {
    pub(crate) color0: [u8; 4],
    pub(crate) color1: [u8; 4],
    pub(crate) x: f32,
    pub(crate) y: f32,
}

impl UiVertex {
    #[inline]
    pub(crate) fn from_le_bytes(chunk: &[u8]) -> Option<Self> {
        if chunk.len() < 16 {
            return None;
        }
        Some(Self {
            color0: [chunk[0], chunk[1], chunk[2], chunk[3]],
            color1: [chunk[4], chunk[5], chunk[6], chunk[7]],
            x: f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
            y: f32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]),
        })
    }

    #[inline]
    pub(crate) fn to_le_bytes(self) -> [u8; 16] {
        let xb = self.x.to_le_bytes();
        let yb = self.y.to_le_bytes();
        [
            self.color0[0],
            self.color0[1],
            self.color0[2],
            self.color0[3],
            self.color1[0],
            self.color1[1],
            self.color1[2],
            self.color1[3],
            xb[0],
            xb[1],
            xb[2],
            xb[3],
            yb[0],
            yb[1],
            yb[2],
            yb[3],
        ]
    }

    #[inline]
    pub(crate) fn entry_idx(self) -> u8 {
        self.color1[2]
    }

    #[inline]
    pub(crate) fn is_inner(self) -> bool {
        self.color1[3] != 0
    }
}

/// Screen viewport rectangle `(x, y, width, height)` in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ViewportRect {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) width: f32,
    pub(crate) height: f32,
}

impl ViewportRect {
    /// Convert NDC `(dx, dy)` in `[-1, 1]` to top-left pixel coordinates.
    #[inline]
    pub(crate) fn ndc_to_px(self, dx: f32, dy: f32) -> (f32, f32) {
        let cx = self.x + (dx * 0.5 + 0.5) * self.width;
        let cy = self.y + (0.5 - dy * 0.5) * self.height;
        (cx, cy)
    }
}

/// One entry from the external `VICTORY_INPUT_PROMPTS_MAP` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PromptMapEntry {
    pub(crate) button: LogicalButton,
    pub(crate) kbm_label: Option<String>,
}

/// Loaded external fingerprint-to-button mapping table.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PromptMap {
    entries: HashMap<u64, PromptMapEntry>,
}

impl PromptMap {
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn get(&self, fp: u64) -> Option<&PromptMapEntry> {
        self.entries.get(&fp)
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

/// A recognized `(disc, ring, glyph)` UI prompt triple inside a vector UI draw.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RecognizedTriple {
    pub(crate) disc_entry: u8,
    pub(crate) ring_entry: u8,
    pub(crate) glyph_entry: u8,
    pub(crate) fingerprint: u64,
    pub(crate) glyph_tris: usize,
    pub(crate) glyph_verts: usize,
    pub(crate) cx_px: f32,
    pub(crate) cy_px: f32,
    pub(crate) glyph_style: GlyphStyle,
}

/// Replacement vertex/index slices for a single Metal draw (never mutating guest memory).
#[derive(Clone, Debug)]
pub(crate) struct PromptDrawOverride {
    pub(crate) vertex_slot: u32,
    pub(crate) vertices_bytes: Vec<u8>,
    pub(crate) indices: Vec<u32>,
}

#[cold]
#[inline(never)]
fn init_census_state() -> bool {
    let raw = victory_flags::flag_var!("VICTORY_INPUT_PROMPTS_CENSUS");
    let on = raw.as_deref().is_some_and(|v| {
        let t = v.trim();
        t == "1" || t.eq_ignore_ascii_case("on") || t.eq_ignore_ascii_case("true")
    });
    let state = if on { CENSUS_ON } else { CENSUS_OFF };
    let _ = CENSUS_STATE.compare_exchange(CENSUS_UNREAD, state, Ordering::Relaxed, Ordering::Relaxed);
    on
}

/// Fast-path check for `VICTORY_INPUT_PROMPTS_CENSUS` (single `Relaxed` atomic load).
#[inline]
pub(crate) fn census_active() -> bool {
    match CENSUS_STATE.load(Ordering::Relaxed) {
        CENSUS_OFF => false,
        CENSUS_ON => true,
        _ => init_census_state(),
    }
}

/// Lock-free read of the current active prompt family.
#[inline]
pub(crate) fn active_prompt_family() -> Option<PromptFamily> {
    #[cfg(windows)]
    {
        victory_core::input_prompt::active_prompt_family().map(|f| match f {
            victory_core::InputFamily::Xbox => PromptFamily::Xbox,
            victory_core::InputFamily::PlayStation => PromptFamily::PlayStation,
            victory_core::InputFamily::KeyboardMouse => PromptFamily::KeyboardMouse,
        })
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Returns `Some(family)` only when replacement is active (`PlayStation` or `KeyboardMouse`).
#[inline]
pub(crate) fn replacement_family() -> Option<PromptFamily> {
    match active_prompt_family() {
        Some(f @ (PromptFamily::PlayStation | PromptFamily::KeyboardMouse)) => Some(f),
        _ => None,
    }
}

/// Hot-path gate for `draw.rs`: single relaxed atomic load for census + single
/// lock-free atomic load for active prompt family. Returns `false` when census is
/// off AND active family is `None` or `Some(Xbox)` with zero allocations or reads.
/// Without census, an empty or missing map also returns `false`: nothing could be
/// replaced, so no guest memory is read.
#[inline]
pub(crate) fn active() -> bool {
    census_active() || (replacement_family().is_some() && !prompt_map().is_empty())
}

/// Gate for `PresentX` Plane 1 tracking: true whenever census OR any `VICTORY_INPUT_PROMPTS`
/// mode (including `auto` currently on `Xbox`) is active, so switching mid-session to
/// `PlayStation` or `KeyboardMouse` already knows Plane 1's identity.
#[inline]
pub(crate) fn tracking_plane1() -> bool {
    census_active() || active_prompt_family().is_some()
}

/// Record Plane 1's identity from `PresentX`.
pub(crate) fn on_present(plane1: Option<PlaneIdentity>) {
    let Some(p1) = plane1 else {
        return;
    };
    let lock = KNOWN_PLANE1.get_or_init(|| Mutex::new(Vec::new()));
    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    if !guard
        .iter()
        .any(|existing| existing.resource_key == p1.resource_key && existing.guest_address == p1.guest_address)
    {
        if guard.len() >= 16 {
            guard.remove(0);
        }
        guard.push(p1);
    }
}

/// Check whether `targets` matches a known Plane 1 identity (or allows any color
/// target before the first `PresentX` has observed Plane 1).
pub(crate) fn is_plane1_candidate(targets: &[TargetInfo]) -> bool {
    if targets.is_empty() {
        return false;
    }
    let Some(lock) = KNOWN_PLANE1.get() else {
        return true;
    };
    let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_empty() {
        return true;
    }
    targets.iter().any(|t| {
        guard
            .iter()
            .any(|p| p.matches_target(t) || p.matches_shape(t))
    })
}

/// Lazily load and cache the external `VICTORY_INPUT_PROMPTS_MAP` table.
pub(crate) fn prompt_map() -> &'static PromptMap {
    PROMPT_MAP.get_or_init(|| {
        let Some(raw_path) = victory_flags::flag_var!("VICTORY_INPUT_PROMPTS_MAP") else {
            return PromptMap::default();
        };
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            return PromptMap::default();
        }
        match load_prompt_map(Path::new(trimmed)) {
            Ok(map) => {
                tracing::info!(
                    entries = map.len(),
                    path = trimmed,
                    "[vm-prompt-replace] loaded external prompt fingerprint map"
                );
                map
            }
            Err(err) => {
                tracing::warn!(
                    path = trimmed,
                    %err,
                    "[vm-prompt-replace] disabled prompt replacement map"
                );
                PromptMap::default()
            }
        }
    })
}

/// Validate `path` with `out_policy::ensure_outside_repo` BEFORE opening, enforce
/// `<= 1 MiB`, and parse `<16-hex-fp> <button_name> [kbm_label]` lines.
pub(crate) fn load_prompt_map(path: &Path) -> Result<PromptMap, String> {
    super::out_policy::ensure_outside_repo(path)
        .map_err(|e| format!("VICTORY_INPUT_PROMPTS_MAP: {e}"))?;

    let file =
        File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
    if meta.len() > MAX_MAP_FILE_BYTES {
        return Err(format!(
            "prompt map {} exceeds {} byte limit ({} bytes)",
            path.display(),
            MAX_MAP_FILE_BYTES,
            meta.len()
        ));
    }

    let mut buf = String::new();
    file.take(MAX_MAP_FILE_BYTES + 1)
        .read_to_string(&mut buf)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if buf.len() as u64 > MAX_MAP_FILE_BYTES {
        return Err(format!(
            "prompt map {} exceeds {} byte limit",
            path.display(),
            MAX_MAP_FILE_BYTES
        ));
    }

    Ok(parse_prompt_map_str(&buf))
}

/// Parse external prompt map text: `<16-hex-fp> <button_name> [optional_kbm_label]`.
pub(crate) fn parse_prompt_map_str(content: &str) -> PromptMap {
    let mut entries = HashMap::new();
    for (line_idx, raw_line) in content.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(fp_tok) = parts.next() else {
            continue;
        };
        let Some(btn_tok) = parts.next() else {
            tracing::warn!(
                line = line_idx + 1,
                "[vm-prompt-replace] ignoring incomplete map line"
            );
            continue;
        };
        let fp_hex = fp_tok
            .strip_prefix("0x")
            .or_else(|| fp_tok.strip_prefix("0X"))
            .unwrap_or(fp_tok);
        if fp_hex.len() != 16 {
            tracing::warn!(
                line = line_idx + 1,
                token = fp_tok,
                "[vm-prompt-replace] ignoring map line with non-16-hex fingerprint"
            );
            continue;
        }
        let Ok(fp) = u64::from_str_radix(fp_hex, 16) else {
            tracing::warn!(
                line = line_idx + 1,
                token = fp_tok,
                "[vm-prompt-replace] ignoring map line with invalid hex fingerprint"
            );
            continue;
        };
        let Some(button) = LogicalButton::parse(btn_tok) else {
            tracing::warn!(
                line = line_idx + 1,
                button = btn_tok,
                "[vm-prompt-replace] ignoring map line with unknown button name"
            );
            continue;
        };
        let kbm_label = parts.next().and_then(|tok| {
            let clean: String = tok
                .chars()
                .filter(char::is_ascii_graphic)
                .take(6)
                .map(|c| c.to_ascii_uppercase())
                .collect();
            (!clean.is_empty()).then_some(clean)
        });
        entries.insert(fp, PromptMapEntry { button, kbm_label });
    }
    PromptMap { entries }
}

/// Emit deduplicated `[vm-prompt-census]` log lines for newly seen triples.
pub(crate) fn record_census(triples: &[RecognizedTriple]) {
    if triples.is_empty() {
        return;
    }
    let lock = CENSUS_SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    let mut seen = lock.lock().unwrap_or_else(|e| e.into_inner());
    for t in triples {
        if seen.len() >= MAX_CENSUS_ENTRIES {
            break;
        }
        if seen.insert(t.fingerprint) {
            tracing::info!("{}", format_census_line(t));
        }
    }
}

/// Pure helper that returns the exact formatted census line for a triple.
pub(crate) fn format_census_line(t: &RecognizedTriple) -> String {
    format!(
        "[vm-prompt-census] fp={:016x} tris={} verts={} cx_px={:.1} cy_px={:.1} entry={}",
        t.fingerprint, t.glyph_tris, t.glyph_verts, t.cx_px, t.cy_px, t.glyph_entry
    )
}

/// Identify the per-vertex input slot that matches the 16-byte UI vector layout:
/// `COLOR0` (4B at offset 0), `COLOR1` (4B at offset 4), `POSITION` (`R32G32_FLOAT`, 8B at offset 8).
pub(crate) fn find_ui_vector_vertex_slot(
    inputs: &[InputElement],
    slot_strides: &[u32],
) -> Option<u32> {
    let mut slot_offsets = [0u32; 24];
    let mut has_color0 = [false; 24];
    let mut has_color1 = [false; 24];
    let mut has_pos = [false; 24];

    for elem in inputs {
        let slot = elem.input_slot as usize;
        if slot >= 24 || elem.slot_class != d3d12_input_class::PER_VERTEX_DATA {
            continue;
        }
        let elem_size = dxgi_element_bytes(elem.format);
        let offset = if elem.aligned_byte_offset == APPEND_ALIGNED_ELEMENT {
            slot_offsets[slot]
        } else {
            elem.aligned_byte_offset
        };
        slot_offsets[slot] = offset.saturating_add(elem_size);

        if elem.semantic_name.eq_ignore_ascii_case("COLOR") && elem.semantic_index == 0 {
            if offset == 0 && elem_size == 4 {
                has_color0[slot] = true;
            }
        } else if elem.semantic_name.eq_ignore_ascii_case("COLOR") && elem.semantic_index == 1 {
            if offset == 4 && elem_size == 4 {
                has_color1[slot] = true;
            }
        } else if elem.semantic_name.eq_ignore_ascii_case("POSITION")
            && elem.semantic_index == 0
            && offset == 8
            && elem.format == DXGI_FORMAT_R32G32_FLOAT
        {
            has_pos[slot] = true;
        }
    }

    for slot in 0..24 {
        if has_color0[slot]
            && has_color1[slot]
            && has_pos[slot]
            && slot_strides.get(slot).copied().unwrap_or(0) == UI_VERTEX_STRIDE
        {
            return Some(slot as u32);
        }
    }
    None
}

fn dxgi_element_bytes(dxgi_format: i32) -> u32 {
    match dxgi_format {
        // R32G32B32A32_*
        1..=4 => 16,
        // R32G32B32_*
        5..=8 => 12,
        // R16G16B16A16_* / R32G32_*
        9..=18 => 8,
        // R10G10B10A2_* / R11G11B10_* / R8G8B8A8_* / R16G16_* / R32_* / B8G8R8A8_*
        23..=43 | 87..=91 => 4,
        // R8G8_* / R16_*
        48..=59 => 2,
        // R8_*
        60..=65 => 1,
        _ => 4,
    }
}

/// Transform rows `(ax, dx, ay, dy)` extracted from a 64-byte vertex `b0` shape-table entry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CbvEntryTransform {
    pub(crate) ax: f32,
    pub(crate) dx: f32,
    pub(crate) ay: f32,
    pub(crate) dy: f32,
}

/// Extract the transform rows `(ax, dx, ay, dy)` of `entry_idx` from vertex `b0` CBV.
/// Each entry is 64 bytes: color mul (16B), color add (16B), X row `(ax, bx, 0, dx)` (16B),
/// Y row `(cx, ay, 0, dy)` (16B) in NDC `-1..1`.
pub(crate) fn cbv_entry_transform(cbv: &[u8], entry_idx: u8) -> Option<CbvEntryTransform> {
    let base = usize::from(entry_idx) * SHAPE_ENTRY_BYTES;
    if cbv.len() < base + SHAPE_ENTRY_BYTES {
        return None;
    }
    let read_f32 = |float_idx: usize| -> f32 {
        let off = base + float_idx * 4;
        f32::from_le_bytes([cbv[off], cbv[off + 1], cbv[off + 2], cbv[off + 3]])
    };
    let ax = read_f32(8);
    let dx = read_f32(11);
    let ay = read_f32(13);
    let dy = read_f32(15);
    if !ax.is_finite() || !ay.is_finite() || !dx.is_finite() || !dy.is_finite() {
        return None;
    }
    Some(CbvEntryTransform { ax, dx, ay, dy })
}

/// Byte-for-byte equality check on the first 32 bytes (`color_mul` + `color_add`)
/// of two 64-byte vertex `b0` shape-table entries.
pub(crate) fn cbv_color_rows_equal(cbv: &[u8], entry_a: u8, entry_b: u8) -> bool {
    let base_a = usize::from(entry_a) * SHAPE_ENTRY_BYTES;
    let base_b = usize::from(entry_b) * SHAPE_ENTRY_BYTES;
    if cbv.len() < base_a + 32 || cbv.len() < base_b + 32 {
        return false;
    }
    cbv[base_a..base_a + 32] == cbv[base_b..base_b + 32]
}

struct ShapeBucket {
    triangles: Vec<[usize; 3]>,
}

/// Recognize all `(disc, ring, glyph)` triples in a single UI vector draw.
pub(crate) fn recognize_prompt_triples(
    vertices: &[UiVertex],
    indices: &[u16],
    cbv_b0: &[u8],
    viewport: ViewportRect,
) -> Vec<RecognizedTriple> {
    if vertices.is_empty() || indices.len() < 9 || cbv_b0.len() < SHAPE_ENTRY_BYTES * 3 {
        return Vec::new();
    }

    let mut buckets: [Option<ShapeBucket>; 256] = std::array::from_fn(|_| None);
    for tri in indices.chunks_exact(3) {
        let i0 = usize::from(tri[0]);
        let i1 = usize::from(tri[1]);
        let i2 = usize::from(tri[2]);
        let (Some(v0), Some(v1), Some(v2)) =
            (vertices.get(i0), vertices.get(i1), vertices.get(i2))
        else {
            continue;
        };
        if !v0.x.is_finite()
            || !v0.y.is_finite()
            || !v1.x.is_finite()
            || !v1.y.is_finite()
            || !v2.x.is_finite()
            || !v2.y.is_finite()
        {
            continue;
        }
        let e = v0.entry_idx();
        if v1.entry_idx() != e || v2.entry_idx() != e {
            continue;
        }
        buckets[usize::from(e)]
            .get_or_insert_with(|| ShapeBucket {
                triangles: Vec::new(),
            })
            .triangles
            .push([i0, i1, i2]);
    }

    let mut triples = Vec::new();
    let mut e = 0usize;
    while e <= 253 {
        let (Some(disc), Some(ring), Some(glyph)) =
            (&buckets[e], &buckets[e + 1], &buckets[e + 2])
        else {
            e += 1;
            continue;
        };
        let disc_entry = e as u8;
        let ring_entry = (e + 1) as u8;
        let glyph_entry = (e + 2) as u8;

        let (Some(t_disc), Some(t_ring), Some(t_glyph)) = (
            cbv_entry_transform(cbv_b0, disc_entry),
            cbv_entry_transform(cbv_b0, ring_entry),
            cbv_entry_transform(cbv_b0, glyph_entry),
        ) else {
            e += 1;
            continue;
        };
        let c_disc = viewport.ndc_to_px(t_disc.dx, t_disc.dy);
        let c_ring = viewport.ndc_to_px(t_ring.dx, t_ring.dy);
        let c_glyph = viewport.ndc_to_px(t_glyph.dx, t_glyph.dy);

        let dist_ring = (c_ring.0 - c_disc.0).hypot(c_ring.1 - c_disc.1);
        let dist_glyph = (c_glyph.0 - c_disc.0).hypot(c_glyph.1 - c_disc.1);
        if dist_ring > CENTER_TOLERANCE_PX || dist_glyph > CENTER_TOLERANCE_PX {
            e += 1;
            continue;
        }

        if is_geometric_disc(vertices, &disc.triangles)
            && is_geometric_ring(vertices, &ring.triangles)
            && !glyph.triangles.is_empty()
        {
            let (fingerprint, glyph_verts) = compute_glyph_fingerprint(vertices, &glyph.triangles);
            let mut glyph_style = measure_glyph_style(vertices, &glyph.triangles, glyph_entry);

            let half_w = viewport.width * 0.5;
            let half_h = viewport.height * 0.5;
            let disc_px_x = t_disc.ax.abs() * half_w;
            let disc_px_y = t_disc.ay.abs() * half_h;
            let glyph_px_x = t_glyph.ax.abs() * half_w;
            let glyph_px_y = t_glyph.ay.abs() * half_h;

            if cbv_color_rows_equal(cbv_b0, disc_entry, glyph_entry)
                && disc_px_x > 1e-9
                && disc_px_y > 1e-9
            {
                // Primary path: emit replacement geometry in the disc's 1:1 shape-table entry
                // while preserving the glyph's COLOR0. Size symbols to ~44.5% of disc diameter
                // (43-46% target band) and scale AA fringe width from glyph units into disc units.
                let disc_outer_r = measure_disc_outer_radius(vertices, &disc.triangles);
                glyph_style.entry_idx = disc_entry;
                glyph_style.extent = disc_outer_r * 0.445;
                glyph_style.max_text_half_width = disc_outer_r * 0.72;
                glyph_style.x_scale = (disc_px_y / disc_px_x).clamp(0.5, 2.0);
                if glyph_px_y > 1e-9 {
                    glyph_style.fringe_width = (glyph_style.fringe_width
                        * (glyph_px_y / disc_px_y))
                        .clamp(meshes::MIN_FRINGE_WIDTH, meshes::MAX_FRINGE_WIDTH);
                }
            } else if glyph_px_x > 1e-9 && glyph_px_y > 1e-9 {
                // Fallback when color rows differ: stay in the glyph's shape-table entry and
                // compensate X by `px_scale_y / px_scale_x` (= 1 / aspect_xy) so circles stay
                // circular in pixels without clipping [-32765, 32764].
                let x_scale = (glyph_px_y / glyph_px_x).clamp(0.5, 2.0);
                glyph_style.x_scale = x_scale;
                let safe_limit = ((meshes::COORD_MAX * 0.98) / x_scale.max(1.0)
                    - glyph_style.fringe_width * 1.25)
                    .clamp(6000.0, 29000.0);
                glyph_style.extent = glyph_style.extent.min(safe_limit);
                glyph_style.max_text_half_width = safe_limit;
            }

            triples.push(RecognizedTriple {
                disc_entry,
                ring_entry,
                glyph_entry,
                fingerprint,
                glyph_tris: glyph.triangles.len(),
                glyph_verts,
                cx_px: c_disc.0,
                cy_px: c_disc.1,
                glyph_style,
            });
            e += 3;
            continue;
        }

        e += 1;
    }

    triples
}

/// Purely geometric filled-disc detector (tolerant to vertex/triangle counts and
/// triangulation strategy, no hardcoded game hashes).
pub(crate) fn is_geometric_disc(vertices: &[UiVertex], triangles: &[[usize; 3]]) -> bool {
    if triangles.len() < 12 {
        return false;
    }
    let unique = collect_unique_indices(triangles);
    if unique.len() < 16 {
        return false;
    }

    let (min_x, max_x, min_y, max_y) = bounds_of(vertices, &unique);
    let w = max_x - min_x;
    let h = max_y - min_y;
    if w < 200.0 || h < 200.0 {
        return false;
    }
    let aspect = w / h;
    if !(0.85..=1.18).contains(&aspect) {
        return false;
    }

    let mx = (min_x + max_x) * 0.5;
    let my = (min_y + max_y) * 0.5;

    let mut inner_count = 0usize;
    let mut fringe_r_min = f32::INFINITY;
    let mut fringe_r_max = 0.0f32;
    let mut fringe_octants = 0u8;
    let mut fringe_count = 0usize;

    for &idx in &unique {
        let v = vertices[idx];
        let dx = v.x - mx;
        let dy = v.y - my;
        let r = dx.hypot(dy);
        if v.is_inner() {
            inner_count += 1;
        } else {
            fringe_count += 1;
            fringe_r_min = fringe_r_min.min(r);
            fringe_r_max = fringe_r_max.max(r);
            fringe_octants |= 1u8 << octant(dx, dy);
        }
    }

    // A filled disc has both inner and outer AA fringe vertices, full 360° fringe
    // coverage across all 8 octants, and a circular outer rim (r_max / r_min <= 1.18
    // rejects squares which have sqrt(2) = 1.414 and rejects rings which have an
    // inner-hole fringe with a much smaller radius).
    if inner_count < 8 || fringe_count < 8 || fringe_octants != 0xff {
        return false;
    }
    if fringe_r_min < 100.0 || fringe_r_max / fringe_r_min > 1.18 {
        return false;
    }

    // Must be filled (center point lies inside at least one inner triangle).
    triangles.iter().any(|&[a, b, c]| {
        let va = vertices[a];
        let vb = vertices[b];
        let vc = vertices[c];
        (va.is_inner() && vb.is_inner() && vc.is_inner())
            && point_in_triangle((mx, my), (va.x, va.y), (vb.x, vb.y), (vc.x, vc.y))
    })
}

/// Purely geometric annular-ring detector (rotation and start-angle invariant).
pub(crate) fn is_geometric_ring(vertices: &[UiVertex], triangles: &[[usize; 3]]) -> bool {
    if triangles.len() < 16 {
        return false;
    }
    let unique = collect_unique_indices(triangles);
    if unique.len() < 24 {
        return false;
    }

    let (min_x, max_x, min_y, max_y) = bounds_of(vertices, &unique);
    let w = max_x - min_x;
    let h = max_y - min_y;
    if w < 200.0 || h < 200.0 {
        return false;
    }
    let aspect = w / h;
    if !(0.85..=1.18).contains(&aspect) {
        return false;
    }

    let mx = (min_x + max_x) * 0.5;
    let my = (min_y + max_y) * 0.5;

    let mut r_min = f32::INFINITY;
    let mut r_max = 0.0f32;
    let mut inner_count = 0usize;
    let mut fringe_count = 0usize;
    for &idx in &unique {
        let v = vertices[idx];
        let r = (v.x - mx).hypot(v.y - my);
        r_min = r_min.min(r);
        r_max = r_max.max(r);
        if v.is_inner() {
            inner_count += 1;
        } else {
            fringe_count += 1;
        }
    }

    // Must be hollow (no center vertex) and have both inner and AA fringe vertices.
    if inner_count < 8 || fringe_count < 8 || r_max < 100.0 {
        return false;
    }
    if r_min < r_max * 0.20 || r_min > r_max * 0.96 {
        return false;
    }

    // Center must NOT be covered by any triangle (strictly hollow).
    let covers_center = triangles.iter().any(|&[a, b, c]| {
        let va = vertices[a];
        let vb = vertices[b];
        let vc = vertices[c];
        point_in_triangle((mx, my), (va.x, va.y), (vb.x, vb.y), (vc.x, vc.y))
    });
    if covers_center {
        return false;
    }

    // Split vertices into inner-rim band and outer-rim band around midpoint radius;
    // both bands must cover all 8 octants with near-constant radii.
    let r_mid = (r_min + r_max) * 0.5;
    let mut lo_octants = 0u8;
    let mut hi_octants = 0u8;
    let mut lo_min = f32::INFINITY;
    let mut lo_max = 0.0f32;
    let mut hi_min = f32::INFINITY;
    let mut hi_max = 0.0f32;
    for &idx in &unique {
        let v = vertices[idx];
        let dx = v.x - mx;
        let dy = v.y - my;
        let r = dx.hypot(dy);
        let oct = 1u8 << octant(dx, dy);
        if r <= r_mid {
            lo_octants |= oct;
            lo_min = lo_min.min(r);
            lo_max = lo_max.max(r);
        } else {
            hi_octants |= oct;
            hi_min = hi_min.min(r);
            hi_max = hi_max.max(r);
        }
    }

    lo_octants == 0xff
        && hi_octants == 0xff
        && lo_min > 0.0
        && hi_min > 0.0
        && (hi_max / hi_min) <= 1.25
        && (lo_max / lo_min) <= 1.35
}

/// Deterministic 64-bit BLAKE3 fingerprint over the sorted set of quantized
/// `(x, y, fringe_flag)` vertices of a glyph entry.
///
/// Explicitly excludes `COLOR1[1]` (which varies per instance), includes
/// `COLOR1[3] != 0` (fringe bit), and is invariant to vertex/triangle ordering.
pub(crate) fn compute_glyph_fingerprint(
    vertices: &[UiVertex],
    triangles: &[[usize; 3]],
) -> (u64, usize) {
    let unique = collect_unique_indices(triangles);
    let mut quantized: Vec<(i32, i32, u8)> = Vec::with_capacity(unique.len());
    for &idx in &unique {
        let v = vertices[idx];
        let qx = v.x.round() as i32;
        let qy = v.y.round() as i32;
        let inner_bit = u8::from(v.is_inner());
        quantized.push((qx, qy, inner_bit));
    }
    quantized.sort_unstable();
    quantized.dedup();

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"victory-prompt-glyph-v1");
    hasher.update(&(quantized.len() as u32).to_le_bytes());
    for &(qx, qy, inner_bit) in &quantized {
        hasher.update(&qx.to_le_bytes());
        hasher.update(&qy.to_le_bytes());
        hasher.update(&[inner_bit]);
    }
    let hash = hasher.finalize();
    let bytes = hash.as_bytes();
    let fp = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    (fp, unique.len())
}

fn measure_glyph_style(
    vertices: &[UiVertex],
    triangles: &[[usize; 3]],
    entry_idx: u8,
) -> GlyphStyle {
    let unique = collect_unique_indices(triangles);
    let sample_vert = unique
        .iter()
        .map(|&i| vertices[i])
        .find(|v| v.is_inner())
        .or_else(|| unique.first().map(|&i| vertices[i]));
    let (color0, color1_prefix) = match sample_vert {
        Some(v) => (v.color0, [v.color1[0], v.color1[1]]),
        None => ([255, 255, 255, 255], [0, 0]),
    };

    // The AA fringe width is the median distance from each fringe vertex to its
    // nearest inner vertex. Inner-to-fringe edge lengths overstate it, because the
    // fringe quads' diagonals are inner-to-fringe edges too.
    let (inner, fringe): (Vec<UiVertex>, Vec<UiVertex>) = unique
        .iter()
        .map(|&i| vertices[i])
        .partition(|v| v.is_inner());
    let mut fringe_edges = Vec::new();
    for v in fringe {
        let d = inner
            .iter()
            .map(|p| (p.x - v.x).hypot(p.y - v.y))
            .fold(f32::INFINITY, f32::min);
        if d.is_finite() && d > 1.0 {
            fringe_edges.push(d);
        }
    }
    let fringe_width = if fringe_edges.is_empty() {
        DEFAULT_FRINGE_WIDTH
    } else {
        fringe_edges.sort_by(f32::total_cmp);
        fringe_edges[fringe_edges.len() / 2]
            .clamp(meshes::MIN_FRINGE_WIDTH, meshes::MAX_FRINGE_WIDTH)
    };

    let (min_x, max_x, min_y, max_y) = bounds_of(vertices, &unique);
    let half_extent = ((max_x - min_x).max(max_y - min_y) * 0.5).clamp(16000.0, 29000.0);
    let extent = if half_extent.is_finite() && half_extent > 0.0 {
        half_extent
    } else {
        DEFAULT_GLYPH_EXTENT
    };

    GlyphStyle {
        color0,
        color1_prefix,
        entry_idx,
        fringe_width,
        extent,
        x_scale: 1.0,
        max_text_half_width: extent,
    }
}

/// Measure the outer radius of a recognized disc in its own shape-table coordinate units.
fn measure_disc_outer_radius(vertices: &[UiVertex], triangles: &[[usize; 3]]) -> f32 {
    let unique = collect_unique_indices(triangles);
    let (min_x, max_x, min_y, max_y) = bounds_of(vertices, &unique);
    let r = (max_x - min_x).max(max_y - min_y) * 0.5;
    if r.is_finite() && r > 0.0 {
        r.clamp(10000.0, meshes::COORD_MAX)
    } else {
        meshes::COORD_MAX
    }
}

/// Build replacement VB/IB slices for a UI vector draw without mutating guest memory.
///
/// Leaves `disc`, `ring`, and all other non-replaced entries completely untouched.
/// Returns `None` if no recognized glyph matches `map` for `family`, or if `u16::MAX`
/// vertex index capacity would be exceeded.
pub(crate) fn build_replaced_draw_buffers(
    vertex_slot: u32,
    vertices: &[UiVertex],
    indices: &[u16],
    triples: &[RecognizedTriple],
    family: PromptFamily,
    map: &PromptMap,
) -> Option<PromptDrawOverride> {
    if matches!(family, PromptFamily::Xbox) || map.is_empty() || triples.is_empty() {
        return None;
    }

    let mut replacements: HashMap<u8, meshes::ProceduralMesh> = HashMap::new();
    for t in triples {
        if let Some(entry) = map.get(t.fingerprint) {
            let mesh = build_prompt_mesh(
                family,
                entry.button,
                entry.kbm_label.as_deref(),
                t.glyph_style,
            );
            if !mesh.vertices.is_empty() && !mesh.indices.is_empty() {
                replacements.insert(t.glyph_entry, mesh);
            }
        }
    }
    if replacements.is_empty() {
        return None;
    }

    let mut out_verts: Vec<UiVertex> = vertices.to_vec();
    let mut out_indices: Vec<u32> = Vec::with_capacity(indices.len() + replacements.len() * 128);
    let mut emitted_entries: HashSet<u8> = HashSet::new();

    for tri in indices.chunks_exact(3) {
        let i0 = usize::from(tri[0]);
        let i1 = usize::from(tri[1]);
        let i2 = usize::from(tri[2]);
        let entry = vertices
            .get(i0)
            .zip(vertices.get(i1))
            .zip(vertices.get(i2))
            .and_then(|((v0, v1), v2)| {
                let e = v0.entry_idx();
                (v1.entry_idx() == e && v2.entry_idx() == e).then_some(e)
            });

        if let Some(e) = entry
            && let Some(mesh) = replacements.get(&e)
        {
            if emitted_entries.insert(e) {
                let base_idx = out_verts.len();
                let new_total = base_idx.saturating_add(mesh.vertices.len());
                if new_total > usize::from(u16::MAX) {
                    tracing::warn!(
                        entry = e,
                        total_verts = new_total,
                        "[vm-prompt-replace] skipping draw replacement: u16 index limit exceeded"
                    );
                    return None;
                }
                out_verts.extend_from_slice(&mesh.vertices);
                for &idx in &mesh.indices {
                    out_indices.push(base_idx as u32 + u32::from(idx));
                }
            }
            // Drop original glyph triangles for this replaced entry.
            continue;
        }

        // Preserve disc, ring, and every other UI triangle untouched.
        out_indices.push(u32::from(tri[0]));
        out_indices.push(u32::from(tri[1]));
        out_indices.push(u32::from(tri[2]));
    }

    let mut vertices_bytes = Vec::with_capacity(out_verts.len() * 16);
    for v in &out_verts {
        vertices_bytes.extend_from_slice(&v.to_le_bytes());
    }

    Some(PromptDrawOverride {
        vertex_slot,
        vertices_bytes,
        indices: out_indices,
    })
}

fn collect_unique_indices(triangles: &[[usize; 3]]) -> Vec<usize> {
    let mut out = Vec::with_capacity(triangles.len() * 2);
    for &[a, b, c] in triangles {
        out.push(a);
        out.push(b);
        out.push(c);
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn bounds_of(vertices: &[UiVertex], indices: &[usize]) -> (f32, f32, f32, f32) {
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &idx in indices {
        let v = vertices[idx];
        min_x = min_x.min(v.x);
        max_x = max_x.max(v.x);
        min_y = min_y.min(v.y);
        max_y = max_y.max(v.y);
    }
    (min_x, max_x, min_y, max_y)
}

#[inline]
fn octant(dx: f32, dy: f32) -> u8 {
    let mut angle = dy.atan2(dx);
    if angle < 0.0 {
        angle += std::f32::consts::TAU;
    }
    ((angle / std::f32::consts::TAU) * 8.0).floor().clamp(0.0, 7.0) as u8
}

#[inline]
fn point_in_triangle(p: (f32, f32), a: (f32, f32), b: (f32, f32), c: (f32, f32)) -> bool {
    let cross = |u: (f32, f32), v: (f32, f32), w: (f32, f32)| -> f32 {
        (v.0 - u.0) * (w.1 - u.1) - (v.1 - u.1) * (w.0 - u.0)
    };
    let d1 = cross(a, b, p);
    let d2 = cross(b, c, p);
    let d3 = cross(c, a, p);
    let has_neg = d1 < -1e-3 || d2 < -1e-3 || d3 < -1e-3;
    let has_pos = d1 > 1e-3 || d2 > 1e-3 || d3 > 1e-3;
    !(has_neg && has_pos)
}
