//! Procedural vector button-prompt meshes for PlayStation and Keyboard/Mouse.
//!
//! All geometry is generated purely from code in the 16-byte UI vertex format:
//! - `COLOR0` (4 bytes): preserved from the original glyph
//! - `COLOR1` (4 bytes): `[prefix0, prefix1, entry_idx, 255 (inner) | 0 (AA fringe)]`
//! - `POSITION` (`f32`, `f32`): strictly within `[-32765.0, 32764.0]`
//!
//! Zero game assets, zero embedded font tables, zero hardcoded game hashes.

use super::{LogicalButton, PromptFamily, UiVertex};

/// Strict coordinate bounds matching the UI vector shape box.
pub(crate) const COORD_MIN: f32 = -32765.0;
pub(crate) const COORD_MAX: f32 = 32764.0;
pub(crate) const DEFAULT_GLYPH_EXTENT: f32 = 25000.0;
pub(crate) const DEFAULT_FRINGE_WIDTH: f32 = 1400.0;
pub(crate) const MIN_FRINGE_WIDTH: f32 = 400.0;
pub(crate) const MAX_FRINGE_WIDTH: f32 = 4000.0;

#[derive(Clone, Debug)]
pub(crate) struct ProceduralMesh {
    pub(crate) vertices: Vec<UiVertex>,
    pub(crate) indices: Vec<u16>,
}

/// Style parameters carried over from the replaced glyph (or promoted into the
/// disc's 1:1 shape-table entry when color rows match).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GlyphStyle {
    pub(crate) color0: [u8; 4],
    pub(crate) color1_prefix: [u8; 2],
    pub(crate) entry_idx: u8,
    pub(crate) fringe_width: f32,
    pub(crate) extent: f32,
    /// Horizontal scale factor (`px_scale_y / px_scale_x`) applied to emitted
    /// mesh X coordinates so circles stay circular in pixels. `1.0` in 1:1 disc space.
    pub(crate) x_scale: f32,
    /// Maximum half-width available for multi-character stroke text in the
    /// target entry's coordinate space.
    pub(crate) max_text_half_width: f32,
}

impl Default for GlyphStyle {
    fn default() -> Self {
        Self {
            color0: [255, 255, 255, 255],
            color1_prefix: [0, 0],
            entry_idx: 2,
            fringe_width: DEFAULT_FRINGE_WIDTH,
            extent: DEFAULT_GLYPH_EXTENT,
            x_scale: 1.0,
            max_text_half_width: DEFAULT_GLYPH_EXTENT,
        }
    }
}

/// Default keyboard/mouse prompt representation matching `victory-hle`'s `gameinput.rs` bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KbmDefaultPrompt {
    EnterIcon,
    SpaceIcon,
    TabIcon,
    LmbIcon,
    RmbIcon,
    ArrowUp,
    ArrowDown,
    ArrowLeft,
    ArrowRight,
    Text(&'static str),
}

pub(crate) fn default_kbm_prompt(button: LogicalButton) -> KbmDefaultPrompt {
    match button {
        LogicalButton::A => KbmDefaultPrompt::EnterIcon,
        LogicalButton::B => KbmDefaultPrompt::Text("R"),
        LogicalButton::X => KbmDefaultPrompt::SpaceIcon,
        LogicalButton::Y => KbmDefaultPrompt::Text("E"),
        LogicalButton::Lb => KbmDefaultPrompt::TabIcon,
        LogicalButton::Rb => KbmDefaultPrompt::Text("Q"),
        LogicalButton::Lt => KbmDefaultPrompt::RmbIcon,
        LogicalButton::Rt => KbmDefaultPrompt::LmbIcon,
        LogicalButton::Ls => KbmDefaultPrompt::Text("CTRL"),
        LogicalButton::Rs => KbmDefaultPrompt::Text("G"),
        LogicalButton::View => KbmDefaultPrompt::Text("M"),
        LogicalButton::Menu => KbmDefaultPrompt::Text("ESC"),
        LogicalButton::DPadUp => KbmDefaultPrompt::ArrowUp,
        LogicalButton::DPadDown => KbmDefaultPrompt::ArrowDown,
        LogicalButton::DPadLeft => KbmDefaultPrompt::ArrowLeft,
        LogicalButton::DPadRight => KbmDefaultPrompt::ArrowRight,
    }
}

/// Generate a procedural vector replacement mesh for `button` in `family`.
pub(crate) fn build_prompt_mesh(
    family: PromptFamily,
    button: LogicalButton,
    custom_kbm_label: Option<&str>,
    style: GlyphStyle,
) -> ProceduralMesh {
    let x_scale = if style.x_scale.is_finite() && style.x_scale > 0.0 {
        style.x_scale.clamp(0.5, 2.0)
    } else {
        1.0
    };
    let fringe = style.fringe_width.clamp(MIN_FRINGE_WIDTH, MAX_FRINGE_WIDTH);
    // Reserve space for the outer AA fringe and any horizontal aspect scaling so
    // vertices never clip against [-32765, 32764].
    let max_safe_extent =
        ((COORD_MAX * 0.98) / x_scale.max(1.0) - fringe * 1.25).clamp(6000.0, 29000.0);
    let extent = style.extent.clamp(6000.0, max_safe_extent);
    let max_text_hw = style
        .max_text_half_width
        .max(extent)
        .clamp(6000.0, max_safe_extent);

    let mut b = MeshBuilder::new(style, x_scale);

    match family {
        PromptFamily::Xbox => {
            // Replacement is never active for Xbox, but provide a clean fallback if called directly.
            b.add_stroke_text(button.short_name(), extent, max_text_hw, fringe);
        }
        PromptFamily::PlayStation => match button {
            LogicalButton::A => build_ps_cross(&mut b, extent, fringe),
            LogicalButton::B => build_ps_circle(&mut b, extent, fringe),
            LogicalButton::X => build_ps_square(&mut b, extent, fringe),
            LogicalButton::Y => build_ps_triangle(&mut b, extent, fringe),
            LogicalButton::Lb => b.add_stroke_text("L1", extent, max_text_hw, fringe),
            LogicalButton::Rb => b.add_stroke_text("R1", extent, max_text_hw, fringe),
            LogicalButton::Lt => b.add_stroke_text("L2", extent, max_text_hw, fringe),
            LogicalButton::Rt => b.add_stroke_text("R2", extent, max_text_hw, fringe),
            LogicalButton::Ls => b.add_stroke_text("L3", extent, max_text_hw, fringe),
            LogicalButton::Rs => b.add_stroke_text("R3", extent, max_text_hw, fringe),
            LogicalButton::View => build_ps_touchpad(&mut b, extent, fringe),
            LogicalButton::Menu => build_ps_options(&mut b, extent, fringe),
            LogicalButton::DPadUp => build_arrow(&mut b, 0.0, -1.0, extent, fringe),
            LogicalButton::DPadDown => build_arrow(&mut b, 0.0, 1.0, extent, fringe),
            LogicalButton::DPadLeft => build_arrow(&mut b, -1.0, 0.0, extent, fringe),
            LogicalButton::DPadRight => build_arrow(&mut b, 1.0, 0.0, extent, fringe),
        },
        PromptFamily::KeyboardMouse => {
            if let Some(custom) = custom_kbm_label {
                b.add_stroke_text(custom, extent, max_text_hw, fringe);
            } else {
                match default_kbm_prompt(button) {
                    KbmDefaultPrompt::EnterIcon => build_kbm_enter(&mut b, extent, fringe),
                    KbmDefaultPrompt::SpaceIcon => build_kbm_space(&mut b, extent, fringe),
                    KbmDefaultPrompt::TabIcon => build_kbm_tab(&mut b, extent, fringe),
                    KbmDefaultPrompt::LmbIcon => build_kbm_mouse_button(&mut b, true, extent, fringe),
                    KbmDefaultPrompt::RmbIcon => build_kbm_mouse_button(&mut b, false, extent, fringe),
                    KbmDefaultPrompt::ArrowUp => build_arrow(&mut b, 0.0, -1.0, extent, fringe),
                    KbmDefaultPrompt::ArrowDown => build_arrow(&mut b, 0.0, 1.0, extent, fringe),
                    KbmDefaultPrompt::ArrowLeft => build_arrow(&mut b, -1.0, 0.0, extent, fringe),
                    KbmDefaultPrompt::ArrowRight => build_arrow(&mut b, 1.0, 0.0, extent, fringe),
                    KbmDefaultPrompt::Text(label) => {
                        b.add_stroke_text(label, extent, max_text_hw, fringe)
                    }
                }
            }
        }
    }

    b.finish()
}

fn build_ps_cross(b: &mut MeshBuilder, extent: f32, fringe: f32) {
    // Diagonal thick segments whose solid corners span [-extent, +extent].
    let hw = extent * 0.165;
    let r = extent - hw * 0.884;
    b.add_thick_segment((-r, -r), (r, r), hw, fringe);
    b.add_thick_segment((-r, r), (r, -r), hw, fringe);
}

fn build_ps_circle(b: &mut MeshBuilder, extent: f32, fringe: f32) {
    // Outer solid boundary sits at `radius + hw == extent` (1:1 circle).
    let hw = extent * 0.16;
    let radius = extent - hw;
    const SEGMENTS: usize = 32;
    let mut pts = Vec::with_capacity(SEGMENTS);
    for i in 0..SEGMENTS {
        let theta = (i as f32) * std::f32::consts::TAU / (SEGMENTS as f32);
        pts.push((radius * theta.cos(), radius * theta.sin()));
    }
    b.add_stroked_loop(&pts, hw, fringe);
}

fn build_ps_square(b: &mut MeshBuilder, extent: f32, fringe: f32) {
    // Slightly inset (0.98) for optical balance with Circle while staying in 43-46%.
    let hw = extent * 0.16;
    let r = extent * 0.98 - hw;
    let pts = [(-r, -r), (r, -r), (r, r), (-r, r)];
    b.add_stroked_loop(&pts, hw, fringe);
}

fn build_ps_triangle(b: &mut MeshBuilder, extent: f32, fringe: f32) {
    // Equilateral triangle pointing up (-Y in screen space), solid base width == 2 * extent.
    // At 60° corners, miter_scale = 2.0, so top solid tip is at top_y - 2*hw and
    // bottom solid corners are at (±(half_base + sqrt(3)*hw), bot_y + hw).
    const SQRT_3: f32 = 1.732_050_8;
    let hw = extent * 0.155;
    let half_h = extent * (SQRT_3 * 0.5);
    let top_y = -half_h + 2.0 * hw;
    let bot_y = half_h - hw;
    let half_base = extent - SQRT_3 * hw;
    let top = (0.0, top_y);
    let br = (half_base, bot_y);
    let bl = (-half_base, bot_y);
    b.add_stroked_loop(&[top, br, bl], hw, fringe);
}

fn build_ps_touchpad(b: &mut MeshBuilder, extent: f32, fringe: f32) {
    let hw = extent * 0.13;
    let rx = extent - hw;
    let ry = extent * 0.68 - hw;
    b.add_stroked_loop(&[(-rx, -ry), (rx, -ry), (rx, ry), (-rx, ry)], hw, fringe);
    // Subtle top light-bar indicator inside the touchpad rectangle.
    let bar_x = rx * 0.55;
    let bar_y = -ry * 0.45;
    b.add_thick_segment((-bar_x, bar_y), (bar_x, bar_y), hw * 0.7, fringe);
}

fn build_ps_options(b: &mut MeshBuilder, extent: f32, fringe: f32) {
    let hw = extent * 0.13;
    let rx = extent * 0.84;
    let dy = extent * 0.56;
    b.add_thick_segment((-rx, -dy), (rx, -dy), hw, fringe);
    b.add_thick_segment((-rx, 0.0), (rx, 0.0), hw, fringe);
    b.add_thick_segment((-rx, dy), (rx, dy), hw, fringe);
}

fn build_arrow(b: &mut MeshBuilder, dx: f32, dy: f32, extent: f32, fringe: f32) {
    // Unit direction `(dx, dy)` and perpendicular `(px, py)`.
    let len = dx.hypot(dy).max(1e-5);
    let ux = dx / len;
    let uy = dy / len;
    let px = -uy;
    let py = ux;

    let hw = extent * 0.145;
    let tail = (-ux * extent * 0.80, -uy * extent * 0.80);
    let tip = (ux * extent * 0.84, uy * extent * 0.84);
    let head_back = (ux * extent * 0.16, uy * extent * 0.16);
    let wing = extent * 0.66;
    let left_wing = (head_back.0 + px * wing, head_back.1 + py * wing);
    let right_wing = (head_back.0 - px * wing, head_back.1 - py * wing);

    b.add_thick_segment(tail, tip, hw, fringe);
    b.add_thick_segment(left_wing, tip, hw, fringe);
    b.add_thick_segment(right_wing, tip, hw, fringe);
}

/// Return/Enter icon: vertical stem down on the right + horizontal shaft left + left arrowhead.
fn build_kbm_enter(b: &mut MeshBuilder, extent: f32, fringe: f32) {
    let hw = extent * 0.14;
    let x_right = extent * 0.80;
    let y_top = -extent * 0.62;
    let y_mid = extent * 0.18;
    let x_tip = -extent * 0.80;
    let x_head = -extent * 0.24;
    let wing_y = extent * 0.54;

    // Vertical stem down on the right
    b.add_thick_segment((x_right, y_top), (x_right, y_mid), hw, fringe);
    // Horizontal shaft to the left
    b.add_thick_segment((x_right, y_mid), (x_tip, y_mid), hw, fringe);
    // Left arrowhead
    b.add_thick_segment((x_head, y_mid - wing_y), (x_tip, y_mid), hw, fringe);
    b.add_thick_segment((x_head, y_mid + wing_y), (x_tip, y_mid), hw, fringe);
}

/// Space icon: wide bracket/underscore (`└────┘`).
fn build_kbm_space(b: &mut MeshBuilder, extent: f32, fringe: f32) {
    let hw = extent * 0.15;
    let rx = extent * 0.88;
    let y_top = -extent * 0.20;
    let y_bot = extent * 0.34;

    b.add_thick_segment((-rx, y_top), (-rx, y_bot), hw, fringe);
    b.add_thick_segment((-rx, y_bot), (rx, y_bot), hw, fringe);
    b.add_thick_segment((rx, y_top), (rx, y_bot), hw, fringe);
}

/// Tab icon: right-pointing arrow into a vertical stop bar (`→|`).
fn build_kbm_tab(b: &mut MeshBuilder, extent: f32, fringe: f32) {
    let hw = extent * 0.135;
    let x_left = -extent * 0.88;
    let x_tip = extent * 0.36;
    let x_head = -extent * 0.12;
    let wing_y = extent * 0.52;
    let x_bar = extent * 0.82;
    let bar_h = extent * 0.64;

    b.add_thick_segment((x_left, 0.0), (x_tip, 0.0), hw, fringe);
    b.add_thick_segment((x_head, -wing_y), (x_tip, 0.0), hw, fringe);
    b.add_thick_segment((x_head, wing_y), (x_tip, 0.0), hw, fringe);
    b.add_thick_segment((x_bar, -bar_h), (x_bar, bar_h), hw, fringe);
}

/// Mouse silhouette with the left (`is_left = true`, LMB) or right (`is_left = false`, RMB)
/// top quadrant solidly filled.
fn build_kbm_mouse_button(b: &mut MeshBuilder, is_left: bool, extent: f32, fringe: f32) {
    let rx = extent * 0.66;
    let ry = extent * 0.96;
    let hw = extent * 0.105;
    let split_y = -extent * 0.04;

    // Build rounded-capsule outline (semicircular top and bottom caps of radius `rx`).
    let cap_cy = (ry - rx).max(0.0);
    const ARC_STEPS: usize = 10;
    let mut outline = Vec::with_capacity((ARC_STEPS + 1) * 2);
    // Top semicircle: left (-rx, -cap_cy) -> top (0, -ry) -> right (+rx, -cap_cy).
    for i in 0..=ARC_STEPS {
        let t = (i as f32) / (ARC_STEPS as f32);
        let theta = std::f32::consts::PI * (1.0 - t); // PI -> 0
        outline.push((rx * theta.cos(), -cap_cy - rx * theta.sin()));
    }
    // Bottom semicircle: right (+rx, +cap_cy) -> bottom (0, +ry) -> left (-rx, +cap_cy).
    for i in 0..=ARC_STEPS {
        let t = (i as f32) / (ARC_STEPS as f32);
        let theta = std::f32::consts::PI * t; // 0 -> PI
        outline.push((rx * theta.cos(), cap_cy + rx * theta.sin()));
    }
    b.add_stroked_loop(&outline, hw, fringe);

    // Internal button dividers: horizontal waist + top vertical split.
    let div_hw = extent * 0.075;
    b.add_thick_segment((-rx, split_y), (rx, split_y), div_hw, fringe);
    b.add_thick_segment((0.0, -ry), (0.0, split_y), div_hw, fringe);

    // Solid filled top-left (LMB) or top-right (RMB) quadrant inside the outline.
    let inset = hw * 0.35;
    let fill_rx = (rx - inset).max(1.0);
    let fill_cap_cy = (ry - inset - fill_rx).max(0.0);
    let fill_split_y = split_y - div_hw * 0.3;
    const QUAD_ARC_STEPS: usize = 6;
    let mut quad_pts = Vec::with_capacity(QUAD_ARC_STEPS + 4);
    if is_left {
        quad_pts.push((-div_hw * 0.3, fill_split_y));
        quad_pts.push((-fill_rx, fill_split_y));
        for i in 0..=QUAD_ARC_STEPS {
            let t = (i as f32) / (QUAD_ARC_STEPS as f32);
            let theta = std::f32::consts::PI - t * std::f32::consts::FRAC_PI_2; // PI -> PI/2
            quad_pts.push((fill_rx * theta.cos(), -fill_cap_cy - fill_rx * theta.sin()));
        }
    } else {
        quad_pts.push((div_hw * 0.3, fill_split_y));
        for i in 0..=QUAD_ARC_STEPS {
            let t = (i as f32) / (QUAD_ARC_STEPS as f32);
            let theta = std::f32::consts::FRAC_PI_2 * (1.0 - t); // PI/2 -> 0
            quad_pts.push((fill_rx * theta.cos(), -fill_cap_cy - fill_rx * theta.sin()));
        }
        quad_pts.push((fill_rx, fill_split_y));
    }
    b.add_filled_convex_polygon(&quad_pts, fringe);
}

struct MeshBuilder {
    style: GlyphStyle,
    x_scale: f32,
    vertices: Vec<UiVertex>,
    indices: Vec<u16>,
}

impl MeshBuilder {
    fn new(style: GlyphStyle, x_scale: f32) -> Self {
        Self {
            style,
            x_scale,
            vertices: Vec::with_capacity(128),
            indices: Vec::with_capacity(256),
        }
    }

    fn push_vertex(&mut self, x: f32, y: f32, inner: bool) -> Option<u16> {
        let idx = u16::try_from(self.vertices.len()).ok()?;
        let cx = (x * self.x_scale).clamp(COORD_MIN, COORD_MAX);
        let cy = y.clamp(COORD_MIN, COORD_MAX);
        let alpha = if inner { 255 } else { 0 };
        self.vertices.push(UiVertex {
            color0: self.style.color0,
            color1: [
                self.style.color1_prefix[0],
                self.style.color1_prefix[1],
                self.style.entry_idx,
                alpha,
            ],
            x: cx,
            y: cy,
        });
        Some(idx)
    }

    fn push_tri(&mut self, a: u16, b: u16, c: u16) {
        self.indices.push(a);
        self.indices.push(b);
        self.indices.push(c);
    }

    fn push_quad(&mut self, a: u16, b: u16, c: u16, d: u16) {
        self.push_tri(a, b, c);
        self.push_tri(a, c, d);
    }

    /// Add one thick line segment with an inner solid quad (`[3]=255`) and a full
    /// 4-sided AA fringe (`[3]=0`).
    fn add_thick_segment(&mut self, p0: (f32, f32), p1: (f32, f32), half_w: f32, fringe: f32) {
        let dx = p1.0 - p0.0;
        let dy = p1.1 - p0.1;
        let len = dx.hypot(dy);
        if len < 1e-3 {
            return;
        }
        let ux = dx / len;
        let uy = dy / len;
        let nx = -uy;
        let ny = ux;

        // Slight cap extension so connected stroke endpoints meet cleanly.
        let cap = half_w * 0.25;
        let a0 = (p0.0 - ux * cap, p0.1 - uy * cap);
        let a1 = (p1.0 + ux * cap, p1.1 + uy * cap);

        let i0 = (a0.0 + nx * half_w, a0.1 + ny * half_w);
        let i1 = (a1.0 + nx * half_w, a1.1 + ny * half_w);
        let i2 = (a1.0 - nx * half_w, a1.1 - ny * half_w);
        let i3 = (a0.0 - nx * half_w, a0.1 - ny * half_w);

        let o0 = (i0.0 - ux * fringe + nx * fringe, i0.1 - uy * fringe + ny * fringe);
        let o1 = (i1.0 + ux * fringe + nx * fringe, i1.1 + uy * fringe + ny * fringe);
        let o2 = (i2.0 + ux * fringe - nx * fringe, i2.1 + uy * fringe - ny * fringe);
        let o3 = (i3.0 - ux * fringe - nx * fringe, i3.1 - uy * fringe - ny * fringe);

        let (Some(vi0), Some(vi1), Some(vi2), Some(vi3)) = (
            self.push_vertex(i0.0, i0.1, true),
            self.push_vertex(i1.0, i1.1, true),
            self.push_vertex(i2.0, i2.1, true),
            self.push_vertex(i3.0, i3.1, true),
        ) else {
            return;
        };
        let (Some(vo0), Some(vo1), Some(vo2), Some(vo3)) = (
            self.push_vertex(o0.0, o0.1, false),
            self.push_vertex(o1.0, o1.1, false),
            self.push_vertex(o2.0, o2.1, false),
            self.push_vertex(o3.0, o3.1, false),
        ) else {
            return;
        };

        // Inner solid quad.
        self.push_quad(vi0, vi1, vi2, vi3);
        // Outer AA fringe around all 4 edges.
        self.push_quad(vi0, vi1, vo1, vo0);
        self.push_quad(vi1, vi2, vo2, vo1);
        self.push_quad(vi2, vi3, vo3, vo2);
        self.push_quad(vi3, vi0, vo0, vo3);
    }

    /// Add a closed convex/regular stroked loop with mitered joints, solid inner ring
    /// (`[3]=255`), and both outer and inner AA fringes (`[3]=0`).
    fn add_stroked_loop(&mut self, pts: &[(f32, f32)], half_w: f32, fringe: f32) {
        let n = pts.len();
        if n < 3 {
            return;
        }
        // Compute signed area to orient outward normals consistently.
        let mut area2 = 0.0f32;
        for i in 0..n {
            let (x0, y0) = pts[i];
            let (x1, y1) = pts[(i + 1) % n];
            area2 += x0 * y1 - x1 * y0;
        }
        let sign = if area2 >= 0.0 { 1.0f32 } else { -1.0f32 };

        let mut v_out_f = Vec::with_capacity(n);
        let mut v_out = Vec::with_capacity(n);
        let mut v_in = Vec::with_capacity(n);
        let mut v_in_f = Vec::with_capacity(n);

        for i in 0..n {
            let prev = pts[(i + n - 1) % n];
            let curr = pts[i];
            let next = pts[(i + 1) % n];

            let (n1x, n1y) = edge_outward_normal(prev, curr, sign);
            let (n2x, n2y) = edge_outward_normal(curr, next, sign);
            let mut mx = n1x + n2x;
            let mut my = n1y + n2y;
            let mlen = mx.hypot(my);
            let (ux, uy, miter_scale) = if mlen > 1e-4 {
                mx /= mlen;
                my /= mlen;
                let dot = (mx * n1x + my * n1y).max(0.35);
                (mx, my, (1.0 / dot).min(2.5))
            } else {
                (n1x, n1y, 1.0)
            };

            let off_body = half_w * miter_scale;
            let off_fringe = (half_w + fringe) * miter_scale;
            let in_fringe = (half_w + fringe) * miter_scale;

            let Some(of) = self.push_vertex(curr.0 + ux * off_fringe, curr.1 + uy * off_fringe, false) else {
                return;
            };
            let Some(ob) = self.push_vertex(curr.0 + ux * off_body, curr.1 + uy * off_body, true) else {
                return;
            };
            let Some(ib) = self.push_vertex(curr.0 - ux * off_body, curr.1 - uy * off_body, true) else {
                return;
            };
            let Some(inf) = self.push_vertex(curr.0 - ux * in_fringe, curr.1 - uy * in_fringe, false) else {
                return;
            };
            v_out_f.push(of);
            v_out.push(ob);
            v_in.push(ib);
            v_in_f.push(inf);
        }

        for i in 0..n {
            let j = (i + 1) % n;
            // Solid stroked body.
            self.push_quad(v_in[i], v_out[i], v_out[j], v_in[j]);
            // Outer AA fringe.
            self.push_quad(v_out[i], v_out_f[i], v_out_f[j], v_out[j]);
            // Inner-hole AA fringe.
            self.push_quad(v_in_f[i], v_in[i], v_in[j], v_in_f[j]);
        }
    }

    /// Add a filled convex polygon (`[3]=255`) with an outward AA fringe (`[3]=0`).
    fn add_filled_convex_polygon(&mut self, pts: &[(f32, f32)], fringe: f32) {
        let n = pts.len();
        if n < 3 {
            return;
        }
        let mut area2 = 0.0f32;
        let mut cx = 0.0f32;
        let mut cy = 0.0f32;
        for i in 0..n {
            let (x0, y0) = pts[i];
            let (x1, y1) = pts[(i + 1) % n];
            area2 += x0 * y1 - x1 * y0;
            cx += x0;
            cy += y0;
        }
        let sign = if area2 >= 0.0 { 1.0f32 } else { -1.0f32 };
        let Some(v_center) = self.push_vertex(cx / (n as f32), cy / (n as f32), true) else {
            return;
        };

        let mut v_in = Vec::with_capacity(n);
        let mut v_out = Vec::with_capacity(n);
        for i in 0..n {
            let prev = pts[(i + n - 1) % n];
            let curr = pts[i];
            let next = pts[(i + 1) % n];

            let (n1x, n1y) = edge_outward_normal(prev, curr, sign);
            let (n2x, n2y) = edge_outward_normal(curr, next, sign);
            let mut mx = n1x + n2x;
            let mut my = n1y + n2y;
            let mlen = mx.hypot(my);
            let (ux, uy, miter_scale) = if mlen > 1e-4 {
                mx /= mlen;
                my /= mlen;
                let dot = (mx * n1x + my * n1y).max(0.40);
                (mx, my, (1.0 / dot).min(2.0))
            } else {
                (n1x, n1y, 1.0)
            };

            let off = fringe * miter_scale;
            let Some(vi) = self.push_vertex(curr.0, curr.1, true) else {
                return;
            };
            let Some(vo) = self.push_vertex(curr.0 + ux * off, curr.1 + uy * off, false) else {
                return;
            };
            v_in.push(vi);
            v_out.push(vo);
        }

        for i in 0..n {
            let j = (i + 1) % n;
            self.push_tri(v_center, v_in[i], v_in[j]);
            self.push_quad(v_in[i], v_out[i], v_out[j], v_in[j]);
        }
    }

    /// Render a short uppercase label (`1..=6` chars) centered inside the disc/glyph.
    /// Single-character labels span ~2 * `extent` (~44% of disc diameter); multi-char
    /// labels expand horizontally up to `2 * max_text_hw` (e.g. `ESC`, `CTRL`).
    fn add_stroke_text(&mut self, text: &str, extent: f32, max_text_hw: f32, fringe: f32) {
        let chars: Vec<char> = text
            .trim()
            .chars()
            .filter(|c| !c.is_whitespace())
            .take(6)
            .map(|c| c.to_ascii_uppercase())
            .collect();
        if chars.is_empty() {
            return;
        }
        let n = chars.len() as f32;
        let char_aspect = 0.60f32;
        let gap_ratio = 0.24f32;
        let max_total_w = max_text_hw * 1.92;
        let max_h = extent
            * match chars.len() {
                1 => 1.80,
                2 => 1.62,
                3 => 1.48,
                _ => 1.32,
            };
        let denom = n * char_aspect + (n - 1.0) * gap_ratio;
        let char_h = max_h.min(max_total_w / denom);
        let char_w = char_h * char_aspect;
        let gap = char_h * gap_ratio;
        let total_w = n * char_w + (n - 1.0) * gap;
        let start_x = -total_w * 0.5;
        let top_y = -char_h * 0.5;
        let half_w = (char_h * 0.095).clamp(900.0, 2600.0);

        for (idx, ch) in chars.iter().copied().enumerate() {
            let gx = start_x + (idx as f32) * (char_w + gap);
            for &[(x0, y0), (x1, y1)] in glyph_strokes(ch) {
                let p0 = (gx + x0 * char_w, top_y + y0 * char_h);
                let p1 = (gx + x1 * char_w, top_y + y1 * char_h);
                self.add_thick_segment(p0, p1, half_w, fringe);
            }
        }
    }

    fn finish(self) -> ProceduralMesh {
        ProceduralMesh {
            vertices: self.vertices,
            indices: self.indices,
        }
    }
}

fn edge_outward_normal(a: (f32, f32), b: (f32, f32), sign: f32) -> (f32, f32) {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len = dx.hypot(dy).max(1e-5);
    ((dy / len) * sign, (-dx / len) * sign)
}

/// Code-generated stroke font in normalized `[0, 1] x [0, 1]` glyph coordinates
/// (`y = 0` top, `y = 1` bottom). Covers `A`–`Z`, `0`–`9`, and common symbols.
fn glyph_strokes(ch: char) -> &'static [[(f32, f32); 2]] {
    match ch {
        'A' => &[
            [(0.0, 1.0), (0.5, 0.0)],
            [(0.5, 0.0), (1.0, 1.0)],
            [(0.2, 0.65), (0.8, 0.65)],
        ],
        'B' => &[
            [(0.0, 0.0), (0.0, 1.0)],
            [(0.0, 0.0), (0.72, 0.0)],
            [(0.72, 0.0), (0.95, 0.16)],
            [(0.95, 0.16), (0.95, 0.34)],
            [(0.95, 0.34), (0.72, 0.48)],
            [(0.0, 0.48), (0.75, 0.48)],
            [(0.75, 0.48), (1.0, 0.64)],
            [(1.0, 0.64), (1.0, 0.84)],
            [(1.0, 0.84), (0.75, 1.0)],
            [(0.75, 1.0), (0.0, 1.0)],
        ],
        'C' => &[
            [(1.0, 0.18), (0.72, 0.0)],
            [(0.72, 0.0), (0.28, 0.0)],
            [(0.28, 0.0), (0.0, 0.22)],
            [(0.0, 0.22), (0.0, 0.78)],
            [(0.0, 0.78), (0.28, 1.0)],
            [(0.28, 1.0), (0.72, 1.0)],
            [(0.72, 1.0), (1.0, 0.82)],
        ],
        'D' => &[
            [(0.0, 0.0), (0.0, 1.0)],
            [(0.0, 0.0), (0.65, 0.0)],
            [(0.65, 0.0), (1.0, 0.24)],
            [(1.0, 0.24), (1.0, 0.76)],
            [(1.0, 0.76), (0.65, 1.0)],
            [(0.65, 1.0), (0.0, 1.0)],
        ],
        'E' => &[
            [(0.0, 0.0), (0.0, 1.0)],
            [(0.0, 0.0), (1.0, 0.0)],
            [(0.0, 0.5), (0.82, 0.5)],
            [(0.0, 1.0), (1.0, 1.0)],
        ],
        'F' => &[
            [(0.0, 0.0), (0.0, 1.0)],
            [(0.0, 0.0), (1.0, 0.0)],
            [(0.0, 0.5), (0.82, 0.5)],
        ],
        'G' => &[
            [(1.0, 0.18), (0.72, 0.0)],
            [(0.72, 0.0), (0.28, 0.0)],
            [(0.28, 0.0), (0.0, 0.22)],
            [(0.0, 0.22), (0.0, 0.78)],
            [(0.0, 0.78), (0.28, 1.0)],
            [(0.28, 1.0), (0.78, 1.0)],
            [(0.78, 1.0), (1.0, 0.78)],
            [(1.0, 0.78), (1.0, 0.52)],
            [(1.0, 0.52), (0.55, 0.52)],
        ],
        'H' => &[
            [(0.0, 0.0), (0.0, 1.0)],
            [(1.0, 0.0), (1.0, 1.0)],
            [(0.0, 0.5), (1.0, 0.5)],
        ],
        'I' => &[
            [(0.15, 0.0), (0.85, 0.0)],
            [(0.5, 0.0), (0.5, 1.0)],
            [(0.15, 1.0), (0.85, 1.0)],
        ],
        'J' => &[
            [(0.2, 0.0), (1.0, 0.0)],
            [(0.78, 0.0), (0.78, 0.78)],
            [(0.78, 0.78), (0.52, 1.0)],
            [(0.52, 1.0), (0.22, 1.0)],
            [(0.22, 1.0), (0.0, 0.78)],
        ],
        'K' => &[
            [(0.0, 0.0), (0.0, 1.0)],
            [(1.0, 0.0), (0.0, 0.55)],
            [(0.25, 0.42), (1.0, 1.0)],
        ],
        'L' => &[[(0.0, 0.0), (0.0, 1.0)], [(0.0, 1.0), (1.0, 1.0)]],
        'M' => &[
            [(0.0, 1.0), (0.0, 0.0)],
            [(0.0, 0.0), (0.5, 0.55)],
            [(0.5, 0.55), (1.0, 0.0)],
            [(1.0, 0.0), (1.0, 1.0)],
        ],
        'N' => &[
            [(0.0, 1.0), (0.0, 0.0)],
            [(0.0, 0.0), (1.0, 1.0)],
            [(1.0, 1.0), (1.0, 0.0)],
        ],
        'O' => &[
            [(0.25, 0.0), (0.75, 0.0)],
            [(0.75, 0.0), (1.0, 0.22)],
            [(1.0, 0.22), (1.0, 0.78)],
            [(1.0, 0.78), (0.75, 1.0)],
            [(0.75, 1.0), (0.25, 1.0)],
            [(0.25, 1.0), (0.0, 0.78)],
            [(0.0, 0.78), (0.0, 0.22)],
            [(0.0, 0.22), (0.25, 0.0)],
        ],
        'P' => &[
            [(0.0, 0.0), (0.0, 1.0)],
            [(0.0, 0.0), (0.75, 0.0)],
            [(0.75, 0.0), (1.0, 0.16)],
            [(1.0, 0.16), (1.0, 0.38)],
            [(1.0, 0.38), (0.75, 0.54)],
            [(0.75, 0.54), (0.0, 0.54)],
        ],
        'Q' => &[
            [(0.25, 0.0), (0.75, 0.0)],
            [(0.75, 0.0), (1.0, 0.22)],
            [(1.0, 0.22), (1.0, 0.72)],
            [(1.0, 0.72), (0.72, 1.0)],
            [(0.72, 1.0), (0.25, 1.0)],
            [(0.25, 1.0), (0.0, 0.78)],
            [(0.0, 0.78), (0.0, 0.22)],
            [(0.0, 0.22), (0.25, 0.0)],
            [(0.58, 0.68), (1.0, 1.0)],
        ],
        'R' => &[
            [(0.0, 0.0), (0.0, 1.0)],
            [(0.0, 0.0), (0.75, 0.0)],
            [(0.75, 0.0), (1.0, 0.16)],
            [(1.0, 0.16), (1.0, 0.36)],
            [(1.0, 0.36), (0.75, 0.52)],
            [(0.75, 0.52), (0.0, 0.52)],
            [(0.55, 0.52), (1.0, 1.0)],
        ],
        'S' => &[
            [(1.0, 0.16), (0.75, 0.0)],
            [(0.75, 0.0), (0.25, 0.0)],
            [(0.25, 0.0), (0.0, 0.18)],
            [(0.0, 0.18), (0.0, 0.36)],
            [(0.0, 0.36), (0.25, 0.48)],
            [(0.25, 0.48), (0.75, 0.52)],
            [(0.75, 0.52), (1.0, 0.66)],
            [(1.0, 0.66), (1.0, 0.84)],
            [(1.0, 0.84), (0.75, 1.0)],
            [(0.75, 1.0), (0.25, 1.0)],
            [(0.25, 1.0), (0.0, 0.84)],
        ],
        'T' => &[[(0.0, 0.0), (1.0, 0.0)], [(0.5, 0.0), (0.5, 1.0)]],
        'U' => &[
            [(0.0, 0.0), (0.0, 0.76)],
            [(0.0, 0.76), (0.25, 1.0)],
            [(0.25, 1.0), (0.75, 1.0)],
            [(0.75, 1.0), (1.0, 0.76)],
            [(1.0, 0.76), (1.0, 0.0)],
        ],
        'V' => &[[(0.0, 0.0), (0.5, 1.0)], [(0.5, 1.0), (1.0, 0.0)]],
        'W' => &[
            [(0.0, 0.0), (0.22, 1.0)],
            [(0.22, 1.0), (0.5, 0.42)],
            [(0.5, 0.42), (0.78, 1.0)],
            [(0.78, 1.0), (1.0, 0.0)],
        ],
        'X' => &[[(0.0, 0.0), (1.0, 1.0)], [(1.0, 0.0), (0.0, 1.0)]],
        'Y' => &[
            [(0.0, 0.0), (0.5, 0.48)],
            [(1.0, 0.0), (0.5, 0.48)],
            [(0.5, 0.48), (0.5, 1.0)],
        ],
        'Z' => &[
            [(0.0, 0.0), (1.0, 0.0)],
            [(1.0, 0.0), (0.0, 1.0)],
            [(0.0, 1.0), (1.0, 1.0)],
        ],
        '0' => &[
            [(0.25, 0.0), (0.75, 0.0)],
            [(0.75, 0.0), (1.0, 0.22)],
            [(1.0, 0.22), (1.0, 0.78)],
            [(1.0, 0.78), (0.75, 1.0)],
            [(0.75, 1.0), (0.25, 1.0)],
            [(0.25, 1.0), (0.0, 0.78)],
            [(0.0, 0.78), (0.0, 0.22)],
            [(0.0, 0.22), (0.25, 0.0)],
            [(0.18, 0.82), (0.82, 0.18)],
        ],
        '1' => &[
            [(0.22, 0.22), (0.55, 0.0)],
            [(0.55, 0.0), (0.55, 1.0)],
            [(0.18, 1.0), (0.9, 1.0)],
        ],
        '2' => &[
            [(0.0, 0.22), (0.25, 0.0)],
            [(0.25, 0.0), (0.75, 0.0)],
            [(0.75, 0.0), (1.0, 0.22)],
            [(1.0, 0.22), (1.0, 0.4)],
            [(1.0, 0.4), (0.0, 1.0)],
            [(0.0, 1.0), (1.0, 1.0)],
        ],
        '3' => &[
            [(0.0, 0.16), (0.25, 0.0)],
            [(0.25, 0.0), (0.75, 0.0)],
            [(0.75, 0.0), (1.0, 0.18)],
            [(1.0, 0.18), (1.0, 0.36)],
            [(1.0, 0.36), (0.72, 0.48)],
            [(0.35, 0.48), (0.72, 0.48)],
            [(0.72, 0.48), (1.0, 0.62)],
            [(1.0, 0.62), (1.0, 0.82)],
            [(1.0, 0.82), (0.75, 1.0)],
            [(0.75, 1.0), (0.25, 1.0)],
            [(0.25, 1.0), (0.0, 0.84)],
        ],
        '4' => &[
            [(0.75, 1.0), (0.75, 0.0)],
            [(0.75, 0.0), (0.0, 0.65)],
            [(0.0, 0.65), (1.0, 0.65)],
        ],
        '5' => &[
            [(1.0, 0.0), (0.0, 0.0)],
            [(0.0, 0.0), (0.0, 0.46)],
            [(0.0, 0.46), (0.75, 0.46)],
            [(0.75, 0.46), (1.0, 0.62)],
            [(1.0, 0.62), (1.0, 0.82)],
            [(1.0, 0.82), (0.75, 1.0)],
            [(0.75, 1.0), (0.22, 1.0)],
            [(0.22, 1.0), (0.0, 0.84)],
        ],
        '6' => &[
            [(0.88, 0.12), (0.65, 0.0)],
            [(0.65, 0.0), (0.25, 0.0)],
            [(0.25, 0.0), (0.0, 0.25)],
            [(0.0, 0.25), (0.0, 0.78)],
            [(0.0, 0.78), (0.25, 1.0)],
            [(0.25, 1.0), (0.75, 1.0)],
            [(0.75, 1.0), (1.0, 0.78)],
            [(1.0, 0.78), (1.0, 0.6)],
            [(1.0, 0.6), (0.75, 0.46)],
            [(0.75, 0.46), (0.0, 0.46)],
        ],
        '7' => &[
            [(0.0, 0.0), (1.0, 0.0)],
            [(1.0, 0.0), (0.35, 1.0)],
        ],
        '8' => &[
            [(0.25, 0.0), (0.75, 0.0)],
            [(0.75, 0.0), (0.95, 0.16)],
            [(0.95, 0.16), (0.95, 0.34)],
            [(0.95, 0.34), (0.75, 0.48)],
            [(0.25, 0.48), (0.75, 0.48)],
            [(0.25, 0.48), (0.05, 0.34)],
            [(0.05, 0.34), (0.05, 0.16)],
            [(0.05, 0.16), (0.25, 0.0)],
            [(0.75, 0.48), (1.0, 0.64)],
            [(1.0, 0.64), (1.0, 0.84)],
            [(1.0, 0.84), (0.75, 1.0)],
            [(0.75, 1.0), (0.25, 1.0)],
            [(0.25, 1.0), (0.0, 0.84)],
            [(0.0, 0.84), (0.0, 0.64)],
            [(0.0, 0.64), (0.25, 0.48)],
        ],
        '9' => &[
            [(1.0, 0.52), (0.25, 0.52)],
            [(0.25, 0.52), (0.0, 0.36)],
            [(0.0, 0.36), (0.0, 0.18)],
            [(0.0, 0.18), (0.25, 0.0)],
            [(0.25, 0.0), (0.75, 0.0)],
            [(0.75, 0.0), (1.0, 0.2)],
            [(1.0, 0.2), (1.0, 0.78)],
            [(1.0, 0.78), (0.72, 1.0)],
            [(0.72, 1.0), (0.22, 1.0)],
        ],
        '+' => &[[(0.5, 0.15), (0.5, 0.85)], [(0.1, 0.5), (0.9, 0.5)]],
        '-' => &[[(0.1, 0.5), (0.9, 0.5)]],
        '/' => &[[(0.1, 1.0), (0.9, 0.0)]],
        '^' => &[[(0.0, 0.7), (0.5, 0.2)], [(0.5, 0.2), (1.0, 0.7)]],
        '<' => &[[(0.85, 0.1), (0.15, 0.5)], [(0.15, 0.5), (0.85, 0.9)]],
        '>' => &[[(0.15, 0.1), (0.85, 0.5)], [(0.85, 0.5), (0.15, 0.9)]],
        _ => &[
            [(0.1, 0.1), (0.9, 0.1)],
            [(0.9, 0.1), (0.9, 0.9)],
            [(0.9, 0.9), (0.1, 0.9)],
            [(0.1, 0.9), (0.1, 0.1)],
        ],
    }
}
