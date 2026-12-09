//! The compile splash frame, composed on the CPU in the drawable's BGRA8
//! layout: the title's splash image fitted into the drawable (aspect kept,
//! centered on a dark ground), a light shade over the bottom quarter, a
//! full-width progress bar near the bottom, and the status line just above
//! the bar's left end in white with a black outline (no card behind it).
//! The fitted image and shade are made once per drawable size; each frame
//! only repaints the bar and the line.

use super::metal_splash_png::RgbaImage;

/// RGB colors.
const BACKGROUND: [u8; 3] = [8, 8, 12];
const FILL_FROM: [u8; 3] = [255, 70, 140];
const FILL_TO: [u8; 3] = [255, 170, 60];
const TEXT: [u8; 3] = [255, 255, 255];
const OUTLINE: [u8; 3] = [0, 0, 0];
/// How much of the image shows through the unfilled track, in 256ths.
const TRACK_KEEP: u64 = 96;
/// How dark the shade gets at the bottom row, in 256ths of the image.
const SHADE_MIN: u64 = 176;
/// The largest canvas side made, on each axis: 4096 x 4096 BGRA8 is 64 MiB,
/// held twice (the base and a frame).
pub(super) const MAX_SIDE: u32 = 4096;

/// Font glyphs are [`GLYPH_W`] x [`GLYPH_H`] font pixels, [`ADVANCE`] apart.
const GLYPH_W: u32 = 5;
const GLYPH_H: u32 = 7;
const ADVANCE: u32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Rect {
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) width: u32,
    pub(super) height: u32,
}

/// Where a `source`-sized image goes in `target`: as large as fits with its
/// aspect kept, centered. `None` when either size is empty.
pub(super) fn fit(source: [u32; 2], target: [u32; 2]) -> Option<Rect> {
    let [sw, sh] = source.map(u64::from);
    let [tw, th] = target.map(u64::from);
    if sw == 0 || sh == 0 || tw == 0 || th == 0 {
        return None;
    }
    let (w, h) = if sw * th >= sh * tw {
        (tw, (sh * tw / sw).max(1))
    } else {
        ((sw * th / sh).max(1), th)
    };
    Some(Rect { x: ((tw - w) / 2) as u32, y: ((th - h) / 2) as u32, width: w as u32, height: h as u32 })
}

/// The progress track: the full width less a 2.5% inset per side, 8 pixels
/// tall at 1080p, near the bottom. `None` on a canvas too small for one.
pub(super) fn bar(width: u32, height: u32) -> Option<Rect> {
    if width < 4 || height < 4 {
        return None;
    }
    let track_height = (height / 135).max(2);
    let margin = width / 40;
    let gap = (height / 24).max(track_height);
    Some(Rect {
        x: margin,
        y: height.saturating_sub(gap + track_height),
        width: width - 2 * margin,
        height: track_height,
    })
}

/// Filled pixels of a `track`-wide bar at `progress` (0 to 1; anything
/// else is clamped, NaN is empty). Below 1 the last pixel stays unfilled,
/// so a bar whose line reads 99% never looks complete.
pub(super) fn fill_width(track: u32, progress: f32) -> u32 {
    if progress.is_nan() {
        return 0;
    }
    let progress = progress.clamp(0.0, 1.0);
    let filled = ((progress * track as f32).round() as u32).min(track);
    if progress < 1.0 { filled.min(track.saturating_sub(1)) } else { filled }
}

/// The status line's placement: its glyph box (outline excluded) and the
/// size of one font pixel and of the outline, in canvas pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TextLayout {
    pub(super) x: i64,
    pub(super) y: i64,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) scale: u32,
    pub(super) outline: u32,
}

/// The outline around a glyph drawn at `scale`: 2 pixels at 1080p (scale 3).
fn outline_for(scale: u32) -> u32 {
    (scale * 2).div_ceil(3)
}

/// Lays `chars` glyphs out above the left end of `bar`: 3 canvas pixels
/// per font pixel at 1080p, smaller when the line would run past the bar.
/// `None` for an empty line.
pub(super) fn text_layout(bar: Rect, canvas_height: u32, chars: usize) -> Option<TextLayout> {
    if chars == 0 {
        return None;
    }
    let chars = u32::try_from(chars).unwrap_or(u32::MAX);
    let width_at = |scale: u32| chars.saturating_mul(ADVANCE).saturating_sub(ADVANCE - GLYPH_W).saturating_mul(scale);
    let mut scale = (canvas_height / 360).max(1);
    while scale > 1 && width_at(scale) > bar.width {
        scale -= 1;
    }
    let outline = outline_for(scale);
    let height = GLYPH_H * scale;
    let gap = 3 * scale + outline;
    Some(TextLayout {
        x: i64::from(bar.x),
        y: i64::from(bar.y) - i64::from(gap) - i64::from(height),
        width: width_at(scale),
        height,
        scale,
        outline,
    })
}

pub(super) struct Canvas {
    width: u32,
    height: u32,
    base: Vec<u8>,
    bar: Option<Rect>,
    scratch: TextScratch,
}

/// The status line's masks, kept across frames so a frame allocates
/// nothing once they have grown to the line's size.
#[derive(Default)]
struct TextScratch {
    /// Glyph coverage over the text box plus the outline on every side.
    glyphs: Vec<bool>,
    /// `glyphs` grown by the outline across each row.
    across: Vec<bool>,
}

impl Canvas {
    /// `None`, before anything is allocated, when either side exceeds [`MAX_SIDE`].
    pub(super) fn new(image: Option<&RgbaImage>, width: u32, height: u32) -> Option<Self> {
        if width > MAX_SIDE || height > MAX_SIDE {
            return None;
        }
        let mut base = bgra(BACKGROUND).repeat(width as usize * height as usize);
        if let Some(image) = image
            && let Some(rect) = fit([image.width, image.height], [width, height])
        {
            draw_scaled(&mut base, width, image, rect);
        }
        shade(&mut base, width, height);
        Some(Self { width, height, base, bar: bar(width, height), scratch: TextScratch::default() })
    }

    pub(super) fn size(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    /// The frame at `progress` with the status line `text` into `out`:
    /// `width * height * 4` bytes, BGRA.
    pub(super) fn frame_into(&mut self, progress: f32, text: &str, out: &mut Vec<u8>) {
        out.clear();
        out.extend_from_slice(&self.base);
        let Some(bar) = self.bar else { return };
        let filled = fill_width(bar.width, progress);
        let row_bytes = self.width as usize * 4;
        for y in bar.y..bar.y + bar.height {
            let row = &mut out[y as usize * row_bytes..][..row_bytes];
            for x in 0..bar.width {
                let at = (bar.x + x) as usize * 4;
                let px = &mut row[at..at + 4];
                if x < filled {
                    px.copy_from_slice(&bgra(gradient(x, bar.width)));
                } else {
                    // The unfilled track darkens the art under it.
                    for c in &mut px[..3] {
                        *c = (u64::from(*c) * TRACK_KEEP / 256) as u8;
                    }
                }
            }
        }
        // Glyphs past the canvas's right edge are never drawn: cut them off
        // here so an overlong line cannot grow the text mask.
        let fits = (self.width / ADVANCE + 1) as usize;
        let text = text.char_indices().nth(fits).map_or(text, |(end, _)| &text[..end]);
        if let Some(layout) = text_layout(bar, self.height, text.chars().count()) {
            draw_text(out, self.width, self.height, text, layout, &mut self.scratch);
        }
    }
}

fn bgra([r, g, b]: [u8; 3]) -> [u8; 4] {
    [b, g, r, 255]
}

/// The fill color `x` pixels into a `width`-wide bar.
fn gradient(x: u32, width: u32) -> [u8; 3] {
    let span = i64::from(width.saturating_sub(1).max(1));
    let x = i64::from(x).min(span);
    std::array::from_fn(|c| {
        let (from, to) = (i64::from(FILL_FROM[c]), i64::from(FILL_TO[c]));
        (from + (to - from) * x / span) as u8
    })
}

/// Draws `text` at `layout`: white glyphs, each ringed by a black outline
/// `layout.outline` pixels wide; nothing behind them. Clipped to the canvas.
/// The masks live in `scratch`, cleared here, so no frame allocates them.
fn draw_text(out: &mut [u8], width: u32, height: u32, text: &str, layout: TextLayout, scratch: &mut TextScratch) {
    let pad = layout.outline as usize;
    let (mw, mh) = (layout.width as usize + 2 * pad, layout.height as usize + 2 * pad);
    let TextScratch { glyphs, across } = scratch;
    glyphs.clear();
    glyphs.resize(mw * mh, false);
    let scale = layout.scale as usize;
    for (i, ch) in text.chars().enumerate() {
        let left = pad + i * (ADVANCE as usize) * scale;
        for (row, bits) in glyph(ch).into_iter().enumerate() {
            for col in 0..GLYPH_W as usize {
                if bits & (0x10 >> col) == 0 {
                    continue;
                }
                for dy in 0..scale {
                    let y = pad + row * scale + dy;
                    let x = left + col * scale;
                    glyphs[y * mw + x..][..scale].fill(true);
                }
            }
        }
    }
    // The outline: the coverage grown by `pad` (separable square dilation).
    across.clear();
    across.resize(mw * mh, false);
    for y in 0..mh {
        let row = &glyphs[y * mw..][..mw];
        for x in 0..mw {
            across[y * mw + x] = row[x.saturating_sub(pad)..(x + pad + 1).min(mw)].contains(&true);
        }
    }
    let row_bytes = width as usize * 4;
    let (ox, oy) = (layout.x - pad as i64, layout.y - pad as i64);
    for y in 0..mh {
        let cy = oy + y as i64;
        if cy < 0 || cy >= i64::from(height) {
            continue;
        }
        for x in 0..mw {
            let cx = ox + x as i64;
            if cx < 0 || cx >= i64::from(width) {
                continue;
            }
            let color = if glyphs[y * mw + x] {
                TEXT
            } else if (y.saturating_sub(pad)..(y + pad + 1).min(mh)).any(|yy| across[yy * mw + x]) {
                OUTLINE
            } else {
                continue;
            };
            let at = cy as usize * row_bytes + cx as usize * 4;
            out[at..at + 4].copy_from_slice(&bgra(color));
        }
    }
}

/// A 5x7 glyph, one row per byte from the top, bit 4 the leftmost column.
/// Printable ASCII the status line uses; anything else draws as `?`.
fn glyph(ch: char) -> [u8; 7] {
    match ch {
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        'd' => [0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11],
        'n' => [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x00, 0x0D, 0x13, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0E, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '/' => [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x0C, 0x04, 0x08],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        '\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        _ => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
    }
}

/// Box-filters `image` into `rect` of the canvas, over the background by
/// the image's alpha. Each canvas pixel averages the image pixels it covers
/// (at least one), so any scale works.
fn draw_scaled(base: &mut [u8], canvas_width: u32, image: &RgbaImage, rect: Rect) {
    let (iw, ih) = (u64::from(image.width), u64::from(image.height));
    if image.rgba.len() as u64 != iw * ih * 4 {
        return;
    }
    let span = |d: u64, source: u64, target: u64| {
        let lo = d * source / target;
        (lo, ((d + 1) * source / target).clamp(lo + 1, source))
    };
    let (rw, rh) = (u64::from(rect.width), u64::from(rect.height));
    for dy in 0..rh {
        let (y0, y1) = span(dy, ih, rh);
        for dx in 0..rw {
            let (x0, x1) = span(dx, iw, rw);
            // Alpha-weighted color sums and the alpha sum.
            let (mut color, mut alpha) = ([0u64; 3], 0u64);
            for sy in y0..y1 {
                let row = &image.rgba[(sy * iw * 4) as usize..][..(iw * 4) as usize];
                for px in row[(x0 * 4) as usize..(x1 * 4) as usize].chunks_exact(4) {
                    let a = u64::from(px[3]);
                    for c in 0..3 {
                        color[c] += u64::from(px[c]) * a;
                    }
                    alpha += a;
                }
            }
            let full = 255 * (y1 - y0) * (x1 - x0);
            let rgb: [u8; 3] = std::array::from_fn(|c| {
                ((color[c] + u64::from(BACKGROUND[c]) * (full - alpha)) / full) as u8
            });
            let at = ((u64::from(rect.y) + dy) * u64::from(canvas_width) + u64::from(rect.x) + dx) as usize * 4;
            base[at..at + 4].copy_from_slice(&bgra(rgb));
        }
    }
}

/// Lightly darkens the bottom quarter, more toward the bottom row: a soft
/// gradient under the line and bar, never a card.
fn shade(base: &mut [u8], width: u32, height: u32) {
    let rows = u64::from(height / 4);
    if rows == 0 {
        return;
    }
    let start = u64::from(height) - rows;
    let row_bytes = width as usize * 4;
    for y in start..u64::from(height) {
        let factor = 256 - (256 - SHADE_MIN) * (y - start + 1) / rows;
        for px in base[y as usize * row_bytes..][..row_bytes].chunks_exact_mut(4) {
            for c in &mut px[..3] {
                *c = (u64::from(*c) * factor / 256) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(width: u32, height: u32, rgba: [u8; 4]) -> RgbaImage {
        RgbaImage { width, height, rgba: rgba.repeat(width as usize * height as usize) }
    }

    fn px(frame: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let at = (y * width + x) as usize * 4;
        [frame[at], frame[at + 1], frame[at + 2], frame[at + 3]]
    }

    fn frame(canvas: &mut Canvas, progress: f32) -> Vec<u8> {
        framed(canvas, progress, "")
    }

    fn framed(canvas: &mut Canvas, progress: f32, text: &str) -> Vec<u8> {
        let mut out = Vec::new();
        canvas.frame_into(progress, text, &mut out);
        out
    }

    /// The base pixel under the unfilled track.
    fn track_over(base: [u8; 4]) -> [u8; 4] {
        let keep = |c: u8| (u64::from(c) * TRACK_KEEP / 256) as u8;
        [keep(base[0]), keep(base[1]), keep(base[2]), 255]
    }

    #[test]
    fn fit_keeps_aspect_and_centers() {
        assert_eq!(fit([1920, 1080], [1280, 720]), Some(Rect { x: 0, y: 0, width: 1280, height: 720 }));
        // Wider image: bars above and below.
        assert_eq!(fit([1920, 1080], [1024, 768]), Some(Rect { x: 0, y: 96, width: 1024, height: 576 }));
        // Taller image: bars left and right.
        assert_eq!(fit([1080, 1920], [1280, 720]), Some(Rect { x: 437, y: 0, width: 405, height: 720 }));
        // Small images grow to fit.
        assert_eq!(fit([16, 9], [1280, 720]), Some(Rect { x: 0, y: 0, width: 1280, height: 720 }));
        // Extreme aspects keep at least one pixel.
        assert_eq!(fit([1, 100_000], [1000, 10]), Some(Rect { x: 499, y: 0, width: 1, height: 10 }));
        assert_eq!(fit([100_000, 1], [10, 1000]), Some(Rect { x: 0, y: 499, width: 10, height: 1 }));
        assert_eq!(fit([0, 9], [1280, 720]), None);
        assert_eq!(fit([16, 9], [0, 720]), None);
    }

    #[test]
    fn bar_sits_near_the_bottom_inside_the_canvas() {
        assert_eq!(bar(1280, 720), Some(Rect { x: 32, y: 685, width: 1216, height: 5 }));
        assert_eq!(bar(3, 100), None);
        assert_eq!(bar(100, 3), None);
        for (w, h) in [(4, 4), (5, 9), (640, 360), (1920, 1080), (3840, 2160), (100, 4000), (4000, 100)] {
            let bar = bar(w, h).unwrap();
            assert!(bar.width > 0 && bar.height > 0);
            assert!(bar.x + bar.width <= w && bar.y + bar.height <= h, "{w}x{h}: {bar:?}");
        }
    }

    #[test]
    fn bar_spans_the_full_width_less_a_small_inset() {
        // 1080p: 48 px (2.5%) per side, 8 px tall, 45 px above the bottom.
        assert_eq!(bar(1920, 1080), Some(Rect { x: 48, y: 1027, width: 1824, height: 8 }));
        assert_eq!(bar(3840, 2160), Some(Rect { x: 96, y: 2054, width: 3648, height: 16 }));
        for (w, h) in [(640, 360), (1280, 720), (1920, 1080), (2560, 1440), (3840, 2160), (4096, 2304)] {
            let bar = bar(w, h).unwrap();
            // Centered, at least 94% of the width, a thin line in the bottom tenth.
            assert_eq!(bar.x, w - bar.x - bar.width, "{w}x{h}");
            assert!(u64::from(bar.width) * 100 >= u64::from(w) * 94, "{w}x{h}: {bar:?}");
            assert!(bar.height >= 2 && bar.height <= h / 100, "{w}x{h}: {bar:?}");
            assert!(bar.y >= h - h / 10, "{w}x{h}: {bar:?}");
        }
    }

    #[test]
    fn fill_width_clamps_progress() {
        assert_eq!(fill_width(1000, 0.0), 0);
        assert_eq!(fill_width(1000, 0.5), 500);
        assert_eq!(fill_width(1000, 1.0), 1000);
        assert_eq!(fill_width(1000, 1.5), 1000);
        assert_eq!(fill_width(1000, -0.5), 0);
        assert_eq!(fill_width(1000, f32::NAN), 0);
        assert_eq!(fill_width(1000, f32::INFINITY), 1000);
        assert_eq!(fill_width(0, 0.5), 0);
        // Short of 1 the last pixel stays empty, however close: 99% reads
        // 99%, never a full bar.
        assert_eq!(fill_width(1000, 0.9999), 999);
        assert_eq!(fill_width(1000, 0.99), 990);
        assert_eq!(fill_width(1824, 0.9997), 1823);
        assert_eq!(fill_width(1, 0.5), 0);
        assert_eq!(fill_width(1, 1.0), 1);
    }

    #[test]
    fn bar_fills_with_progress() {
        let mut canvas = Canvas::new(Some(&solid(16, 9, [200, 0, 0, 255])), 320, 180).unwrap();
        let bar = bar(320, 180).unwrap();
        let y = bar.y;
        let track = track_over(px(&canvas.base, 320, bar.x, y));
        assert_ne!(track, px(&canvas.base, 320, bar.x, y), "the track darkens the art");
        let empty = frame(&mut canvas, 0.0);
        assert!((bar.x..bar.x + bar.width).all(|x| px(&empty, 320, x, y) == track));

        let half = frame(&mut canvas, 0.5);
        let filled = fill_width(bar.width, 0.5);
        assert_eq!(px(&half, 320, bar.x, y), bgra(FILL_FROM));
        assert!((bar.x..bar.x + filled).all(|x| px(&half, 320, x, y) != track));
        assert!((bar.x + filled..bar.x + bar.width).all(|x| px(&half, 320, x, y) == track));

        let full = frame(&mut canvas, 1.0);
        assert!((bar.x..bar.x + bar.width).all(|x| px(&full, 320, x, y) != track));
        assert_eq!(px(&full, 320, bar.x + bar.width - 1, y), bgra(FILL_TO));
        // Outside the bar the frame is the same at any progress.
        assert_eq!(px(&empty, 320, 160, 90), px(&full, 320, 160, 90));
        assert_eq!(px(&empty, 320, 0, y), px(&full, 320, 0, y));
    }

    #[test]
    fn image_is_fitted_over_the_background() {
        // A wide red image in a square canvas: background above and below.
        let mut canvas = Canvas::new(Some(&solid(32, 8, [255, 0, 0, 255])), 64, 64).unwrap();
        let out = frame(&mut canvas, 0.0);
        assert_eq!(out.len(), 64 * 64 * 4);
        assert_eq!(px(&out, 64, 32, 2), bgra(BACKGROUND));
        assert_eq!(px(&out, 64, 32, 32), bgra([255, 0, 0]));
        // A tall image: background left and right.
        let mut canvas = Canvas::new(Some(&solid(8, 32, [0, 255, 0, 255])), 64, 32).unwrap();
        let out = frame(&mut canvas, 0.0);
        assert_eq!(px(&out, 64, 2, 10), bgra(BACKGROUND));
        assert_eq!(px(&out, 64, 32, 10), bgra([0, 255, 0]));
    }

    #[test]
    fn transparent_pixels_show_the_background_and_no_image_is_dark() {
        let mut canvas = Canvas::new(Some(&solid(4, 4, [255, 255, 255, 0])), 16, 16).unwrap();
        assert_eq!(px(&frame(&mut canvas, 0.0), 16, 8, 4), bgra(BACKGROUND));
        let mut canvas = Canvas::new(None, 16, 16).unwrap();
        assert_eq!(px(&frame(&mut canvas, 0.0), 16, 8, 4), bgra(BACKGROUND));
    }

    #[test]
    fn downscale_averages_and_shade_darkens_the_bottom() {
        // Alternating black and white columns average to gray.
        let mut image = solid(4, 2, [0, 0, 0, 255]);
        for x in [1, 3] {
            for y in 0..2 {
                image.rgba[(y * 4 + x) * 4..][..3].copy_from_slice(&[255, 255, 255]);
            }
        }
        let mut canvas = Canvas::new(Some(&image), 2, 1).unwrap();
        assert_eq!(px(&frame(&mut canvas, 0.0), 2, 0, 0), bgra([127, 127, 127]));

        let mut canvas = Canvas::new(Some(&solid(8, 8, [200, 200, 200, 255])), 8, 8).unwrap();
        let out = frame(&mut canvas, 0.0);
        assert_eq!(px(&out, 8, 4, 0), bgra([200, 200, 200]));
        let bottom = px(&out, 8, 4, 7);
        assert!(bottom[0] < 200 && bottom[0] == (200 * SHADE_MIN / 256) as u8);
    }

    #[test]
    fn degenerate_sizes_never_panic() {
        for (w, h) in [(0, 0), (0, 5), (5, 0), (1, 1), (3, 2), (2, 3), (4, 4), (7, 1), (1, 7)] {
            for image in [None, Some(solid(1, 1, [9, 9, 9, 255])), Some(solid(500, 3, [1, 2, 3, 4]))] {
                let mut canvas = Canvas::new(image.as_ref(), w, h).unwrap();
                assert_eq!(canvas.size(), [w, h]);
                for progress in [0.0, 0.5, 1.0, f32::NAN] {
                    assert_eq!(frame(&mut canvas, progress).len(), (w * h * 4) as usize);
                    let text = "Compiling shaders 13047/13049 (99%)  S:1 PSO:1";
                    assert_eq!(framed(&mut canvas, progress, text).len(), (w * h * 4) as usize);
                }
            }
        }
        // A malformed image (pixels do not match its size) is skipped.
        let bad = RgbaImage { width: 4, height: 4, rgba: vec![255; 8] };
        let mut canvas = Canvas::new(Some(&bad), 8, 8).unwrap();
        assert_eq!(px(&frame(&mut canvas, 0.0), 8, 4, 0), bgra(BACKGROUND));
    }

    #[test]
    fn oversized_canvases_are_refused_before_allocation() {
        assert!(Canvas::new(None, MAX_SIDE, 1).is_some_and(|canvas| canvas.size() == [MAX_SIDE, 1]));
        assert!(Canvas::new(None, 1, MAX_SIDE).is_some_and(|canvas| canvas.size() == [1, MAX_SIDE]));
        for (w, h) in [(MAX_SIDE + 1, 1), (1, MAX_SIDE + 1), (u32::MAX, u32::MAX), (100_000, 2)] {
            assert!(Canvas::new(None, w, h).is_none(), "{w}x{h}");
        }
    }

    const STATUS: &str = "Compiling shaders 13047/13049 (99%)  S:1 PSO:1";

    #[test]
    fn status_line_sits_above_the_bar_left_end() {
        let track = bar(1920, 1080).unwrap();
        let layout = text_layout(track, 1080, STATUS.chars().count()).unwrap();
        // 3 px per font pixel and a 2 px outline at 1080p.
        assert_eq!(layout, TextLayout { x: 48, y: 995, width: (46 * 6 - 1) * 3, height: 21, scale: 3, outline: 2 });
        // Clear of the bar, outline included.
        assert!(layout.y + i64::from(layout.height + layout.outline) < i64::from(track.y));
        assert_eq!(text_layout(track, 1080, 0), None);
        // 4K doubles it; a line too long for the bar shrinks, down to 1 px.
        assert_eq!(text_layout(bar(3840, 2160).unwrap(), 2160, 46).unwrap().scale, 6);
        let narrow = bar(640, 1080).unwrap();
        let shrunk = text_layout(narrow, 1080, 46).unwrap();
        assert_eq!((shrunk.scale, shrunk.outline), (2, 2));
        assert!(shrunk.width <= narrow.width);
        assert_eq!(text_layout(narrow, 1080, 400).unwrap().scale, 1);
        assert_eq!(outline_for(1), 1);
        assert_eq!(outline_for(6), 4);
    }

    #[test]
    fn status_line_is_white_with_a_black_outline_and_no_card() {
        let (w, h) = (1920, 1080);
        let mut canvas = Canvas::new(Some(&solid(16, 9, [150, 120, 200, 255])), w, h).unwrap();
        let plain = framed(&mut canvas, 0.99, "");
        let text = framed(&mut canvas, 0.99, STATUS);
        let layout = text_layout(bar(w, h).unwrap(), h, STATUS.chars().count()).unwrap();
        let pad = i64::from(layout.outline);
        let (white, black) = (bgra(TEXT), bgra(OUTLINE));
        let (mut whites, mut blacks) = (0, 0);
        for y in 0..h {
            for x in 0..w {
                let (before, after) = (px(&plain, w, x, y), px(&text, w, x, y));
                if before == after {
                    continue;
                }
                // Only glyph and outline pixels change, all inside the
                // outlined text box: nothing behind the line.
                let (x, y) = (i64::from(x), i64::from(y));
                assert!(x >= layout.x - pad && x < layout.x + i64::from(layout.width) + pad, "{x},{y}");
                assert!(y >= layout.y - pad && y < layout.y + i64::from(layout.height) + pad, "{x},{y}");
                if after == white {
                    whites += 1;
                } else {
                    assert_eq!(after, black, "{x},{y}");
                    blacks += 1;
                }
            }
        }
        assert!(whites > 0 && blacks > whites, "{whites} white, {blacks} black");
        // `C` (top row .###.): white glyph pixels, then exactly 2 px of
        // outline above and to the left, then the art again.
        let (x0, y0) = (layout.x as u32, layout.y as u32);
        assert_eq!(px(&text, w, x0 + 3, y0), white);
        assert_eq!(px(&text, w, x0 + 3, y0 - 1), black);
        assert_eq!(px(&text, w, x0 + 3, y0 - 2), black);
        assert_eq!(px(&text, w, x0 + 3, y0 - 3), px(&plain, w, x0 + 3, y0 - 3));
        assert_eq!(px(&text, w, x0 + 2, y0), black);
        assert_eq!(px(&text, w, x0 + 1, y0), black);
        assert_eq!(px(&text, w, x0, y0), px(&plain, w, x0, y0));
        // The space between words is untouched in its middle.
        let space = layout.x as u32 + 9 * 6 * 3 + 7;
        assert_eq!(px(&text, w, space, y0 + 10), px(&plain, w, space, y0 + 10));
        // The bar below is unchanged by the line.
        let bar = bar(w, h).unwrap();
        assert_eq!(&text[(bar.y * w * 4) as usize..], &plain[(bar.y * w * 4) as usize..]);
    }

    #[test]
    fn small_canvas_text_is_one_pixel_glyphs_with_a_one_pixel_outline() {
        let mut canvas = Canvas::new(Some(&solid(16, 9, [200, 200, 200, 255])), 320, 180).unwrap();
        let out = framed(&mut canvas, 0.0, "I");
        let plain = frame(&mut canvas, 0.0);
        let layout = text_layout(bar(320, 180).unwrap(), 180, 1).unwrap();
        assert_eq!((layout.scale, layout.outline, layout.x, layout.y), (1, 1, 8, 160));
        let (x, y) = (8, 160);
        // `I`: rows .###. / ..#.. ; glyph white, its ring black, beyond it the art.
        assert_eq!(px(&out, 320, x + 2, y), bgra(TEXT));
        assert_eq!(px(&out, 320, x + 2, y + 1), bgra(TEXT));
        assert_eq!(px(&out, 320, x + 1, y + 1), bgra(OUTLINE));
        assert_eq!(px(&out, 320, x, y), bgra(OUTLINE));
        assert_eq!(px(&out, 320, x + 2, y - 1), bgra(OUTLINE));
        assert_eq!(px(&out, 320, x + 2, y - 2), px(&plain, 320, x + 2, y - 2));
        assert_eq!(px(&out, 320, x - 2, y), px(&plain, 320, x - 2, y));
    }

    #[test]
    fn overlong_and_unknown_text_is_clipped_not_panicking() {
        let mut canvas = Canvas::new(None, 64, 360).unwrap();
        let long = "Compiling shaders 13047/13049 (99%)  S:1 PSO:1 ".repeat(1_000);
        assert_eq!(framed(&mut canvas, 0.5, &long).len(), 64 * 360 * 4);
        // Unknown characters draw as `?`.
        assert_eq!(glyph('\u{e9}'), glyph('?'));
        assert_eq!(framed(&mut canvas, 0.5, "\u{e9}\u{1F600}").len(), 64 * 360 * 4);
        // Every glyph the status line uses is distinct from `?`.
        for ch in "Compiling shaders 0123456789/()%:SPO".chars().filter(|&c| c != '?') {
            assert_ne!(glyph(ch), glyph('?'), "{ch:?}");
        }
    }

    #[test]
    fn text_masks_are_reused_across_frames() {
        let mut canvas = Canvas::new(Some(&solid(16, 9, [90, 140, 60, 255])), 1920, 1080).unwrap();
        let first = framed(&mut canvas, 0.5, STATUS);
        let (glyphs, across) = (canvas.scratch.glyphs.as_ptr(), canvas.scratch.across.as_ptr());
        let capacity = (canvas.scratch.glyphs.capacity(), canvas.scratch.across.capacity());
        assert!(capacity.0 > 0 && capacity.1 > 0);
        // The same line again, and a shorter one: no mask is reallocated.
        assert_eq!(framed(&mut canvas, 0.5, STATUS), first);
        let short = framed(&mut canvas, 0.5, "Compiling shaders 1/2 (50%)  S:1 PSO:0");
        assert_eq!((canvas.scratch.glyphs.as_ptr(), canvas.scratch.across.as_ptr()), (glyphs, across));
        assert_eq!((canvas.scratch.glyphs.capacity(), canvas.scratch.across.capacity()), capacity);
        // Reused masks carry nothing over: a fresh canvas draws the same.
        let mut fresh = Canvas::new(Some(&solid(16, 9, [90, 140, 60, 255])), 1920, 1080).unwrap();
        assert_eq!(framed(&mut fresh, 0.5, "Compiling shaders 1/2 (50%)  S:1 PSO:0"), short);
        // A frame without a line leaves the masks alone.
        framed(&mut canvas, 0.5, "");
        assert_eq!(canvas.scratch.glyphs.as_ptr(), glyphs);
    }

    #[test]
    fn a_bar_short_of_done_never_fills_the_track() {
        let mut canvas = Canvas::new(Some(&solid(16, 9, [200, 0, 0, 255])), 1920, 1080).unwrap();
        let bar = bar(1920, 1080).unwrap();
        let (y, last) = (bar.y, bar.x + bar.width - 1);
        let track = track_over(px(&canvas.base, 1920, last, y));
        // 99.97%: the line reads 99%, the bar's last pixel is still track.
        assert_eq!(px(&frame(&mut canvas, 0.9997), 1920, last, y), track);
        assert_eq!(px(&frame(&mut canvas, 1.0), 1920, last, y), bgra(FILL_TO));
    }
}
