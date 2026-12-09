//! Design tokens of XSEmu's launcher, "Direction C, Cover grid": the light and dark palettes,
//! the type scale, radii, spacing and control heights (XSEmu `launcher/src/theme/Theme.{h,cpp}`).
//!
//! Views never hard-code a colour: they take the active `Palette` and ask for a role.

use gpui::{Rgba, WindowAppearance};
use serde::{Deserialize, Serialize};

/// Control heights, widths, radii, spacing and the type scale, in points: XSEmu's whole
/// token set, whether or not every page uses each one yet.
#[allow(dead_code)]
pub mod metrics {
    pub const PAGE_ACTION: f32 = 36.;
    pub const ROW: f32 = 32.;
    pub const NAV_ITEM: f32 = 32.;
    pub const SIDEBAR: f32 = 248.;
    pub const PAGE_COLUMN: f32 = 840.;
    pub const PAGE_COLUMN_WIDE: f32 = 1120.;
    pub const SHELL_RADIUS: f32 = 14.;
    pub const SHELL_STRIP: f32 = 40.;
    pub const BADGE_HEIGHT: f32 = 22.;
    pub const RADIUS_SM: f32 = 4.;
    pub const RADIUS_MD: f32 = 6.;
    pub const RADIUS_LG: f32 = 8.;
    pub const RADIUS_XL: f32 = 12.;
    pub const S1: f32 = 4.;
    pub const S2: f32 = 8.;
    pub const S3: f32 = 12.;
    pub const S4: f32 = 16.;
    pub const S5: f32 = 20.;
    pub const S6: f32 = 24.;
    pub const S8: f32 = 32.;
    pub const S12: f32 = 48.;
    pub const PAGE_PADDING: f32 = 32.;
    pub const TEXT_XS: f32 = 12.;
    pub const TEXT_SM: f32 = 13.;
    pub const TEXT_BASE: f32 = 14.;
    pub const TEXT_LG: f32 = 16.;
    pub const TEXT_XL: f32 = 20.;
    pub const TEXT_2XL: f32 = 28.;
    pub const TEXT_DISPLAY: f32 = 36.;
    pub const DISABLED_OPACITY: f32 = 0.45;
    /// A cover tile's art: 2:3 portrait.
    pub const COVER_W: f32 = 168.;
    pub const COVER_H: f32 = 252.;
    pub const SETTINGS_NAV: f32 = 220.;
}

/// The monospace face for paths and variables.
pub const MONO: &str = "Menlo";

const fn hex(value: u32) -> Rgba {
    hexa(value, 1.)
}

const fn hexa(value: u32, a: f32) -> Rgba {
    Rgba {
        r: ((value >> 16) & 0xff) as f32 / 255.,
        g: ((value >> 8) & 0xff) as f32 / 255.,
        b: (value & 0xff) as f32 / 255.,
        a,
    }
}

/// Colour roles. `raised` is the selected sidebar row, `well` a shell's inner panel and
/// `divider` the hairline between rows inside a panel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Palette {
    pub dark: bool,
    pub bg: Rgba,
    pub surface: Rgba,
    pub sunken: Rgba,
    pub hover: Rgba,
    pub raised: Rgba,
    pub well: Rgba,
    pub divider: Rgba,
    pub text: Rgba,
    pub text2: Rgba,
    pub text3: Rgba,
    pub border: Rgba,
    pub border_strong: Rgba,
    pub accent: Rgba,
    pub accent_soft: Rgba,
    pub accent_text: Rgba,
    pub on_accent: Rgba,
    pub success: Rgba,
    pub success_soft: Rgba,
    pub warning: Rgba,
    pub warning_soft: Rgba,
    pub danger: Rgba,
    pub danger_soft: Rgba,
    pub scrim: Rgba,
    pub panel: Rgba,
    pub hud: Rgba,
    pub hud_text: Rgba,
    pub hud_text2: Rgba,
}

pub static LIGHT: Palette = Palette {
    dark: false,
    bg: hex(0xF7F7F7),
    surface: hex(0xEFEFEF),
    sunken: hex(0xE8E8E8),
    hover: hex(0xECECEC),
    raised: hex(0xE6E6E6),
    well: hex(0xFFFFFF),
    divider: hex(0xEEEEEE),
    text: hex(0x171717),
    text2: hex(0x636363),
    text3: hex(0x8F8F8F),
    border: hex(0xE3E3E3),
    border_strong: hex(0xD6D6D6),
    accent: hex(0x566BF2),
    accent_soft: hexa(0x566BF2, 0.10),
    accent_text: hex(0x4155D9),
    on_accent: hex(0xFFFFFF),
    success: hex(0x1F8A3F),
    success_soft: hexa(0x1F8A3F, 0.10),
    warning: hex(0x9A6A00),
    warning_soft: hexa(0xD6A014, 0.13),
    danger: hex(0xC93B34),
    danger_soft: hexa(0xC93B34, 0.09),
    scrim: hexa(0x0A0A0A, 0.38),
    panel: hex(0xF7F7F7),
    hud: hexa(0x0E0E0E, 0.86),
    hud_text: hex(0xEDEDED),
    hud_text2: hex(0x9B9B9B),
};

/// The launcher's own dark: near-black page, a lighter frame around each panel, hairlines
/// one step up. The HUD tokens have no dark variant.
pub static DARK: Palette = Palette {
    dark: true,
    bg: hex(0x0C0C0C),
    surface: hex(0x111111),
    sunken: hex(0x1A1A1A),
    hover: hex(0x151515),
    raised: hex(0x1C1C1C),
    well: hex(0x0C0C0C),
    divider: hex(0x161616),
    text: hex(0xEDEDED),
    text2: hex(0x9B9B9B),
    text3: hex(0x6F6F6F),
    border: hex(0x1A1A1A),
    border_strong: hex(0x262626),
    accent: hex(0x7B8FFF),
    accent_soft: hexa(0x7B8FFF, 0.14),
    accent_text: hex(0xA3B1FF),
    on_accent: hex(0x0C0C0C),
    success: hex(0x6FCF86),
    success_soft: hexa(0x6FCF86, 0.12),
    warning: hex(0xE3B66B),
    warning_soft: hexa(0xE3B66B, 0.12),
    danger: hex(0xEC7A74),
    danger_soft: hexa(0xEC7A74, 0.12),
    scrim: hexa(0x000000, 0.62),
    panel: hex(0x0C0C0C),
    hud: LIGHT.hud,
    hud_text: LIGHT.hud_text,
    hud_text2: LIGHT.hud_text2,
};

/// Semantic tones shared by badges, notes, buttons and status dots.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Tone {
    Neutral,
    Accent,
    Success,
    Warning,
    Danger,
}

impl Palette {
    /// The strong colour of a tone: a dot or its text.
    pub fn tone(&self, tone: Tone) -> Rgba {
        match tone {
            Tone::Neutral => self.text3,
            Tone::Accent => self.accent,
            Tone::Success => self.success,
            Tone::Warning => self.warning,
            Tone::Danger => self.danger,
        }
    }

    /// The soft background behind a tone's text.
    pub fn tone_soft(&self, tone: Tone) -> Rgba {
        match tone {
            Tone::Neutral => self.sunken,
            Tone::Accent => self.accent_soft,
            Tone::Success => self.success_soft,
            Tone::Warning => self.warning_soft,
            Tone::Danger => self.danger_soft,
        }
    }

    /// The text of a tone on its soft background.
    pub fn tone_text(&self, tone: Tone) -> Rgba {
        match tone {
            Tone::Neutral => self.text2,
            Tone::Accent => self.accent_text,
            other => self.tone(other),
        }
    }
}

/// `c` with its alpha replaced.
pub fn alpha(c: Rgba, a: f32) -> Rgba {
    Rgba { a, ..c }
}

/// `from` moved toward `to` by `t` in 0..=1 (XSEmu `Motion::mix`).
pub fn mix(from: Rgba, to: Rgba, t: f32) -> Rgba {
    let t = t.clamp(0., 1.);
    let lerp = |a: f32, b: f32| a + (b - a) * t;
    Rgba {
        r: lerp(from.r, to.r),
        g: lerp(from.g, to.g),
        b: lerp(from.b, to.b),
        a: lerp(from.a, to.a),
    }
}

/// Light, dark, or whatever macOS is set to. XSEmu's screenshots are the light theme.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
    System,
    #[default]
    Light,
    Dark,
}

impl Mode {
    pub const ALL: [Self; 3] = [Self::System, Self::Light, Self::Dark];

    pub fn label(self) -> &'static str {
        match self {
            Self::System => "System",
            Self::Light => "Light",
            Self::Dark => "Dark",
        }
    }

    pub fn palette(self, appearance: WindowAppearance) -> &'static Palette {
        let dark = match self {
            Self::Light => false,
            Self::Dark => true,
            Self::System => matches!(
                appearance,
                WindowAppearance::Dark | WindowAppearance::VibrantDark
            ),
        };
        if dark { &DARK } else { &LIGHT }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(c: Rgba) -> u32 {
        let byte = |v: f32| (v * 255.).round() as u32;
        (byte(c.r) << 16) | (byte(c.g) << 8) | byte(c.b)
    }

    #[test]
    fn light_tokens_match_xsemu_theme_cpp() {
        let p = &LIGHT;
        let expect = [
            (p.bg, 0xF7F7F7),
            (p.surface, 0xEFEFEF),
            (p.sunken, 0xE8E8E8),
            (p.hover, 0xECECEC),
            (p.raised, 0xE6E6E6),
            (p.well, 0xFFFFFF),
            (p.divider, 0xEEEEEE),
            (p.text, 0x171717),
            (p.text2, 0x636363),
            (p.text3, 0x8F8F8F),
            (p.border, 0xE3E3E3),
            (p.border_strong, 0xD6D6D6),
            (p.accent, 0x566BF2),
            (p.accent_text, 0x4155D9),
            (p.success, 0x1F8A3F),
            (p.warning, 0x9A6A00),
            (p.danger, 0xC93B34),
        ];
        for (index, (color, hex)) in expect.into_iter().enumerate() {
            assert_eq!(to_hex(color), hex, "light token #{index}");
            assert_eq!(color.a, 1., "light token #{index} is opaque");
        }
        assert_eq!(to_hex(p.accent_soft), 0x566BF2);
        assert!((p.accent_soft.a - 0.10).abs() < 1e-6);
        assert!((p.warning_soft.a - 0.13).abs() < 1e-6);
        assert!((p.scrim.a - 0.38).abs() < 1e-6);
        assert!(!p.dark);
    }

    #[test]
    fn dark_tokens_match_xsemu_and_keep_the_hud() {
        let p = &DARK;
        assert!(p.dark);
        assert_eq!(to_hex(p.bg), 0x0C0C0C);
        assert_eq!(to_hex(p.text), 0xEDEDED);
        assert_eq!(to_hex(p.accent), 0x7B8FFF);
        assert_eq!(to_hex(p.accent_text), 0xA3B1FF);
        assert_eq!(to_hex(p.on_accent), 0x0C0C0C);
        assert_eq!(to_hex(p.success), 0x6FCF86);
        assert_eq!(p.hud, LIGHT.hud);
        assert_eq!(p.hud_text2, LIGHT.hud_text2);
    }

    #[test]
    fn modes_pick_palettes_and_system_follows_macos() {
        assert!(!Mode::Light.palette(WindowAppearance::Dark).dark);
        assert!(Mode::Dark.palette(WindowAppearance::Light).dark);
        assert!(Mode::System.palette(WindowAppearance::VibrantDark).dark);
        assert!(!Mode::System.palette(WindowAppearance::Light).dark);
        assert_eq!(Mode::default(), Mode::Light);
        assert_eq!(serde_json::to_string(&Mode::System).unwrap(), "\"system\"");
    }

    #[test]
    fn tones_and_mixing() {
        assert_eq!(LIGHT.tone(Tone::Success), LIGHT.success);
        assert_eq!(LIGHT.tone_soft(Tone::Warning), LIGHT.warning_soft);
        assert_eq!(LIGHT.tone_text(Tone::Accent), LIGHT.accent_text);
        assert_eq!(mix(LIGHT.text, LIGHT.well, 0.), LIGHT.text);
        assert_eq!(mix(LIGHT.text, LIGHT.well, 1.), LIGHT.well);
        assert_eq!(alpha(LIGHT.accent, 0.5).a, 0.5);
        assert_eq!(metrics::COVER_H / metrics::COVER_W, 1.5);
    }
}
