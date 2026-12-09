//! XSEmu's widget kit in GPUI: buttons, badges, nav rows, shells and cards, segmented
//! controls, toggles, choice cards, the search box and text fields, the pixel bar and cover
//! art. Each takes the active palette; none hard-codes a colour.

use crate::app::Launcher;
use crate::model::Game;
use crate::theme::{Palette, Tone, alpha, metrics as m, mix};
use gpui::{
    AnyElement, App, Bounds, ClickEvent, Context, Div, ElementId, FocusHandle, FontWeight,
    KeyDownEvent, ObjectFit, Pixels, Rgba, SharedString, Stateful, Svg, Window, canvas, div, fill,
    img, linear_color_stop, linear_gradient, point, prelude::*, px, size, svg,
};
use std::rc::Rc;

pub type Handler = Rc<dyn Fn(&mut Launcher, &mut Window, &mut Context<Launcher>)>;

/// What a segmented control runs with the index of the segment picked.
pub type Pick = Rc<dyn Fn(usize, &mut Launcher, &mut Context<Launcher>)>;

pub fn on(f: impl Fn(&mut Launcher, &mut Window, &mut Context<Launcher>) + 'static) -> Handler {
    Rc::new(f)
}

/// Makes `el` run `handler` on click, or leaves it inert without one.
pub fn clickable(
    el: Stateful<Div>,
    handler: Option<Handler>,
    cx: &Context<Launcher>,
) -> Stateful<Div> {
    match handler {
        Some(handler) => el.cursor_pointer().on_click(cx.listener(
            move |this, event: &ClickEvent, window, cx| {
                // a mouse click leaves no focus ring: XSEmu rings keyboard focus only
                if !event.is_keyboard() {
                    this.focus.focus(window);
                }
                handler(this, window, cx)
            },
        )),
        None => el,
    }
}

pub fn row() -> Div {
    div().flex().flex_row().items_center()
}

pub fn col() -> Div {
    div().flex().flex_col()
}

pub fn icon(name: &'static str, side: f32, color: Rgba) -> Svg {
    svg()
        .path(name)
        .size(px(side))
        .flex_none()
        .text_color(color)
}

/// A line of text in the type scale: size in points and weight.
pub fn text(size: f32, weight: FontWeight, color: Rgba, content: impl Into<SharedString>) -> Div {
    div()
        .text_size(px(size))
        .font_weight(weight)
        .text_color(color)
        .child(content.into())
}

pub fn body(t: &Palette, content: impl Into<SharedString>) -> Div {
    text(m::TEXT_SM, FontWeight::NORMAL, t.text, content)
}

pub fn muted(t: &Palette, content: impl Into<SharedString>) -> Div {
    text(m::TEXT_SM, FontWeight::NORMAL, t.text2, content)
}

pub fn caption(t: &Palette, content: impl Into<SharedString>) -> Div {
    text(m::TEXT_XS, FontWeight::NORMAL, t.text3, content)
}

pub fn mono(t: &Palette, content: impl Into<SharedString>) -> Div {
    text(12.5, FontWeight::NORMAL, t.text, content).font_family(crate::theme::MONO)
}

pub fn dot(color: Rgba, side: f32) -> Div {
    div().size(px(side)).flex_none().rounded_full().bg(color)
}

pub fn hairline(t: &Palette) -> Div {
    div().h(px(1.)).w_full().flex_none().bg(t.divider)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Variant {
    /// The accent fill: Play.
    Accent,
    /// The text colour itself, XSEmu's strongest page action.
    Primary,
    Secondary,
    Ghost,
    Soft,
    Link,
    Danger,
    DangerGhost,
    /// Over cover art or a dark banner.
    OnArt,
}

pub struct Button {
    id: ElementId,
    label: Option<SharedString>,
    icon: Option<&'static str>,
    variant: Variant,
    height: f32,
    enabled: bool,
    selected: bool,
}

impl Button {
    pub fn new(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Self {
        Self {
            id: id.into(),
            label: Some(label.into()),
            icon: None,
            variant: Variant::Secondary,
            height: m::ROW,
            enabled: true,
            selected: false,
        }
    }

    pub fn icon_only(id: impl Into<ElementId>, icon: &'static str) -> Self {
        Self {
            label: None,
            icon: Some(icon),
            variant: Variant::Ghost,
            ..Self::new(id, "")
        }
    }

    pub fn icon(mut self, icon: &'static str) -> Self {
        self.icon = Some(icon);
        self
    }

    pub fn variant(mut self, variant: Variant) -> Self {
        self.variant = variant;
        self
    }

    pub fn page(mut self) -> Self {
        self.height = m::PAGE_ACTION;
        self
    }

    pub fn small(mut self) -> Self {
        self.height = 28.;
        self
    }

    pub fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    pub fn selected(mut self, selected: bool) -> Self {
        self.selected = selected;
        self
    }

    /// (fill, text, ring, hover fill, hover text)
    fn colors(&self, t: &Palette) -> (Rgba, Rgba, Option<Rgba>, Rgba, Rgba) {
        let clear = alpha(t.well, 0.);
        let white = gpui::rgb(0xffffff);
        match self.variant {
            Variant::Accent => (
                t.accent,
                t.on_accent,
                None,
                mix(t.accent, t.text, 0.12),
                t.on_accent,
            ),
            Variant::Primary => {
                let hover = if t.dark { white } else { gpui::rgb(0x333333) };
                (t.text, t.bg, None, hover, t.bg)
            }
            Variant::Secondary => (t.well, t.text, Some(t.border_strong), t.raised, t.text),
            Variant::Ghost => {
                let fill = if self.selected { t.raised } else { clear };
                let fg = if self.selected { t.text } else { t.text2 };
                (fill, fg, None, t.raised, t.text)
            }
            Variant::Soft => (
                t.accent_soft,
                t.accent_text,
                None,
                alpha(t.accent, 0.22),
                t.accent_text,
            ),
            Variant::Link => (
                clear,
                t.accent_text,
                None,
                alpha(t.accent, 0.08),
                mix(t.accent_text, t.text, 0.4),
            ),
            Variant::Danger => (
                t.danger,
                if t.dark { t.bg } else { white },
                None,
                mix(t.danger, white, 0.1),
                white,
            ),
            Variant::DangerGhost => (clear, t.danger, None, t.danger_soft, t.danger),
            Variant::OnArt => (
                gpui::rgba(0x0000006e),
                white,
                Some(gpui::rgba(0xffffff24)),
                gpui::rgba(0x00000096),
                white,
            ),
        }
    }

    pub fn render(
        self,
        t: &Palette,
        handler: Option<Handler>,
        cx: &Context<Launcher>,
    ) -> Stateful<Div> {
        let (fill, fg, ring, hover_fill, hover_fg) = self.colors(t);
        let icon_side = if self.height >= m::PAGE_ACTION {
            16.
        } else {
            15.
        };
        let square = self.label.is_none();
        let enabled = self.enabled;
        let strong = matches!(self.variant, Variant::Accent | Variant::Primary);
        let focus = t.accent;
        let el = row()
            .id(self.id)
            .flex_none()
            .justify_center()
            .gap(px(6.))
            .h(px(self.height))
            .when(square, |el| el.w(px(self.height)))
            .when(!square, |el| {
                el.px(px(if self.variant == Variant::Link {
                    6.
                } else {
                    14.
                }))
            })
            .rounded(px(m::RADIUS_LG))
            .bg(fill)
            .border_1()
            .border_color(ring.unwrap_or(alpha(fill, 0.)))
            .text_color(fg)
            .text_size(px(m::TEXT_SM))
            .font_weight(if strong {
                FontWeight::SEMIBOLD
            } else {
                FontWeight::MEDIUM
            })
            .when_some(self.icon, |el, name| {
                el.child(
                    svg()
                        .path(name)
                        .size(px(icon_side))
                        .flex_none()
                        .text_color(fg),
                )
            })
            .when_some(self.label, |el, label| {
                el.child(div().whitespace_nowrap().child(label))
            });
        if enabled {
            clickable(
                el.tab_index(0)
                    .hover(move |s| s.bg(hover_fill).text_color(hover_fg))
                    .focus(move |s| s.border_color(focus)),
                handler,
                cx,
            )
        } else {
            el.opacity(m::DISABLED_OPACITY)
        }
    }
}

/// A status pill: a dot and a word on the tone's soft fill ("● Shaders ready").
pub fn pill(t: &Palette, tone: Tone, label: impl Into<SharedString>) -> Div {
    row()
        .flex_none()
        .gap(px(6.))
        .h(px(m::BADGE_HEIGHT))
        .px(px(8.))
        .rounded(px(7.))
        .bg(t.tone_soft(tone))
        .child(dot(t.tone(tone), 6.))
        .child(text(
            m::TEXT_XS,
            FontWeight::MEDIUM,
            t.tone_text(tone),
            label,
        ))
}

/// A quiet tag: "Default", "1 update".
pub fn tag(t: &Palette, tone: Tone, label: impl Into<SharedString>) -> Div {
    row()
        .flex_none()
        .h(px(20.))
        .px(px(7.))
        .rounded(px(6.))
        .bg(t.tone_soft(tone))
        .child(text(
            m::TEXT_XS,
            FontWeight::MEDIUM,
            t.tone_text(tone),
            label,
        ))
}

/// An outlined chip with an icon: "▣ APPLE9".
pub fn chip(t: &Palette, icon_name: Option<&'static str>, label: impl Into<SharedString>) -> Div {
    row()
        .flex_none()
        .gap(px(4.))
        .h(px(20.))
        .px(px(6.))
        .rounded(px(6.))
        .border_1()
        .border_color(t.border)
        .bg(t.well)
        .when_some(icon_name, |el, name| el.child(icon(name, 12., t.text2)))
        .child(text(11., FontWeight::SEMIBOLD, t.text, label))
}

/// A chip on the sidebar's foot: "● Series S", "Offline".
pub fn foot_chip(t: &Palette, live: Option<Tone>, label: impl Into<SharedString>) -> Div {
    row()
        .flex_none()
        .gap(px(6.))
        .h(px(24.))
        .px(px(8.))
        .rounded(px(6.))
        .bg(t.raised)
        .when_some(live, |el, tone| el.child(dot(t.tone(tone), 6.)))
        .child(text(m::TEXT_XS, FontWeight::MEDIUM, t.text2, label))
}

/// A sidebar destination: icon, label and an optional trailing count or note.
#[allow(clippy::too_many_arguments)]
pub fn nav_item(
    t: &Palette,
    id: impl Into<ElementId>,
    icon_name: &'static str,
    label: impl Into<SharedString>,
    selected: bool,
    trailing: Option<(String, Rgba)>,
    text_size: f32,
    handler: Handler,
    cx: &Context<Launcher>,
) -> Stateful<Div> {
    let rest = mix(t.text2, t.text, 0.55);
    let fg = if selected { t.text } else { rest };
    let icon_color = if selected { t.text } else { t.text2 };
    let hover = t.hover;
    let focus = alpha(t.accent, 0.7);
    clickable(
        row()
            .id(id)
            .h(px(m::NAV_ITEM))
            .px(px(8.))
            .gap(px(10.))
            .rounded(px(m::RADIUS_LG))
            .border_1()
            .border_color(alpha(t.accent, 0.))
            .when(selected, |el| el.bg(t.raised))
            .when(!selected, |el| el.hover(move |s| s.bg(hover)))
            .tab_index(0)
            .focus(move |s| s.border_color(focus))
            .child(icon(icon_name, 17., icon_color))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_size(px(text_size))
                    .text_color(fg)
                    .font_weight(if selected {
                        FontWeight::MEDIUM
                    } else {
                        FontWeight::NORMAL
                    })
                    .child(label.into()),
            )
            .when_some(trailing, |el, (label, color)| {
                el.child(text(m::TEXT_XS, FontWeight::MEDIUM, color, label))
            }),
        Some(handler),
        cx,
    )
}

/// A quiet group label between destinations ("Build", "App").
pub fn group_label(t: &Palette, label: &'static str, first: bool) -> Div {
    div()
        .pl(px(8.))
        .pt(px(if first { 0. } else { 20. }))
        .pb(px(4.))
        .child(caption(t, label))
}

/// XSEmu's shell: a surface frame with a title strip and a white well inside.
pub fn shell(
    t: &Palette,
    icon_name: &'static str,
    title: impl Into<SharedString>,
    trailing: Option<AnyElement>,
    body: impl IntoElement,
) -> Div {
    col()
        .w_full()
        .rounded(px(m::SHELL_RADIUS))
        .bg(t.surface)
        .p(px(1.))
        .pt_0()
        .child(
            row()
                .h(px(m::SHELL_STRIP))
                .pl(px(15.))
                .pr(px(11.))
                .gap(px(8.))
                .child(icon(icon_name, 16., t.text2))
                .child(text(m::TEXT_BASE, FontWeight::MEDIUM, t.text, title).flex_1())
                .when_some(trailing, |el, trailing| el.child(trailing)),
        )
        .child(
            div()
                .w_full()
                .rounded(px(m::SHELL_RADIUS - 1.))
                .bg(t.well)
                .border_1()
                .border_color(t.border)
                .child(body),
        )
}

/// A details card: white well, hairline frame, 12 pt corners.
pub fn card(t: &Palette) -> Div {
    col()
        .rounded(px(m::RADIUS_XL))
        .bg(t.well)
        .border_1()
        .border_color(t.border)
        .overflow_hidden()
}

/// A card's head: its caption in small capitals and something on the right.
pub fn card_head(t: &Palette, label: &str, trailing: Option<AnyElement>) -> Div {
    row()
        .h(px(46.))
        .px(px(18.))
        .gap(px(8.))
        .child(
            div()
                .flex_1()
                .text_size(px(m::TEXT_XS))
                .font_weight(FontWeight::MEDIUM)
                .text_color(t.text2)
                .child(label.to_uppercase()),
        )
        .when_some(trailing, |el, trailing| el.child(trailing))
}

/// A label and a value on one line of a card, with a hairline above.
pub fn kv(t: &Palette, label: impl Into<SharedString>, value: impl IntoElement) -> Div {
    row()
        .min_h(px(36.))
        .px(px(18.))
        .py(px(6.))
        .gap(px(12.))
        .border_t_1()
        .border_color(t.divider)
        .child(
            div()
                .w(px(144.))
                .flex_none()
                .text_size(px(m::TEXT_SM))
                .text_color(t.text2)
                .child(label.into()),
        )
        .child(
            row()
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .text_size(px(m::TEXT_SM))
                .text_color(t.text)
                .child(value),
        )
}

/// A setting: its name and explanation on the left, its control on the right.
pub fn setting(
    t: &Palette,
    title: impl Into<SharedString>,
    detail: Option<SharedString>,
    control: impl IntoElement,
) -> Div {
    row()
        .w_full()
        .gap(px(24.))
        .py(px(14.))
        .border_t_1()
        .border_color(t.divider)
        .child(
            col()
                .flex_1()
                .min_w_0()
                .gap(px(3.))
                .child(text(m::TEXT_SM + 1., FontWeight::MEDIUM, t.text, title))
                .when_some(detail, |el, detail| {
                    el.child(
                        text(m::TEXT_SM, FontWeight::NORMAL, t.text2, detail).line_height(px(19.)),
                    )
                }),
        )
        .child(div().flex_none().child(control))
}

/// A segmented control; `selected` lights one segment.
pub fn segmented(
    t: &Palette,
    id: &'static str,
    items: &[&str],
    selected: Option<usize>,
    enabled: bool,
    on_pick: Pick,
    cx: &Context<Launcher>,
) -> Div {
    let seg_fill = if t.dark { t.surface } else { t.well };
    row()
        .flex_none()
        .h(px(30.))
        .p(px(2.))
        .gap(px(2.))
        .rounded(px(7.))
        .bg(t.sunken)
        .when(!enabled, |el| el.opacity(m::DISABLED_OPACITY))
        .children(items.iter().enumerate().map(|(index, label)| {
            let on = selected == Some(index);
            let hover = t.text;
            let el = row()
                .id((id, index))
                .h_full()
                .px(px(10.))
                .justify_center()
                .rounded(px(5.))
                .text_size(px(m::TEXT_XS))
                .font_weight(if on {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::MEDIUM
                })
                .text_color(if on { t.text } else { t.text2 })
                .when(on, |el| el.bg(seg_fill).border_1().border_color(t.border))
                .child(label.to_string());
            if enabled && !on {
                let on_pick = on_pick.clone();
                el.hover(move |s| s.text_color(hover))
                    .cursor_pointer()
                    .on_click(
                        cx.listener(move |this, _: &ClickEvent, _, cx| on_pick(index, this, cx)),
                    )
            } else {
                el
            }
        }))
}

/// A 36×20 switch.
pub fn toggle(
    t: &Palette,
    id: impl Into<ElementId>,
    on: bool,
    enabled: bool,
    handler: Handler,
    cx: &Context<Launcher>,
) -> Stateful<Div> {
    let track = if on { t.accent } else { t.border_strong };
    let el = div()
        .id(id)
        .flex_none()
        .relative()
        .w(px(36.))
        .h(px(20.))
        .rounded(px(10.))
        .bg(track)
        .child(
            div()
                .absolute()
                .top(px(2.))
                .left(px(if on { 18. } else { 2. }))
                .size(px(16.))
                .rounded_full()
                .bg(gpui::rgb(0xffffff))
                .shadow_sm(),
        );
    if enabled {
        clickable(el.tab_index(0), Some(handler), cx)
    } else {
        el.opacity(m::DISABLED_OPACITY)
    }
}

/// A radio card: title, explanation, and a ring that fills when chosen.
#[allow(clippy::too_many_arguments)]
pub fn choice_card(
    t: &Palette,
    id: impl Into<ElementId>,
    title: impl Into<SharedString>,
    detail: impl Into<SharedString>,
    selected: bool,
    enabled: bool,
    handler: Handler,
    cx: &Context<Launcher>,
) -> Stateful<Div> {
    let hover = t.border_strong;
    let el = row()
        .id(id)
        .flex_1()
        .min_w_0()
        .items_start()
        .gap(px(12.))
        .p(px(14.))
        .rounded(px(10.))
        .border_1()
        .border_color(if selected { t.accent } else { t.border })
        .bg(if selected { t.accent_soft } else { t.well })
        .child(
            div()
                .mt(px(1.))
                .size(px(16.))
                .flex_none()
                .rounded_full()
                .border_1()
                .border_color(if selected { t.accent } else { t.border_strong })
                .flex()
                .items_center()
                .justify_center()
                .when(selected, |el| el.child(dot(t.accent, 8.))),
        )
        .child(
            col()
                .flex_1()
                .min_w_0()
                .gap(px(4.))
                .child(text(m::TEXT_SM + 1., FontWeight::SEMIBOLD, t.text, title))
                .child(text(m::TEXT_SM, FontWeight::NORMAL, t.text2, detail).line_height(px(19.))),
        );
    if !enabled {
        el.opacity(m::DISABLED_OPACITY)
    } else if selected {
        el
    } else {
        clickable(
            el.tab_index(0).hover(move |s| s.border_color(hover)),
            Some(handler),
            cx,
        )
    }
}

/// An info note: an icon and a sentence on a tone's soft fill.
pub fn note(t: &Palette, tone: Tone, content: impl Into<SharedString>) -> Div {
    let icon_name = match tone {
        Tone::Warning | Tone::Danger => "warning.svg",
        _ => "info.svg",
    };
    row()
        .items_start()
        .gap(px(10.))
        .px(px(12.))
        .py(px(10.))
        .rounded(px(m::RADIUS_LG))
        .bg(t.tone_soft(tone))
        .child(icon(icon_name, 16., t.tone(tone)).mt(px(1.)))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .text_size(px(m::TEXT_SM))
                .line_height(px(19.))
                .text_color(if tone == Tone::Neutral {
                    t.text2
                } else {
                    t.tone_text(tone)
                })
                .child(content.into()),
        )
}

/// A single-line text field the window routes keys to.
pub struct TextField {
    pub text: String,
    pub focus: FocusHandle,
}

#[derive(Debug, Eq, PartialEq)]
pub enum FieldEvent {
    Changed,
    Submit,
    Escape,
    Ignored,
}

impl TextField {
    pub fn new(cx: &mut App) -> Self {
        Self {
            text: String::new(),
            focus: cx.focus_handle(),
        }
    }

    /// Applies a key to the text: typing, backspace, ⌘⌫ and ⌘V; Return and Esc report back.
    pub fn key(&mut self, event: &KeyDownEvent, cx: &App) -> FieldEvent {
        let keystroke = &event.keystroke;
        let modifiers = keystroke.modifiers;
        match keystroke.key.as_str() {
            "enter" => return FieldEvent::Submit,
            "escape" => return FieldEvent::Escape,
            "backspace" if modifiers.platform || modifiers.alt => {
                self.text.clear();
                return FieldEvent::Changed;
            }
            "backspace" => {
                return if self.text.pop().is_some() {
                    FieldEvent::Changed
                } else {
                    FieldEvent::Ignored
                };
            }
            "v" if modifiers.platform => {
                let pasted = cx
                    .read_from_clipboard()
                    .and_then(|item| item.text())
                    .unwrap_or_default();
                let line = pasted.lines().next().unwrap_or("");
                if line.is_empty() {
                    return FieldEvent::Ignored;
                }
                self.text.push_str(line);
                return FieldEvent::Changed;
            }
            _ => {}
        }
        if modifiers.platform || modifiers.control {
            return FieldEvent::Ignored;
        }
        match &keystroke.key_char {
            Some(typed) if !typed.chars().any(char::is_control) => {
                self.text.push_str(typed);
                FieldEvent::Changed
            }
            _ => FieldEvent::Ignored,
        }
    }
}

/// The field's box: 32 pt, an optional leading icon, the text or placeholder, a caret
/// while focused and an optional hint on the right ("⌘K").
pub fn field_box(
    t: &Palette,
    id: impl Into<ElementId>,
    field: &TextField,
    focused: bool,
    placeholder: &str,
    leading: Option<&'static str>,
    hint: Option<&'static str>,
) -> Stateful<Div> {
    let empty = field.text.is_empty();
    row()
        .id(id)
        .track_focus(&field.focus)
        .h(px(m::ROW))
        .px(px(10.))
        .gap(px(8.))
        .rounded(px(7.))
        .bg(t.surface)
        .border_1()
        .border_color(if focused { t.accent } else { t.border_strong })
        .cursor_text()
        .when_some(leading, |el, name| el.child(icon(name, 14., t.text3)))
        .child(
            row()
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .text_size(px(m::TEXT_SM))
                .when(!empty, |el| {
                    el.child(
                        div()
                            .whitespace_nowrap()
                            .text_color(t.text)
                            .child(field.text.clone()),
                    )
                })
                .when(focused, |el| {
                    el.child(div().w(px(1.)).h(px(15.)).bg(t.accent))
                })
                .when(empty, |el| {
                    el.child(
                        div()
                            .whitespace_nowrap()
                            .text_color(t.text3)
                            .child(placeholder.to_owned()),
                    )
                }),
        )
        .when_some(hint.filter(|_| empty && !focused), |el, hint| {
            el.child(caption(t, hint))
        })
}

/// XSEmu's pixel bar: 3 pt cells on a 4 pt pitch; `None` is work without a known total.
pub fn pixel_bar(t: &Palette, fraction: Option<f32>, height: f32, color: Rgba) -> impl IntoElement {
    let track = t.sunken;
    canvas(
        |_, _, _| {},
        move |bounds: Bounds<Pixels>, _, window, _| {
            const CELL: f32 = 3.;
            const PITCH: f32 = 4.;
            let width: f32 = bounds.size.width.into();
            let height: f32 = bounds.size.height.into();
            let cols = ((width + PITCH - CELL) / PITCH).floor().max(1.) as usize;
            let rows = ((height + PITCH - CELL) / PITCH).floor().max(1.) as usize;
            let lit = match fraction {
                Some(f) if f > 0. => ((f.clamp(0., 1.) * cols as f32).round() as usize)
                    .max(4)
                    .min(cols),
                Some(_) => 0,
                None => cols / 6,
            };
            for r in 0..rows {
                for c in 0..cols {
                    let on = c < lit;
                    let origin = point(
                        bounds.origin.x + px(c as f32 * PITCH),
                        bounds.origin.y + px(r as f32 * PITCH),
                    );
                    window.paint_quad(fill(
                        Bounds::new(origin, size(px(CELL), px(CELL))),
                        if on { color } else { track },
                    ));
                }
            }
        },
    )
    .w_full()
    .h(px(height))
}

/// `#RRGGBB` from MicrosoftGame.config.
pub fn parse_hex(value: &str) -> Option<Rgba> {
    let hex = value.trim().strip_prefix('#')?;
    (hex.len() == 6)
        .then(|| u32::from_str_radix(hex, 16).ok())
        .flatten()
        .map(gpui::rgb)
}

/// A game's cover in a `w`×`h` box: its cover art, else its logo on its own colour, else
/// XSEmu's typographic stand-in.
pub fn cover_art(t: &Palette, game: &Game, w: f32, h: f32, radius: f32, large: bool) -> Div {
    let frame = div()
        .relative()
        .w(px(w))
        .h(px(h))
        .flex_none()
        .rounded(px(radius))
        .overflow_hidden();
    if let Some(path) = game.cover_path() {
        return frame.bg(gpui::rgb(0x222222)).child(
            img(path)
                .size_full()
                .rounded(px(radius))
                .object_fit(ObjectFit::Cover),
        );
    }
    if let Some(path) = game.logo_path() {
        let backdrop = game
            .background
            .as_deref()
            .and_then(parse_hex)
            .unwrap_or(gpui::rgb(0x111111));
        // the logo fills the tile; a square logo loses its sides, never gets bars
        return frame.bg(backdrop).child(
            img(path)
                .size_full()
                .rounded(px(radius))
                .object_fit(ObjectFit::Cover),
        );
    }
    let title = game.title.clone();
    if !large {
        let initials: String = title
            .split_whitespace()
            .filter_map(|word| word.chars().next())
            .filter(|c| c.is_alphanumeric())
            .take(2)
            .collect();
        return frame
            .bg(t.sunken)
            .border_1()
            .border_color(t.border)
            .flex()
            .items_center()
            .justify_center()
            .child(text(
                (w * 0.32).clamp(10., 28.),
                FontWeight::BOLD,
                t.text3,
                initials.to_uppercase(),
            ));
    }
    frame
        .bg(t.sunken)
        .border_1()
        .border_color(t.border)
        .p(px(16.))
        .flex()
        .flex_col()
        .justify_between()
        .child(
            div()
                .text_size(px(m::TEXT_XS))
                .font_weight(FontWeight::MEDIUM)
                .text_color(t.text3)
                .child("NO COVER ART"),
        )
        .child(
            div()
                .text_size(px(22.))
                .line_height(px(26.))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(t.text2)
                .child(title),
        )
}

/// A wide backdrop for banners: the game's splash, cropped to fill.
pub fn backdrop(game: &Game) -> Option<AnyElement> {
    let path = game.splash_path().or_else(|| game.cover_path())?;
    Some(
        img(path)
            .absolute()
            .top_0()
            .left_0()
            .size_full()
            .object_fit(ObjectFit::Cover)
            .into_any_element(),
    )
}

/// The fade from `color` on the left to clear on the right, over a banner's art.
pub fn fade_right(color: Rgba, from: f32, to: f32) -> Div {
    div()
        .absolute()
        .top_0()
        .left_0()
        .size_full()
        .bg(linear_gradient(
            90.,
            linear_color_stop(color, from),
            linear_color_stop(alpha(color, 0.), to),
        ))
}

pub fn fade_up(color: Rgba, strength: f32) -> Div {
    div()
        .absolute()
        .top_0()
        .left_0()
        .size_full()
        .bg(linear_gradient(
            180.,
            linear_color_stop(alpha(color, strength * 0.35), 0.),
            linear_color_stop(alpha(color, strength), 1.),
        ))
}

/// The page's heading: its title, a line under it, and actions on the right.
pub fn page_header(
    t: &Palette,
    title: impl Into<SharedString>,
    subtitle: Option<SharedString>,
    actions: Option<AnyElement>,
) -> Div {
    row()
        .w_full()
        .items_start()
        .gap(px(16.))
        .pb(px(m::S8))
        .child(
            col()
                .flex_1()
                .min_w_0()
                .gap(px(4.))
                .child(
                    div()
                        .text_size(px(m::TEXT_2XL - 4.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(t.text)
                        .child(title.into()),
                )
                .when_some(subtitle, |el, subtitle| {
                    el.child(text(m::TEXT_BASE, FontWeight::NORMAL, t.text2, subtitle))
                }),
        )
        .when_some(actions, |el, actions| el.child(actions))
}

/// A menu row in a popover.
#[allow(clippy::too_many_arguments)]
pub fn menu_item(
    t: &Palette,
    id: impl Into<ElementId>,
    icon_name: &'static str,
    label: impl Into<SharedString>,
    danger: bool,
    enabled: bool,
    handler: Handler,
    cx: &Context<Launcher>,
) -> Stateful<Div> {
    let fg = if danger { t.danger } else { t.text };
    let hover = if danger { t.danger_soft } else { t.hover };
    let el = row()
        .id(id)
        .h(px(32.))
        .px(px(10.))
        .gap(px(10.))
        .rounded(px(6.))
        .child(icon(
            icon_name,
            15.,
            if danger { t.danger } else { t.text2 },
        ))
        .child(text(m::TEXT_SM, FontWeight::NORMAL, fg, label));
    if enabled {
        clickable(el.hover(move |s| s.bg(hover)), Some(handler), cx)
    } else {
        el.opacity(m::DISABLED_OPACITY)
    }
}

/// A floating panel: well, hairline, 12 pt corners and a soft shadow.
pub fn popover(t: &Palette, width: f32) -> Div {
    col()
        .w(px(width))
        .rounded(px(m::RADIUS_XL))
        .bg(t.well)
        .border_1()
        .border_color(t.border_strong)
        .shadow_lg()
        .occlude()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_colours_parse() {
        assert_eq!(parse_hex("#000000"), Some(gpui::rgb(0)));
        assert_eq!(parse_hex(" #1F8A3F "), Some(gpui::rgb(0x1f8a3f)));
        assert_eq!(parse_hex("000000"), None);
        assert_eq!(parse_hex("#12345"), None);
        assert_eq!(parse_hex("#zzzzzz"), None);
    }
}
