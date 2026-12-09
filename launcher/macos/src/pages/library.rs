//! The library: "Jump back in" and the cover grid (XSEmu `pages/LibraryPage`).

use crate::app::{FieldId, Launcher, Popover};
use crate::format;
use crate::model::{Game, Route};
use crate::shell::{anchored_below, page_scroll, sort_menu};
use crate::theme::{Palette, Tone, alpha, metrics as m};
use crate::widgets::*;
use gpui::{
    AnyElement, ClickEvent, Context, FontWeight, KeyDownEvent, Window, div, prelude::*, px,
};

pub fn render(
    this: &mut Launcher,
    t: &'static Palette,
    window: &mut Window,
    cx: &mut Context<Launcher>,
) -> AnyElement {
    let query = this.search.text.clone();
    let focused = this.search.focus.is_focused(window);
    let total = this.store.games.len();
    let games: Vec<Game> = this
        .store
        .search(&query, this.store.app.sort)
        .into_iter()
        .cloned()
        .collect();
    let subtitle = if query.trim().is_empty() {
        format::count(total, "game", "games")
    } else {
        format!(
            "{} of {}",
            games.len(),
            format::count(total, "game", "games")
        )
    };
    let search = field_box(
        t,
        "library-search",
        &this.search,
        focused,
        "Search games",
        Some("search.svg"),
        Some("⌘K"),
    )
    .w(px(260.))
    .on_key_down(
        cx.listener(|this, e: &KeyDownEvent, w, cx| this.field_key(FieldId::Search, e, w, cx)),
    );
    let header = page_header(
        t,
        "Library",
        Some(subtitle.into()),
        Some(row().gap(px(8.)).child(search).into_any_element()),
    );
    let jump = this
        .store
        .jump_back_in()
        .cloned()
        .filter(|_| query.trim().is_empty());
    let mut page = col().w_full().gap(px(24.)).child(header);
    if let Some(game) = jump {
        page = page.child(shell(
            t,
            "clock-bold.svg",
            "Jump back in",
            None,
            jump_back_in(this, t, &game, cx),
        ));
    }
    let sort_open = this.popover == Some(Popover::Sort);
    let sort = anchored_below(
        Button::new("library-sort", this.store.app.sort.label())
            .icon("chevron-down.svg")
            .variant(Variant::Ghost)
            .small()
            .render(
                t,
                Some(on(|this, _, cx| this.toggle_popover(Popover::Sort, cx))),
                cx,
            ),
        sort_open,
        || sort_menu(this, t, cx),
    );
    let body: AnyElement = if total == 0 {
        empty_library(this, t, cx)
    } else if games.is_empty() {
        no_results(t, &query, cx)
    } else {
        div()
            .flex()
            .flex_wrap()
            .gap(px(24.))
            .p(px(28.))
            .children(games.iter().map(|game| tile(this, t, game, cx)))
            .child(add_tile(t, this.scanning, cx))
            .into_any_element()
    };
    page = page.child(shell(
        t,
        "library.svg",
        if query.trim().is_empty() {
            "All games".to_owned()
        } else {
            format!("Results for “{}”", query.trim())
        },
        Some(sort.into_any_element()),
        body,
    ));
    page_scroll("library-page", m::PAGE_COLUMN_WIDE, page).into_any_element()
}

/// The last game played: its cover, name and time, its art fading in from the right.
fn jump_back_in(
    this: &Launcher,
    t: &'static Palette,
    game: &Game,
    cx: &Context<Launcher>,
) -> impl IntoElement {
    let now = crate::library::unix_now();
    let mut meta = vec![];
    if let Some(publisher) = &game.publisher {
        meta.push(publisher.clone());
    }
    meta.push(format::played(game.played_secs));
    if let Some(last) = game.last_played {
        meta.push(format!("last played {}", format::ago(last, now)));
    }
    let id = game.id.clone();
    let details = game.id.clone();
    let running = this.active_for(&game.id).is_some();
    let busy = this.busy();
    let status = this.status.get(&game.id);
    let can_play = game.playable() && status.is_some_and(|s| s.play_issue.is_none()) && !busy;
    let has_art = backdrop(game).is_some();
    let hover = t.hover;
    clickable(
        div()
            .id("jump-back-in")
            .relative()
            .w_full()
            .h(px(150.))
            .rounded(px(m::SHELL_RADIUS - 1.))
            .overflow_hidden()
            .hover(move |s| s.bg(hover))
            .when_some(backdrop(game), |el, art| {
                el.child(
                    div()
                        .absolute()
                        .top_0()
                        .right_0()
                        .h_full()
                        .w(gpui::relative(0.62))
                        .child(art)
                        .child(fade_right(t.well, 0., 0.75)),
                )
            })
            .child(
                row()
                    .relative()
                    .size_full()
                    .px(px(28.))
                    .gap(px(22.))
                    .child(cover_art(t, game, 76., 96., 6., false).shadow_md())
                    .child(
                        col()
                            .flex_1()
                            .min_w_0()
                            .gap(px(6.))
                            .child(
                                text(m::TEXT_XL, FontWeight::SEMIBOLD, t.text, game.title.clone())
                                    .truncate(),
                            )
                            .child(
                                text(m::TEXT_BASE, FontWeight::NORMAL, t.text2, meta.join(" · "))
                                    .truncate(),
                            ),
                    )
                    .child(
                        row()
                            .gap(px(8.))
                            .child(
                                Button::new("jump-play", if running { "Playing" } else { "Play" })
                                    .icon("play-bold.svg")
                                    .variant(Variant::Accent)
                                    .page()
                                    .enabled(can_play)
                                    .render(t, Some(on(move |this, _, cx| this.play(&id, cx))), cx),
                            )
                            .child(
                                Button::new("jump-details", "Details")
                                    .variant(if has_art {
                                        Variant::OnArt
                                    } else {
                                        Variant::Secondary
                                    })
                                    .page()
                                    .render(
                                        t,
                                        Some(on(move |this, _, cx| {
                                            this.navigate(Route::Game(details.clone()), cx)
                                        })),
                                        cx,
                                    ),
                            ),
                    ),
            ),
        Some(on({
            let id = game.id.clone();
            move |this, _, cx| this.navigate(Route::Game(id.clone()), cx)
        })),
        cx,
    )
}

/// A cover tile: the art, a play disc on hover, the title and its status line.
fn tile(
    this: &Launcher,
    t: &'static Palette,
    game: &Game,
    cx: &Context<Launcher>,
) -> impl IntoElement {
    let id = game.id.clone();
    let group: gpui::SharedString = format!("tile-{}", game.id).into();
    let status = this.status.get(&game.id);
    let (tone, label) = if !game.present() {
        (Tone::Danger, "Game files missing")
    } else if let Some(run) = this.active_for(&game.id) {
        match run.kind() {
            crate::jobs::Kind::Play => (Tone::Success, "Playing"),
            crate::jobs::Kind::Warm => (Tone::Accent, "Warming up…"),
        }
    } else if !game.playable() {
        (Tone::Neutral, "Not a MetalVI title yet")
    } else {
        super::shader_state(status, false)
    };
    let can_play =
        game.playable() && status.is_some_and(|s| s.play_issue.is_none()) && !this.busy();
    let ring = alpha(t.accent, 0.35);
    let play_id = game.id.clone();
    clickable(
        col()
            .id(gpui::SharedString::from(format!("tile-{}", game.id)))
            .group(group.clone())
            .w(px(m::COVER_W + 8.))
            .gap(px(10.))
            .child(
                div()
                    .relative()
                    .p(px(3.))
                    .rounded(px(m::RADIUS_LG + 3.))
                    .border_1()
                    .border_color(alpha(ring, 0.))
                    .group_hover(group.clone(), move |s| s.border_color(ring))
                    .child(cover_art(
                        t,
                        game,
                        m::COVER_W,
                        m::COVER_H,
                        m::RADIUS_LG,
                        true,
                    ))
                    .when(can_play, |el| {
                        el.child(
                            div()
                                .absolute()
                                .inset_0()
                                .flex()
                                .items_center()
                                .justify_center()
                                .invisible()
                                .group_hover(group.clone(), |s| s.visible())
                                .child(
                                    div()
                                        .id(gpui::SharedString::from(format!(
                                            "tile-play-{}",
                                            game.id
                                        )))
                                        .size(px(48.))
                                        .rounded_full()
                                        .bg(gpui::rgba(0x000000a6))
                                        .border_1()
                                        .border_color(gpui::rgba(0xffffff33))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .cursor_pointer()
                                        .child(icon("play-bold.svg", 20., gpui::rgb(0xffffff)))
                                        .on_click(cx.listener(
                                            move |this, _: &ClickEvent, _, cx| {
                                                cx.stop_propagation();
                                                this.play(&play_id, cx);
                                            },
                                        )),
                                ),
                        )
                    }),
            )
            .child(
                col()
                    .px(px(5.))
                    .gap(px(4.))
                    .child(
                        text(m::TEXT_SM, FontWeight::MEDIUM, t.text, game.title.clone()).truncate(),
                    )
                    .child(
                        row()
                            .gap(px(6.))
                            .child(dot(t.tone(tone), 6.))
                            .child(text(m::TEXT_XS, FontWeight::NORMAL, t.text2, label).truncate()),
                    ),
            ),
        Some(on(move |this, _, cx| {
            this.navigate(Route::Game(id.clone()), cx)
        })),
        cx,
    )
}

/// The dashed "Add games / or drop a folder here" tile.
fn add_tile(t: &'static Palette, scanning: bool, cx: &Context<Launcher>) -> impl IntoElement {
    let hover = t.hover;
    let strong = t.text3;
    div().p(px(3.)).child(clickable(
        col()
            .id("add-games")
            .w(px(m::COVER_W + 2.))
            .h(px(m::COVER_H + 2.))
            .items_center()
            .justify_center()
            .gap(px(6.))
            .rounded(px(m::RADIUS_LG))
            .border_2()
            .border_dashed()
            .border_color(t.border_strong)
            .hover(move |s| s.bg(hover).border_color(strong))
            .child(icon("plus.svg", 20., t.text3))
            .child(text(
                m::TEXT_SM,
                FontWeight::MEDIUM,
                t.text2,
                if scanning { "Scanning…" } else { "Add games" },
            ))
            .child(caption(t, "or drop a folder here")),
        Some(on(|this, _, cx| this.prompt_add_games(cx))),
        cx,
    ))
}

fn empty_library(this: &Launcher, t: &'static Palette, cx: &Context<Launcher>) -> AnyElement {
    col()
        .items_center()
        .gap(px(10.))
        .py(px(56.))
        .px(px(28.))
        .child(icon("library.svg", 28., t.text3))
        .child(text(m::TEXT_LG, FontWeight::SEMIBOLD, t.text, "Add your first game"))
        .child(
            muted(t, "Pick a folder that holds an extracted Xbox Series title. MetalVI Launcher checks it and each subfolder for a MicrosoftGame.config and adds what it finds.")
                .max_w(px(460.))
                .text_center()
                .line_height(px(19.)),
        )
        .child(
            div().pt(px(8.)).child(
                Button::new("empty-add", if this.scanning { "Scanning…" } else { "Add games folder" })
                    .icon("folder.svg")
                    .variant(Variant::Primary)
                    .page()
                    .enabled(!this.scanning)
                    .render(t, Some(on(|this, _, cx| this.prompt_add_games(cx))), cx),
            ),
        )
        .child(caption(t, "You can also drop a folder anywhere on this window"))
        .into_any_element()
}

fn no_results(t: &'static Palette, query: &str, cx: &Context<Launcher>) -> AnyElement {
    col()
        .items_center()
        .gap(px(10.))
        .py(px(48.))
        .child(text(m::TEXT_LG, FontWeight::SEMIBOLD, t.text, format!("No games match “{}”", query.trim())))
        .child(
            muted(t, "Search looks at titles, publishers and folder names in your library. The game may be in a folder MetalVI Launcher doesn't scan yet.")
                .max_w(px(460.))
                .text_center()
                .line_height(px(19.)),
        )
        .child(
            row()
                .gap(px(8.))
                .pt(px(6.))
                .child(Button::new("clear-search", "Clear search").render(
                    t,
                    Some(on(|this, _, cx| {
                        this.search.text.clear();
                        cx.notify();
                    })),
                    cx,
                ))
                .child(
                    Button::new("search-add", "Add games folder")
                        .variant(Variant::Ghost)
                        .render(t, Some(on(|this, _, cx| this.prompt_add_games(cx))), cx),
                ),
        )
        .into_any_element()
}
