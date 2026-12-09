//! The window's frame: the sidebar, the page area, the Runs with picker and the overflow
//! menu, dialogs and the toast (XSEmu `shell/MainWindow`, `shell/Sidebar`,
//! `pages/RunsWithPicker`, `widgets/Dialog`).

use crate::app::{Dialog, FieldId, Launcher, root_key};
use crate::jobs::Kind;
use crate::model::{self, Console, Nav, Route};
use crate::pages;
use crate::theme::{Palette, Tone, metrics as m};
use crate::widgets::*;
use gpui::{
    AnyElement, Context, Corner, Div, ExternalPaths, FontWeight, KeyDownEvent, MouseButton,
    MouseDownEvent, Render, Window, anchored, deferred, div, point, prelude::*, px,
};
use std::rc::Rc;

impl Render for Launcher {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.store.app.theme.palette(window.appearance());
        let page = pages::render(self, t, window, cx);
        let overlays = self.popover.is_some();
        div()
            .id("launcher")
            .key_context("Launcher")
            .track_focus(&self.focus)
            .tab_group()
            .on_action(|_: &crate::Tab, window, _| window.focus_next())
            .on_action(|_: &crate::BackTab, window, _| window.focus_prev())
            .on_action(|_: &crate::Close, window, _| window.remove_window())
            .on_action(
                cx.listener(|this, _: &crate::FocusSearch, window, cx| {
                    this.focus_search(window, cx)
                }),
            )
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| root_key(this, event, cx)))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| this.on_drop(paths, cx)))
            .drag_over::<ExternalPaths>(move |style, _, _, _| style.bg(t.accent_soft))
            .relative()
            .flex()
            .size_full()
            .bg(t.bg)
            .text_color(t.text)
            .text_size(px(m::TEXT_BASE))
            .child(sidebar(self, t, cx))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .relative()
                    .flex()
                    .flex_col()
                    .child(page),
            )
            .when(overlays, |el| {
                // a click anywhere outside the open popover closes it
                el.child(
                    deferred(
                        div()
                            .id("popover-catcher")
                            .absolute()
                            .inset_0()
                            .occlude()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.popover = None;
                                    cx.notify();
                                }),
                            ),
                    )
                    .with_priority(1),
                )
            })
            .when_some(self.dialog.clone(), |el, dialog| {
                el.child(deferred(dialog_layer(self, t, &dialog, window, cx)).with_priority(3))
            })
            .when_some(self.toast.clone(), |el, (message, tone)| {
                el.child(deferred(toast(t, message, tone)).with_priority(4))
            })
    }
}

fn brand(side: f32, t: &Palette) -> Div {
    div()
        .size(px(side))
        .flex_none()
        .rounded(px(side * 0.28))
        .bg(t.accent)
        .flex()
        .items_center()
        .justify_center()
        .child(icon("brand.svg", side * 0.72, gpui::rgb(0xffffff)))
}

fn sidebar(this: &Launcher, t: &'static Palette, cx: &Context<Launcher>) -> Div {
    let current = this.route.nav();
    let active = this.active();
    let warm_percent = active
        .filter(|run| run.kind() == Kind::Warm)
        .map(|run| pages::warm_percent(this, run));
    let item = |nav: Nav, trailing: Option<(String, gpui::Rgba)>| {
        let selected = current == nav;
        nav_item(
            t,
            nav.label(),
            nav.icon(selected),
            nav.label(),
            selected,
            trailing,
            m::TEXT_BASE,
            on(move |this, _, cx| this.navigate(nav.route(), cx)),
            cx,
        )
    };
    let count_color = if current == Nav::Library {
        t.accent_text
    } else {
        t.text3
    };
    let runners_note = if this.builds.is_empty() {
        Some(("Set up".to_owned(), t.warning))
    } else {
        None
    };
    let console = Console::of(this.settings.profile);
    col()
        .w(px(m::SIDEBAR))
        .flex_none()
        .h_full()
        .bg(t.bg)
        .border_r_1()
        .border_color(t.border)
        .px(px(12.))
        .pt(px(16.))
        .gap(px(2.))
        .child(
            row()
                .h(px(32.))
                .pl(px(8.))
                .pr(px(2.))
                .gap(px(10.))
                .child(brand(20., t))
                .child(text(15., FontWeight::SEMIBOLD, t.text, "MetalVI").flex_1())
                .child(
                    Button::icon_only("sidebar-search", "search.svg")
                        .small()
                        .render(
                            t,
                            Some(on(|this, window, cx| this.focus_search(window, cx))),
                            cx,
                        ),
                ),
        )
        .child(div().h(px(22.)))
        .child(item(
            Nav::Library,
            Some((this.store.games.len().to_string(), count_color)),
        ))
        .child(item(Nav::Saves, None))
        .child(group_label(t, "Build", false))
        .child(item(
            Nav::Warmup,
            warm_percent.map(|p| (p.map_or("…".to_owned(), |p| format!("{p}%")), t.accent_text)),
        ))
        .child(item(Nav::Runners, runners_note))
        .child(group_label(t, "App", false))
        .child(item(Nav::Settings, None))
        .child(div().flex_1())
        .when_some(active, |el, run| el.child(task_card(this, t, run, cx)))
        .child(
            row()
                .h(px(48.))
                .mt(px(8.))
                .mx(px(-12.))
                .px(px(16.))
                .gap(px(6.))
                .border_t_1()
                .border_color(t.divider)
                .child(foot_chip(t, Some(Tone::Success), console.label()))
                .child(if this.gpu_locked {
                    foot_chip(t, Some(Tone::Warning), "GPU in use")
                } else {
                    foot_chip(t, None, "Offline")
                }),
        )
}

/// The running game or warm-up, at the sidebar's foot: click to go to it.
fn task_card(
    this: &Launcher,
    t: &'static Palette,
    run: &crate::jobs::Run,
    cx: &Context<Launcher>,
) -> impl IntoElement {
    let game_id = this.run_game_id(run);
    let game = game_id.as_deref().and_then(|id| this.store.game(id));
    let title = game.map_or_else(|| crate::runtime::GAME.to_owned(), |g| g.title.clone());
    let (status, route) = match run.kind() {
        Kind::Play => (
            pages::play_status(run),
            game_id.clone().map_or(Route::Library, Route::Game),
        ),
        Kind::Warm => (
            format!("Warming up · {}", crate::format::clock(run.elapsed())),
            Route::Warmup,
        ),
    };
    let percent = (run.kind() == Kind::Warm).then(|| pages::warm_percent(this, run));
    let hover = t.hover;
    clickable(
        col()
            .id("task-card")
            .gap(px(9.))
            .p(px(12.))
            .rounded(px(10.))
            .border_1()
            .border_color(t.raised)
            .hover(move |s| s.bg(hover))
            .child(
                row()
                    .gap(px(10.))
                    .when_some(game, |el, game| {
                        el.child(cover_art(t, game, 26., 32., 4., false))
                    })
                    .child(
                        col()
                            .flex_1()
                            .min_w_0()
                            .gap(px(2.))
                            .child(text(m::TEXT_SM, FontWeight::MEDIUM, t.text, title).truncate())
                            .child(
                                row()
                                    .gap(px(6.))
                                    .child(dot(
                                        if run.kind() == Kind::Play {
                                            t.success
                                        } else {
                                            t.accent
                                        },
                                        6.,
                                    ))
                                    .child(caption(t, status).text_color(t.text2).truncate()),
                            ),
                    )
                    .when_some(percent.flatten(), |el, p| {
                        el.child(text(
                            m::TEXT_XS,
                            FontWeight::MEDIUM,
                            t.accent_text,
                            format!("{p}%"),
                        ))
                    }),
            )
            .when_some(percent, |el, p| {
                el.child(pixel_bar(t, p.map(|p| p as f32 / 100.), 3., t.accent))
            }),
        Some(on(move |this, _, cx| this.navigate(route.clone(), cx))),
        cx,
    )
}

/// Wraps a trigger so `panel` floats under it, its top-right at the trigger's bottom-right.
pub fn anchored_below(
    trigger: impl IntoElement,
    open: bool,
    panel: impl FnOnce() -> AnyElement,
) -> Div {
    div().relative().child(trigger).when(open, |el| {
        el.child(
            div().absolute().right_0().bottom_0().child(
                deferred(
                    anchored()
                        .anchor(Corner::TopRight)
                        .offset(point(px(0.), px(6.)))
                        .snap_to_window_with_margin(px(8.))
                        .child(panel()),
                )
                .with_priority(2),
            ),
        )
    })
}

/// XSEmu's Runs with picker: every runner this game can run with, and which it uses.
pub fn runs_with_picker(
    this: &Launcher,
    t: &'static Palette,
    game: &model::Game,
    cx: &Context<Launcher>,
) -> AnyElement {
    let list = this.runner_list();
    let chosen = this.runner_for(game).id;
    let gpu = this.host.as_ref().map_or_else(
        || "Your GPU: Apple silicon".to_owned(),
        |host| format!("Your GPU: {}", host.chip),
    );
    let id = game.id.clone();
    let title = game.title.clone();
    let rows = list.into_iter().enumerate().map(|(index, runner)| {
        let selected = runner.id == chosen;
        let is_auto = runner.id == model::AUTO_RUNNER;
        let installed = runner.installed;
        let hover = t.hover;
        let id = id.clone();
        let runner_id = runner.id.clone();
        let mark = if is_auto {
            div()
                .size(px(30.))
                .flex_none()
                .rounded(px(7.))
                .bg(t.accent)
                .flex()
                .items_center()
                .justify_center()
                .child(icon("brand.svg", 20., gpui::rgb(0xffffff)))
        } else {
            div()
                .size(px(30.))
                .flex_none()
                .rounded(px(7.))
                .bg(t.sunken)
                .border_1()
                .border_color(t.border)
                .flex()
                .items_center()
                .justify_center()
                .child(icon("runner.svg", 15., t.text2))
        };
        let description = if is_auto {
            format!(
                "Built in · {} · opens its own window",
                runner.detail.trim_start_matches("Newest VIctory build · ")
            )
        } else if runner.custom {
            format!("Added by you · {}", crate::format::tilde(&runner.detail))
        } else if installed {
            format!("Installed · {}", crate::format::tilde(&runner.detail))
        } else {
            "Not found · its victory.exe is gone".to_owned()
        };
        let el = row()
            .id(("runs-with", index))
            .items_start()
            .gap(px(12.))
            .px(px(12.))
            .py(px(10.))
            .rounded(px(m::RADIUS_LG))
            .when(selected, |el| el.bg(t.accent_soft))
            .child(mark)
            .child(
                col()
                    .flex_1()
                    .min_w_0()
                    .gap(px(4.))
                    .child(
                        row()
                            .gap(px(6.))
                            .child(text(
                                m::TEXT_SM + 1.,
                                FontWeight::SEMIBOLD,
                                t.text,
                                runner.name.clone(),
                            ))
                            .when(is_auto, |el| {
                                el.child(text(m::TEXT_XS, FontWeight::NORMAL, t.text2, "Default"))
                            })
                            .when(!is_auto, |el| {
                                el.child(chip(t, Some("chip.svg"), "APPLE METAL"))
                            }),
                    )
                    .when(runner.recommended, |el| {
                        el.child(
                            row().child(
                                row()
                                    .gap(px(5.))
                                    .h(px(22.))
                                    .px(px(7.))
                                    .rounded(px(6.))
                                    .bg(t.accent_soft)
                                    .w_auto()
                                    .flex_none()
                                    .child(icon("check.svg", 12., t.accent_text))
                                    .child(text(
                                        m::TEXT_XS,
                                        FontWeight::MEDIUM,
                                        t.accent_text,
                                        "Recommended for your GPU",
                                    )),
                            ),
                        )
                    })
                    .child(caption(t, description).text_color(t.text2).truncate()),
            )
            .when(selected, |el| {
                el.child(icon("check.svg", 16., t.accent).mt(px(6.)))
            });
        if selected || !installed {
            el.when(!installed, |el| el.opacity(m::DISABLED_OPACITY))
                .into_any_element()
        } else {
            clickable(
                el.hover(move |s| s.bg(hover)),
                Some(on(move |this, _, cx| {
                    this.set_runner(&id, Some(runner_id.clone()), cx)
                })),
                cx,
            )
            .into_any_element()
        }
    });
    popover(t, 460.)
        .id("runs-with-picker")
        .child(
            row()
                .h(px(40.))
                .px(px(18.))
                .gap(px(8.))
                .child(
                    div()
                        .flex_1()
                        .text_size(px(m::TEXT_XS))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(t.text2)
                        .child("RUNS WITH"),
                )
                .child(icon("chip.svg", 13., t.text3))
                .child(caption(t, gpu)),
        )
        .child(
            div()
                .id("runs-with-list")
                .max_h(px(372.))
                .overflow_y_scroll()
                .child(col().px(px(6.)).pb(px(6.)).gap(px(2.)).children(rows)),
        )
        .child(
            row()
                .h(px(42.))
                .px(px(18.))
                .border_t_1()
                .border_color(t.divider)
                .child(caption(t, format!("Applies to {title} only.")).flex_1())
                .child(
                    Button::new("manage-runners", "Manage runners")
                        .variant(Variant::Link)
                        .small()
                        .render(
                            t,
                            Some(on(|this, _, cx| this.navigate(Route::Runners, cx))),
                            cx,
                        ),
                ),
        )
        .into_any_element()
}

/// The details page's "…" menu.
pub fn more_menu(
    this: &Launcher,
    t: &'static Palette,
    game: &model::Game,
    cx: &Context<Launcher>,
) -> AnyElement {
    let status = this.status.get(&game.id);
    let cache = status.map(|s| s.paths.cache());
    let log = game.last_run.as_ref().map(|run| run.log.clone());
    let (id1, id2, id3, id4) = (
        game.id.clone(),
        game.id.clone(),
        game.id.clone(),
        game.id.clone(),
    );
    let profile = status.map_or("", |s| s.paths.profile().name);
    popover(t, 260.)
        .id("more-menu")
        .p(px(4.))
        .child(menu_item(
            t,
            "more-cover",
            "file.svg",
            "Choose cover art…",
            false,
            true,
            on(move |this, _, cx| this.choose_cover(&id1, cx)),
            cx,
        ))
        .child(menu_item(
            t,
            "more-copy",
            "external.svg",
            "Copy launch command",
            false,
            true,
            on(move |this, _, cx| match this.launch_command(&id2) {
                Ok(line) => this.copy(line, "Launch command", cx),
                Err(issue) => {
                    this.popover = None;
                    this.toast(issue, Tone::Warning, cx);
                }
            }),
            cx,
        ))
        .child(menu_item(
            t,
            "more-log",
            "file.svg",
            "Open last log",
            false,
            log.is_some(),
            on(move |this, _, cx| {
                if let Some(log) = &log {
                    this.popover = None;
                    this.open(Some("-t"), log, cx);
                }
            }),
            cx,
        ))
        .child(menu_item(
            t,
            "more-logs",
            "folder.svg",
            "Open logs folder",
            false,
            true,
            on(|this, _, cx| {
                this.popover = None;
                let runs = this.support.join("runs");
                this.open(None, &runs, cx);
            }),
            cx,
        ))
        .child(div().my(px(4.)).mx(px(6.)).child(hairline(t)))
        .child(menu_item(
            t,
            "more-clear",
            "trash.svg",
            "Clear shader cache…",
            true,
            cache.is_some() && !this.busy(),
            on(move |this, window, cx| {
                if let Some(path) = cache.clone() {
                    let what = format!("the {profile} shader cache");
                    this.open_dialog(Dialog::ClearCache { path, what }, window, cx);
                }
            }),
            cx,
        ))
        .child(menu_item(
            t,
            "more-remove",
            "close-circle.svg",
            "Remove from library…",
            true,
            this.active_for(&id3).is_none(),
            on(move |this, window, cx| {
                this.open_dialog(Dialog::RemoveGame(id4.clone()), window, cx)
            }),
            cx,
        ))
        .into_any_element()
}

/// The library's sort menu.
pub fn sort_menu(this: &Launcher, t: &'static Palette, cx: &Context<Launcher>) -> AnyElement {
    let current = this.store.app.sort;
    popover(t, 200.)
        .id("sort-menu")
        .p(px(4.))
        .children(model::Sort::ALL.into_iter().map(|sort| {
            menu_item(
                t,
                ("sort", sort as usize),
                if sort == current {
                    "check.svg"
                } else {
                    "pending.svg"
                },
                sort.label(),
                false,
                true,
                on(move |this, _, cx| {
                    this.popover = None;
                    this.update_app(cx, |app| app.sort = sort);
                }),
                cx,
            )
        }))
        .into_any_element()
}

fn dialog_frame(t: &Palette, title: &str, body: impl IntoElement, buttons: Vec<AnyElement>) -> Div {
    col()
        .w(px(440.))
        .rounded(px(m::SHELL_RADIUS))
        .bg(t.well)
        .border_1()
        .border_color(t.border_strong)
        .shadow_lg()
        .occlude()
        .child(
            col()
                .p(px(24.))
                .gap(px(12.))
                .child(text(
                    m::TEXT_LG,
                    FontWeight::SEMIBOLD,
                    t.text,
                    title.to_owned(),
                ))
                .child(body),
        )
        .child(
            row()
                .justify_end()
                .gap(px(8.))
                .px(px(24.))
                .py(px(16.))
                .bg(t.panel)
                .border_t_1()
                .border_color(t.divider)
                .rounded_b(px(m::SHELL_RADIUS))
                .children(buttons),
        )
}

fn cancel(t: &'static Palette, cx: &Context<Launcher>) -> AnyElement {
    Button::new("dialog-cancel", "Cancel")
        .render(t, Some(on(|this, _, cx| this.close_overlays(cx))), cx)
        .into_any_element()
}

fn dialog_layer(
    this: &Launcher,
    t: &'static Palette,
    dialog: &Dialog,
    window: &Window,
    cx: &Context<Launcher>,
) -> impl IntoElement {
    let body = match dialog {
        Dialog::ClearCache { path, what } => {
            let target = path.clone();
            let size = this
                .size_of(path)
                .map(|b| format!(" ({})", crate::format::bytes(b)))
                .unwrap_or_default();
            dialog_frame(
                t,
                "Clear the shader cache?",
                col()
                    .gap(px(10.))
                    .child(muted(t, format!("This deletes {what}{size}. Every game that uses it stalls on its next run until you warm it up again.")).line_height(px(19.)))
                    .child(mono(t, crate::format::tilde(&path.display().to_string())).text_color(t.text2)),
                vec![
                    cancel(t, cx),
                    Button::new("dialog-clear", "Clear cache")
                        .variant(Variant::Danger)
                        .render(t, Some(on(move |this, _, cx| this.clear_cache(target.clone(), cx))), cx)
                        .into_any_element(),
                ],
            )
        }
        Dialog::RemoveGame(id) => {
            let title = this
                .store
                .game(id)
                .map_or_else(String::new, |g| g.title.clone());
            let id = id.clone();
            dialog_frame(
                t,
                &format!("Remove {title}?"),
                muted(t, "It leaves the library only. Its files, saves and shader cache stay on this Mac, and a rescan of its folder adds it back.").line_height(px(19.)),
                vec![
                    cancel(t, cx),
                    Button::new("dialog-remove", "Remove")
                        .variant(Variant::Danger)
                        .render(t, Some(on(move |this, _, cx| this.remove_game(&id, cx))), cx)
                        .into_any_element(),
                ],
            )
        }
        Dialog::CustomRunner { path } => {
            let chosen = path.clone();
            let name_focused = this.runner_name.focus.is_focused(window);
            let desc_focused = this.runner_desc.focus.is_focused(window);
            dialog_frame(
                t,
                "Add custom runner",
                col()
                    .gap(px(12.))
                    .child(muted(t, "Pick a victory.exe you built yourself, for example from your own fork. MetalVI runs it through the same Wine and Metal bridge as its own builds.").line_height(px(19.)))
                    .child(
                        row()
                            .gap(px(10.))
                            .child(
                                div().flex_1().min_w_0().child(match path {
                                    Some(path) => mono(t, crate::format::tilde(&path.display().to_string())).truncate(),
                                    None => caption(t, "No victory.exe chosen"),
                                }),
                            )
                            .child(
                                Button::new("runner-choose", "Choose victory.exe…")
                                    .icon("folder.svg")
                                    .render(t, Some(on(|this, _, cx| this.choose_runner_exe(cx))), cx),
                            ),
                    )
                    .child(caption(t, "Name"))
                    .child(field_box(t, "runner-name", &this.runner_name, name_focused, "My VIctory build", None, None)
                        .on_key_down(cx.listener(|this, e: &KeyDownEvent, w, cx| this.field_key(FieldId::RunnerName, e, w, cx))))
                    .child(caption(t, "Description"))
                    .child(field_box(t, "runner-desc", &this.runner_desc, desc_focused, "What this build is (optional)", None, None)
                        .on_key_down(cx.listener(|this, e: &KeyDownEvent, w, cx| this.field_key(FieldId::RunnerDesc, e, w, cx)))),
                vec![
                    cancel(t, cx),
                    Button::new("dialog-add-runner", "Add runner")
                        .variant(Variant::Primary)
                        .enabled(chosen.is_some())
                        .render(t, Some(on(move |this, _, cx| this.add_custom_runner(chosen.clone(), cx))), cx)
                        .into_any_element(),
                ],
            )
        }
        Dialog::Share(code) => {
            let copy = code.clone();
            dialog_frame(
                t,
                "Share settings",
                col()
                    .gap(px(10.))
                    .child(muted(t, "This code carries your graphics, overlay and run profile choices. Paste it into Settings → Run profile → Import on another Mac.").line_height(px(19.)))
                    .child(
                        div()
                            .p(px(12.))
                            .rounded(px(m::RADIUS_LG))
                            .bg(t.sunken)
                            .child(mono(t, code.clone()).text_color(t.text2).line_height(px(18.))),
                    ),
                vec![
                    cancel(t, cx),
                    Button::new("dialog-copy-code", "Copy code")
                        .variant(Variant::Primary)
                        .render(t, Some(on(move |this, _, cx| {
                            this.dialog = None;
                            this.copy(copy.clone(), "Settings code", cx);
                        })), cx)
                        .into_any_element(),
                ],
            )
        }
        Dialog::Import => {
            let focused = this.paste_field.focus.is_focused(window);
            dialog_frame(
                t,
                "Import settings",
                col()
                    .gap(px(10.))
                    .child(muted(t, "Paste a settings code (⌘V). It replaces your graphics, overlay and run profile choices; your games and runners stay.").line_height(px(19.)))
                    .child(field_box(t, "paste-code", &this.paste_field, focused, "metalvi-settings:{…}", None, None)
                        .on_key_down(cx.listener(|this, e: &KeyDownEvent, w, cx| this.field_key(FieldId::Paste, e, w, cx)))),
                vec![
                    cancel(t, cx),
                    Button::new("dialog-import", "Import")
                        .variant(Variant::Primary)
                        .enabled(!this.paste_field.text.is_empty())
                        .render(t, Some(on(|this, _, cx| {
                            let code = this.paste_field.text.clone();
                            this.import_settings(&code, cx);
                        })), cx)
                        .into_any_element(),
                ],
            )
        }
        Dialog::Restore {
            backup,
            title_id,
            title,
        } => {
            let (b, id) = (backup.clone(), title_id.clone());
            dialog_frame(
                t,
                "Restore this backup?",
                muted(t, format!("The saves of {title} are replaced by this backup. The launcher backs up the current saves first, so you can go back.")).line_height(px(19.)),
                vec![
                    cancel(t, cx),
                    Button::new("dialog-restore", "Restore")
                        .variant(Variant::Primary)
                        .render(t, Some(on(move |this, _, cx| this.restore(b.clone(), id.clone(), cx))), cx)
                        .into_any_element(),
                ],
            )
        }
    };
    div()
        .id("dialog-scrim")
        .absolute()
        .inset_0()
        .bg(t.scrim)
        .occlude()
        .flex()
        .items_center()
        .justify_center()
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(|this, _: &MouseDownEvent, _, cx| this.close_overlays(cx)),
        )
        .child(
            div()
                .id("dialog")
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .child(body),
        )
}

fn toast(t: &Palette, message: String, tone: Tone) -> impl IntoElement {
    div()
        .absolute()
        .bottom(px(20.))
        .left_0()
        .right_0()
        .flex()
        .justify_center()
        .child(
            row()
                .max_w(px(620.))
                .gap(px(10.))
                .px(px(14.))
                .py(px(10.))
                .rounded(px(10.))
                .bg(t.hud)
                .shadow_lg()
                .child(dot(
                    if tone == Tone::Neutral {
                        t.hud_text2
                    } else {
                        t.tone(tone)
                    },
                    7.,
                ))
                .child(
                    text(m::TEXT_SM, FontWeight::MEDIUM, t.hud_text, message).line_height(px(18.)),
                ),
        )
}

/// The scroll area every page but the details page sits in: a centred column.
pub fn page_scroll(id: &'static str, width: f32, content: impl IntoElement) -> impl IntoElement {
    div().id(id).flex_1().min_h_0().overflow_y_scroll().child(
        div().w_full().flex().justify_center().child(
            div()
                .w_full()
                .max_w(px(width + 2. * m::PAGE_PADDING))
                .px(px(m::PAGE_PADDING))
                .pt(px(m::S12 - 8.))
                .pb(px(m::S12))
                .child(content),
        ),
    )
}

pub fn picker<F: Fn(usize, &mut Launcher, &mut Context<Launcher>) + 'static>(f: F) -> Pick {
    Rc::new(f)
}
