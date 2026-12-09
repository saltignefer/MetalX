//! A game's details: hero, action bar with Runs with, and its cards (XSEmu
//! `pages/GameDetailsPage`, `widgets/GameHero`).

use crate::app::{Dialog, Launcher, Popover};
use crate::cache::Readiness;
use crate::format;
use crate::jobs::{Kind, Run, State};
use crate::model::{self, Console, Game, Overrides, Route, Upscaler, WindowSize};
use crate::shell::{anchored_below, more_menu, picker, runs_with_picker};
use crate::theme::{Palette, Tone, metrics as m};
use crate::widgets::*;
use gpui::{AnyElement, Context, Div, FontWeight, Window, div, prelude::*, px};

pub fn render(
    this: &mut Launcher,
    t: &'static Palette,
    id: &str,
    _window: &mut Window,
    cx: &mut Context<Launcher>,
) -> AnyElement {
    let Some(game) = this.store.game(id).cloned() else {
        return col()
            .p(px(40.))
            .gap(px(12.))
            .child(text(
                m::TEXT_LG,
                FontWeight::SEMIBOLD,
                t.text,
                "This game left the library.",
            ))
            .child(
                div().child(
                    Button::new("back-library", "Library")
                        .icon("back.svg")
                        .render(
                            t,
                            Some(on(|this, _, cx| this.navigate(Route::Library, cx))),
                            cx,
                        ),
                ),
            )
            .into_any_element();
    };
    let content = col()
        .w_full()
        .child(hero(t, &game, cx))
        .child(action_bar(this, t, &game, cx))
        .child(
            col()
                .w_full()
                .px(px(m::PAGE_PADDING))
                .py(px(24.))
                .gap(px(16.))
                .children(issue(this, t, &game))
                .children(
                    this.active_for(&game.id)
                        .cloned()
                        .map(|run| live_run(this, t, &run, cx)),
                )
                .child(
                    row()
                        .w_full()
                        .items_start()
                        .gap(px(16.))
                        .child(
                            col()
                                .flex_1()
                                .min_w_0()
                                .gap(px(16.))
                                .child(game_card(this, t, &game, cx))
                                .child(last_run_card(this, t, &game, cx)),
                        )
                        .child(
                            col()
                                .flex_1()
                                .min_w_0()
                                .gap(px(16.))
                                .child(cache_card(this, t, &game, cx))
                                .child(overrides_card(this, t, &game, cx)),
                        ),
                ),
        );
    div()
        .id("details-page")
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .child(content)
        .into_any_element()
}

fn hero(t: &'static Palette, game: &Game, cx: &Context<Launcher>) -> impl IntoElement {
    let mut meta = vec![];
    if let Some(publisher) = &game.publisher {
        meta.push(publisher.clone());
    }
    meta.push(format::played(game.played_secs));
    if let Some(last) = game.last_played {
        meta.push(format!(
            "last played {}",
            format::ago(last, crate::library::unix_now())
        ));
    }
    let white = gpui::rgb(0xffffff);
    div()
        .relative()
        .w_full()
        .h(px(232.))
        .flex_none()
        .overflow_hidden()
        .bg(gpui::linear_gradient(
            115.,
            gpui::linear_color_stop(gpui::rgb(0x1b1b22), 0.),
            gpui::linear_color_stop(gpui::rgb(0x3a2f3c), 1.),
        ))
        .when_some(backdrop(game), |el, art| el.child(art))
        .child(fade_right(gpui::rgb(0x111111), 0.05, 0.9).opacity(0.85))
        .child(fade_up(gpui::rgb(0x000000), 0.55))
        .child(
            col()
                .relative()
                .size_full()
                .px(px(m::PAGE_PADDING))
                .pt(px(20.))
                .pb(px(24.))
                .justify_between()
                .child(
                    div().child(clickable(
                        row()
                            .id("hero-back")
                            .gap(px(6.))
                            .h(px(28.))
                            .px(px(6.))
                            .ml(px(-6.))
                            .rounded(px(6.))
                            .hover(|s| s.bg(gpui::rgba(0xffffff1f)))
                            .child(icon("back.svg", 15., white))
                            .child(text(m::TEXT_SM, FontWeight::MEDIUM, white, "Library")),
                        Some(on(|this, _, cx| this.navigate(Route::Library, cx))),
                        cx,
                    )),
                )
                .child(
                    row()
                        .items_end()
                        .gap(px(20.))
                        .child(cover_art(t, game, 96., 144., m::RADIUS_LG, false).shadow_lg())
                        .child(
                            col()
                                .flex_1()
                                .min_w_0()
                                .gap(px(6.))
                                .pb(px(14.))
                                .child(
                                    text(
                                        m::TEXT_2XL + 2.,
                                        FontWeight::SEMIBOLD,
                                        white,
                                        game.title.clone(),
                                    )
                                    .truncate(),
                                )
                                .child(text(
                                    m::TEXT_SM + 1.,
                                    FontWeight::NORMAL,
                                    gpui::rgba(0xffffffbf),
                                    meta.join(" · "),
                                )),
                        ),
                ),
        )
}

fn action_bar(
    this: &Launcher,
    t: &'static Palette,
    game: &Game,
    cx: &Context<Launcher>,
) -> impl IntoElement {
    let status = this.status.get(&game.id);
    let active = this.active_for(&game.id);
    let warming = super::warming(this, &game.id);
    let other_busy = this.busy() && active.is_none() && !warming;
    let playable = game.playable();
    let play_issue = status.and_then(|s| s.play_issue.clone());
    let warm_issue = status.and_then(|s| s.warm_issue.clone());
    let ready = status.is_some_and(|s| s.readiness.ready());
    let id = game.id.clone();
    let play_button = match active.map(Run::kind) {
        Some(Kind::Play) => Button::new(
            "play",
            if active.is_some_and(|r| r.cancellation_pending()) {
                "Stopping…"
            } else {
                "Stop"
            },
        )
        .icon("stop-bold.svg")
        .variant(Variant::Danger)
        .page()
        .render(t, Some(on(|this, _, cx| this.stop(cx))), cx),
        _ => {
            let label = if this.pending.as_ref().is_some_and(|p| p.game == game.id) {
                "Warming, then playing…"
            } else if !ready && this.store.app.warm_before_play {
                "Warm up & Play"
            } else {
                "Play"
            };
            Button::new("play", label)
                .icon("play-bold.svg")
                .variant(Variant::Accent)
                .page()
                .enabled(playable && play_issue.is_none() && !this.busy())
                .render(t, Some(on(move |this, _, cx| this.play(&id, cx))), cx)
        }
    };
    let warm_id = game.id.clone();
    let warm_button = match active.map(Run::kind) {
        Some(Kind::Warm) => Button::new("warm", "Cancel warm-up")
            .icon("close.svg")
            .page()
            .render(t, Some(on(|this, _, cx| this.stop(cx))), cx),
        _ => Button::new(
            "warm",
            if status.is_some_and(|s| !matches!(s.readiness, Readiness::Cold)) {
                "Warm up again"
            } else {
                "Warm up"
            },
        )
        .icon("bolt.svg")
        .page()
        .enabled(playable && warm_issue.is_none() && !this.busy())
        .render(t, Some(on(move |this, _, cx| this.warm(&warm_id, cx))), cx),
    };
    let runner = this.runner_for(game);
    let is_default = game.runner.is_none();
    let picker_open = this.popover == Some(Popover::RunsWith(game.id.clone()));
    let more_open = this.popover == Some(Popover::More(game.id.clone()));
    let runs_id = game.id.clone();
    let more_id = game.id.clone();
    let folder = game.folder.clone();
    let hover = t.raised;
    let trigger = clickable(
        row()
            .id("runs-with-trigger")
            .h(px(m::PAGE_ACTION))
            .pl(px(6.))
            .pr(px(10.))
            .gap(px(8.))
            .rounded(px(m::RADIUS_LG))
            .bg(t.well)
            .border_1()
            .border_color(if picker_open {
                t.accent
            } else {
                t.border_strong
            })
            .hover(move |s| s.bg(hover))
            .child(
                div()
                    .size(px(22.))
                    .rounded(px(6.))
                    .bg(if runner.id == model::AUTO_RUNNER {
                        t.accent
                    } else {
                        t.sunken
                    })
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(if runner.id == model::AUTO_RUNNER {
                        icon("brand.svg", 15., gpui::rgb(0xffffff))
                    } else {
                        icon("runner.svg", 13., t.text2)
                    }),
            )
            .child(
                text(
                    m::TEXT_SM,
                    FontWeight::SEMIBOLD,
                    t.text,
                    runner.name.clone(),
                )
                .max_w(px(180.))
                .truncate(),
            )
            .when(is_default, |el| el.child(caption(t, "Default")))
            .child(icon("chevron-down.svg", 14., t.text3)),
        Some(on(move |this, _, cx| {
            this.toggle_popover(Popover::RunsWith(runs_id.clone()), cx)
        })),
        cx,
    );
    row()
        .w_full()
        .h(px(68.))
        .flex_none()
        .px(px(m::PAGE_PADDING))
        .gap(px(8.))
        .bg(t.well)
        .border_b_1()
        .border_color(t.border)
        .child(play_button)
        .child(warm_button)
        .child(div().ml(px(14.)).child(if !playable {
            pill(t, Tone::Neutral, "Not a MetalVI title yet")
        } else if other_busy {
            pill(t, Tone::Warning, "Emulator busy")
        } else {
            super::shader_pill(t, status, warming)
        }))
        .child(div().flex_1())
        .child(
            caption(t, "Runs with")
                .text_size(px(m::TEXT_SM))
                .text_color(t.text2)
                .mr(px(2.)),
        )
        .child(anchored_below(trigger, picker_open, || {
            runs_with_picker(this, t, game, cx)
        }))
        .child(
            Button::new("open-folder", "Open folder")
                .icon("folder.svg")
                .variant(Variant::Ghost)
                .page()
                .enabled(game.present())
                .render(
                    t,
                    Some(on(move |this, _, cx| this.open(None, &folder, cx))),
                    cx,
                ),
        )
        .child(anchored_below(
            Button::icon_only("more", "more.svg")
                .page()
                .selected(more_open)
                .render(
                    t,
                    Some(on(move |this, _, cx| {
                        this.toggle_popover(Popover::More(more_id.clone()), cx)
                    })),
                    cx,
                ),
            more_open,
            || more_menu(this, t, game, cx),
        ))
}

fn issue(this: &Launcher, t: &Palette, game: &Game) -> Option<Div> {
    if !game.present() {
        return Some(note(
            t,
            Tone::Danger,
            format!(
                "Game files missing: {} is gone. Reconnect its drive or remove the game.",
                game.folder.display()
            ),
        ));
    }
    if !game.playable() {
        return Some(note(
            t,
            Tone::Neutral,
            format!(
                "MetalVI plays {} titles today. This folder's executable is {}, so Play and Warm-up stay off.",
                crate::runtime::GAME,
                game.exe.as_deref().unwrap_or("unknown")
            ),
        ));
    }
    let status = this.status.get(&game.id)?;
    status
        .play_issue
        .as_ref()
        .map(|issue| note(t, Tone::Warning, issue.clone()))
}

/// The running Play or Warm of this game, with its progress and the log's last lines.
fn live_run(this: &Launcher, t: &'static Palette, run: &Run, cx: &Context<Launcher>) -> Div {
    let stopping = run.cancellation_pending() || run.state() == &State::Stopping;
    let (title, tone) = match run.kind() {
        Kind::Play => (super::play_status(run), Tone::Success),
        Kind::Warm => (
            match super::warm_percent(this, run) {
                Some(p) => format!("Building Metal pipelines · {p}%"),
                None => "Scanning game files".into(),
            },
            Tone::Accent,
        ),
    };
    let log = run.log();
    card(t)
        .child(
            row()
                .px(px(18.))
                .py(px(14.))
                .gap(px(10.))
                .child(dot(t.tone(tone), 7.))
                .child(text(m::TEXT_SM + 1., FontWeight::SEMIBOLD, t.text, title).flex_1())
                .child(caption(
                    t,
                    format!("Elapsed {}", format::clock(run.elapsed())),
                ))
                .child(
                    Button::new("live-log", "Show log")
                        .small()
                        .variant(Variant::Ghost)
                        .render(
                            t,
                            Some(on(move |this, _, cx| this.open(Some("-t"), &log, cx))),
                            cx,
                        ),
                )
                .child(
                    Button::new("live-stop", if stopping { "Stopping…" } else { "Stop" })
                        .small()
                        .enabled(!stopping)
                        .render(t, Some(on(|this, _, cx| this.stop(cx))), cx),
                ),
        )
        .when(run.kind() == Kind::Warm, |el| {
            el.child(div().px(px(18.)).pb(px(12.)).child(pixel_bar(
                t,
                super::warm_percent(this, run).map(|p| p as f32 / 100.),
                7.,
                t.accent,
            )))
        })
        .when(!this.log_tail.is_empty(), |el| {
            el.child(
                col()
                    .mx(px(18.))
                    .mb(px(16.))
                    .p(px(10.))
                    .rounded(px(m::RADIUS_LG))
                    .bg(t.sunken)
                    .gap(px(2.))
                    .children(this.log_tail.iter().map(|line| {
                        mono(t, line.clone())
                            .text_size(px(11.5))
                            .text_color(t.text2)
                            .truncate()
                    })),
            )
        })
}

fn path_value(
    t: &'static Palette,
    id: &'static str,
    path: std::path::PathBuf,
    cx: &Context<Launcher>,
) -> impl IntoElement {
    row()
        .flex_1()
        .min_w_0()
        .overflow_hidden()
        .gap(px(8.))
        .child(
            mono(t, crate::format::tilde(&path.display().to_string()))
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .whitespace_nowrap()
                .text_ellipsis(),
        )
        .child(
            Button::new(id, "Show")
                .variant(Variant::Link)
                .small()
                .enabled(path.exists())
                .render(
                    t,
                    Some(on(move |this, _, cx| this.open(Some("-R"), &path, cx))),
                    cx,
                ),
        )
}

fn game_card(this: &Launcher, t: &'static Palette, game: &Game, cx: &Context<Launcher>) -> Div {
    let size = match game.size {
        Some(bytes) => format::bytes(bytes),
        None if this.is_measuring(&game.folder) => "Measuring…".into(),
        None => "Not measured".into(),
    };
    let profile = this
        .status
        .get(&game.id)
        .map_or("", |s| s.paths.profile().name);
    card(t)
        .child(card_head(t, "Game", None))
        .child(kv(
            t,
            "Version",
            game.version.clone().unwrap_or_else(|| "Unknown".into()),
        ))
        .child(kv(
            t,
            "Publisher",
            game.publisher.clone().unwrap_or_else(|| "Unknown".into()),
        ))
        .when_some(game.title_id.clone(), |el, id| {
            el.child(kv(t, "Title ID", mono(t, id)))
        })
        .child(kv(t, "Install size", size))
        .child(kv(
            t,
            "Executable",
            mono(t, game.exe.clone().unwrap_or_else(|| "Not found".into())),
        ))
        .child(kv(t, "Console target", profile.to_owned()))
        .child(kv(
            t,
            "Folder",
            path_value(t, "show-folder", game.folder.clone(), cx),
        ))
}

fn cache_card(this: &Launcher, t: &'static Palette, game: &Game, cx: &Context<Launcher>) -> Div {
    let status = this.status.get(&game.id);
    let warming = super::warming(this, &game.id);
    let (tone, word) = super::shader_state(status, warming);
    let cache = status.map(|s| s.paths.cache());
    let detail = match status.map(|s| &s.readiness) {
        Some(Readiness::WarmReady {
            shaders,
            metal_bytes,
        }) => format!(
            "{} cached shaders · {} Metal archive",
            format::thousands(*shaders),
            format::bytes(*metal_bytes)
        ),
        Some(Readiness::Stale { reason }) => format!("Stale: {reason}"),
        _ => "Play compiles shaders as they first appear.".into(),
    };
    let last_warm = this.runs.iter().find(|run| {
        run.kind() == Kind::Warm
            && this.run_game(run) == Some(game.folder.as_path())
            && !run.state().active()
    });
    let now = crate::library::unix_now();
    let clear = cache.clone().filter(|path| path.exists() && !this.busy());
    let profile = status.map_or("", |s| s.paths.profile().name);
    let size = cache.as_ref().and_then(|c| this.size_of(c));
    card(t)
        .child(card_head(
            t,
            "Shader cache",
            clear.map(|path| {
                Button::new("clear-game-cache", "Clear for this game")
                    .variant(Variant::DangerGhost)
                    .small()
                    .render(
                        t,
                        Some(on(move |this, window, cx| {
                            let what = format!("the {profile} shader cache");
                            this.open_dialog(
                                Dialog::ClearCache {
                                    path: path.clone(),
                                    what,
                                },
                                window,
                                cx,
                            );
                        })),
                        cx,
                    )
                    .into_any_element()
            }),
        ))
        .child(kv(
            t,
            "State",
            row().gap(px(8.)).child(dot(t.tone(tone), 6.)).child(word),
        ))
        .child(kv(t, "Pipelines", detail))
        .child(kv(
            t,
            "Size",
            size.map_or_else(|| "Not measured".into(), format::bytes),
        ))
        .child(kv(
            t,
            "Last warm-up",
            match last_warm {
                Some(run) => {
                    let log = run.log();
                    row()
                        .gap(px(8.))
                        .child(div().flex_1().min_w_0().truncate().child(format!(
                            "{} · {}",
                            format::when(run.started(), now),
                            model::run_result(run.state())
                        )))
                        .child(
                            Button::new("last-warm-log", "Open log")
                                .variant(Variant::Link)
                                .small()
                                .render(
                                    t,
                                    Some(on(move |this, _, cx| this.open(Some("-t"), &log, cx))),
                                    cx,
                                ),
                        )
                        .into_any_element()
                }
                None => "Never".into_any_element(),
            },
        ))
        .when_some(cache, |el, cache| {
            el.child(kv(t, "Folder", path_value(t, "show-cache", cache, cx)))
        })
}

fn last_run_card(
    _this: &Launcher,
    t: &'static Palette,
    game: &Game,
    cx: &Context<Launcher>,
) -> Div {
    let now = crate::library::unix_now();
    let head = card(t).child(card_head(t, "Last run", None));
    let Some(run) = &game.last_run else {
        return head.child(kv(t, "Result", "Not played yet"));
    };
    let log = run.log.clone();
    let tone = match run.result.as_str() {
        "The game exited" | "Stopped by you" => Tone::Success,
        _ => Tone::Danger,
    };
    head.child(kv(
        t,
        "Result",
        row()
            .gap(px(8.))
            .child(dot(t.tone(tone), 6.))
            .child(run.result.clone()),
    ))
    .child(kv(
        t,
        "When",
        format!(
            "{} · ran {}",
            format::when(run.started, now),
            format::duration(run.elapsed)
        ),
    ))
    .child(kv(t, "Played in total", format::played(game.played_secs)))
    .child(kv(
        t,
        "Log",
        row().child(
            Button::new("last-run-log", "Open log")
                .variant(Variant::Link)
                .small()
                .enabled(log.exists())
                .render(
                    t,
                    Some(on(move |this, _, cx| this.open(Some("-t"), &log, cx))),
                    cx,
                ),
        ),
    ))
}

#[allow(clippy::too_many_arguments)]
fn override_row(
    t: &'static Palette,
    label: &str,
    id: &'static str,
    items: &[&str],
    selected: usize,
    enabled: bool,
    pick: Pick,
    cx: &Context<Launcher>,
) -> Div {
    kv(
        t,
        label.to_owned(),
        segmented(t, id, items, Some(selected), enabled, pick, cx),
    )
}

fn overrides_card(
    this: &Launcher,
    t: &'static Palette,
    game: &Game,
    cx: &Context<Launcher>,
) -> Div {
    let o = &game.overrides;
    let count = o.count();
    let locked = this.active_for(&game.id).is_some();
    let default_console = Console::of(this.settings.profile);
    let id = game.id.clone();
    let set = move |change: fn(&mut Overrides, usize)| {
        let id = id.clone();
        picker(move |index, this, cx| this.update_overrides(&id, cx, |o| change(o, index)))
    };
    let console_items = [
        format!(
            "Default ({})",
            if default_console == Console::SeriesS {
                "S"
            } else {
                "X"
            }
        ),
        "Series S".to_owned(),
        "Series X".to_owned(),
    ];
    let console_refs: Vec<&str> = console_items.iter().map(String::as_str).collect();
    let console_sel = match o.console {
        None => 0,
        Some(Console::SeriesS) => 1,
        Some(Console::SeriesX) => 2,
    };
    let window_sel = o.window.map_or(0, |w| {
        1 + WindowSize::ALL.iter().position(|x| *x == w).unwrap_or(0)
    });
    let upscaler_sel = o.upscaler.map_or(0, |u| {
        1 + Upscaler::ALL.iter().position(|x| *x == u).unwrap_or(0)
    });
    let tri = |value: Option<bool>| match value {
        None => 0,
        Some(true) => 1,
        Some(false) => 2,
    };
    let reset_id = game.id.clone();
    card(t)
        .child(card_head(
            t,
            "Per-game overrides",
            Some(
                row()
                    .gap(px(6.))
                    .child(caption(t, match count {
                        0 => "None".to_owned(),
                        n => format::count(n, "override", "overrides"),
                    }))
                    .when(count > 0, |el| {
                        el.child(
                            Button::new("reset-overrides", "Use defaults")
                                .variant(Variant::Link)
                                .small()
                                .enabled(!locked)
                                .render(t, Some(on(move |this, _, cx| this.update_overrides(&reset_id, cx, |o| *o = Overrides::default()))), cx),
                        )
                    })
                    .into_any_element(),
            ),
        ))
        .child(override_row(t, "Console", "ov-console", &console_refs, console_sel, !locked, set(|o, i| {
            o.console = [None, Some(Console::SeriesS), Some(Console::SeriesX)][i];
        }), cx))
        .child(override_row(t, "Window size", "ov-window", &super::settings::with_default(WindowSize::ALL.map(WindowSize::label)), window_sel, !locked, set(|o, i| {
            o.window = i.checked_sub(1).map(|i| WindowSize::ALL[i]);
        }), cx))
        .child(override_row(t, "MetalFX", "ov-upscaler", &super::settings::with_default(Upscaler::ALL.map(Upscaler::label)), upscaler_sel, !locked, set(|o, i| {
            o.upscaler = i.checked_sub(1).map(|i| Upscaler::ALL[i]);
        }), cx))
        .child(override_row(t, "Metal HUD", "ov-hud", &["Default", "On", "Off"], tri(o.hud), !locked, set(|o, i| {
            o.hud = [None, Some(true), Some(false)][i];
        }), cx))
        .child(override_row(t, "Mute audio", "ov-mute", &["Default", "On", "Off"], tri(o.mute), !locked, set(|o, i| {
            o.mute = [None, Some(true), Some(false)][i];
        }), cx))
        .child(kv(
            t,
            "Start in",
            row()
                .gap(px(10.))
                .child(segmented(t, "ov-start", &["Window", "Fullscreen"], Some(0), false, picker(|_, _, _| {}), cx))
                .child(caption(t, "Not in this MetalVI build yet")),
        ))
        .child(
            div()
                .px(px(18.))
                .py(px(12.))
                .border_t_1()
                .border_color(t.divider)
                .child(caption(t, if locked {
                    "The game is running. Changes apply the next time it starts.".to_owned()
                } else {
                    format!("Changes apply the next time {} starts. Native ray tracing comes with Series X.", game.title)
                })),
        )
}
