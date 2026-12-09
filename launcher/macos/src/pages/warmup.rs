//! Shader warm-up: the running warm-up, every game's cache state, the caches on disk and
//! recent runs (XSEmu `pages/WarmupPage`, `widgets/ProgressBlock`).

use crate::app::{Dialog, Launcher};
use crate::format;
use crate::jobs::{Kind, Run, State};
use crate::model::Route;
use crate::shell::page_scroll;
use crate::theme::{Palette, Tone, metrics as m};
use crate::widgets::*;
use gpui::{AnyElement, Context, Div, FontWeight, div, prelude::*, px};

pub fn render(this: &mut Launcher, t: &'static Palette, cx: &mut Context<Launcher>) -> AnyElement {
    let header = page_header(
        t,
        "Shader warm-up",
        Some(
            "Pre-builds every pipeline with the game's runner so the first run doesn't stall."
                .into(),
        ),
        None,
    );
    let mut page = col().w_full().gap(px(20.)).child(header);
    let active_warm = this
        .active()
        .filter(|run| run.kind() == Kind::Warm)
        .cloned();
    if let Some(run) = &active_warm {
        page = page.child(progress_block(this, t, run, cx));
    } else if let Some(run) = this.active().filter(|run| run.kind() == Kind::Play) {
        page = page.child(note(t, Tone::Warning, format!(
            "A game is running ({}). Only one MetalVI process runs at a time: stop it to warm up.",
            super::play_status(run)
        )));
    }
    page = page
        .child(games(this, t, cx))
        .child(caches(this, t, cx))
        .child(recent(this, t, cx));
    page_scroll("warmup-page", m::PAGE_COLUMN, page).into_any_element()
}

fn metric(t: &Palette, label: &str, value: Option<String>) -> Div {
    col()
        .flex_1()
        .min_w_0()
        .gap(px(3.))
        .child(caption(t, label.to_owned()))
        .child(text(
            m::TEXT_BASE,
            FontWeight::MEDIUM,
            t.text,
            value.unwrap_or_else(|| "—".into()),
        ))
}

fn progress_block(
    this: &Launcher,
    t: &'static Palette,
    run: &Run,
    cx: &Context<Launcher>,
) -> impl IntoElement {
    let progress = run.progress();
    let stopping = run.cancellation_pending() || run.state() == &State::Stopping;
    let previous = progress.and_then(|p| this.meter.prior_total(p));
    let rate = this.meter.rate();
    let scanning = progress.is_some_and(|p| p.scanning);
    let remaining = progress.map(|p| previous.unwrap_or(p.total).saturating_sub(p.done));
    let queue_only = scanning && previous.is_none();
    let eta = match (remaining, rate) {
        (Some(n), Some(r)) if n > 0 && r > 0.0 => {
            Some(format!("~{}", format::clock((n as f64 / r).ceil() as u64)))
        }
        (Some(0), _) if queue_only => Some("Looking for more".to_owned()),
        _ => run.eta().map(format::clock),
    };
    let percent = super::warm_percent(this, run);
    let game = this
        .run_game_id(run)
        .and_then(|id| this.store.game(&id).cloned());
    let title = game
        .as_ref()
        .map_or_else(|| crate::runtime::GAME.to_owned(), |g| g.title.clone());
    let detail = match run.state() {
        State::Starting => "Checking the runner and the GPU lock".to_owned(),
        State::Stopping => "No new compiles start. The ones in flight finish first.".to_owned(),
        _ if scanning => run
            .scan()
            .map(|s| s.describe())
            .unwrap_or_else(|| "Scanning game files".into()),
        _ => "Building discovered pipelines".to_owned(),
    };
    let log = run.log();
    shell(
        t,
        "bolt-bold.svg",
        if stopping {
            "Cancelling…"
        } else {
            "Warming up shaders"
        },
        Some(
            row()
                .gap(px(6.))
                .child(
                    Button::new("warm-log", "Show log")
                        .variant(Variant::Ghost)
                        .small()
                        .render(
                            t,
                            Some(on(move |this, _, cx| this.open(Some("-t"), &log, cx))),
                            cx,
                        ),
                )
                .child(
                    Button::new(
                        "warm-cancel",
                        if stopping { "Cancelling…" } else { "Cancel" },
                    )
                    .small()
                    .enabled(!stopping)
                    .render(t, Some(on(|this, _, cx| this.stop(cx))), cx),
                )
                .into_any_element(),
        ),
        col()
            .p(px(20.))
            .gap(px(16.))
            .child(
                row()
                    .gap(px(14.))
                    .when_some(game.as_ref(), |el, game| {
                        el.child(cover_art(t, game, 40., 50., 5., false))
                    })
                    .child(
                        col()
                            .flex_1()
                            .min_w_0()
                            .gap(px(3.))
                            .child(text(m::TEXT_BASE + 1., FontWeight::SEMIBOLD, t.text, title))
                            .child(muted(t, detail).truncate()),
                    )
                    .child(text(
                        m::TEXT_XL,
                        FontWeight::SEMIBOLD,
                        t.accent_text,
                        percent.map_or_else(|| "…".into(), |p| format!("{p}%")),
                    )),
            )
            .child(pixel_bar(
                t,
                percent.map(|p| p as f32 / 100.),
                11.,
                t.accent,
            ))
            .child(
                row()
                    .gap(px(16.))
                    .child(metric(
                        t,
                        if queue_only {
                            "Done / discovered"
                        } else {
                            "Work items"
                        },
                        progress.map(|p| match previous {
                            Some(total) => format!(
                                "{} / ~{}",
                                format::thousands(p.done),
                                format::thousands(total)
                            ),
                            None => format!(
                                "{} / {}",
                                format::thousands(p.done),
                                format::thousands(p.total)
                            ),
                        }),
                    ))
                    .child(metric(
                        t,
                        "Metal PSOs",
                        progress.map(|p| format::thousands(p.pipelines)),
                    ))
                    .child(metric(
                        t,
                        "Couldn't build",
                        progress.map(|p| format::thousands(p.refused)),
                    ))
                    .child(metric(t, "Rate", rate.map(|r| format!("{r:.1}/s"))))
                    .child(metric(
                        t,
                        if queue_only { "Queue ETA" } else { "Time left" },
                        eta.or_else(|| Some("Measuring…".into())),
                    ))
                    .child(metric(t, "Elapsed", Some(format::clock(run.elapsed())))),
            )
            .when(!this.log_tail.is_empty(), |el| {
                el.child(
                    col()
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
            }),
    )
}

fn games(this: &Launcher, t: &'static Palette, cx: &Context<Launcher>) -> impl IntoElement {
    let busy = this.busy();
    let rows = this.store.games.iter().enumerate().map(|(index, game)| {
        let status = this.status.get(&game.id);
        let warming = super::warming(this, &game.id);
        let detail = match status.map(|s| &s.readiness) {
            Some(crate::cache::Readiness::WarmReady {
                shaders,
                metal_bytes,
            }) => {
                format!(
                    "{} cached shaders · {} Metal archive",
                    format::thousands(*shaders),
                    format::bytes(*metal_bytes)
                )
            }
            Some(crate::cache::Readiness::Stale { reason }) => format!("Warm again: {reason}"),
            _ if !game.playable() => "Not a MetalVI title yet".to_owned(),
            _ => format!("{} has never been warmed up", game.title),
        };
        let profile = status.map_or("", |s| s.paths.profile().name);
        let can_warm = game.playable() && status.is_some_and(|s| s.warm_issue.is_none()) && !busy;
        let (id, open) = (game.id.clone(), game.id.clone());
        let cache = status.map(|s| s.paths.cache()).filter(|p| p.exists());
        row()
            .min_h(px(64.))
            .px(px(18.))
            .py(px(10.))
            .gap(px(14.))
            .when(index > 0, |el| el.border_t_1().border_color(t.divider))
            .child(cover_art(t, game, 32., 40., 4., false))
            .child(
                col()
                    .flex_1()
                    .min_w_0()
                    .gap(px(3.))
                    .child(
                        row()
                            .gap(px(8.))
                            .child(clickable(
                                div().id(("warm-game", index)).child(text(
                                    m::TEXT_SM + 1.,
                                    FontWeight::SEMIBOLD,
                                    t.text,
                                    game.title.clone(),
                                )),
                                Some(on(move |this, _, cx| {
                                    this.navigate(Route::Game(open.clone()), cx)
                                })),
                                cx,
                            ))
                            .child(super::shader_pill(t, status, warming)),
                    )
                    .child(
                        caption(t, format!("{detail} · {profile}"))
                            .text_color(t.text2)
                            .truncate(),
                    ),
            )
            .when_some(cache, |el, path| {
                el.child(
                    Button::new(("warm-clear", index), "Clear cache")
                        .variant(Variant::DangerGhost)
                        .small()
                        .enabled(!busy)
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
                                )
                            })),
                            cx,
                        ),
                )
            })
            .child(
                Button::new(
                    ("warm-start", index),
                    if warming { "Warming…" } else { "Warm up" },
                )
                .icon("bolt.svg")
                .small()
                .enabled(can_warm)
                .render(t, Some(on(move |this, _, cx| this.warm(&id, cx))), cx),
            )
    });
    shell(
        t,
        "library.svg",
        "Games",
        None,
        col()
            .children(rows)
            .when(this.store.games.is_empty(), |el| {
                el.child(
                    div()
                        .p(px(20.))
                        .child(muted(t, "Add a game to the library to warm it up.")),
                )
            }),
    )
}

fn caches(this: &Launcher, t: &'static Palette, cx: &Context<Launcher>) -> impl IntoElement {
    let busy = this.busy();
    let total: u64 = this.caches.iter().filter_map(|c| this.size_of(c)).sum();
    let rows = this.caches.iter().enumerate().map(|(index, dir)| {
        let name = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let current = *dir == this.base.cache();
        let size = match this.size_of(dir) {
            Some(bytes) => format::bytes(bytes),
            None if this.is_measuring(dir) => "Measuring…".into(),
            None => "—".into(),
        };
        let (show, clear) = (dir.clone(), dir.clone());
        let what = format!("the cache {name}");
        row()
            .h(px(48.))
            .px(px(18.))
            .gap(px(12.))
            .when(index > 0, |el| el.border_t_1().border_color(t.divider))
            .child(icon("chip.svg", 15., t.text3))
            .child(mono(t, name).flex_1().min_w_0().truncate())
            .when(current, |el| {
                el.child(tag(t, Tone::Accent, "Default profile"))
            })
            .child(caption(t, size).w(px(80.)))
            .child(
                Button::new(("cache-show", index), "Show")
                    .variant(Variant::Ghost)
                    .small()
                    .render(
                        t,
                        Some(on(move |this, _, cx| this.open(Some("-R"), &show, cx))),
                        cx,
                    ),
            )
            .child(
                Button::new(("cache-clear", index), "Clear…")
                    .variant(Variant::DangerGhost)
                    .small()
                    .enabled(!busy)
                    .render(
                        t,
                        Some(on(move |this, window, cx| {
                            this.open_dialog(
                                Dialog::ClearCache {
                                    path: clear.clone(),
                                    what: what.clone(),
                                },
                                window,
                                cx,
                            )
                        })),
                        cx,
                    ),
            )
    });
    shell(
        t,
        "chip.svg",
        "Shader caches",
        Some(caption(t, format!("{} on disk", format::bytes(total))).into_any_element()),
        col().children(rows).when(this.caches.is_empty(), |el| {
            el.child(div().p(px(20.)).child(muted(
                t,
                "No caches yet. A warm-up or a first Play makes one per profile and Metal bridge.",
            )))
        }),
    )
}

fn recent(this: &Launcher, t: &'static Palette, cx: &Context<Launcher>) -> impl IntoElement {
    let now = crate::library::unix_now();
    let runs: Vec<&Run> = this
        .runs
        .iter()
        .filter(|run| run.kind() == Kind::Warm)
        .collect();
    let rows = runs.iter().enumerate().map(|(index, run)| {
        let game = this.run_game_id(run).and_then(|id| this.store.game(&id));
        let (tone, result) = match run.state() {
            State::Finished if run.progress().is_some_and(|p| p.refused > 0) => {
                (Tone::Warning, "Done with skips".to_owned())
            }
            State::Finished => (Tone::Success, "Done".to_owned()),
            State::Cancelled => (Tone::Neutral, "Cancelled".to_owned()),
            State::Failed(message) => (Tone::Danger, message.clone()),
            _ => (Tone::Accent, "Running".to_owned()),
        };
        let log = run.log();
        row()
            .h(px(48.))
            .px(px(18.))
            .gap(px(12.))
            .when(index > 0, |el| el.border_t_1().border_color(t.divider))
            .child(
                body(
                    t,
                    game.map_or_else(|| crate::runtime::GAME.to_owned(), |g| g.title.clone()),
                )
                .flex_1()
                .min_w_0()
                .truncate(),
            )
            .child(
                caption(
                    t,
                    run.progress().map_or("—".into(), |p| {
                        format!("{} PSOs", format::thousands(p.pipelines))
                    }),
                )
                .w(px(90.)),
            )
            .child(caption(t, format::duration(run.elapsed())).w(px(70.)))
            .child(
                row()
                    .w(px(150.))
                    .gap(px(6.))
                    .child(dot(t.tone(tone), 6.))
                    .child(caption(t, result).text_color(t.text2).truncate()),
            )
            .child(caption(t, format::ago(run.started(), now)).w(px(80.)))
            .child(
                Button::new(("recent-log", index), "Log")
                    .variant(Variant::Ghost)
                    .small()
                    .render(
                        t,
                        Some(on(move |this, _, cx| this.open(Some("-t"), &log, cx))),
                        cx,
                    ),
            )
    });
    shell(
        t,
        "clock.svg",
        "Recent runs",
        Some(caption(t, "Last 20 kept").into_any_element()),
        col().children(rows).when(runs.is_empty(), |el| {
            el.child(div().p(px(20.)).child(muted(
                t,
                "No warm-ups yet. A run shows up here with what it built and how it ended.",
            )))
        }),
    )
}
