//! Runners: the VIctory builds and custom runners games run with, and the Wine runtime and
//! Metal bridge under them (XSEmu `pages/RunnersPage`, `pages/RunnerUi`).

use crate::app::{Dialog, Launcher};
use crate::model::{self, RunnerEntry};
use crate::runtime::{BRIDGE_FILES, Field};
use crate::shell::page_scroll;
use crate::theme::{Palette, Tone, metrics as m};
use crate::widgets::*;
use gpui::{AnyElement, Context, FontWeight, div, prelude::*, px};

pub fn render(this: &mut Launcher, t: &'static Palette, cx: &mut Context<Launcher>) -> AnyElement {
    let header = page_header(
        t,
        "Runners",
        Some("Programs that can run your games".into()),
        Some(
            row()
                .gap(px(8.))
                .child(
                    Button::new("runners-refresh", "Refresh list")
                        .icon("refresh.svg")
                        .variant(Variant::Ghost)
                        .render(t, Some(on(|this, _, cx| this.refresh(cx))), cx),
                )
                .child(
                    Button::new("runners-add", "Add custom runner")
                        .icon("plus.svg")
                        .variant(Variant::Primary)
                        .render(
                            t,
                            Some(on(|this, window, cx| {
                                this.open_dialog(Dialog::CustomRunner { path: None }, window, cx)
                            })),
                            cx,
                        ),
                )
                .into_any_element(),
        ),
    );
    let host = this.host.clone().unwrap_or_default();
    let gpu = card(t).child(
        row()
            .px(px(18.))
            .py(px(14.))
            .gap(px(12.))
            .child(icon("chip.svg", 20., t.text2))
            .child(
                col()
                    .flex_1()
                    .gap(px(2.))
                    .child(caption(t, "Detected GPU"))
                    .child(text(
                        m::TEXT_BASE,
                        FontWeight::SEMIBOLD,
                        t.text,
                        if host.chip.is_empty() {
                            "Reading…".to_owned()
                        } else {
                            host.chip.clone()
                        },
                    )),
            )
            .child(chip(t, Some("chip.svg"), "APPLE METAL"))
            .child(if host.apple9 {
                tag(t, Tone::Success, "Apple9 shaders")
            } else {
                tag(t, Tone::Warning, "No Apple9: Wave 7 profiles off")
            }),
    );
    let list = this.runner_list();
    let default = this
        .store
        .app
        .default_runner
        .clone()
        .unwrap_or_else(|| model::AUTO_RUNNER.into());
    let runners = list
        .iter()
        .enumerate()
        .map(|(index, runner)| runner_row(this, t, index, runner, runner.id == default, cx));
    let page = col()
        .w_full()
        .gap(px(20.))
        .child(header)
        .child(gpu)
        .child(shell(
            t,
            "runner.svg",
            "VIctory builds",
            Some(caption(t, format!("{} on this Mac", crate::format::count(this.builds.len(), "build", "builds"))).into_any_element()),
            col().children(runners),
        ))
        .when(this.builds.is_empty(), |el| {
            el.child(note(t, Tone::Warning, "No VIctory build found under metalvi-runtime/cargo-target-msvc. Choose a victory.exe in Settings → Runtime paths, or add a custom runner."))
        })
        .child(wine(this, t, cx))
        .child(bridge(this, t, cx));
    page_scroll("runners-page", m::PAGE_COLUMN, page).into_any_element()
}

fn runner_row(
    this: &Launcher,
    t: &'static Palette,
    index: usize,
    runner: &RunnerEntry,
    is_default: bool,
    cx: &Context<Launcher>,
) -> impl IntoElement {
    let auto = runner.id == model::AUTO_RUNNER;
    let users = this
        .store
        .games
        .iter()
        .filter(|game| this.runner_for(game).id == runner.id)
        .count();
    let (make, remove) = (runner.id.clone(), runner.id.clone());
    let folder = runner
        .path
        .clone()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()));
    row()
        .px(px(18.))
        .py(px(14.))
        .gap(px(14.))
        .items_start()
        .when(index > 0, |el| el.border_t_1().border_color(t.divider))
        .child(
            div()
                .size(px(34.))
                .flex_none()
                .rounded(px(8.))
                .bg(if auto { t.accent } else { t.sunken })
                .border_1()
                .border_color(if auto { t.accent } else { t.border })
                .flex()
                .items_center()
                .justify_center()
                .child(if auto {
                    icon("brand.svg", 24., gpui::rgb(0xffffff))
                } else {
                    icon("runner.svg", 17., t.text2)
                }),
        )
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
                        .when(is_default, |el| el.child(tag(t, Tone::Neutral, "Default")))
                        .when(runner.recommended, |el| {
                            el.child(tag(t, Tone::Accent, "Recommended for your GPU"))
                        })
                        .when(runner.custom, |el| {
                            el.child(tag(t, Tone::Neutral, "Custom"))
                        })
                        .when(!runner.installed, |el| {
                            el.child(tag(t, Tone::Danger, "Not found"))
                        }),
                )
                .child(if auto {
                    caption(
                        t,
                        format!("{} · picks the newest build each time", runner.detail),
                    )
                    .text_color(t.text2)
                } else {
                    mono(t, crate::format::tilde(&runner.detail))
                        .text_color(t.text2)
                        .truncate()
                })
                .child(caption(
                    t,
                    match users {
                        0 => "No game uses it".to_owned(),
                        n => format!(
                            "{} {}",
                            crate::format::count(n, "game", "games"),
                            if n == 1 {
                                "runs with it"
                            } else {
                                "run with it"
                            }
                        ),
                    },
                )),
        )
        .child(
            row()
                .gap(px(6.))
                .when(!is_default && runner.installed, |el| {
                    el.child(
                        Button::new(("runner-default", index), "Make default")
                            .small()
                            .variant(Variant::Soft)
                            .render(
                                t,
                                Some(on(move |this, _, cx| {
                                    let id = make.clone();
                                    this.update_app(cx, |app| {
                                        app.default_runner =
                                            (id != model::AUTO_RUNNER).then_some(id)
                                    });
                                })),
                                cx,
                            ),
                    )
                })
                .when_some(folder, |el, folder| {
                    el.child(
                        Button::icon_only(("runner-show", index), "folder.svg")
                            .small()
                            .enabled(folder.exists())
                            .render(
                                t,
                                Some(on(move |this, _, cx| this.open(None, &folder, cx))),
                                cx,
                            ),
                    )
                })
                .when(runner.custom, |el| {
                    el.child(
                        Button::icon_only(("runner-remove", index), "trash.svg")
                            .small()
                            .variant(Variant::DangerGhost)
                            .render(
                                t,
                                Some(on(move |this, _, cx| {
                                    this.remove_custom_runner(&remove, cx)
                                })),
                                cx,
                            ),
                    )
                }),
        )
}

fn wine(this: &Launcher, t: &'static Palette, cx: &Context<Launcher>) -> impl IntoElement {
    let current = this.base.wine.clone();
    let mut candidates = this.base.wine_candidates();
    if !candidates.contains(&current) {
        candidates.insert(0, current.clone());
    }
    let rows = candidates.into_iter().enumerate().map(|(index, path)| {
        let found = path.join("bin/wine").is_file();
        let in_use = path == current;
        let name = if path.ends_with("wine-audio-stage") {
            "MetalVI Wine stage".to_owned()
        } else if path.to_string_lossy().contains("CrossOver Preview") {
            "CrossOver Preview".to_owned()
        } else if path.to_string_lossy().contains("CrossOver.app") {
            "CrossOver".to_owned()
        } else {
            "Chosen in Settings".to_owned()
        };
        let pick = path.clone();
        row()
            .h(px(56.))
            .px(px(18.))
            .gap(px(12.))
            .when(index > 0, |el| el.border_t_1().border_color(t.divider))
            .child(dot(if found { t.success } else { t.border_strong }, 7.))
            .child(
                col()
                    .flex_1()
                    .min_w_0()
                    .gap(px(2.))
                    .child(
                        row()
                            .gap(px(6.))
                            .child(body(t, name))
                            .when(in_use, |el| el.child(tag(t, Tone::Success, "In use"))),
                    )
                    .child(
                        mono(t, crate::format::tilde(&path.display().to_string()))
                            .text_size(px(11.5))
                            .text_color(t.text3)
                            .truncate(),
                    ),
            )
            .when(!in_use && found, |el| {
                el.child(
                    Button::new(("wine-use", index), "Use this")
                        .small()
                        .enabled(!this.busy())
                        .render(
                            t,
                            Some(on(move |this, _, cx| {
                                let mut settings = this.settings.clone();
                                settings.set(Field::Wine, pick.clone());
                                this.save_settings(settings, cx);
                            })),
                            cx,
                        ),
                )
            })
            .when(!found, |el| el.child(caption(t, "Not installed")))
    });
    shell(t, "window.svg", "Wine runtime", None, col().children(rows))
}

fn bridge(this: &Launcher, t: &'static Palette, cx: &Context<Launcher>) -> impl IntoElement {
    let stage = this.base.warm_bridge.clone();
    let parts = BRIDGE_FILES.iter().enumerate().map(|(index, part)| {
        let found = stage.join(part).is_file();
        row()
            .h(px(40.))
            .px(px(18.))
            .gap(px(10.))
            .border_t_1()
            .border_color(t.divider)
            .when(index == 0, |el| el)
            .child(icon(
                if found {
                    "tick-circle.svg"
                } else {
                    "close-circle.svg"
                },
                15.,
                if found { t.success } else { t.danger },
            ))
            .child(mono(t, (*part).to_owned()).flex_1().text_color(t.text2))
    });
    let show = stage.clone();
    shell(
        t,
        "build.svg",
        "Metal bridge",
        Some(
            row()
                .gap(px(6.))
                .child(Button::new("bridge-show", "Show").variant(Variant::Ghost).small().enabled(show.exists()).render(
                    t,
                    Some(on(move |this, _, cx| this.open(None, &show, cx))),
                    cx,
                ))
                .child(Button::new("bridge-change", "Change…").small().render(
                    t,
                    Some(on(|this, _, cx| this.choose_path(Field::WarmBridge, cx))),
                    cx,
                ))
                .into_any_element(),
        ),
        col()
            .child(
                col()
                    .px(px(18.))
                    .py(px(12.))
                    .gap(px(4.))
                    .child(muted(t, "Warm and Play load the converter and both bridges from this stage. A new stage opens a fresh shader cache.").line_height(px(19.)))
                    .child(mono(t, stage.display().to_string()).text_color(t.text3).truncate()),
            )
            .children(parts),
    )
}
