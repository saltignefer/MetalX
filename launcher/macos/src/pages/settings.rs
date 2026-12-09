//! Settings: a sub-navigation column and one section at a time (XSEmu `pages/SettingsPage`,
//! `pages/settings/*`).

use crate::app::{Dialog, FieldId, Launcher};
use crate::format;
use crate::model::{Console, Route, Section, Upscaler, WindowSize};
use crate::profile::ProfileId;
use crate::runtime::Field;
use crate::shell::picker;
use crate::theme::{Mode, Palette, Tone, metrics as m};
use crate::widgets::*;
use gpui::{
    AnyElement, Context, Div, FontWeight, KeyDownEvent, SharedString, Window, div, prelude::*, px,
};

pub fn render(
    this: &mut Launcher,
    t: &'static Palette,
    section: Section,
    window: &mut Window,
    cx: &mut Context<Launcher>,
) -> AnyElement {
    let mut nav = col()
        .w(px(m::SETTINGS_NAV))
        .flex_none()
        .h_full()
        .border_r_1()
        .border_color(t.divider)
        .px(px(12.))
        .pt(px(m::S12 - 4.))
        .pb(px(16.))
        .gap(px(2.))
        .child(div().pl(px(8.)).pb(px(10.)).child(text(
            m::TEXT_XL,
            FontWeight::SEMIBOLD,
            t.text,
            "Settings",
        )));
    for (group, (caption_text, sections)) in Section::GROUPS.iter().enumerate() {
        nav = nav.child(group_label(t, caption_text, group == 0));
        for &s in sections.iter() {
            nav = nav.child(nav_item(
                t,
                SharedString::from(format!("settings-{}", s.label())),
                s.icon(),
                s.label(),
                s == section,
                None,
                m::TEXT_SM,
                on(move |this, _, cx| this.navigate(Route::Settings(s), cx)),
                cx,
            ));
        }
    }
    nav = nav.child(div().flex_1()).child(
        div()
            .px(px(10.))
            .child(caption(t, "Changes save as you make them. Console and graphics changes apply on the next launch.").line_height(px(17.))),
    );
    let (title, intro, body) = match section {
        Section::Console => console(this, t, cx),
        Section::Graphics => graphics(this, t, cx),
        Section::Input => input(t),
        Section::Overlay => overlay(this, t, cx),
        Section::Shaders => shaders(this, t, cx),
        Section::RunProfile => run_profile(this, t, window, cx),
        Section::Paths => paths(this, t, cx),
        Section::GameFolders => folders(this, t, cx),
        Section::Logs => logs(this, t, cx),
        Section::About => about(this, t, cx),
    };
    row()
        .size_full()
        .items_start()
        .child(nav)
        .child(
            div()
                .id(SharedString::from(format!(
                    "settings-scroll-{}",
                    section.label()
                )))
                .flex_1()
                .min_w_0()
                .h_full()
                .overflow_y_scroll()
                .child(
                    col()
                        .max_w(px(720.))
                        .px(px(40.))
                        .pt(px(m::S12 - 4.))
                        .pb(px(m::S12))
                        .gap(px(6.))
                        .child(text(m::TEXT_XL + 2., FontWeight::SEMIBOLD, t.text, title))
                        .child(muted(t, intro).line_height(px(20.)).pb(px(16.)))
                        .child(body),
                ),
        )
        .into_any_element()
}

type Section3 = (&'static str, String, Div);

/// "Default" and then each choice, for an inheriting segmented control.
pub fn with_default<const N: usize>(labels: [&'static str; N]) -> Vec<&'static str> {
    std::iter::once("Default").chain(labels).collect()
}

fn later(t: &Palette) -> Div {
    caption(t, "Not in this MetalVI build yet")
}

fn console(this: &Launcher, t: &'static Palette, cx: &Context<Launcher>) -> Section3 {
    let profile = this.settings.profile;
    let console = Console::of(profile);
    let locked = this.busy();
    let s_profile = if console == Console::SeriesS {
        profile
    } else {
        ProfileId::SeriesSWave7
    };
    let body = col()
        .gap(px(12.))
        .child(text(m::TEXT_SM + 1., FontWeight::MEDIUM, t.text, "Device type"))
        .child(
            row()
                .items_start()
                .gap(px(12.))
                .child(choice_card(t, "console-s", "Series S",
                    "Lower resolution targets and smaller allocations. MetalFX temporal upscaling to the window. The model MetalVI is tuned for.",
                    console == Console::SeriesS, !locked, on(move |this, _, cx| this.select_profile(s_profile, cx)), cx))
                .child(choice_card(t, "console-x", "Series X",
                    "Native 1440p with hardware ray tracing on Apple GPUs. Needs much more memory and a fast GPU.",
                    console == Console::SeriesX, !locked, on(|this, _, cx| this.select_profile(ProfileId::SeriesXRt, cx)), cx)),
        )
        .when(console == Console::SeriesS, |el| {
            el.child(setting(
                t,
                "Series S build",
                Some("Wave 7 is the fastest shader pack. Certified stable is the Wave 6 base for when a newer pack misbehaves.".into()),
                segmented(t, "series-s-build", &["Wave 7 performance", "Certified stable"],
                    Some(if profile == ProfileId::SeriesSWave6 { 1 } else { 0 }), !locked,
                    picker(|i, this, cx| this.select_profile([ProfileId::SeriesSWave7, ProfileId::SeriesSWave6][i], cx)), cx),
            ))
        })
        .child(setting(t, "Region and language", Some("The title follows its own system settings.".into()), later(t)))
        .child(note(t, Tone::Neutral, format!(
            "Switching applies on the next launch. Each profile keeps its own shader cache, saves are shared, and a game's own Console choice in its details wins over this default. Now: {} ({}).",
            this.base.profile().name,
            this.base.profile().summary
        )))
        .when(locked, |el| el.child(note(t, Tone::Warning, "The console can change once the current run ends.")));
    ("Console", "The Xbox Series model the game sees. It sets the title's memory budget and the resolution it picks.".into(), body)
}

fn graphics(this: &Launcher, t: &'static Palette, cx: &Context<Launcher>) -> Section3 {
    let app = &this.store.app;
    let theme_sel = Mode::ALL.iter().position(|mode| *mode == app.theme);
    let window_sel = app.window.map_or(0, |w| {
        1 + WindowSize::ALL.iter().position(|x| *x == w).unwrap_or(0)
    });
    let upscaler_sel = app.upscaler.map_or(0, |u| {
        1 + Upscaler::ALL.iter().position(|x| *x == u).unwrap_or(0)
    });
    let body = col()
        .child(setting(t, "Appearance", Some("System follows the macOS appearance.".into()),
            segmented(t, "theme", &Mode::ALL.map(Mode::label), theme_sel, true,
                picker(|i, this, cx| this.update_app(cx, |app| app.theme = Mode::ALL[i])), cx)))
        .child(setting(t, "Window size", Some("The game window's drawable. Default is the profile's own: 1920×1080 on Series S, 1280×720 on Series X.".into()),
            segmented(t, "window", &with_default(WindowSize::ALL.map(WindowSize::label)), Some(window_sel), true,
                picker(|i, this, cx| this.update_app(cx, |app| app.window = i.checked_sub(1).map(|i| WindowSize::ALL[i]))), cx)))
        .child(setting(t, "MetalFX upscaling", Some("How the title's image reaches the window. Default is the profile's: temporal on Series S, off on Series X.".into()),
            segmented(t, "upscaler", &with_default(Upscaler::ALL.map(Upscaler::label)), Some(upscaler_sel), true,
                picker(|i, this, cx| this.update_app(cx, |app| app.upscaler = i.checked_sub(1).map(|i| Upscaler::ALL[i]))), cx)))
        .child(setting(t, "Display", Some("The display the game window opens on.".into()),
            segmented(t, "monitor", &["Main", "Second"], Some(app.monitor.min(1) as usize), true,
                picker(|i, this, cx| this.update_app(cx, |app| app.monitor = i as u8)), cx)))
        .child(setting(t, "Native ray tracing", Some("Comes with the Series X profile: Metal ray tracing for the title's traversals.".into()),
            tag(t, if Console::of(this.settings.profile) == Console::SeriesX { Tone::Success } else { Tone::Neutral },
                if Console::of(this.settings.profile) == Console::SeriesX { "On with Series X" } else { "Off on Series S" })))
        .child(setting(t, "Start games in", Some("Games start in a window.".into()), later(t)))
        .child(setting(t, "Low-latency present", Some("One frame in flight. Lowers input lag.".into()), later(t)));
    ("Graphics", "How the launcher looks and how the game image reaches the screen. MetalVI renders with Metal.".into(), body)
}

fn input(t: &'static Palette) -> Section3 {
    let key = |keys: &'static str, what: &'static str| {
        row()
            .h(px(40.))
            .gap(px(12.))
            .border_t_1()
            .border_color(t.divider)
            .child(body(t, what).flex_1())
            .child(
                div()
                    .px(px(8.))
                    .py(px(2.))
                    .rounded(px(5.))
                    .bg(t.sunken)
                    .border_1()
                    .border_color(t.border)
                    .child(text(m::TEXT_XS, FontWeight::MEDIUM, t.text2, keys)),
            )
    };
    let body = col()
        .child(text(m::TEXT_SM + 1., FontWeight::MEDIUM, t.text, "Launcher keys").pb(px(8.)))
        .child(key("⌘K", "Search games"))
        .child(key("Esc", "Close a menu or dialog"))
        .child(key("Tab", "Move between controls"))
        .child(key("⌘W", "Close the window"))
        .child(key("⌘Q", "Quit the launcher"))
        .child(setting(
            t,
            "Controller",
            Some("The game reads controllers through the Wine runtime.".into()),
            later(t),
        ))
        .child(setting(t, "Keyboard and mouse as gamepad", None, later(t)));
    ("Input", "Keyboard, mouse and controller.".into(), body)
}

fn overlay(this: &Launcher, t: &'static Palette, cx: &Context<Launcher>) -> Section3 {
    let hud = this.store.app.hud;
    let body = col()
        .child(setting(t, "Metal Performance HUD",
            Some("Apple's HUD in the game window: frame rate, frame time graph, GPU time and memory. Shown from the first frame; a game's own choice in its details wins.".into()),
            toggle(t, "hud", hud, true, on(move |this, _, cx| this.update_app(cx, |app| app.hud = !hud)), cx)))
        .child(setting(t, "Position", Some("macOS draws it in the top-right corner.".into()), later(t)))
        .child(note(t, Tone::Neutral, "The HUD is part of macOS (MTL_HUD_ENABLED), so it shows in captures and costs no extra window."));
    (
        "Overlay",
        "What MetalVI draws over the game image.".into(),
        body,
    )
}

fn shaders(this: &Launcher, t: &'static Palette, cx: &Context<Launcher>) -> Section3 {
    let cache = this.base.cache();
    let size = match this.size_of(&cache) {
        Some(b) => format::bytes(b),
        None if this.is_measuring(&cache) => "Measuring…".into(),
        None => "Empty".into(),
    };
    let warm_first = this.store.app.warm_before_play;
    let (open, clear, measure) = (cache.clone(), cache.clone(), cache.clone());
    let profile = this.base.profile().name;
    let body = col()
        .child(setting(t, "Warm up before playing",
            Some("Play runs the warm-up first when the game's cache is cold or stale, then starts the game. Off starts at once and compiles shaders as they first appear.".into()),
            toggle(t, "warm-first", warm_first, true, on(move |this, _, cx| this.update_app(cx, |app| app.warm_before_play = !warm_first)), cx)))
        .child(setting(t, "Cache size", Some(format!("The {profile} cache under the current Metal bridge.").into()),
            row().gap(px(8.)).child(body(t, size)).child(
                Button::icon_only("shader-measure", "refresh.svg").small().render(t, Some(on(move |this, _, cx| this.measure(measure.clone(), cx))), cx))))
        .child(setting(t, "Shader cache", Some(cache.display().to_string().into()),
            row().gap(px(6.))
                .child(Button::new("shader-open", "Open folder").small().enabled(open.exists()).render(t, Some(on(move |this, _, cx| this.open(None, &open, cx))), cx))
                .child(Button::new("shader-clear", "Clear cache…").small().variant(Variant::DangerGhost).enabled(clear.exists() && !this.busy()).render(t,
                    Some(on(move |this, window, cx| this.open_dialog(Dialog::ClearCache { path: clear.clone(), what: format!("the {profile} shader cache") }, window, cx))), cx))))
        .child(setting(t, "Warm-up threads", Some("VIctory picks the thread count for this Mac.".into()), later(t)))
        .child(note(t, Tone::Neutral, "MetalVI translates console shaders to Metal and keeps the result per profile, so each one compiles once. The graphics driver's own cache isn't touched."));
    ("Shaders", "How shaders are built and kept.".into(), body)
}

fn run_profile(
    this: &Launcher,
    t: &'static Palette,
    window: &Window,
    cx: &Context<Launcher>,
) -> Section3 {
    let profile = this.base.profile();
    let switches = profile.switches();
    let extra = this.store.app.extra_env.clone();
    let focused = this.env_field.focus.is_focused(window);
    let switches_list = col()
        .rounded(px(m::RADIUS_LG))
        .bg(t.sunken)
        .p(px(12.))
        .gap(px(3.))
        .children(switches.iter().map(|(k, v)| {
            mono(t, format!("{k}={v}"))
                .text_size(px(11.5))
                .text_color(t.text2)
        }));
    let body = col()
        .gap(px(10.))
        .child(row()
            .gap(px(8.))
            .child(text(m::TEXT_SM + 1., FontWeight::MEDIUM, t.text, format!("{} · {}", profile.name, format::count(switches.len(), "variable", "variables"))).flex_1())
            .child(Button::new("profile-copy", "Copy").small().variant(Variant::Ghost).render(t,
                Some(on(move |this, _, cx| {
                    let text: String = this.base.profile().switches().iter().map(|(k, v)| format!("{k}={v}\n")).collect();
                    this.copy(text, "Profile variables", cx);
                })), cx)))
        .child(caption(t, format!("Cache key {} · Warm and Play share these, so a change opens a fresh cache.", profile.cache_key())))
        .child(switches_list)
        .child(text(m::TEXT_SM + 1., FontWeight::MEDIUM, t.text, "Extra variables").pt(px(14.)))
        .child(caption(t, "VICTORY_* variables added to every warm-up and Play after the profile's switches. They name their own shader cache, so a Play never uses shaders built without them. Profile switches, caller levers and the launcher's own settings can't be set here."))
        .children(extra.iter().enumerate().map(|(index, (k, v))| {
            let key = k.clone();
            let issue = crate::runtime::extra_env_issue(k, v);
            row()
                .h(px(36.))
                .gap(px(8.))
                .border_t_1()
                .border_color(t.divider)
                .child(mono(t, format!("{k}={v}")).flex_1().min_w_0().truncate())
                .when_some(issue, |el, issue| {
                    el.child(caption(t, format!("Not used. {issue}")).text_color(t.warning).max_w(px(320.)).truncate())
                })
                .child(Button::icon_only(("env-remove", index), "close.svg").small().render(t,
                    Some(on(move |this, _, cx| { let key = key.clone(); this.update_app(cx, |app| app.extra_env.retain(|(k, _)| *k != key)) })), cx))
        }))
        .child(row().gap(px(8.)).pt(px(4.))
            .child(field_box(t, "env-field", &this.env_field, focused, "NAME=value", Some("key.svg"), None).flex_1()
                .on_key_down(cx.listener(|this, e: &KeyDownEvent, w, cx| this.field_key(FieldId::Env, e, w, cx))))
            .child(Button::new("env-add", "Add").enabled(!this.env_field.text.is_empty()).render(t, Some(on(|this, _, cx| this.add_env(cx))), cx)))
        .child(text(m::TEXT_SM + 1., FontWeight::MEDIUM, t.text, "Share").pt(px(14.)))
        .child(row().gap(px(8.))
            .child(Button::new("share", "Share settings…").icon("external.svg").render(t,
                Some(on(|this, window, cx| { let code = this.share_code(); this.open_dialog(Dialog::Share(code), window, cx) })), cx))
            .child(Button::new("import", "Import settings…").icon("download.svg").variant(Variant::Ghost).render(t,
                Some(on(|this, window, cx| this.open_dialog(Dialog::Import, window, cx))), cx)));
    (
        "Run profile",
        "The VICTORY_* switches Warm and Play run with, and your own additions.".into(),
        body,
    )
}

fn paths(this: &Launcher, t: &'static Palette, cx: &Context<Launcher>) -> Section3 {
    let body = col()
        .children(Field::ALL.into_iter().map(|field| {
            let path = this.base.field(field).to_path_buf();
            let exists = path.exists();
            setting(
                t,
                field.label(),
                Some(crate::format::tilde(&path.display().to_string()).into()),
                row()
                    .gap(px(6.))
                    .child(if exists {
                        tag(t, Tone::Success, "Found")
                    } else {
                        tag(t, Tone::Danger, "Missing")
                    })
                    .child(
                        Button::new(("choose-path", field as usize), "Choose…")
                            .small()
                            .render(
                                t,
                                Some(on(move |this, _, cx| this.choose_path(field, cx))),
                                cx,
                            ),
                    ),
            )
        }))
        .child(
            div().pt(px(12.)).child(
                Button::new("reset-paths", "Use detected paths")
                    .variant(Variant::Ghost)
                    .render(
                        t,
                        Some(on(|this, _, cx| {
                            let s = this.settings.detected();
                            this.save_settings(s, cx)
                        })),
                        cx,
                    ),
            ),
        )
        .child(note(
            t,
            Tone::Neutral,
            format!(
                "Unset paths are detected again on each start, under {}.",
                this.base.runtime.display()
            ),
        ));
    ("Runtime paths", "Where MetalVI's runner, Wine, Metal bridge and default game install are. Saved on this Mac.".into(), body)
}

fn folders(this: &Launcher, t: &'static Palette, cx: &Context<Launcher>) -> Section3 {
    let rescan = this.store.app.rescan_on_start;
    let rows = this
        .store
        .folders
        .iter()
        .enumerate()
        .map(|(index, folder)| {
            let count = this
                .store
                .games
                .iter()
                .filter(|g| g.folder.starts_with(folder))
                .count();
            let (show, remove) = (folder.clone(), folder.clone());
            row()
                .min_h(px(52.))
                .gap(px(12.))
                .border_t_1()
                .border_color(t.divider)
                .child(icon("folder.svg", 16., t.text3))
                .child(
                    col()
                        .flex_1()
                        .min_w_0()
                        .gap(px(2.))
                        .child(mono(t, folder.display().to_string()).truncate())
                        .child(caption(
                            t,
                            if !folder.exists() {
                                "folder not found".to_owned()
                            } else if count == 0 {
                                "0 games · no MicrosoftGame.config found".to_owned()
                            } else {
                                format::count(count, "game", "games")
                            },
                        )),
                )
                .child(
                    Button::icon_only(("folder-show", index), "external.svg")
                        .small()
                        .render(
                            t,
                            Some(on(move |this, _, cx| this.open(None, &show, cx))),
                            cx,
                        ),
                )
                .child(
                    Button::icon_only(("folder-remove", index), "trash.svg")
                        .small()
                        .variant(Variant::DangerGhost)
                        .render(
                            t,
                            Some(on(move |this, _, cx| this.remove_folder(&remove, cx))),
                            cx,
                        ),
                )
        });
    let body = col()
        .children(rows)
        .child(
            row()
                .gap(px(8.))
                .pt(px(12.))
                .pb(px(8.))
                .child(
                    Button::new("folders-add", "Add folder…")
                        .icon("plus.svg")
                        .render(t, Some(on(|this, _, cx| this.prompt_add_games(cx))), cx),
                )
                .child(
                    Button::new(
                        "folders-rescan",
                        if this.scanning {
                            "Scanning…"
                        } else {
                            "Rescan now"
                        },
                    )
                    .icon("refresh.svg")
                    .variant(Variant::Ghost)
                    .enabled(!this.scanning)
                    .render(t, Some(on(|this, _, cx| this.rescan(cx))), cx),
                ),
        )
        .child(setting(
            t,
            "Rescan when the launcher starts",
            Some("Picks up games you copied in while it was closed.".into()),
            toggle(
                t,
                "rescan",
                rescan,
                true,
                on(move |this, _, cx| this.update_app(cx, |app| app.rescan_on_start = !rescan)),
                cx,
            ),
        ));
    ("Game folders", "MetalVI Launcher scans these folders for extracted titles: a folder that is a game, or one game per subfolder, each with a MicrosoftGame.config.".into(), body)
}

fn logs(this: &Launcher, t: &'static Palette, cx: &Context<Launcher>) -> Section3 {
    let now = crate::library::unix_now();
    let runs_dir = this.support.join("runs");
    let rows = this.runs.iter().take(8).enumerate().map(|(index, run)| {
        let log = run.log();
        let dir = run.dir().to_path_buf();
        let game = this
            .run_game_id(run)
            .and_then(|id| this.store.game(&id))
            .map_or_else(|| crate::runtime::GAME.to_owned(), |g| g.title.clone());
        row()
            .min_h(px(48.))
            .gap(px(12.))
            .border_t_1()
            .border_color(t.divider)
            .child(icon("file.svg", 15., t.text3))
            .child(
                col()
                    .flex_1()
                    .min_w_0()
                    .gap(px(2.))
                    .child(body(
                        t,
                        format!(
                            "{game} · {}",
                            if run.kind() == crate::jobs::Kind::Play {
                                "Play"
                            } else {
                                "Warm-up"
                            }
                        ),
                    ))
                    .child(
                        caption(
                            t,
                            format!(
                                "runner.log · {} · {}",
                                format::when(run.started(), now),
                                crate::model::run_result(run.state())
                            ),
                        )
                        .truncate(),
                    ),
            )
            .child(
                Button::new(("log-open", index), "Open log")
                    .small()
                    .variant(Variant::Ghost)
                    .render(
                        t,
                        Some(on(move |this, _, cx| this.open(Some("-t"), &log, cx))),
                        cx,
                    ),
            )
            .child(
                Button::icon_only(("log-show", index), "folder.svg")
                    .small()
                    .render(
                        t,
                        Some(on(move |this, _, cx| this.open(None, &dir, cx))),
                        cx,
                    ),
            )
    });
    let body = col()
        .child(
            row()
                .gap(px(8.))
                .pb(px(12.))
                .child(
                    Button::new("logs-folder", "Open logs folder")
                        .icon("folder.svg")
                        .render(
                            t,
                            Some(on(move |this, _, cx| {
                                let _ = std::fs::create_dir_all(&runs_dir);
                                this.open(None, &runs_dir, cx)
                            })),
                            cx,
                        ),
                )
                .child(
                    Button::new("logs-diag", "Copy diagnostics")
                        .icon("external.svg")
                        .variant(Variant::Ghost)
                        .render(
                            t,
                            Some(on(|this, _, cx| {
                                let text = this.diagnostics();
                                this.copy(text, "Diagnostics", cx)
                            })),
                            cx,
                        ),
                ),
        )
        .children(rows)
        .when(this.runs.is_empty(), |el| {
            el.child(muted(
                t,
                "No runs yet. Each Play and warm-up writes a runner.log here.",
            ))
        })
        .child(setting(
            t,
            "Crash reports",
            Some("Wine writes its own backtraces into runner.log.".into()),
            later(t),
        ));
    ("Logs & crash reports", "What MetalVI wrote while your games ran. Everything stays on this Mac; nothing is uploaded.".into(), body)
}

fn about(this: &Launcher, t: &'static Palette, cx: &Context<Launcher>) -> Section3 {
    let host = this.host.clone().unwrap_or_default();
    let version = format!("MetalVI Launcher {}", env!("CARGO_PKG_VERSION"));
    let copy = version.clone();
    let body = col()
        .child(row().gap(px(14.)).pb(px(18.))
            .child(div().size(px(48.)).rounded(px(13.)).bg(t.accent).flex().items_center().justify_center().child(icon("brand.svg", 34., gpui::rgb(0xffffff))))
            .child(col().flex_1().gap(px(2.))
                .child(text(m::TEXT_LG, FontWeight::SEMIBOLD, t.text, version))
                .child(caption(t, "Native macOS launcher · GPUI 0.2.2")))
            .child(Button::new("copy-version", "Copy version").small().render(t, Some(on(move |this, _, cx| this.copy(copy.clone(), "Version", cx))), cx)))
        .child(setting(t, "Chip", None, body(t, if host.chip.is_empty() { "Reading…".to_owned() } else { host.chip.clone() })))
        .child(setting(t, "Memory", None, body(t, if host.memory == 0 { "—".to_owned() } else { format!("{} GB", host.memory >> 30) })))
        .child(setting(t, "CPU", None, body(t, host.cores.clone())))
        .child(setting(t, "macOS", None, body(t, host.macos.clone())))
        .child(setting(t, "Apple9 shaders", Some("Wave 7 profiles need an M3 or later on macOS 15.".into()),
            tag(t, if host.apple9 { Tone::Success } else { Tone::Warning }, if host.apple9 { "Supported" } else { "Not supported" })))
        .child(setting(t, "Runtime", None, mono(t, this.base.runtime.display().to_string())))
        .child(note(t, Tone::Neutral, "New code under the GNU General Public License v3. The layout follows XSEmu's launcher (Direction C, Cover grid); icons are Iconsax (MIT)."));
    ("About", "This launcher and this Mac.".into(), body)
}
