//! Saves: each title's slots in the Play worker, with backups (XSEmu `pages/SavesPage`).

use crate::app::{Dialog, Launcher};
use crate::format;
use crate::library::SaveSet;
use crate::shell::page_scroll;
use crate::theme::{Palette, Tone, metrics as m};
use crate::widgets::*;
use gpui::{AnyElement, Context, FontWeight, div, prelude::*, px};

pub fn render(this: &mut Launcher, t: &'static Palette, cx: &mut Context<Launcher>) -> AnyElement {
    let data = this.saves_data();
    let backups = this.backups_root();
    let playing = this
        .active()
        .is_some_and(|run| run.kind() == crate::jobs::Kind::Play);
    let running = this.active().is_some() || this.pending.is_some();
    let header = page_header(
        t,
        "Saves",
        Some("Saves for each game, with backups you can go back to".into()),
        Some(
            row()
                .gap(px(8.))
                .child(
                    Button::new("saves-refresh", "Refresh")
                        .icon("refresh.svg")
                        .variant(Variant::Ghost)
                        .render(t, Some(on(|this, _, cx| this.load_saves(cx))), cx),
                )
                .child(
                    Button::new("saves-backups", "Backups folder")
                        .icon("folder.svg")
                        .render(
                            t,
                            Some(on(move |this, _, cx| {
                                let _ = std::fs::create_dir_all(&backups);
                                this.open(None, &backups, cx);
                            })),
                            cx,
                        ),
                )
                .into_any_element(),
        ),
    );
    let mut page = col().w_full().gap(px(20.)).child(header);
    if playing {
        page = page.child(note(
            t,
            Tone::Warning,
            "Close the game before working with saves. It writes them while it runs.",
        ));
    } else if running {
        page = page.child(note(
            t,
            Tone::Warning,
            "Backups and restores wait until the warm-up and the game it starts are done.",
        ));
    }
    if this.saves.is_empty() {
        page = page.child(shell(
            t,
            "save.svg",
            "No saves yet",
            None,
            col()
                .p(px(28.))
                .gap(px(8.))
                .child(muted(t, "Saves show up here after you play. MetalVI keeps them in the Play worker's data folder, the same for every profile.").line_height(px(19.)))
                .child(mono(t, crate::format::tilde(&data.display().to_string())).text_color(t.text3)),
        ));
    }
    let sets = this.saves.clone();
    for (index, set) in sets.iter().enumerate() {
        page = page.child(save_shell(this, t, index, set, cx));
    }
    page_scroll("saves-page", m::PAGE_COLUMN, page).into_any_element()
}

fn save_shell(
    this: &Launcher,
    t: &'static Palette,
    index: usize,
    set: &SaveSet,
    cx: &Context<Launcher>,
) -> impl IntoElement {
    let now = crate::library::unix_now();
    let game = this.store.games.iter().find(|game| {
        game.title_id
            .as_deref()
            .is_some_and(|id| id.eq_ignore_ascii_case(&set.title_id))
    });
    let title = game.map_or_else(|| format!("Title {}", set.title_id), |g| g.title.clone());
    let backup_set = set.clone();
    let dir = set.dir.clone();
    let trailing = row()
        .gap(px(6.))
        .child(caption(t, format::count(set.slots.len(), "save", "saves")))
        .child(
            Button::new(("save-show", index), "Show in Finder")
                .variant(Variant::Ghost)
                .small()
                .enabled(dir.exists())
                .render(
                    t,
                    Some(on(move |this, _, cx| this.open(None, &dir, cx))),
                    cx,
                ),
        )
        .child(
            Button::new(
                ("save-backup", index),
                if this.saves_busy {
                    "Working…"
                } else {
                    "Back up now"
                },
            )
            .small()
            .enabled(!this.busy() && !set.slots.is_empty())
            .render(
                t,
                Some(on(move |this, _, cx| this.back_up(&backup_set, cx))),
                cx,
            ),
        )
        .into_any_element();
    let slots = set.slots.iter().map(|slot| {
        row()
            .h(px(44.))
            .px(px(18.))
            .gap(px(12.))
            .border_t_1()
            .border_color(t.divider)
            .child(icon("file.svg", 15., t.text3))
            .child(body(t, slot.name.clone()).flex_1().min_w_0().truncate())
            .child(caption(t, format::bytes(slot.bytes)).w(px(80.)))
            .child(caption(t, format::when(slot.modified, now)).w(px(120.)))
    });
    let backups = set.backups.iter().enumerate().map(|(b, backup)| {
        let (path, title_id, name) = (backup.dir.clone(), set.title_id.clone(), title.clone());
        let show = backup.dir.clone();
        row()
            .h(px(44.))
            .px(px(18.))
            .gap(px(12.))
            .border_t_1()
            .border_color(t.divider)
            .child(icon("clock.svg", 15., t.text3))
            .child(
                col()
                    .flex_1()
                    .min_w_0()
                    .child(body(
                        t,
                        format!("Backup of {}", format::when(backup.made, now)),
                    ))
                    .child(caption(
                        t,
                        format!(
                            "{} · made {}",
                            format::bytes(backup.bytes),
                            format::ago(backup.made, now)
                        ),
                    )),
            )
            .child(
                Button::new(("backup-show", index * 1000 + b), "Show")
                    .variant(Variant::Ghost)
                    .small()
                    .render(
                        t,
                        Some(on(move |this, _, cx| this.open(Some("-R"), &show, cx))),
                        cx,
                    ),
            )
            .child(
                Button::new(("backup-restore", index * 1000 + b), "Restore…")
                    .small()
                    .enabled(!this.busy())
                    .render(
                        t,
                        Some(on(move |this, window, cx| {
                            this.open_dialog(
                                Dialog::Restore {
                                    backup: path.clone(),
                                    title_id: title_id.clone(),
                                    title: name.clone(),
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
        "save.svg",
        title.clone(),
        Some(trailing),
        col()
            .child(
                row()
                    .px(px(18.))
                    .py(px(12.))
                    .gap(px(12.))
                    .when_some(game, |el, game| {
                        el.child(cover_art(t, game, 26., 32., 4., false))
                    })
                    .child(caption(t, format!("Title ID {}", set.title_id)))
                    .child(div().flex_1())
                    .child(caption(
                        t,
                        if set.slots.is_empty() {
                            "No slots in its save folder".into()
                        } else {
                            String::new()
                        },
                    )),
            )
            .children(slots)
            .when(!set.backups.is_empty(), |el| {
                el.child(
                    div()
                        .px(px(18.))
                        .pt(px(16.))
                        .pb(px(6.))
                        .border_t_1()
                        .border_color(t.divider)
                        .child(text(m::TEXT_XS, FontWeight::MEDIUM, t.text2, "BACKUPS")),
                )
                .children(backups)
            }),
    )
}
