mod air_shards;
mod app;
mod cache;
mod format;
mod icons;
mod jobs;
mod library;
mod model;
mod pages;
mod profile;
mod runtime;
mod shell;
mod theme;
mod widgets;

use gpui::{
    App, AppContext, Application, Bounds, KeyBinding, Menu, MenuItem, TitlebarOptions,
    WindowBounds, WindowOptions, px, size,
};

gpui::actions!(launcher, [Quit, Close, Tab, BackTab, FocusSearch]);

/// `--print-switches <profile>`: the variables a Warm under that profile sets, one
/// `KEY=VALUE` per line, sorted by name.
fn print_switches(slug: Option<&str>) -> Result<String, String> {
    let known = || {
        profile::ProfileId::ALL
            .map(|id| id.profile().slug)
            .join(", ")
    };
    let slug = slug.ok_or_else(|| format!("--print-switches needs a profile: {}", known()))?;
    let id = profile::ProfileId::from_slug(slug)
        .ok_or_else(|| format!("unknown profile {slug:?}; known: {}", known()))?;
    Ok(runtime::warm_switches(id.profile())
        .into_iter()
        .map(|(name, value)| format!("{name}={value}\n"))
        .collect())
}

fn main() {
    let mut args = std::env::args_os().skip(1);
    let first = args.next();
    if first.as_deref() == Some(std::ffi::OsStr::new("--print-switches")) {
        let slug = args.next().map(|slug| slug.to_string_lossy().into_owned());
        match print_switches(slug.as_deref()) {
            Ok(text) => print!("{text}"),
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(2);
            }
        }
        return;
    }
    if first.as_deref() == Some(std::ffi::OsStr::new("--play")) {
        let result = args
            .next()
            .map(std::path::PathBuf::from)
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "missing paths file")
            })
            .and_then(|file| jobs::play_from(&file));
        match result {
            Ok(jobs::PlayEnd::Finished) => {}
            Ok(end) => {
                use std::io::Write;
                let _ = writeln!(std::io::stderr(), "The Play was cancelled.");
                std::process::exit(end.exit_code());
            }
            Err(error) => {
                use std::io::Write;
                let _ = writeln!(std::io::stderr(), "{error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if first.as_deref() == Some(std::ffi::OsStr::new("--run-job")) {
        let result = args
            .next()
            .map(std::path::PathBuf::from)
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "missing run directory")
            })
            .and_then(jobs::worker);
        if let Err(error) = result {
            eprintln!("{error}");
            std::process::exit(1);
        }
        return;
    }

    Application::new()
        .with_assets(icons::Icons)
        .run(|cx: &mut App| {
            cx.bind_keys([
                KeyBinding::new("cmd-q", Quit, None),
                KeyBinding::new("cmd-w", Close, None),
                KeyBinding::new("tab", Tab, None),
                KeyBinding::new("shift-tab", BackTab, None),
                KeyBinding::new("cmd-k", FocusSearch, None),
            ]);
            cx.on_action(|_: &Quit, cx| cx.quit());
            cx.set_menus(vec![Menu {
                name: "MetalVI Launcher".into(),
                items: vec![MenuItem::action("Quit MetalVI Launcher", Quit)],
            }]);
            cx.on_window_closed(|cx| {
                if cx.windows().is_empty() {
                    cx.quit();
                }
            })
            .detach();
            let bounds = Bounds::centered(None, size(px(1280.), px(800.)), cx);
            cx.open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    window_min_size: Some(size(px(1060.), px(640.))),
                    titlebar: Some(TitlebarOptions {
                        title: Some("MetalVI Launcher".into()),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                |window, cx| cx.new(|cx| app::Launcher::new(window, cx)),
            )
            .expect("open MetalVI Launcher window");
            cx.activate(true);
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::ProfileId;

    #[test]
    fn print_switches_prints_each_profiles_warm_env() {
        for id in ProfileId::ALL {
            let text = print_switches(Some(id.profile().slug)).unwrap();
            assert!(text.ends_with('\n'), "{id:?}");
            let lines: Vec<(&str, &str)> = text
                .lines()
                .map(|line| line.split_once('=').expect("KEY=VALUE"))
                .collect();
            assert_eq!(lines, runtime::warm_switches(id.profile()), "{id:?}");
            assert!(lines.contains(&("VICTORY_METAL", "render")), "{id:?}");
            assert!(lines.contains(&("VICTORY_METAL_ARCHIVE", "1")), "{id:?}");
            assert!(
                lines.contains(&("VICTORY_CONSOLE", id.profile().console)),
                "{id:?}"
            );
        }
        let x = print_switches(Some("series-x-rt")).unwrap();
        assert!(x.lines().any(|line| line == "VICTORY_RT=native"));
        let s6 = print_switches(Some("series-s-wave6")).unwrap();
        assert!(s6.lines().any(|line| line == "VICTORY_FLOAT_LEAN=2"));
    }

    #[test]
    fn print_switches_refuses_unknown_or_missing_profiles() {
        let missing = print_switches(None).unwrap_err();
        assert!(missing.contains("needs a profile"), "{missing}");
        for bad in ["series-s", "nope", ""] {
            let error = print_switches(Some(bad)).unwrap_err();
            assert!(error.contains("unknown profile"), "{error}");
            for id in ProfileId::ALL {
                assert!(error.contains(id.profile().slug), "{error}");
            }
        }
    }
}
