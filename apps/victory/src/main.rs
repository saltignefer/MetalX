//! `victory`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod census;
mod inspect;
mod pipeline_cache;
mod run;
mod shader;
mod translate;
mod warm_scan;

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;
use victory::cli::{Cli, Command};

#[cfg(windows)]
#[global_allocator]
static ALLOC: victory_alloc::Alloc = victory_alloc::Alloc;

fn main() -> Result<()> {
    victory_core::logging::init("info");
    #[cfg(windows)]
    tracing::info!(allocator = victory_alloc::name(), "global allocator");
    // The audio recorder `run` starts for `VICTORY_AUDIO_CAPTURE`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if victory_hle::modules::audio::capture::child() {
        return Ok(());
    }
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
        } => {
            // `VICTORY_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            if let Some(n) = std::env::var("VICTORY_VIEW_LIMIT").ok().and_then(|v| v.parse().ok()) {
                victory_shader::emit::set_view_heap_limit(n);
            }
            // `VICTORY_HOST_WAVE=32`: translate as for a GPU whose waves are at most 32 lanes
            if let Some(n) = std::env::var("VICTORY_HOST_WAVE").ok().and_then(|v| v.parse().ok()) {
                victory_shader::emit::set_host_max_wave(n);
            }
            translate::run(paths, validate, pipelines, list, jobs)
        }
        Command::PipelineCache { game } => pipeline_cache::run(&game),
        Command::WarmInventory { paths } => warm_scan::inventory(paths),
        Command::Warm {
            paths,
            jobs,
            no_pipelines,
            metal,
            manifest,
            pso_workers,
        } => {
            if metal {
                translate::warm_metal(
                    paths,
                    jobs,
                    manifest.as_deref(),
                    (!no_pipelines).then_some(pso_workers),
                )
            } else {
                translate::warm(paths, jobs, !no_pipelines)
            }
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            title_args: _,
        } => run::run(&exe, unimplemented, strict, execute, console),
        Command::Config => show_config(),
    }
}

fn show_config() -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!(
        "config file : {}",
        cfg.source
            .as_ref()
            .map_or("(none)".into(), |p| p.display().to_string())
    );
    println!("game_dir    : {}", status(&cfg.game_dir));
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for t in &cfg.test_titles {
        println!("test_title  : {}", status(&Some(t.clone())));
    }
    for p in cfg
        .game_dir
        .iter()
        .chain(&cfg.test_titles)
        .chain([&cfg.cache_dir, &cfg.data_dir])
    {
        if let Err(e) = victory_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Scan roots given on the command line, or the configured game and test titles.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    let paths = if paths.is_empty() {
        let cfg = victory_core::Config::load()?;
        let configured: Vec<_> = cfg.game_dir.into_iter().chain(cfg.test_titles).collect();
        anyhow::ensure!(
            !configured.is_empty(),
            "no paths given and none configured (see victory.example.toml)"
        );
        configured
    } else {
        paths
    };
    // Check all roots before a scanner can skip the error or report partial results.
    for path in &paths {
        path.metadata()
            .with_context(|| format!("cannot access scan input {}", path.display()))?;
    }
    Ok(paths)
}
