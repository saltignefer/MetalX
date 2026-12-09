use std::num::NonZeroUsize;
use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "victory",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the configured
    /// game and test-title directories.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`VICTORY_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<NonZeroUsize>,
    },
    /// Inspect the precompiled pipeline cache in a shader archive.
    PipelineCache {
        /// Game directory or path to shaders.rpf.
        game: PathBuf,
    },
    /// Count standalone shaders eligible for unfiltered Metal warm-up without compiling.
    WarmInventory {
        paths: Vec<PathBuf>,
    },
    /// Translate the shaders of a title's archives into the cache and make
    /// their pipelines, so that a run finds them there.
    Warm {
        paths: Vec<PathBuf>,
        /// Worker threads (all logical cores for D3D12, half up to six for Metal).
        #[arg(long)]
        jobs: Option<NonZeroUsize>,
        /// Only translate: no host pipelines.
        #[arg(long)]
        no_pipelines: bool,
        /// Warm native Metal shader and pipeline caches.
        #[arg(long)]
        metal: bool,
        /// Only warm graphics shaders listed in this used-pipeline manifest.
        /// VICTORY_METAL_PREWARM=used also warms only previously bound compute
        /// shaders and the required face-map pipeline when compute history exists.
        #[arg(long, requires = "metal", value_name = "PATH")]
        manifest: Option<PathBuf>,
        /// Metal pipeline compiler threads (clamped to 1–16).
        #[arg(long, requires = "metal", default_value_t = 8, value_name = "N")]
        pso_workers: usize,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesX)]
        console: Console,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the resolved configuration and check it.
    Config,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Console {
    SeriesX,
    SeriesS,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translate_and_warm_require_a_positive_worker_count() {
        for command in ["translate", "warm"] {
            assert!(Cli::try_parse_from(["victory", command]).is_ok());
            assert!(Cli::try_parse_from(["victory", command, "--jobs", "2"]).is_ok());
            assert!(Cli::try_parse_from(["victory", command, "--jobs", "0"]).is_err());
        }
    }

    #[test]
    fn metal_warm_accepts_manifest_and_worker_options() {
        let cli = Cli::try_parse_from([
            "victory",
            "warm",
            "--metal",
            "--manifest",
            "used-pipelines.manifest",
            "--pso-workers",
            "8",
            "--jobs",
            "2",
            "--no-pipelines",
            "title",
        ])
        .unwrap();
        let Command::Warm {
            paths,
            jobs,
            no_pipelines,
            metal,
            manifest,
            pso_workers,
        } = cli.command
        else {
            panic!("expected warm")
        };
        assert!(metal && no_pipelines);
        assert_eq!(paths, [PathBuf::from("title")]);
        assert_eq!(manifest, Some("used-pipelines.manifest".into()));
        assert_eq!(jobs.unwrap().get(), 2);
        assert_eq!(pso_workers, 8);
    }

    #[test]
    fn metal_warm_uses_default_workers_and_requires_metal_for_extra_options() {
        let cli = Cli::try_parse_from(["victory", "warm", "--metal"]).unwrap();
        assert!(matches!(
            cli.command,
            Command::Warm {
                metal: true,
                pso_workers: 8,
                ..
            }
        ));
        let cli = Cli::try_parse_from(["victory", "warm"]).unwrap();
        assert!(matches!(cli.command, Command::Warm { metal: false, .. }));
        assert!(Cli::try_parse_from(["victory", "warm", "--pso-workers", "4"]).is_err());
        assert!(Cli::try_parse_from(["victory", "warm", "--manifest", "file"]).is_err());
    }
}
