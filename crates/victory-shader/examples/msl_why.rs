//! Direct MSL eligibility of shader containers under the native Metal target's settings.
//! `cargo run -p victory-shader --example msl_why -- <file.container>...`
//!
//! Prints one `RESULT <path> <stage> ok|refused <why>` line for the module the runtime takes:
//! the captured compute kernel or pixel fragment whose DXIL is the translation's
//! (`HostShader::dxil`), as `metal_direct_msl` matches it, never a variant the translation
//! discarded (Wave64 paired vs scheduled). Kernels print with the offline source limit
//! (`MAX_OFFLINE_SOURCE_BYTES`) and say whether their source fits the live one
//! (`LIVE_SOURCE_BYTES`, else only a `.dmsl.metallib` runs it). Files are named by their
//! container's BLAKE3 hex head (`<hash>.container`), which the runtime's container name lists
//! match.
//! `MSL_WHY_U32_ADDR=1` prints with 32-bit buffer offsets; `MSL_WHY_SOURCE=<dir>` writes each
//! printed kernel's and fragment's whole source there (`<hash>.metal`, `<hash>.ps.metal`, safe
//! math, placeholder root offsets). `MSL_WHY_SOURCE_LIMIT=<bytes>` prints with that source limit
//! in place of the offline one.
//! `VICTORY_SHADER_DIRECT_MSL_LEAN=1` (or `on`, as the runtime reads it) prints kernels and
//! fragments lean, as the runtime does with direct compute and direct fragments on.
//! `VICTORY_SHADER_DMSL_FAST_BOUNDS=1` (or `on`) reads constant buffer rows with fast bounds
//! (`msl::Options::fast_bounds`), as the runtime does with direct compute and direct fragments on.
//! `VICTORY_SHADER_DMSL_TEX_READ_OPT=hoist|hw|1|on` optimizes `lod == 0` SRV `texture.read` bounds
//! guards (`msl::Options::tex_read`), as the runtime does with direct compute and direct fragments on.
use victory_shader::msl;

fn main() {
    // `dxil_warm::set_metal_shader_target`: the settings a native Metal run translates with.
    victory_shader::emit::set_host_max_wave(32);
    victory_shader::emit::set_host_f64(false);
    victory_shader::emit::set_host_native_f16(true);
    victory_shader::emit::set_host_sampler_bias(true);
    victory_shader::emit::set_host_const_window(true);
    victory_shader::emit::set_host_shared_size_queries(true);
    let addr = if std::env::var_os("MSL_WHY_U32_ADDR").is_some_and(|v| v == "1") {
        msl::Addr::U32
    } else {
        msl::Addr::Wide
    };
    let out = std::env::var_os("MSL_WHY_SOURCE").map(std::path::PathBuf::from);
    // The runtime prints with the offline limit and gates the live one on a precompiled library.
    let lean = msl::lean_lever_on(std::env::var("VICTORY_SHADER_DIRECT_MSL_LEAN").ok().as_deref());
    let source_limit = std::env::var("MSL_WHY_SOURCE_LIMIT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(msl::MAX_OFFLINE_SOURCE_BYTES);
    let fast_bounds = msl::fast_bounds_lever_on(std::env::var("VICTORY_SHADER_DMSL_FAST_BOUNDS").ok().as_deref());
    let bounds_v2 = msl::bounds_v2_lever_on(std::env::var("VICTORY_SHADER_DMSL_BOUNDS_V2").ok().as_deref());
    let bounds_v3 = msl::bounds_v3_lever_on(std::env::var("VICTORY_SHADER_DMSL_BOUNDS_V3").ok().as_deref());
    let tex_read = msl::tex_read_opt_mode(std::env::var("VICTORY_SHADER_DMSL_TEX_READ_OPT").ok().as_deref());
    let bool_fold = victory_shader::emit::remat_v3_fold_for(std::env::var("VICTORY_SHADER_REMAT_V3").ok().as_deref());
    let typed_buf_cse = victory_shader::emit::typed_buf_cse_for(std::env::var("VICTORY_SHADER_TYPED_BUF_CSE").ok().as_deref())
        || victory_shader::emit::typed_buf_v2_for(std::env::var("VICTORY_SHADER_TYPED_BUF_V2").ok().as_deref());
    let agx_uniform = victory_shader::emit::agx_spill_uniform().uniform();
    let agx_fp16_sat = victory_shader::emit::agx_fp16_sat_opt();
    let agx_vec_ballot =
        msl::AgxVecBallotOpt::parse(std::env::var("VICTORY_SHADER_AGX_VEC_BALLOT_OPT").ok().as_deref());
    let options = msl::Options { addr, source_limit, rays: std::env::var("VICTORY_SHADER_RT_OPT").is_ok_and(|v| v == "1"), narrow64: std::env::var("VICTORY_SHADER_DIRECT_MSL_CS").is_ok_and(|v| v == "1"), lean, fast_bounds, bounds_v2, bounds_v3, tex_read, bool_fold, typed_buf_cse, agx_uniform, agx_fp16_sat, agx_vec_ballot };
    for path in std::env::args().skip(1) {
        let bytes = std::fs::read(&path).expect("read");
        // Containers are named by their BLAKE3 head, which is what the name lists match.
        let hash = std::path::Path::new(&path).file_stem().map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        let past = victory_shader::emit::lds_past_header_for(&hash);
        let exact = victory_shader::emit::wave32_exact_loop_for(&hash);
        let ((host, kernels), fragments) = msl::with_fragment_ps_opt_v1(victory_shader::emit::ps_opt_v1(), || msl::with_fragment_bounds_v3(bounds_v3, || msl::with_fragment_bounds_v2(bounds_v2, || msl::with_fragment_tex_read(tex_read, || msl::with_fragment_bool_fold(bool_fold, || msl::with_fragment_typed_buf_cse(typed_buf_cse, || msl::with_fragment_agx_uniform(agx_uniform, || msl::with_fragment_agx_fp16_sat(agx_fp16_sat, || msl::with_fragment_agx_vec_ballot(agx_vec_ballot, || msl::with_fragment_fast_bounds(fast_bounds, || msl::with_fragment_lean(lean, || msl::capture_fragments(|| {
            msl::capture(|| {
                msl::with_options(options, || {
                    victory_shader::emit::with_wave32_exact_loop(exact, || {
                        victory_shader::emit::with_lds_past_header(past, || {
                            victory_shader::emit::with_pixel_mask(false, || {
                                victory_shader::emit::translate(&bytes)
                            })
                        })
                    })
                })
            })
        }))))))))))));
        let host = match host {
            Ok(host) => host,
            Err(e) => {
                println!("RESULT {path} - translate-error {e}");
                continue;
            }
        };
        // The runtime takes the module printed as the DXIL it converts, not the last one offered.
        let kernel = kernels.iter().rev().find(|(dxil, _)| *dxil == host.dxil).map(|(_, k)| k);
        let fragment = fragments.iter().rev().find(|(dxil, _)| *dxil == host.dxil).map(|(_, f)| f);
        if kernel.is_none() && fragment.is_none() && !(kernels.is_empty() && fragments.is_empty()) {
            println!("RESULT {path} - refused {}", msl::NOT_WRITTEN);
        }
        match kernel {
            Some(Ok(k)) => {
                let layout = layout_for(k.roots());
                match k.source(&layout, msl::MathMode::Safe) {
                    Ok(s) => {
                        let fits = if s.len() <= msl::LIVE_SOURCE_BYTES { "live" } else { "offline-only" };
                        println!(
                            "RESULT {path} cs ok threads={:?} roots={:?} bytes={} fits={fits} (live {} / offline {})",
                            k.threads,
                            k.roots(),
                            s.len(),
                            msl::LIVE_SOURCE_BYTES,
                            msl::MAX_OFFLINE_SOURCE_BYTES
                        );
                        if let Some(dir) = &out {
                            std::fs::write(dir.join(format!("{hash}.metal")), s).expect("write");
                        }
                    }
                    Err(e) => println!("RESULT {path} cs refused {e}"),
                }
            }
            Some(Err(e)) => println!("RESULT {path} cs refused {e}"),
            None => {}
        }
        match fragment {
            Some(Ok(f)) => match f.source(&layout_for(f.roots()), msl::MathMode::Safe) {
                Ok(s) => {
                    println!("RESULT {path} ps ok bytes={}", s.len());
                    if let Some(dir) = &out {
                        std::fs::write(dir.join(format!("{hash}.ps.metal")), s).expect("write");
                    }
                }
                Err(e) => println!("RESULT {path} ps refused {e}"),
            },
            Some(Err(e)) => println!("RESULT {path} ps refused {e}"),
            None => {}
        }
    }
}

/// A layout with every root the kernel reads, eight bytes apart (only for printing a whole
/// source; the GPU backend uses MSC's offsets).
fn layout_for(roots: &[msl::Root]) -> Vec<msl::Location> {
    roots
        .iter()
        .enumerate()
        .map(|(i, r)| msl::Location {
            binding: match *r {
                msl::Root::UserData => msl::Binding::UserData,
                msl::Root::Cbv(n) => msl::Binding::RootCbv(n),
                msl::Root::Srv(n) => msl::Binding::RootSrv(n),
                msl::Root::Uav(n) => msl::Binding::RootUav(n),
                msl::Root::StaticSamplers => msl::Binding::StaticSamplers,
            },
            offset: 8 * i as u32,
        })
        .collect()
}
