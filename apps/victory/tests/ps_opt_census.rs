//! Pixel shader corpus census for W12-317 (`VICTORY_SHADER_PS_OPT_V1`).
//!
//! `VICTORY_SHADER_CENSUS=1 VICTORY_PS_OPT_CENSUS=/work/gpu-next/data/shaders.rpf cargo test --release -p victory --test ps_opt_census -- --ignored --nocapture`
use std::collections::{BTreeMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use victory_game::sgd5;
use victory_shader::emit::census::{self, KINDS};
use victory_shader::msl::{self, Addr, Binding, Location, MathMode, Root};
use victory_shader::{Container, HwStage, emit};

const TARGETS: &[&str] = &[
    "1cd9bc634417a981",
    "2fd87e3bf6ca992f",
    "d1cb6b708fcf895f",
    "5ad3a82b1c3cc63a",
    "edc1cad8ffb79bc9",
    "4e1ca5001eccbd27",
    "53a2a19c",
    "b7a81f5b",
    "15c34c90",
];

fn layout(roots: &[Root]) -> Vec<Location> {
    roots
        .iter()
        .enumerate()
        .map(|(i, r)| Location {
            binding: match *r {
                Root::UserData => Binding::UserData,
                Root::Cbv(n) => Binding::RootCbv(n),
                Root::Srv(n) => Binding::RootSrv(n),
                Root::Uav(n) => Binding::RootUav(n),
                Root::StaticSamplers => Binding::StaticSamplers,
            },
            offset: 8 * i as u32,
        })
        .collect()
}

fn kind_idx(name: &str) -> usize {
    KINDS.iter().position(|k| *k == name).expect("kind")
}

#[test]
#[ignore = "reads a title's shader archive (VICTORY_PS_OPT_CENSUS)"]
fn ps_opt_census() {
    let Some(path) = std::env::var_os("VICTORY_PS_OPT_CENSUS") else {
        eprintln!("VICTORY_PS_OPT_CENSUS unset");
        return;
    };
    let save_dir = std::env::var_os("VICTORY_PS_OPT_SAVE_TARGETS").map(std::path::PathBuf::from);
    if let Some(ref d) = save_dir {
        let _ = std::fs::create_dir_all(d);
    }
    emit::set_host_max_wave(32);
    emit::set_host_f64(false);
    emit::set_host_native_f16(true);
    emit::set_host_sampler_bias(true);
    emit::set_host_const_window(true);
    emit::set_host_shared_size_queries(true);
    victory_shader::budget::set_translation_budget(Some(std::time::Duration::from_millis(15_000)));

    let data = std::fs::read(&path).expect("read archive");
    assert!(sgd5::is_sgd5(&data), "not SGD5");
    let mut seen = HashSet::new();
    let mut programs: Vec<(String, String, Vec<u8>, bool)> = Vec::new();
    let only_targets = std::env::var_os("VICTORY_PS_OPT_ONLY_TARGETS").is_some();
    for r in sgd5::records(&data) {
        let Some(bytes) = r.unpack() else { continue };
        let Some(len) = bytes.get(0x18..0x1c).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize) else {
            continue;
        };
        let Some(bytes) = bytes.get(..len) else { continue };
        let Ok(c) = Container::parse(bytes) else { continue };
        let Ok(native) = emit::container_program(&c) else { continue };
        if native.stage != HwStage::Ps {
            continue;
        }
        let h = blake3::hash(bytes);
        if !seen.insert(h) {
            continue;
        }
        let hex = h.to_hex().to_string();
        if only_targets && !TARGETS.iter().any(|t| hex.starts_with(t)) {
            continue;
        }
        let name = r.name.unwrap_or("?").to_string();
        let wave64 = native.wave64;
        if let Some(ref d) = save_dir
            && TARGETS.iter().any(|t| hex.starts_with(t))
        {
            let _ = std::fs::write(d.join(format!("{}.container", &hex[..16])), bytes);
        }
        programs.push((hex, name, bytes.to_vec(), wave64));
    }

    let k_max_live = kind_idx("max_live");
    let k_loop = kind_idx("loop_counter");
    let k_total = kind_idx("total");
    let k_blocks = kind_idx("blocks");
    let k_io = kind_idx("io_other");

    let threads = std::env::var("VICTORY_PS_OPT_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8usize);
    let next = AtomicUsize::new(0);
    #[derive(Default)]
    struct Stats {
        total_ps: u64,
        ok: u64,
        err: u64,
        panic: u64,
        degraded: u64,
        wave64: u64,
        over_96: u64,
        over_128: u64,
        sum_max_live: u64,
        ps_with_loops: u64,
        sum_loop_counter: u64,
        sum_io_other: u64,
        dmsl_ok: u64,
        dmsl_refused: u64,
        dmsl_undef: u64,
        refusals: BTreeMap<String, u64>,
        target_lines: Vec<String>,
        dxil_hashes: BTreeMap<String, String>,
    }
    let stats = Mutex::new(Stats::default());
    let dump_hashes = std::env::var_os("VICTORY_PS_OPT_HASH_FILE").map(std::path::PathBuf::from);
    let save_hashes = dump_hashes.is_some();

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some((hex, name, bytes, wave64)) = programs.get(i) else { break };
                let is_target = TARGETS.iter().any(|t| hex.starts_with(t));
                let mut local_refusal: Option<String> = None;
                let mut dmsl_ok = false;
                let mut dmsl_undef = false;
                let res = std::panic::catch_unwind(|| {
                    let (host, obs) = victory_shader::budget::observe(|| emit::translate(bytes));
                    let host = host?;
                    let c = census::take(&host.dxil);
                    let deg = !obs.full();
                    let frag = msl::with_fragment_addr(Addr::U32, || {
                        msl::with_fragment_ps_opt_v1(emit::ps_opt_v1(), || {
                            msl::with_fragment_wave_first(true, || {
                                msl::fragment_for(&host.dxil, || {
                                    let _ = emit::translate(bytes);
                                })
                            })
                        })
                    });
                    Ok::<_, victory_shader::ShaderError>((host, c, deg, frag))
                });
                let mut st = stats.lock().unwrap();
                st.total_ps += 1;
                if *wave64 {
                    st.wave64 += 1;
                }
                match res {
                    Err(_) => st.panic += 1,
                    Ok(Err(_)) => st.err += 1,
                    Ok(Ok((host, c, deg, frag))) => {
                        st.ok += 1;
                        if deg {
                            st.degraded += 1;
                        }
                        if save_hashes {
                            st.dxil_hashes.insert(
                                hex[..16].to_string(),
                                blake3::hash(&host.dxil).to_hex().to_string(),
                            );
                        }
                        let (ml, lc, tot, blk, io) = c.map_or((0, 0, 0, 0, 0), |c| {
                            (
                                c.counts[k_max_live],
                                c.counts[k_loop],
                                c.counts[k_total],
                                c.counts[k_blocks],
                                c.counts[k_io],
                            )
                        });
                        if ml > 96 {
                            st.over_96 += 1;
                        }
                        if ml > 128 {
                            st.over_128 += 1;
                        }
                        st.sum_max_live += u64::from(ml);
                        if lc > 0 {
                            st.ps_with_loops += 1;
                            st.sum_loop_counter += u64::from(lc);
                        }
                        st.sum_io_other += u64::from(io);
                        match frag {
                            Ok(f) => match f.source(&layout(f.roots()), MathMode::Safe) {
                                Ok(src) => {
                                    dmsl_ok = true;
                                    if src.contains("UNDEF") || src.contains("/* unsupported") {
                                        dmsl_undef = true;
                                    }
                                }
                                Err(e) => local_refusal = Some(e.to_string()),
                            },
                            Err(e) => local_refusal = Some(e.to_string()),
                        }
                        if dmsl_ok {
                            st.dmsl_ok += 1;
                            if dmsl_undef {
                                st.dmsl_undef += 1;
                            }
                        } else {
                            st.dmsl_refused += 1;
                            if let Some(ref r) = local_refusal {
                                *st.refusals.entry(r.clone()).or_default() += 1;
                            }
                        }
                        if is_target {
                            st.target_lines.push(format!(
                                "TARGET {} ({}) wave={} max_live={} loop_ctr={} io_other={} total={} blocks={} dmsl={}",
                                &hex[..16],
                                name,
                                if *wave64 { 64 } else { 32 },
                                ml,
                                lc,
                                io,
                                tot,
                                blk,
                                if dmsl_ok { "ok".to_string() } else { format!("refused: {}", local_refusal.unwrap_or_default()) },
                            ));
                        }
                    }
                }
            });
        }
    });

    let mut st = stats.into_inner().unwrap();
    st.target_lines.sort();
    println!("=== TARGET PS ===");
    for line in &st.target_lines {
        println!("{line}");
    }
    println!("=== CORPUS SUMMARY ===");
    println!(
        "total_ps={} ok={} err={} panic={} degraded={} wave64={}",
        st.total_ps, st.ok, st.err, st.panic, st.degraded, st.wave64
    );
    println!(
        "max_live: >96={} >128={} sum_max_live={} ps_with_loops={} sum_loop_counter={} sum_io_other={}",
        st.over_96, st.over_128, st.sum_max_live, st.ps_with_loops, st.sum_loop_counter, st.sum_io_other
    );
    println!(
        "dmsl: ok={} refused={} undef={}",
        st.dmsl_ok, st.dmsl_refused, st.dmsl_undef
    );
    let mut refs: Vec<_> = st.refusals.into_iter().collect();
    refs.sort_by(|a, b| b.1.cmp(&a.1));
    println!("=== TOP DMSL REFUSALS ===");
    for (r, n) in refs.into_iter().take(25) {
        println!("  {n:5}  {r}");
    }
    if let Some(p) = dump_hashes {
        let mut s = String::new();
        for (k, v) in st.dxil_hashes {
            s.push_str(&format!("{k} {v}\n"));
        }
        std::fs::write(p, s).expect("write hashes");
    }
}
