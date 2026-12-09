//! The compute programs of a title's shader archive as direct MSL: how many print, why the
//! others keep MSC, and the printed kernels' footprint under each addressing form.
//!
//! `VICTORY_CS_CENSUS=<shaders.rpf> cargo test -p victory --test cs_census -- --ignored --nocapture`
//!
//! `VICTORY_CS_CENSUS_THREADS=<n>` translates on `n` threads (default 8).
//! `VICTORY_CS_CENSUS_SAVE=<dir>` writes each printed kernel's U32 source there.
//! `VICTORY_CS_CENSUS_OFFLINE=1` prints up to [`msl::MAX_OFFLINE_SOURCE_BYTES`] (the offline
//! `.dmsl.metallib` limit) instead of [`msl::LIVE_SOURCE_BYTES`].
//! `VICTORY_CS_CENSUS_NARROW=1` prints both forms with [`msl::Options::narrow64`]
//! (`VICTORY_SHADER_DIRECT_MSL_CS=1`). `VICTORY_CS_CENSUS_NARROW=both` prints U32 again with it
//! from a translation of its own, and compares the two only where both translations' DXIL has
//! the same BLAKE3 (`NARROW` line). Every row prints its U32 translation's DXIL digest.
//! `VICTORY_CS_CENSUS_ONLY=<hash>[,<hash>...]` takes only those programs (the 16-digit hashes
//! the census prints).
use std::collections::{BTreeMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use victory_game::sgd5;
use victory_shader::msl::{self, Addr, Binding, Location, MathMode, Root};
use victory_shader::{Container, HwStage, emit};

/// Counts of one printed source: what costs integer ALU and registers on AGX.
#[derive(Debug, Default, Clone, Copy)]
struct Footprint {
    bytes: usize,
    lines: usize,
    /// `ulong`/`long` tokens: 64-bit integer values and casts.
    u64: usize,
    /// Local arrays (`thread`/`threadgroup` arrays and `[N]` declarations in the kernel).
    arrays: usize,
}

fn footprint(src: &str) -> Footprint {
    // Only the kernel and its helpers: the prelude is shared by every program.
    let body = src.find("kernel void").map_or(src, |at| &src[at..]);
    let words = || body.split(|c: char| !c.is_ascii_alphanumeric() && c != '_');
    Footprint {
        bytes: body.len(),
        lines: body.lines().count(),
        u64: words().filter(|w| *w == "ulong" || *w == "long").count(),
        arrays: body
            .lines()
            .filter(|l| {
                let l = l.trim_start();
                !l.starts_with("//") && l.ends_with("];") && !l.contains('=')
            })
            .count(),
    }
}

/// A layout giving every root the kernel reads a place, root descriptors for its views.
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

/// The reason without its program-specific numbers, for grouping.
fn reason(e: &str) -> String {
    let mut out = String::new();
    let mut digits = false;
    for c in e.chars() {
        if c.is_ascii_digit() {
            if !digits {
                out.push('N');
            }
            digits = true;
        } else {
            digits = false;
            out.push(c);
        }
    }
    out.chars().take(120).collect()
}

struct Program {
    name: String,
    bytes: Vec<u8>,
    wave64: bool,
}

struct Row {
    name: String,
    hash: String,
    wave64: bool,
    dxil: usize,
    /// The BLAKE3 of the DXIL the U32 form printed from.
    u32_dxil: Option<blake3::Hash>,
    outcome: Result<(Footprint, Footprint), String>,
    /// `VICTORY_CS_CENSUS_NARROW=both`: U32 printed with `narrow64` from a translation of its
    /// own, and whether that translation's DXIL digest is `u32_dxil`.
    narrowed: Option<(bool, Result<Footprint, String>)>,
}

/// `VICTORY_CS_CENSUS_NARROW`: `1` narrows every form, `both` adds a narrowed U32 print.
fn narrow_mode() -> (bool, bool) {
    let v = std::env::var("VICTORY_CS_CENSUS_NARROW").unwrap_or_default();
    (v == "1", v == "both")
}

fn census(p: &Program) -> Row {
    let hash = blake3::hash(&p.bytes).to_hex()[..16].to_owned();
    let mut row = Row {
        name: p.name.clone(),
        hash: hash.clone(),
        wave64: p.wave64,
        dxil: 0,
        u32_dxil: None,
        outcome: Err(String::new()),
        narrowed: None,
    };
    let (narrow_all, both) = narrow_mode();
    let print = |addr, narrow64: bool| {
        let options = msl::Options {
            addr,
            source_limit: if std::env::var_os("VICTORY_CS_CENSUS_OFFLINE").is_some_and(|v| v == "1")
            {
                msl::MAX_OFFLINE_SOURCE_BYTES
            } else {
                msl::LIVE_SOURCE_BYTES
            },
            narrow64,
            ..Default::default()
        };
        msl::with_options(options, || {
            let (host, offered) =
                msl::capture(|| std::panic::catch_unwind(|| emit::translate(&p.bytes)));
            let h = match host {
                Ok(Ok(h)) => h,
                Ok(Err(e)) => return (0, None, Err(format!("translation refused: {e}"))),
                Err(_) => return (0, None, Err("translation panicked".to_owned())),
            };
            let kernel = offered
                .into_iter()
                .rev()
                .find(|(c, _)| *c == h.dxil)
                .map(|(_, k)| k)
                .unwrap_or_else(|| Err(msl::Unsupported(msl::NOT_WRITTEN.to_owned())));
            let source = kernel.and_then(|k| k.source(&layout(k.roots()), MathMode::Safe));
            (h.dxil.len(), Some(blake3::hash(&h.dxil)), source.map_err(|e| e.0))
        })
    };
    let (dxil, _, wide) = print(Addr::Wide, narrow_all);
    row.dxil = dxil;
    row.outcome = match wide {
        Err(e) => Err(e),
        Ok(wide) => match print(Addr::U32, narrow_all) {
            (_, _, Err(e)) => Err(format!("U32 only: {e}")),
            (_, digest, Ok(narrow)) => {
                row.u32_dxil = digest;
                if both {
                    let (_, on, printed) = print(Addr::U32, true);
                    row.narrowed = Some((on.is_some() && on == digest, printed.map(|s| footprint(&s))));
                }
                if let Some(dir) = std::env::var_os("VICTORY_CS_CENSUS_SAVE") {
                    let file = format!("{}.{hash}.metal", p.name.replace([':', '/'], "_"));
                    std::fs::write(std::path::Path::new(&dir).join(file), &narrow).expect("save");
                }
                Ok((footprint(&wide), footprint(&narrow)))
            }
        },
    };
    row
}

#[test]
#[ignore = "reads a title's shader archive (VICTORY_CS_CENSUS)"]
fn cs_census() {
    let Some(path) = std::env::var_os("VICTORY_CS_CENSUS") else {
        eprintln!("VICTORY_CS_CENSUS unset");
        return;
    };
    emit::set_host_max_wave(32);
    emit::set_host_f64(false);
    victory_shader::budget::set_translation_budget(Some(std::time::Duration::from_millis(15_000)));
    let data = std::fs::read(&path).expect("read archive");
    assert!(sgd5::is_sgd5(&data), "not SGD5");
    let mut seen = HashSet::new();
    let (mut records, mut programs) = (0usize, Vec::new());
    for r in sgd5::records(&data) {
        let Some(bytes) = r.unpack() else { continue };
        let Some(len) = bytes
            .get(0x18..0x1c)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
        else {
            continue;
        };
        let Some(bytes) = bytes.get(..len) else {
            continue;
        };
        let Ok(c) = Container::parse(bytes) else {
            continue;
        };
        let Ok(native) = emit::container_program(&c) else {
            continue;
        };
        if native.stage != HwStage::Cs {
            continue;
        }
        records += 1;
        if !seen.insert(blake3::hash(bytes)) {
            continue;
        }
        if let Ok(only) = std::env::var("VICTORY_CS_CENSUS_ONLY")
            && !only
                .split(',')
                .any(|h| blake3::hash(bytes).to_hex().starts_with(h))
        {
            continue;
        }
        programs.push(Program {
            name: r.name.unwrap_or("?").to_owned(),
            bytes: bytes.to_vec(),
            wave64: native.wave64,
        });
    }
    let threads = std::env::var("VICTORY_CS_CENSUS_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8usize);
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                emit::set_host_max_wave(32);
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(p) = programs.get(i) else { break };
                    let row = census(p);
                    rows.lock().unwrap().push(row);
                }
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by(|a, b| b.dxil.cmp(&a.dxil).then(a.hash.cmp(&b.hash)));

    let printed = rows.iter().filter(|r| r.outcome.is_ok()).count();
    let mut reasons: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
    let (mut w, mut n) = (Footprint::default(), Footprint::default());
    for r in &rows {
        match &r.outcome {
            Err(e) => {
                let e = reason(e);
                let entry = reasons.entry(e).or_default();
                entry.0 += 1;
                entry.1 += r.dxil;
                entry.2 += usize::from(!r.wave64);
            }
            Ok((a, b)) => {
                w.bytes += a.bytes;
                w.lines += a.lines;
                w.u64 += a.u64;
                w.arrays += a.arrays;
                n.bytes += b.bytes;
                n.lines += b.lines;
                n.u64 += b.u64;
                n.arrays += b.arrays;
            }
        }
        let line = match &r.outcome {
            Ok((a, b)) => format!(
                "direct wide(lines={} u64={} arrays={}) u32(lines={} u64={} arrays={})",
                a.lines, a.u64, a.arrays, b.lines, b.u64, b.arrays
            ),
            Err(e) => format!("MSC ({e})"),
        };
        let digest = r.u32_dxil.map_or_else(|| "-".to_owned(), |d| d.to_hex()[..16].to_owned());
        let narrowed = match &r.narrowed {
            None => String::new(),
            Some((same, Ok(f))) => format!(" n64(lines={} u64={} same_dxil={same})", f.lines, f.u64),
            Some((same, Err(e))) => format!(" n64(MSC {} same_dxil={same})", reason(e)),
        };
        println!(
            "PROGRAM {} {} wave64={} dxil={} u32_dxil={digest} {line}{narrowed}",
            r.hash, r.name, r.wave64, r.dxil
        );
    }
    if narrow_mode().1 {
        // Off against on, only over programs whose two U32 translations are the same DXIL.
        let (mut pairs, mut differ, mut refused, mut fewer) = (0usize, 0usize, 0usize, 0usize);
        let (mut off, mut on, mut no_ulong) = (Footprint::default(), Footprint::default(), 0usize);
        for r in &rows {
            let (Ok((_, a)), Some((same, printed))) = (&r.outcome, &r.narrowed) else { continue };
            match (same, printed) {
                (false, _) => differ += 1,
                (true, Err(_)) => refused += 1,
                (true, Ok(b)) => {
                    pairs += 1;
                    off.u64 += a.u64;
                    on.u64 += b.u64;
                    off.lines += a.lines;
                    on.lines += b.lines;
                    fewer += usize::from(b.u64 < a.u64);
                    no_ulong += usize::from(a.u64 > 0 && b.u64 == 0);
                }
            }
        }
        println!(
            "NARROW same_dxil_pairs={pairs} dxil_differs={differ} n64_refused={refused} | u32 u64 off={} on={} ({:+.2}%) lines off={} on={} | programs with fewer={fewer} ulong-free={no_ulong}",
            off.u64,
            on.u64,
            100.0 * (on.u64 as f64 - off.u64 as f64) / off.u64.max(1) as f64,
            off.lines,
            on.lines,
        );
    }
    let unique = rows.len();
    let pct = |k: usize| 100.0 * k as f64 / unique.max(1) as f64;
    println!(
        "SUMMARY cs_records={records} unique={unique} direct={printed} ({:.2}%) msc={}",
        pct(printed),
        unique - printed
    );
    println!(
        "FOOTPRINT printed wide: lines={} u64={} arrays={} | u32: lines={} u64={} arrays={}",
        w.lines, w.u64, w.arrays, n.lines, n.u64, n.arrays
    );
    let mut ranked: Vec<_> = reasons.into_iter().collect();
    ranked.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    for (why, (count, dxil, wave32)) in ranked {
        println!("  reason {count:5} wave32={wave32:5} dxil_bytes={dxil:10} {why}");
    }
    println!("TOP20 heaviest by DXIL bytes:");
    for r in rows.iter().take(20) {
        let line = match &r.outcome {
            Ok((a, b)) => format!(
                "direct wide(lines={} u64={} arrays={}) u32(lines={} u64={} arrays={})",
                a.lines, a.u64, a.arrays, b.lines, b.u64, b.arrays
            ),
            Err(e) => format!("MSC ({})", reason(e)),
        };
        println!("  {} {} dxil={} {line}", r.hash, r.name, r.dxil);
    }
}
