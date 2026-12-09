//! Direct MSL properties over an external shader corpus: every `*.container` in
//! `VICTORY_SHADER_CORPUS_DIR` (outside the repository, `docs/asset-policy.md`). Without the
//! variable the tests skip. They print counts and container hashes (file stems), never shader
//! text.
//!
//! `VICTORY_SHADER_CORPUS_DIR=<dir> cargo test -p victory-shader --test msl_corpus -- --nocapture`
//!
//! Each container is translated as the native Metal target does (`msl_why`'s host settings),
//! under the translator levers of the environment, and its compute kernel printed in three
//! forms ([`FORMS`]), each twice. Invariants of every printed kernel:
//! * neither translation nor printing panics;
//! * both runs give the same DXIL byte for byte, and the same refusal or the same source up to
//!   its `vN` names. The module's instruction numbering, which the names are, can change from
//!   run to run while the DXIL does not; such runs are counted, and fail under
//!   `VICTORY_SHADER_CORPUS_STRICT=1`;
//! * every `vm_*` function the source calls is defined in it;
//! * `[[max_total_threads_per_threadgroup(N)]]` appears once, N is the product of the
//!   kernel's thread group and at most [`MAX_THREADS`];
//! * offsets are as wide as the form asks: no `vm_off_*` under [`msl::Addr::Wide`], no
//!   `ulong` offset under [`msl::Addr::U32`].
//!
//! `msl_corpus_apple9_census` counts Apple9 traps instead ([`traps`]): ray queries and the
//! `intersector` candidates among them (run with `VICTORY_RT_LIFT=1` to lift traversals),
//! thread group sizes, 64-bit offsets and ballots, `fast::divide`, barriers and fences,
//! threadgroup memory, private arrays and state machines. It prints a Markdown table.

use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use victory_shader::msl;

/// Fail on sources that differ only in their `vN` names, too.
const STRICT: &str = "VICTORY_SHADER_CORPUS_STRICT";

/// Apple GPUs' largest compute thread group.
const MAX_THREADS: u64 = 1024;

/// The forms each kernel is printed in: name and options. All print a lifted ray query
/// (`rays`), so a program `VICTORY_RT_LIFT` lifts prints rather than being refused.
const FORMS: &[(&str, msl::Options)] = &[
    ("wide", msl::Options { source_limit: msl::MAX_OFFLINE_SOURCE_BYTES, rays: true, ..msl::Options::DEFAULT }),
    (
        "u32",
        msl::Options {
            addr: msl::Addr::U32,
            source_limit: msl::MAX_OFFLINE_SOURCE_BYTES,
            rays: true,
            ..msl::Options::DEFAULT
        },
    ),
    (
        "lean",
        msl::Options {
            source_limit: msl::MAX_OFFLINE_SOURCE_BYTES,
            rays: true,
            lean: true,
            fast_bounds: true,
            ..msl::Options::DEFAULT
        },
    ),
];

/// The corpus files, sorted, or `None` (and a note) without the variable.
fn corpus(test: &str) -> Option<Vec<PathBuf>> {
    let Some(dir) = victory_flags::flag_var_os!("VICTORY_SHADER_CORPUS_DIR") else {
        eprintln!("{test}: skipped, VICTORY_SHADER_CORPUS_DIR is not set (a directory of *.container files)");
        return None;
    };
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("VICTORY_SHADER_CORPUS_DIR={}: {e}", PathBuf::from(&dir).display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "container"))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no *.container in {}", PathBuf::from(&dir).display());
    Some(files)
}

/// What one translation printed for the program's DXIL: the DXIL, and the kernel's source
/// with its thread group, or why there is none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Printed {
    /// The container has no program this target translates, or the translation failed.
    NoTranslation(String),
    /// Translated, but no compute kernel was offered as its DXIL (not a compute program).
    NoKernel,
    /// The printer (or the source's assembly) refused it: the program keeps MSC.
    Refused(String),
    Kernel { threads: [u32; 3], source: String },
}

/// The native Metal target's translator settings (`dxil_warm::set_metal_shader_target`).
fn metal_target() {
    victory_shader::emit::set_host_max_wave(32);
    victory_shader::emit::set_host_f64(false);
    victory_shader::emit::set_host_native_f16(true);
    victory_shader::emit::set_host_sampler_bias(true);
    victory_shader::emit::set_host_const_window(true);
    victory_shader::emit::set_host_shared_size_queries(true);
}

/// Translates `bytes` and prints the kernel the runtime would take, with `options`.
fn print(bytes: &[u8], options: msl::Options) -> (Vec<u8>, Printed) {
    let (host, kernels) = msl::capture(|| {
        msl::with_options(options, || {
            victory_shader::emit::with_pixel_mask(false, || victory_shader::emit::translate(bytes))
        })
    });
    let host = match host {
        Ok(host) => host,
        Err(e) => return (Vec::new(), Printed::NoTranslation(e.to_string())),
    };
    let printed = match kernels.into_iter().rev().find(|(dxil, _)| *dxil == host.dxil) {
        None => Printed::NoKernel,
        Some((_, Err(e))) => Printed::Refused(e.0),
        Some((_, Ok(k))) => match k.source(&layout_for(k.roots()), msl::MathMode::Safe) {
            Ok(source) => Printed::Kernel { threads: k.threads, source },
            Err(e) => Printed::Refused(e.0),
        },
    };
    (host.dxil, printed)
}

/// Every root the kernel reads, eight bytes apart (`msl_why`'s layout).
fn layout_for(roots: &[msl::Root]) -> Vec<msl::Location> {
    roots
        .iter()
        .zip(0u32..)
        .map(|(r, i)| msl::Location {
            binding: match *r {
                msl::Root::UserData => msl::Binding::UserData,
                msl::Root::Cbv(n) => msl::Binding::RootCbv(n),
                msl::Root::Srv(n) => msl::Binding::RootSrv(n),
                msl::Root::Uav(n) => msl::Binding::RootUav(n),
                msl::Root::StaticSamplers => msl::Binding::StaticSamplers,
            },
            offset: 8 * i,
        })
        .collect()
}

fn ident_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// The `vm_*` functions `source` calls but never defines. A name followed by `(` (or by a
/// template argument list and `(`) is a definition when a type ends the text before it on its
/// line (`static inline uint vm_x(`, `kernel void vm_main(`), and a call otherwise (after `=`,
/// `(`, `,`, an operator, `return`, at a statement's start, or in a `#define`).
pub fn undefined_helpers(source: &str) -> BTreeSet<String> {
    let (mut called, mut defined) = (BTreeSet::new(), BTreeSet::new());
    for line in source.lines() {
        let directive = line.trim_start().starts_with('#');
        let b = line.as_bytes();
        let mut i = 0;
        while let Some(at) = line[i..].find("vm_").map(|k| k + i) {
            i = at + 3;
            if at > 0 && ident_char(b[at - 1]) {
                continue;
            }
            let mut end = at + 3;
            while end < b.len() && ident_char(b[end]) {
                end += 1;
            }
            i = end;
            let mut next = end;
            if b.get(next) == Some(&b'<') {
                let mut depth = 0;
                while next < b.len() {
                    match b[next] {
                        b'<' => depth += 1,
                        b'>' => {
                            depth -= 1;
                            if depth == 0 {
                                next += 1;
                                break;
                            }
                        }
                        _ => {}
                    }
                    next += 1;
                }
            }
            if b.get(next) != Some(&b'(') {
                continue;
            }
            let name = line[at..end].to_string();
            let before = line[..at].trim_end();
            let last = before.rsplit(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).next().unwrap_or("");
            let typed = before
                .as_bytes()
                .last()
                .is_some_and(|&c| ident_char(c) || matches!(c, b'*' | b'&' | b'>'))
                && !matches!(last, "return" | "else" | "case" | "do");
            if typed && !directive {
                defined.insert(name);
            } else {
                called.insert(name);
            }
        }
    }
    called.difference(&defined).cloned().collect()
}

/// `source` with each SSA name `v<N>` renamed `v<k>` in order of first appearance (a
/// renaming, not a change of program).
pub fn canonical_names(source: &str) -> String {
    let b = source.as_bytes();
    let (mut out, mut names) = (String::with_capacity(source.len()), BTreeMap::<&str, usize>::new());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'v' && (i == 0 || !ident_char(b[i - 1])) && b.get(i + 1).is_some_and(u8::is_ascii_digit) {
            let mut end = i + 1;
            while end < b.len() && b[end].is_ascii_digit() {
                end += 1;
            }
            let k = names.len();
            let k = *names.entry(&source[i..end]).or_insert(k);
            out.push_str(&format!("v{k}"));
            i = end;
            continue;
        }
        let start = i;
        i += 1;
        while i < b.len() && b[i] != b'v' {
            i += 1;
        }
        out.push_str(&source[start..i]);
    }
    out
}

/// The thread group attribute's values in `source`.
pub fn tg_attributes(source: &str) -> Vec<u64> {
    const OPEN: &str = "[[max_total_threads_per_threadgroup(";
    source
        .match_indices(OPEN)
        .filter_map(|(at, _)| {
            let rest = &source[at + OPEN.len()..];
            rest[..rest.find(')')?].parse().ok()
        })
        .collect()
}

/// The kernel function of `source`, from its attribute on.
pub fn kernel_body(source: &str) -> &str {
    source.find("kernel void vm_main(").map_or("", |at| &source[at..])
}

/// Why `source`'s offsets are not as wide as `addr` asks, if they are not.
pub fn address_width_problem(source: &str, addr: msl::Addr) -> Option<&'static str> {
    let body = kernel_body(source);
    match addr {
        msl::Addr::Wide if body.contains("vm_off_add(") || body.contains("vm_off_mad(") => {
            Some("a 32-bit offset helper in a wide kernel")
        }
        msl::Addr::Wide if source.contains("static inline uint vm_off_add(") => Some("the U32 prelude in a wide kernel"),
        msl::Addr::U32 if body.contains("ulong vm_o ") || body.contains("ulong vm_o=") => {
            Some("a 64-bit offset in a U32 kernel")
        }
        msl::Addr::U32 if !source.contains("static inline uint vm_off_add(") => Some("no U32 prelude in a U32 kernel"),
        _ => None,
    }
}

/// One container's result in one form: both runs.
struct Outcome {
    hash: String,
    form: &'static str,
    first: Result<(Vec<u8>, Printed), String>,
    second: Result<(Vec<u8>, Printed), String>,
}

/// Runs `f` on every corpus file on all cores (translation needs a deep stack).
fn each_container<T: Send + 'static>(
    files: Vec<PathBuf>,
    f: impl Fn(&str, &[u8]) -> Vec<T> + Send + Sync + 'static,
) -> Vec<T> {
    metal_target();
    let files = Arc::new(files);
    let next = Arc::new(AtomicUsize::new(0));
    let out = Arc::new(Mutex::new(Vec::new()));
    let f = Arc::new(f);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let handles: Vec<_> = (0..threads)
        .map(|_| {
            let (files, next, out, f) = (files.clone(), next.clone(), out.clone(), f.clone());
            std::thread::Builder::new()
                .stack_size(256 << 20)
                .spawn(move || {
                    while let Some(path) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let hash = path.file_stem().map_or_else(String::new, |s| s.to_string_lossy().into_owned());
                        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{hash}: {e}"));
                        let items = f(&hash, &bytes);
                        out.lock().unwrap().extend(items);
                    }
                })
                .expect("a worker")
        })
        .collect();
    for h in handles {
        h.join().expect("a worker panicked outside catch_unwind");
    }
    Arc::try_unwrap(out).ok().expect("workers done").into_inner().unwrap()
}

fn panic_text(e: &(dyn std::any::Any + Send)) -> String {
    e.downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| e.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic".to_string())
}

#[test]
fn msl_corpus_invariants() {
    let Some(files) = corpus("msl_corpus_invariants") else {
        return;
    };
    let n = files.len();
    let outcomes = each_container(files, |hash, bytes| {
        FORMS
            .iter()
            .map(|&(form, options)| {
                let run = || catch_unwind(AssertUnwindSafe(|| print(bytes, options))).map_err(|e| panic_text(&*e));
                Outcome { hash: hash.to_string(), form, first: run(), second: run() }
            })
            .collect()
    });
    let mut failures: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    let mut tally: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    // Runs whose sources differ only in their `vN` names (the module's instruction numbering).
    let mut renamed = Vec::new();
    for o in &outcomes {
        let what = |p: &Printed| match p {
            Printed::NoTranslation(_) => "no translation",
            Printed::NoKernel => "no kernel",
            Printed::Refused(_) => "refused",
            Printed::Kernel { .. } => "kernel",
        };
        let ((d1, p1), (d2, p2)) = match (&o.first, &o.second) {
            (Ok(a), Ok(b)) => (a, b),
            _ => {
                failures.entry("panics").or_default().push(format!("{} {}", o.hash, o.form));
                continue;
            }
        };
        *tally.entry((o.form, what(p1))).or_default() += 1;
        if d1 != d2 || p1 != p2 {
            let case = format!("{} {}", o.hash, o.form);
            match (p1, p2) {
                _ if d1 != d2 => failures.entry("not deterministic: DXIL").or_default().push(case),
                (Printed::Kernel { source: a, .. }, Printed::Kernel { source: b, .. })
                    if canonical_names(a) == canonical_names(b) =>
                {
                    renamed.push(case);
                }
                _ => failures.entry("not deterministic: MSL").or_default().push(case),
            }
        }
        let Printed::Kernel { threads, source } = p1 else { continue };
        let undefined = undefined_helpers(source);
        if !undefined.is_empty() {
            failures
                .entry("undefined helpers")
                .or_default()
                .push(format!("{} {}: {}", o.hash, o.form, undefined.into_iter().collect::<Vec<_>>().join(", ")));
        }
        let want: u64 = threads.iter().map(|&t| u64::from(t.max(1))).product();
        let tg = tg_attributes(source);
        if tg != [want] || want > MAX_THREADS {
            failures.entry("thread group attribute").or_default().push(format!("{} {}: {tg:?}, group {threads:?}", o.hash, o.form));
        }
        let addr = FORMS.iter().find(|f| f.0 == o.form).expect("a form").1.addr;
        if let Some(why) = address_width_problem(source, addr) {
            failures.entry("address width").or_default().push(format!("{} {}: {why}", o.hash, o.form));
        }
    }
    eprintln!("msl_corpus_invariants: {n} containers, {} forms, two runs each", FORMS.len());
    for ((form, what), count) in &tally {
        eprintln!("  {form:5} {what:15} {count}");
    }
    eprintln!(
        "  same program, other vN names: {} of {} runs (fails under {STRICT}=1)",
        renamed.len(),
        outcomes.len()
    );
    if std::env::var_os(STRICT).is_some_and(|v| v == "1") && !renamed.is_empty() {
        failures.insert("not deterministic: vN names", renamed);
    }
    for (invariant, cases) in &failures {
        eprintln!("  FAILED {invariant}: {}", cases.len());
        for c in cases.iter().take(20) {
            eprintln!("    {c}");
        }
    }
    assert!(failures.is_empty(), "invariants failed: {:?}", failures.keys().collect::<Vec<_>>());
}

/// The scanners on text written here: a helper called and never defined is reported, and
/// neither a definition nor a call inside a `#define` hides one.
#[test]
fn scanners_on_synthetic_text() {
    let src = "#define VM_UAV_0 vm_table_buf(top, 8u)\n\
               static inline uint vm_ld(VBuf b, ulong off) { return vm_in(b.size, off) ? 1u : 0u; }\n\
               static inline bool vm_in(ulong size, ulong off) { return off < size; }\n\
               template <typename T> static inline T vm_tex(constant uchar* res, uint i) { return T(); }\n\
               [[max_total_threads_per_threadgroup(64)]]\n\
               kernel void vm_main(\n\
               uint x = vm_ld(VM_UAV_0, 0ul) + vm_tex<texture2d<float>>(res, 0u).get_width();\n\
               vm_missing(x); (void)vm_j;\n";
    assert_eq!(
        undefined_helpers(src),
        BTreeSet::from(["vm_missing".to_string(), "vm_table_buf".to_string()])
    );
    assert_eq!(tg_attributes(src), [64]);
    assert_eq!(address_width_problem(src, msl::Addr::Wide), None);
    assert!(address_width_problem("kernel void vm_main(\nuint vm_o = vm_off_add(a, 4u);", msl::Addr::Wide).is_some());
    assert!(address_width_problem("kernel void vm_main(\nulong vm_o = 4ul;", msl::Addr::U32).is_some());
}

/// Apple9 traps in one container: name → sites (0 when absent). Read from its kernel in each
/// [`FORMS`] form, and from its program's node tests.
fn traps(bytes: &[u8]) -> BTreeMap<&'static str, u64> {
    let mut t = BTreeMap::new();
    let mut add = |name: &'static str, n: u64| *t.entry(name).or_insert(0) += n;
    // Node tests (`image_bvh*`) of the program, and which the ray-query lift takes.
    let sites = catch_unwind(AssertUnwindSafe(|| -> Option<(u64, u64, u64, u64)> {
        let c = victory_shader::Container::parse(bytes).ok()?;
        let native = victory_shader::emit::container_program(&c).ok()?;
        let p = victory_shader::ir::build(&native.code, native.wave64, native.vgprs).ok()?;
        let st = victory_shader::structure::structure(&p).ok()?;
        let res = victory_shader::resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
        let all = victory_shader::rays::census::sites(&p, &res, native.stage);
        let lifted: Vec<_> =
            all.iter().filter(|s| s.2 == victory_shader::rays::census::Verdict::Lift).map(|s| s.0).collect();
        // What the flag analysis proves of each lifted site (`rays::flags`): the hardware's
        // opaque path, and a search that ends at the first hit.
        let prep = victory_shader::rays::taint::Prep::new(&p, Some(&st));
        let flags: Vec<_> =
            lifted.iter().filter_map(|&site| victory_shader::rays::flags::site_flags(&p, &res, &prep, site)).collect();
        let opaque = flags.iter().filter(|f| f.opaque_path).count() as u64;
        let first_hit = flags.iter().filter(|f| f.first_hit).count() as u64;
        Some((all.len() as u64, lifted.len() as u64, opaque, first_hit))
    }));
    let lifted = match sites {
        Ok(Some((all, lift, opaque, first_hit))) => {
            add("rt: node tests (image_bvh*)", all);
            add("rt: node tests the lift takes", lift);
            add("rt: lifted sites proven opaque-path (rays::flags)", opaque);
            add("rt: lifted sites proven first-hit (rays::flags)", first_hit);
            lift > 0 && victory_shader::emit::rt_lift() != victory_shader::emit::RtMode::Off
        }
        _ => false,
    };
    for &(form, options) in FORMS {
        let Ok((_, printed)) = catch_unwind(AssertUnwindSafe(|| print(bytes, options))) else {
            continue;
        };
        let source = match printed {
            Printed::Kernel { source, .. } => source,
            Printed::Refused(_) => {
                if form == "wide" {
                    add("dmsl: refused (keeps MSC)", 1);
                    // A lifted query MSC converts: an `intersection_query` in MSC's AIR.
                    if lifted {
                        add("rt: lifted programs DMSL refuses (MSC query)", 1);
                    }
                }
                continue;
            }
            _ => continue,
        };
        let body = kernel_body(&source);
        let count = |s: &str, p: &str| s.matches(p).count() as u64;
        match form {
            "wide" => {
                add("dmsl: printed kernels", 1);
                let queries = count(body, "raytracing::intersection_query<");
                let traces = count(body, ".reset(raytracing::ray(");
                add("rt: intersection_query (declared)", queries);
                add("rt: intersection_query traces", traces);
                // H4: a trace that takes no candidate itself (forced opaque or ends at the
                // first hit) is one an `intersector` could run.
                add(
                    "rt: printed traces forced opaque or first-hit",
                    count(body, "force_opacity(raytracing::forced_opacity::opaque)")
                        .max(count(body, "accept_any_intersection(true)")),
                );
                add("rt: intersector", count(&source, "intersector<"));
                for total in tg_attributes(&source) {
                    let bucket = match total {
                        1 => "tg cap: 1 thread",
                        2..=31 => "tg cap: 2..31 (under one SIMD group)",
                        32 => "tg cap: 32",
                        33..=64 => "tg cap: 33..64",
                        65..=256 => "tg cap: 65..256",
                        _ => "tg cap: 257..1024",
                    };
                    add(bucket, 1);
                    if total % 32 != 0 {
                        add("tg cap: not a multiple of 32", 1);
                    }
                }
                add("ulong: 64-bit offsets (wide, `ulong vm_o`)", count(body, "ulong vm_o "));
                add("ulong: tokens in kernel (wide)", count(body, "ulong"));
                add("ulong: 64-bit ballot (`ulong(simd_vote`)", count(body, "ulong(simd_vote"));
                let barriers = count(body, "threadgroup_barrier(");
                add("barrier: threadgroup_barrier", barriers);
                add("barrier: mem_none", count(body, "threadgroup_barrier(mem_flags::mem_none)"));
                add(
                    "barrier: with device|texture flags",
                    body.match_indices("threadgroup_barrier(")
                        .filter(|(at, _)| body[*at..].lines().next().is_some_and(|l| l.contains("mem_device")))
                        .count() as u64,
                );
                add("barrier: fence alone, group scope", count(body, "vm_fence_tg_"));
                add("barrier: fence alone, device scope", count(body, "vm_fence_dev_"));
                add("simd: simd_shuffle", count(body, "simd_shuffle("));
                add("simd: simd_broadcast_first", count(body, "simd_broadcast_first("));
                add("cfg: state machine (switch (vm_bb))", count(body, "switch (vm_bb)"));
                let private = source.lines().filter(|l| l.contains("_s[") && !l.starts_with("threadgroup")).count();
                add("memory: private arrays (spill risk)", private as u64);
                let shared: u64 = source
                    .lines()
                    .filter(|l| l.starts_with("threadgroup "))
                    .filter_map(|l| {
                        let n: u64 = l[l.find('[')? + 1..l.find(']')?].parse().ok()?;
                        let elem = if l.contains("ushort") || l.contains("half") { 2 } else { 4 };
                        Some(n * elem)
                    })
                    .sum();
                if shared > 16 << 10 {
                    add("memory: threadgroup > 16 KiB", 1);
                }
                if shared > 32 << 10 {
                    add("memory: threadgroup > 32 KiB (Apple limit)", 1);
                }
                if source.len() > msl::LIVE_SOURCE_BYTES {
                    add("size: source past the live limit (offline only)", 1);
                }
                add("half: kernels with half", u64::from(body.contains("half ")));
            }
            "u32" => add("ulong: tokens in kernel (u32)", count(body, "ulong")),
            "lean" => {
                add("fast::divide (lean)", count(body, "fast::divide("));
                add("fast:: calls (lean)", count(body, "fast::"));
            }
            _ => {}
        }
    }
    t
}

/// The census of Apple9 traps ([`traps`]) over the corpus: per trap, the containers that have
/// it and its sites. Counts only; it asserts nothing about the corpus.
#[test]
fn msl_corpus_apple9_census() {
    let Some(files) = corpus("msl_corpus_apple9_census") else {
        return;
    };
    let n = files.len();
    let per = each_container(files, |_, bytes| vec![traps(bytes)]);
    let mut table: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    for t in &per {
        for (&name, &sites) in t {
            let row = table.entry(name).or_default();
            row.0 += u64::from(sites > 0);
            row.1 += sites;
        }
    }
    let lift = victory_flags::flag_var!("VICTORY_RT_LIFT").unwrap_or_default();
    eprintln!("msl_corpus_apple9_census: {n} containers (VICTORY_RT_LIFT={lift:?})");
    eprintln!("| trap | containers | sites |");
    eprintln!("|---|---:|---:|");
    for (name, (containers, sites)) in &table {
        eprintln!("| {name} | {containers} | {sites} |");
    }
}
