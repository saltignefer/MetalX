use std::path::Path;

#[cfg(windows)]
use anyhow::Context;
use anyhow::Result;

use victory::cli::{Console, Unimplemented};

#[cfg(windows)]
pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Console,
) -> Result<()> {
    use std::sync::Arc;
    use victory_hle::{HleResolver, HostPolicy};
    use victory_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};

    // A title that relaunched itself: the old process must be gone first.
    victory_hle::modules::lifecycle::wait_for_previous();
    let cfg = victory_core::Config::load()?;
    // `VICTORY_RT_STRICT=1` (benchmark and A/B runs): a ray-tracing mode the
    // environment does not get as asked stops the run here, not after a
    // load spent in the wrong mode.
    let rt = victory_hle::rt_checked_mode().map_err(anyhow::Error::msg)?;
    println!("ray tracing    {rt:?}");
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let prepared = victory_loader::prepare(&original)?;
    let hash = prepared.original_hash.to_hex();
    let known = victory_game::identify(&hash);
    match known {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }

    let images = cfg.cache_subdir("images")?;
    victory_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    let image = victory_loader::load(&prepared, &images)?;
    let original_hash = prepared.original_hash;
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: run 65's memory map).
    drop(prepared);
    // Rosetta does AVX masked stores as read-modify-writes of all their
    // lanes, undoing other threads' writes to the lanes masked off (the
    // pool-header crashes): they are redone as plain per-lane stores
    // (`victory_loader::masked`). `VICTORY_PATCH_MASKED=none` keeps them.
    let masked = victory_loader::masked::masked_stores(image.info(), &original);
    println!("masked stores  {}", victory_loader::masked::summary(&masked));
    if let Some(which) = victory_loader::masked::choice(std::env::var("VICTORY_PATCH_MASKED").ok(), true) {
        let wanted = victory_loader::masked::wanted_from(Some(&which));
        let n = victory_loader::masked::patch(image.base() as u64, image.info(), &original, &wanted);
        println!("masked stores  {n} patched to plain per-lane stores");
    }
    // The title's hang watchdog off, for slow loads and first world frames.
    #[cfg(windows)]
    if std::env::var_os("VICTORY_NO_HANG_WATCHDOG").is_some_and(|v| v != "0") {
        match known.map(|b| b.hang_watchdog).filter(|p| !p.is_empty()) {
            Some(patches) => {
                for p in patches {
                    if victory_loader::masked::patch_code(image.base() as u64, p.rva, p.original, p.replacement) {
                        println!("hang watchdog  off at +{:#x}", p.rva);
                    } else {
                        println!("hang watchdog  left on: unexpected bytes at +{:#x}", p.rva);
                    }
                }
            }
            None => println!("hang watchdog  left on: unknown build"),
        }
    }
    drop(original);
    victory_hle::runtime::set_main_image(image.base());
    victory_hle::runtime::set_image_path(image.base(), exe);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    // A missing manifest leaves id 0 and no storage quota.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = victory_hle::runtime::Title::from_manifest(&manifest);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    victory_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    victory_hle::modules::files::mount_at('T', &temp);
    victory_hle::runtime::set_title(victory_hle::runtime::Title { storage, ..title });
    victory_hle::console::set(match console {
        Console::SeriesX => victory_hle::console::Console::SeriesX,
        Console::SeriesS => victory_hle::console::Console::SeriesS,
    });
    println!("console        {}", victory_hle::console::current().name());
    // Experimental, stock without `VICTORY_SCENE_SCALE`: the title's scene
    // scale, at the site of this console's render path.
    let profile = match console {
        Console::SeriesX => victory_loader::scene_scale::Profile::SeriesX,
        Console::SeriesS => victory_loader::scene_scale::Profile::SeriesS,
    };
    // SAFETY: mapped above, and no title code has run.
    let scene_scale = unsafe { victory_loader::scene_scale::on_load(&image, &original_hash, profile) };
    victory_hle::console::note_scene_scale(scene_scale.note(), scene_scale.value());
    // Experimental, the title's own pick without `VICTORY_UPSCALER`: which
    // upscaler the title uses (6 its own, 7 FidelityFX / MetalFX).
    // SAFETY: mapped above, and no title code has run.
    if let victory_loader::native_1440p::Outcome::Applied(_) =
        unsafe { victory_loader::upscaler::on_load(&image, &original_hash) }
    {
        println!("upscaler       {} (VICTORY_UPSCALER)", std::env::var("VICTORY_UPSCALER").unwrap_or_default());
    }
    let dlls = victory_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        victory_hle::modules::ffx::observe_loader(name, dll);
        victory_hle::modules::bvh_builder::observe_loader(name, dll);
        println!("title dll      {name} at {:#x}", dll.base());
        victory_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    let with_dlls = victory_hle::modules::ffx::Intercept(&with_dlls);
    let with_dlls = victory_hle::modules::bvh_builder::Intercept(&with_dlls);
    let with_dlls = victory_hle::BinkTrace(&with_dlls);
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    show(&exe_name, image.bind_imports(&with_dlls, policy)?);
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    frame_rate(&image);
    victory_loader::report_crashes();
    victory_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    victory_hle::runtime::use_console_timers();
    #[cfg(feature = "diagnostics")]
    diagnostics(&image, &cfg);
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    victory_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, show).map_err(|e| format!("{e:#}"))
    }));
    victory_hle::modules::ffx::register_native_upscaler();
    if let Err(error) = victory::shutdown::install_console_handler() {
        tracing::warn!(%error, "could not install the console shutdown handler");
    }
    victory::shutdown::start_watchdog(
        std::env::var("VICTORY_EXIT_AFTER_SECS").ok().as_deref(),
        std::env::var("VICTORY_EXIT_AFTER_3D_FRAMES").ok().as_deref(),
        std::env::var("VICTORY_EXIT_AFTER_3D_SECS").ok().as_deref(),
    )?;
    // VICTORY_THREAD_PRECEDENCE: a priority for every title thread at its start;
    // VICTORY_TITLE_THREAD_QOS: a QoS class for it, after the priority.
    let precedence = victory_hle::thread_precedence::mode().logs();
    if victory_hle::thread_qos::prepare_title_threads() | precedence {
        victory_loader::on_title_thread_start(victory_hle::modules::kernel::title_thread_started);
    }
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe { Arc::new(image).spawn_main(dlls)? };
    let result = main.join();
    victory_hle::flush_metal_archive();
    let code = result.map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    println!("title exited with {code}");
    Ok(())
}

/// The frame rate (`VICTORY_FRAME_INTERVAL_MS`, off without it): our frame
/// clock ticks at that interval (victory-gpu), and the title is given the
/// matching rate in place of its setting's 30 (`VICTORY_TITLE_FPS=<rate>`
/// overrides it; `off` leaves the title alone).
#[cfg(windows)]
fn frame_rate(image: &victory_loader::LoadedImage) {
    use victory_loader::frame_rate::{Patched, SITES, apply, title_interval_us, title_rate};
    let Some(interval) = victory_hle::frame_interval_asked() else {
        return;
    };
    let ms = interval.as_secs_f64() * 1e3;
    let asked = std::env::var("VICTORY_TITLE_FPS").ok();
    let Some(rate) = title_rate(interval, asked.as_deref()) else {
        println!("frame rate     our clock {ms:.3} ms; the title's own rate left as it is");
        return;
    };
    let size = image.info().size_of_image as usize;
    // SAFETY: the image stays mapped and nothing of it has run yet.
    let done = unsafe { apply(image.base(), size, rate, &SITES) };
    let patched = done.iter().filter(|d| **d == Patched::Done).count();
    println!(
        "frame rate     our clock {ms:.3} ms; the title's rate {rate} ({patched} of {} reads of its setting patched; it asks for {} us at 60 Hz)",
        SITES.len(),
        title_interval_us(rate, false)
    );
}

/// The debugging aids (README): scheduled stack dumps, watched values and
/// memory saved on a crash.
#[cfg(all(windows, feature = "diagnostics"))]
fn diagnostics(image: &victory_loader::LoadedImage, cfg: &victory_core::Config) {
    victory_loader::dump_stacks_on_schedule();
    victory_hle::modules::audio::capture::start();
    watch(image.base(), image.info().size_of_image as usize);
    // Debugging aid: `VICTORY_CRASH_SAVE=<rva>:<len>,...` (hex) writes those
    // title ranges to `crash-<rva>.bin` in the cache dir on a crash.
    let size = image.info().size_of_image as usize;
    let ranges = std::env::var("VICTORY_CRASH_SAVE").unwrap_or_default();
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    victory_loader::save_on_crash(
        ranges
            .split(',')
            .filter_map(|r| r.split_once(':'))
            .filter_map(|(rva, len)| Some((hex(rva)?, hex(len)?)))
            .filter(|&(rva, len)| rva.checked_add(len).is_some_and(|end| end <= size))
            .map(|(rva, len)| {
                let file = cfg.cache_dir.join(format!("crash-{rva:x}.bin"));
                (image.base() + rva, len, file)
            })
            .collect(),
    );
}

/// Debugging aid: `VICTORY_WATCH=<rva>,...` (hex) logs the u32 at each
/// title+rva whenever it changes, polled every 5 ms (an engine's state, say).
#[cfg(all(windows, feature = "diagnostics"))]
fn watch(base: usize, size: usize) {
    let Ok(list) = std::env::var("VICTORY_WATCH") else {
        return;
    };
    let rvas: Vec<usize> = list
        .split(',')
        .filter_map(|r| usize::from_str_radix(r.trim().trim_start_matches("0x"), 16).ok())
        .filter(|&rva| rva.checked_add(4).is_some_and(|end| end <= size))
        .collect();
    std::thread::spawn(move || {
        let mut seen = vec![None; rvas.len()];
        loop {
            for (&rva, seen) in rvas.iter().zip(&mut seen) {
                // SAFETY: four bytes inside the mapped image, checked above.
                let value = unsafe { ((base + rva) as *const u32).read_volatile() };
                if *seen != Some(value) {
                    eprintln!("VIctory: title+{rva:#x} = {value:#x}");
                    *seen = Some(value);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    });
}

/// DLLs the host or our runtime provide are never taken from the title.
#[cfg(windows)]
fn title_dll(host: &victory_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !victory_hle::registry().iter().any(|m| m.serves(dll))
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
#[cfg(windows)]
struct LateDlls {
    host: victory_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: victory_loader::UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, victory_loader::LoadedImage)>>,
    lock: LoaderLock,
}

#[cfg(windows)]
impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, victory_loader::BindReport),
    ) -> Result<Option<usize>> {
        use victory_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = victory_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = victory_hle::HleResolver::new(self.host.clone());
                let old = victory_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = victory_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                for (name, dll) in &new {
                    victory_hle::modules::ffx::observe_loader(name, dll);
                    victory_hle::modules::bvh_builder::observe_loader(name, dll);
                }
                let resolver = victory_hle::modules::ffx::Intercept(&resolver);
                let resolver = victory_hle::modules::bvh_builder::Intercept(&resolver);
                let resolver = victory_hle::BinkTrace(&resolver);
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll.base()
                    );
                    let report = dll.bind_imports(&resolver, self.policy).inspect_err(|_| {
                        for (_, image) in &new {
                            victory_hle::modules::ffx::forget_loader(image.base());
                            victory_hle::modules::bvh_builder::forget_loader(image.base());
                        }
                    })?;
                    show(name, report);
                }
                for (name, dll) in &new {
                    set_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no title code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[cfg(windows)]
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

#[cfg(windows)]
impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
    }
}

#[cfg(all(test, windows))]
mod tests {
    use std::sync::{Arc, Mutex};

    #[test]
    fn loader_lock_is_reentrant_and_exclusive() {
        let lock = Arc::new(super::LoaderLock::default());
        assert_eq!(lock.hold(|| lock.hold(|| 7)), 7);
        let order = Arc::new(Mutex::new(Vec::new()));
        let other = lock.hold(|| {
            let (theirs, their_order) = (lock.clone(), order.clone());
            let other = std::thread::spawn(move || {
                theirs.hold(|| their_order.lock().unwrap().push(2));
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            order.lock().unwrap().push(1);
            other
        });
        other.join().unwrap();
        assert_eq!(*order.lock().unwrap(), [1, 2]);
    }
}

#[cfg(not(windows))]
pub fn run(_: &Path, _: Unimplemented, _: bool, _: bool, _: Console) -> Result<()> {
    anyhow::bail!("running titles requires Windows")
}
