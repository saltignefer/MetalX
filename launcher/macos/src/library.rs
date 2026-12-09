//! What the launcher reads off the disk: game folders and their MicrosoftGame.config,
//! save slots and their backups, sizes, log tails and what this Mac is. Everything here
//! may block on I/O, so the window calls it on the background executor.

use crate::model::Scanned;
use std::fs;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const CONFIG: &str = "microsoftgame.config";

/// The value of `attr="..."` in the first `<tag ...>` of `xml`.
fn attribute(xml: &str, tag: &str, attr: &str) -> Option<String> {
    let open = format!("<{tag}");
    let mut rest = xml;
    while let Some(at) = rest.find(&open) {
        let after = &rest[at + open.len()..];
        // `<Identity` must not match `<IdentityX`
        if after.starts_with(|c: char| c.is_whitespace() || c == '/' || c == '>') {
            let element = &after[..after.find('>').unwrap_or(after.len())];
            let key = format!(" {attr}=\"");
            let mut search = element;
            while let Some(found) = search.find(&key) {
                let value = &search[found + key.len()..];
                if let Some(end) = value.find('"') {
                    return Some(unescape(&value[..end])).filter(|v| !v.is_empty());
                }
                search = value;
            }
            return None;
        }
        rest = after;
    }
    None
}

/// The text of the first `<tag>...</tag>`.
fn element_text(xml: &str, tag: &str) -> Option<String> {
    let start = xml.find(&format!("<{tag}>"))? + tag.len() + 2;
    let end = xml[start..].find(&format!("</{tag}>"))?;
    Some(unescape(xml[start..start + end].trim())).filter(|v| !v.is_empty())
}

fn unescape(text: &str) -> String {
    text.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// A game folder as MicrosoftGame.config describes it.
pub fn parse_config(folder: &Path, xml: &str) -> Scanned {
    let shell = |attr| attribute(xml, "ShellVisuals", attr);
    let exe = attribute(xml, "Executable", "Name");
    let title = shell("DefaultDisplayName")
        .or_else(|| attribute(xml, "Executable", "OverrideDisplayName"))
        .unwrap_or_else(|| folder_title(folder));
    Scanned {
        folder: folder.to_path_buf(),
        title,
        publisher: shell("PublisherDisplayName"),
        version: attribute(xml, "Identity", "Version"),
        title_id: element_text(xml, "TitleId"),
        exe,
        logo: shell("Square480x480Logo").or_else(|| shell("Square150x150Logo")),
        splash: shell("SplashScreenImage"),
        background: shell("BackgroundColor"),
    }
}

fn folder_title(folder: &Path) -> String {
    folder
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| folder.display().to_string())
}

/// MicrosoftGame.config in `folder`, whatever its case.
fn config_in(folder: &Path) -> Option<PathBuf> {
    fs::read_dir(folder)
        .ok()?
        .flatten()
        .find(|entry| entry.file_name().to_string_lossy().to_lowercase() == CONFIG)
        .map(|entry| entry.path())
}

/// `folder` as a game, when it holds a MicrosoftGame.config or the title MetalVI plays.
pub fn game_at(folder: &Path) -> Option<Scanned> {
    if let Some(config) = config_in(folder) {
        let xml = fs::read_to_string(config).unwrap_or_default();
        return Some(parse_config(folder, &xml));
    }
    folder
        .join(crate::runtime::GAME_EXE)
        .is_file()
        .then(|| Scanned {
            folder: folder.to_path_buf(),
            title: folder_title(folder),
            exe: Some(crate::runtime::GAME_EXE.into()),
            ..Scanned::default()
        })
}

/// The games in `folders`: each folder that is a game itself, else each of its subfolders
/// that is one. Hidden folders are skipped.
pub fn scan(folders: &[PathBuf]) -> Vec<Scanned> {
    let mut found = Vec::new();
    for folder in folders {
        if let Some(game) = game_at(folder) {
            found.push(game);
            continue;
        }
        let mut children: Vec<PathBuf> = fs::read_dir(folder)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|entry| !entry.file_name().to_string_lossy().starts_with('.'))
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect();
        children.sort();
        found.extend(children.iter().filter_map(|child| game_at(child)));
    }
    found
}

/// The bytes under `path`, as `du` counts them.
pub fn disk_usage(path: &Path) -> Option<u64> {
    if !path.exists() {
        return None;
    }
    let output = Command::new("/usr/bin/du")
        .arg("-sk")
        .arg(path)
        .output()
        .ok()?;
    let kib: u64 = String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some(kib.saturating_mul(1024))
}

/// The last `lines` lines of a log, read from its last 16 KiB.
pub fn tail(path: &Path, lines: usize) -> Vec<String> {
    let Ok(mut file) = fs::File::open(path) else {
        return Vec::new();
    };
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let _ = file.seek(SeekFrom::Start(len.saturating_sub(16 << 10)));
    let mut bytes = Vec::new();
    let _ = file.read_to_end(&mut bytes);
    let text = String::from_utf8_lossy(&bytes);
    let clean: Vec<String> = text
        .lines()
        .map(strip_ansi)
        .filter(|line| !line.trim().is_empty())
        .collect();
    clean[clean.len().saturating_sub(lines)..].to_vec()
}

fn strip_ansi(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            if chars.peek() == Some(&'[') {
                chars.next();
                for c in chars.by_ref() {
                    if c.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
            continue;
        }
        if c == '\r' {
            continue;
        }
        out.push(c);
    }
    out
}

pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn modified(meta: &fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs())
}

/// One save slot: a file or folder in a title's `saves`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Slot {
    pub name: String,
    pub bytes: u64,
    pub modified: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Backup {
    pub dir: PathBuf,
    pub made: u64,
    pub bytes: u64,
}

/// A title's saves in the Play worker's `data`, and the backups the launcher made of them.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SaveSet {
    pub title_id: String,
    pub dir: PathBuf,
    pub slots: Vec<Slot>,
    pub backups: Vec<Backup>,
}

fn tree_bytes(path: &Path) -> (u64, u64) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return (0, 0);
    };
    if !meta.is_dir() {
        return (meta.len(), modified(&meta));
    }
    let mut total = (0, modified(&meta));
    for entry in fs::read_dir(path).into_iter().flatten().flatten() {
        let (bytes, when) = tree_bytes(&entry.path());
        total = (total.0 + bytes, total.1.max(when));
    }
    total
}

/// Whether `id` may name a folder under the worker's `data` and the backups: a Title ID
/// is ASCII letters, digits, `_` and `-`, so it can never climb out of either root.
pub fn valid_title_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn checked_title_id(id: &str) -> io::Result<&str> {
    if valid_title_id(id) {
        Ok(id)
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{id:?} is not a Title ID."),
        ))
    }
}

/// Whether `path` is a real folder: `Ok(false)` when nothing is there, an error when
/// something else is, a symbolic link included (it is never followed).
fn real_dir(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_dir() => Ok(true),
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is not a real folder.", path.display()),
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

/// `path` as a real folder, made when absent, with every folder from `top` down to it real
/// folders too. `top` itself is made through whatever leads to it: the runtime's own
/// `workers -> workers.noindex` link sits above `data`, and only `top` and below must
/// never be links.
fn ensure_real_dir(top: &Path, path: &Path) -> io::Result<()> {
    if real_dir(path)? {
        return Ok(());
    }
    if path == top {
        fs::create_dir_all(path)?;
        return match real_dir(path)? {
            true => Ok(()),
            false => Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("{} could not be made.", path.display()),
            )),
        };
    }
    match path.parent() {
        Some(parent) if path.starts_with(top) => ensure_real_dir(top, parent)?,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{} is not inside {}.", path.display(), top.display()),
            ));
        }
    }
    match fs::create_dir(path) {
        Err(error) if error.kind() != io::ErrorKind::AlreadyExists => return Err(error),
        _ => {}
    }
    real_dir(path)?;
    Ok(())
}

/// `<data>/<title id>/saves`, refused when any of the three is a link or not a folder.
/// `Ok(None)` when the saves folder (or its title folder) does not exist.
pub fn live_saves(data: &Path, title_id: &str) -> io::Result<Option<PathBuf>> {
    let title = data.join(checked_title_id(title_id)?);
    let saves = title.join("saves");
    Ok((real_dir(data)? && real_dir(&title)? && real_dir(&saves)?).then_some(saves))
}

/// `<backups>/<title id>`, refused when it or the root is a link.
fn backup_root(backups: &Path, title_id: &str) -> io::Result<PathBuf> {
    let root = backups.join(checked_title_id(title_id)?);
    real_dir(backups)?;
    real_dir(&root)?;
    Ok(root)
}

/// Copies the real folder `from` into a new `to`: folders and regular files only. A link
/// anywhere in the tree fails the copy, so a save can never pull in what it points at.
fn copy_saves_tree(from: &Path, to: &Path) -> io::Result<()> {
    fs::create_dir(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        let kind = entry.file_type()?;
        if kind.is_dir() {
            copy_saves_tree(&entry.path(), &target)?;
        } else if kind.is_file() {
            fs::copy(entry.path(), &target)?;
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{} is a link or special file; saves hold files and folders only.",
                    entry.path().display()
                ),
            ));
        }
    }
    Ok(())
}

/// The backups of one title, newest first: its real `<unix time>` folders. Staging
/// folders (`.tmp-*`) and anything else are skipped.
fn list_backups(root: &Path) -> Vec<Backup> {
    let mut made: Vec<Backup> = fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .filter_map(|entry| {
            let name = entry.file_name();
            let name = name.to_str()?;
            if name.is_empty() || !name.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            Some(Backup {
                dir: entry.path(),
                made: name.parse().ok()?,
                bytes: tree_bytes(&entry.path()).0,
            })
        })
        .collect();
    made.sort_by_key(|backup| std::cmp::Reverse(backup.made));
    made
}

/// The real folders in `dir` whose names are Title IDs.
fn title_dirs(dir: &Path) -> Vec<String> {
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|name| valid_title_id(name))
        .collect()
}

/// The save sets under `data` (`<title id>/saves`), newest slot first, and their backups
/// under `backups/<title id>/<unix time>`. Links are never followed: a title, saves or
/// backup folder that is a link is left out.
pub fn saves(data: &Path, backups: &Path) -> Vec<SaveSet> {
    let mut titles: Vec<String> = if real_dir(data).unwrap_or(false) {
        title_dirs(data)
            .into_iter()
            .filter(|id| live_saves(data, id).is_ok_and(|saves| saves.is_some()))
            .collect()
    } else {
        Vec::new()
    };
    if real_dir(backups).unwrap_or(false) {
        for name in title_dirs(backups) {
            if !titles.contains(&name) {
                titles.push(name);
            }
        }
    }
    titles.sort();
    titles
        .into_iter()
        .map(|title_id| {
            let dir = data.join(&title_id).join("saves");
            let live = live_saves(data, &title_id).ok().flatten();
            let mut slots: Vec<Slot> = live
                .iter()
                .flat_map(|dir| fs::read_dir(dir).into_iter().flatten().flatten())
                .map(|entry| {
                    let (bytes, modified) = tree_bytes(&entry.path());
                    Slot {
                        name: entry.file_name().to_string_lossy().into_owned(),
                        bytes,
                        modified,
                    }
                })
                .collect();
            slots.sort_by(|a, b| b.modified.cmp(&a.modified).then(a.name.cmp(&b.name)));
            let made = backup_root(backups, &title_id)
                .map(|root| list_backups(&root))
                .unwrap_or_default();
            SaveSet {
                title_id,
                dir,
                slots,
                backups: made,
            }
        })
        .collect()
}

/// `rename(2)` that fails instead of replacing an existing `to`.
fn rename_exclusive(from: &Path, to: &Path) -> io::Result<()> {
    match rename_flags(from, to, libc::RENAME_EXCL) {
        Err(error) if matches!(error.raw_os_error(), Some(libc::ENOTSUP | libc::EINVAL)) => {
            // a volume without RENAME_EXCL: check, then rename
            if fs::symlink_metadata(to).is_ok() {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!("{} already exists.", to.display()),
                ));
            }
            fs::rename(from, to)
        }
        other => other,
    }
}

fn rename_flags(from: &Path, to: &Path, flags: libc::c_uint) -> io::Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let c = |path: &Path| {
        CString::new(path.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path holds a NUL byte"))
    };
    let (from, to) = (c(from)?, c(to)?);
    // SAFETY: both are NUL-terminated paths that live across the call.
    if unsafe { libc::renamex_np(from.as_ptr(), to.as_ptr(), flags) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Copies the live saves of `title_id` to a new `backups/<title id>/<now>` (a later second
/// if that one exists). The copy is made in a hidden `.tmp-*` folder and renamed into
/// place only once it is whole, so a failed copy never shows up as a backup.
pub fn back_up(data: &Path, backups: &Path, title_id: &str, now: u64) -> io::Result<PathBuf> {
    let Some(saves) = live_saves(data, title_id)? else {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "No saves at {}",
                data.join(title_id).join("saves").display()
            ),
        ));
    };
    let root = backup_root(backups, title_id)?;
    ensure_real_dir(backups, &root)?;
    let staging = root.join(format!(".tmp-{now}-{}", std::process::id()));
    if real_dir(&staging)? {
        fs::remove_dir_all(&staging)?;
    }
    if let Err(error) = copy_saves_tree(&saves, &staging) {
        let _ = fs::remove_dir_all(&staging);
        return Err(error);
    }
    let mut stamp = now;
    loop {
        let target = root.join(stamp.to_string());
        match rename_exclusive(&staging, &target) {
            Ok(()) => return Ok(target),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => stamp += 1,
            Err(error) => {
                let _ = fs::remove_dir_all(&staging);
                return Err(error);
            }
        }
    }
}

/// Puts `staged` in place of `live` without a moment in which neither exists: an atomic
/// swap when `live` exists (APFS and HFS+), then the old saves, now at `staged`, are
/// removed. Where the volume cannot swap, `live` is moved aside first and moved back if
/// `staged` cannot follow it.
fn commit_restore(staged: &Path, live: &Path, now: u64) -> io::Result<()> {
    if !real_dir(live)? {
        return rename_exclusive(staged, live);
    }
    match rename_flags(staged, live, libc::RENAME_SWAP) {
        Ok(()) => {
            let _ = fs::remove_dir_all(staged);
            Ok(())
        }
        Err(error)
            if matches!(
                error.raw_os_error(),
                Some(libc::ENOTSUP | libc::EINVAL | libc::EXDEV)
            ) =>
        {
            commit_by_moves(staged, live, now)
        }
        Err(error) => Err(error),
    }
}

/// The recoverable fallback of [`commit_restore`]: `live` to `live.old.<now>`, `staged`
/// to `live`, and `live` back from `live.old.<now>` if the second move fails.
fn commit_by_moves(staged: &Path, live: &Path, now: u64) -> io::Result<()> {
    let mut aside = live.as_os_str().to_os_string();
    aside.push(format!(".old.{now}.{}", std::process::id()));
    let aside = PathBuf::from(aside);
    rename_exclusive(live, &aside)?;
    if let Err(error) = rename_exclusive(staged, live) {
        return match fs::rename(&aside, live) {
            Ok(()) => Err(error),
            Err(back) => Err(io::Error::other(format!(
                "{error}; the old saves stay at {} ({back})",
                aside.display()
            ))),
        };
    }
    let _ = fs::remove_dir_all(&aside);
    Ok(())
}

/// Puts `backup` (a `backups/<title id>/<unix time>` folder) back as the title's saves,
/// after backing up what is there now. The backup of the current saves, if there were any.
/// The live saves stay untouched until the copy of the backup is whole.
pub fn restore(
    backup: &Path,
    data: &Path,
    backups: &Path,
    title_id: &str,
    now: u64,
) -> io::Result<Option<PathBuf>> {
    let root = backup_root(backups, title_id)?;
    let is_backup = backup.parent() == Some(root.as_path())
        && backup
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| !name.is_empty() && name.bytes().all(|b| b.is_ascii_digit()));
    if !is_backup {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is not a backup of {title_id}.", backup.display()),
        ));
    }
    if !real_dir(&root)? || !real_dir(backup)? {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "The backup is gone.",
        ));
    }
    let kept = match live_saves(data, title_id)? {
        Some(_) => Some(back_up(data, backups, title_id, now)?),
        None => None,
    };
    let title = data.join(title_id);
    ensure_real_dir(data, &title)?;
    let live = title.join("saves");
    let staged = tempfile::Builder::new()
        .prefix(".restore.")
        .tempdir_in(&title)?;
    let copy = staged.path().join("saves");
    copy_saves_tree(backup, &copy)?;
    commit_restore(&copy, &live, now)?;
    Ok(kept)
}

/// What macOS says this Mac is.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Host {
    pub chip: String,
    pub memory: u64,
    pub macos: String,
    pub cores: String,
    pub apple9: bool,
}

fn sysctl(name: &str) -> Option<String> {
    let output = Command::new("/usr/sbin/sysctl")
        .args(["-n", name])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    (output.status.success() && !text.is_empty()).then_some(text)
}

impl Host {
    pub fn detect() -> Self {
        let macos = Command::new("/usr/bin/sw_vers")
            .arg("-productVersion")
            .output()
            .ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
            .unwrap_or_default();
        let cores = match (
            sysctl("hw.perflevel0.physicalcpu"),
            sysctl("hw.perflevel1.physicalcpu"),
        ) {
            (Some(p), Some(e)) => format!("{p} performance + {e} efficiency cores"),
            _ => sysctl("hw.ncpu")
                .map(|n| format!("{n} cores"))
                .unwrap_or_default(),
        };
        Self {
            chip: sysctl("machdep.cpu.brand_string").unwrap_or_else(|| "Apple silicon".into()),
            memory: sysctl("hw.memsize")
                .and_then(|m| m.parse().ok())
                .unwrap_or(0),
            macos,
            cores,
            apple9: crate::runtime::host_apple9(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG_XML: &str = r##"<?xml version="1.0"?>
<Game configVersion="1">
  <Identity Name="Studio.Game" Publisher="CN=1" Version="1.0.2.1" />
  <TitleId>7952987A</TitleId>
  <ExecutableList>
    <Executable Name="game_scarlett_master.exe" Id="G" OverrideDisplayName="Other Name" />
  </ExecutableList>
  <ShellVisuals DefaultDisplayName="Tom &amp; Jerry" PublisherDisplayName="Harbor Studio"
    Square150x150Logo="logo150.png" Square480x480Logo="logo480.png"
    BackgroundColor="#000000" SplashScreenImage="splash.png" />
</Game>"##;

    #[test]
    fn microsoft_game_config_names_the_game_and_its_art() {
        let game = parse_config(Path::new("/g/x"), CONFIG_XML);
        assert_eq!(game.title, "Tom & Jerry");
        assert_eq!(game.publisher.as_deref(), Some("Harbor Studio"));
        assert_eq!(game.version.as_deref(), Some("1.0.2.1"));
        assert_eq!(game.title_id.as_deref(), Some("7952987A"));
        assert_eq!(game.exe.as_deref(), Some("game_scarlett_master.exe"));
        assert_eq!(game.logo.as_deref(), Some("logo480.png"));
        assert_eq!(game.splash.as_deref(), Some("splash.png"));
        assert_eq!(game.background.as_deref(), Some("#000000"));
        // a config without ShellVisuals falls back to the executable, then the folder
        let bare = parse_config(Path::new("/g/Folder"), "<Identity Version=\"2\"/>");
        assert_eq!(bare.title, "Folder");
        let exe_only = parse_config(
            Path::new("/g/F"),
            "<Executable Name=\"a.exe\" OverrideDisplayName=\"Named\"/>",
        );
        assert_eq!(exe_only.title, "Named");
        assert_eq!(
            attribute("<IdentityX Version=\"1\"/>", "Identity", "Version"),
            None
        );
    }

    #[test]
    fn a_scan_takes_game_folders_and_their_game_subfolders() {
        let root = tempfile::tempdir().unwrap();
        let a = root.path().join("A");
        let b = root.path().join("B");
        let hidden = root.path().join(".hidden");
        let empty = root.path().join("empty");
        for dir in [&a, &b, &hidden, &empty] {
            fs::create_dir(dir).unwrap();
        }
        fs::write(a.join("MicrosoftGame.Config"), CONFIG_XML).unwrap();
        fs::write(b.join(crate::runtime::GAME_EXE), b"").unwrap();
        fs::write(hidden.join(crate::runtime::GAME_EXE), b"").unwrap();
        let found = scan(&[root.path().to_path_buf()]);
        let titles: Vec<_> = found.iter().map(|g| g.title.as_str()).collect();
        assert_eq!(titles, ["Tom & Jerry", "B"]);
        assert_eq!(found[1].exe.as_deref(), Some(crate::runtime::GAME_EXE));
        // a folder that is itself a game is taken as one
        assert_eq!(scan(std::slice::from_ref(&a)).len(), 1);
        assert!(scan(&[root.path().join("missing")]).is_empty());
    }

    #[test]
    fn tails_strip_escapes_and_keep_the_last_lines() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("runner.log");
        fs::write(&log, "one\n\u{1b}[32mtwo\u{1b}[0m\r\n\nthree\n").unwrap();
        assert_eq!(tail(&log, 2), ["two", "three"]);
        assert_eq!(tail(&log, 10).len(), 3);
        assert!(tail(&dir.path().join("none"), 3).is_empty());
    }

    fn sample_saves(root: &Path) -> (PathBuf, PathBuf, PathBuf) {
        let data = root.join("data");
        let backups = root.join("backups");
        let saves = data.join("7952987A/saves");
        fs::create_dir_all(saves.join("slot1")).unwrap();
        fs::write(saves.join("slot1/data.bin"), b"first").unwrap();
        fs::write(saves.join("profile.bin"), b"p").unwrap();
        (data, backups, saves)
    }

    #[test]
    fn saves_back_up_and_restore_without_losing_the_current_slots() {
        let root = tempfile::tempdir().unwrap();
        let (data, backups, saves) = sample_saves(root.path());
        let sets = super::saves(&data, &backups);
        assert_eq!(sets.len(), 1);
        assert_eq!(sets[0].slots.len(), 2);
        assert_eq!(sets[0].slots.iter().map(|s| s.bytes).sum::<u64>(), 6);

        let first = back_up(&data, &backups, "7952987A", 100).unwrap();
        assert!(first.ends_with("7952987A/100"));
        // the same second gets the next stamp
        assert!(
            back_up(&data, &backups, "7952987A", 100)
                .unwrap()
                .ends_with("101")
        );
        fs::write(saves.join("slot1/data.bin"), b"second").unwrap();

        let kept = restore(&first, &data, &backups, "7952987A", 200)
            .unwrap()
            .unwrap();
        assert_eq!(fs::read(saves.join("slot1/data.bin")).unwrap(), b"first");
        assert_eq!(fs::read(kept.join("slot1/data.bin")).unwrap(), b"second");
        let sets = super::saves(&data, &backups);
        assert_eq!(
            sets[0].backups.iter().map(|b| b.made).collect::<Vec<_>>(),
            [200, 101, 100]
        );
        // nothing staged is left next to the saves
        let left: Vec<_> = fs::read_dir(data.join("7952987A"))
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(left, ["saves"]);
        assert!(back_up(&root.path().join("none"), &backups, "7952987A", 1).is_err());
        // a backup with no live saves restores into a new saves folder
        fs::remove_dir_all(&saves).unwrap();
        assert_eq!(
            restore(&first, &data, &backups, "7952987A", 300).unwrap(),
            None
        );
        assert_eq!(fs::read(saves.join("profile.bin")).unwrap(), b"p");
    }

    #[test]
    fn only_a_title_id_names_save_folders_never_a_display_name() {
        let root = tempfile::tempdir().unwrap();
        let (data, backups, _) = sample_saves(root.path());
        for bad in ["../Evil Name", "", "..", "a/b", "a\\b", "Evil Name", "x.y"] {
            assert!(!valid_title_id(bad), "{bad:?}");
            assert!(back_up(&data, &backups, bad, 1).is_err(), "{bad:?}");
            assert!(live_saves(&data, bad).is_err(), "{bad:?}");
        }
        assert!(valid_title_id("7952987A") && valid_title_id("T_1-x"));
        let made = back_up(&data, &backups, "7952987A", 5).unwrap();
        let display_name = "../Evil Name";
        assert!(restore(&made, &data, &backups, display_name, 6).is_err());
        assert!(!root.path().join("Evil Name").exists());
        assert!(!backups.join("../Evil Name").exists());
        // the backup must be one of the title's own
        let other = backups.join("OTHER/7");
        fs::create_dir_all(&other).unwrap();
        assert!(restore(&other, &data, &backups, "7952987A", 6).is_err());
        assert!(restore(&made, &data, &backups, "7952987A", 6).is_ok());
    }

    #[test]
    fn linked_title_or_saves_folders_are_neither_listed_nor_restored_into() {
        let root = tempfile::tempdir().unwrap();
        let (data, backups, _) = sample_saves(root.path());
        let made = back_up(&data, &backups, "7952987A", 10).unwrap();
        // a title folder that is a link to someone else's folder
        let elsewhere = root.path().join("elsewhere");
        fs::create_dir_all(elsewhere.join("saves/slot")).unwrap();
        std::os::unix::fs::symlink(&elsewhere, data.join("LINKED")).unwrap();
        fs::create_dir_all(backups.join("LINKED/20")).unwrap();
        let sets = super::saves(&data, &backups);
        let linked = sets.iter().find(|s| s.title_id == "LINKED").unwrap();
        assert!(linked.slots.is_empty(), "{linked:?}");
        assert!(live_saves(&data, "LINKED").is_err());
        assert!(back_up(&data, &backups, "LINKED", 30).is_err());
        assert!(restore(&backups.join("LINKED/20"), &data, &backups, "LINKED", 31).is_err());
        assert!(elsewhere.join("saves/slot").is_dir());
        assert!(!elsewhere.join("saves/20").exists());
        // a saves folder that is a link
        let title = data.join("LINKSAVES");
        fs::create_dir_all(&title).unwrap();
        std::os::unix::fs::symlink(elsewhere.join("saves"), title.join("saves")).unwrap();
        assert!(live_saves(&data, "LINKSAVES").is_err());
        assert!(
            super::saves(&data, &backups)
                .iter()
                .all(|s| s.title_id != "LINKSAVES")
        );
        // a link inside the saves is refused, not copied
        std::os::unix::fs::symlink("/etc/hosts", data.join("7952987A/saves/hosts")).unwrap();
        assert!(back_up(&data, &backups, "7952987A", 40).is_err());
        // a linked backup root is refused
        let other_backups = root.path().join("backups-link");
        std::os::unix::fs::symlink(&backups, &other_backups).unwrap();
        assert!(restore(&made, &data, &other_backups, "7952987A", 50).is_err());
    }

    #[test]
    fn staged_and_partial_backups_are_not_offered() {
        let root = tempfile::tempdir().unwrap();
        let (data, backups, saves) = sample_saves(root.path());
        fs::create_dir_all(backups.join("7952987A/.tmp-99-1")).unwrap();
        fs::create_dir_all(backups.join("7952987A/notes")).unwrap();
        fs::write(backups.join("7952987A/77"), b"a file, not a backup").unwrap();
        // a copy that fails leaves no staging folder and no backup
        std::os::unix::fs::symlink("/etc/hosts", saves.join("hosts")).unwrap();
        assert!(back_up(&data, &backups, "7952987A", 120).is_err());
        let names: Vec<_> = fs::read_dir(backups.join("7952987A"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.starts_with(".tmp-1"))
            .collect();
        assert!(names.is_empty(), "{names:?}");
        assert!(!backups.join("7952987A/120").exists());
        let sets = super::saves(&data, &backups);
        assert!(sets[0].backups.is_empty(), "{:?}", sets[0].backups);
    }

    #[test]
    fn a_failed_restore_leaves_the_live_saves_in_place() {
        let root = tempfile::tempdir().unwrap();
        let (data, backups, saves) = sample_saves(root.path());
        let made = back_up(&data, &backups, "7952987A", 10).unwrap();
        // a backup whose copy fails part way
        std::os::unix::fs::symlink("/etc/hosts", made.join("hosts")).unwrap();
        fs::write(saves.join("slot1/data.bin"), b"live").unwrap();
        assert!(restore(&made, &data, &backups, "7952987A", 20).is_err());
        assert_eq!(fs::read(saves.join("slot1/data.bin")).unwrap(), b"live");

        // the swap puts the new saves in and the old ones out
        let staged = data.join("7952987A/staged");
        fs::create_dir(&staged).unwrap();
        fs::write(staged.join("new.bin"), b"new").unwrap();
        commit_restore(&staged, &saves, 30).unwrap();
        assert_eq!(fs::read(saves.join("new.bin")).unwrap(), b"new");
        assert!(!staged.exists());

        // the move fallback puts the live saves back when the second move fails
        let missing = data.join("7952987A/missing");
        assert!(commit_by_moves(&missing, &saves, 40).is_err());
        assert_eq!(fs::read(saves.join("new.bin")).unwrap(), b"new");
        let staged = data.join("7952987A/staged2");
        fs::create_dir(&staged).unwrap();
        fs::write(staged.join("two.bin"), b"2").unwrap();
        commit_by_moves(&staged, &saves, 50).unwrap();
        assert_eq!(fs::read(saves.join("two.bin")).unwrap(), b"2");
        let left: Vec<_> = fs::read_dir(data.join("7952987A"))
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(left, ["saves"]);
    }

    /// The runtime links `workers` to `workers.noindex`: a Restore made before the first
    /// Play, with `workers/launcher/data` not there yet, makes `data` through that link
    /// and still refuses a link from `data` down.
    #[test]
    fn a_restore_makes_data_under_the_runtime_workers_link() {
        let root = tempfile::tempdir().unwrap();
        let (data, backups, _) = sample_saves(root.path());
        let made = back_up(&data, &backups, "7952987A", 10).unwrap();
        let runtime = root.path().join("runtime");
        fs::create_dir_all(runtime.join("workers.noindex")).unwrap();
        std::os::unix::fs::symlink("workers.noindex", runtime.join("workers")).unwrap();
        let linked = runtime.join("workers/launcher/data");
        assert_eq!(
            restore(&made, &linked, &backups, "7952987A", 20).unwrap(),
            None
        );
        let restored = runtime.join("workers.noindex/launcher/data/7952987A/saves");
        assert_eq!(fs::read(restored.join("slot1/data.bin")).unwrap(), b"first");

        // a link from `data` down is still refused
        let other = root.path().join("elsewhere");
        fs::create_dir(&other).unwrap();
        let data2 = runtime.join("workers/launcher/data2");
        fs::create_dir(&data2).unwrap();
        std::os::unix::fs::symlink(&other, data2.join("7952987A")).unwrap();
        assert!(restore(&made, &data2, &backups, "7952987A", 30).is_err());
        assert!(fs::read_dir(&other).unwrap().next().is_none());
        assert!(ensure_real_dir(&data, &root.path().join("outside/x")).is_err());
        assert!(!root.path().join("outside").exists());
    }
}
