//! Where derived data may be written (docs/asset-policy.md, rule #1, the
//! runtime half): outside every VIctory source tree.

use std::path::Path;
#[cfg(not(windows))]
use std::path::PathBuf;

#[cfg(windows)]
pub(crate) fn ensure_outside_repo(path: &Path) -> Result<(), String> {
    victory_core::ensure_outside_repo(path).map_err(|e| e.to_string())
}

#[cfg(not(windows))]
pub(crate) fn ensure_outside_repo(path: &Path) -> Result<(), String> {
    const ROOT_MARKER: &str = ".victory-root";
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("cannot resolve {}: {e}", path.display()))?
            .join(path)
    };
    let mut existing = absolute.as_path();
    let mut rest = Vec::new();
    let resolved = loop {
        match std::fs::canonicalize(existing) {
            Ok(mut canon) => {
                for comp in rest.iter().rev() {
                    canon.push(comp);
                }
                let mut norm = PathBuf::new();
                for c in canon.components() {
                    match c {
                        std::path::Component::CurDir => {}
                        std::path::Component::ParentDir => {
                            norm.pop();
                        }
                        other => norm.push(other),
                    }
                }
                break norm;
            }
            Err(e) => match (existing.parent(), existing.file_name()) {
                (Some(parent), Some(name)) => {
                    rest.push(name.to_os_string());
                    existing = parent;
                }
                (Some(parent), None) if existing.ends_with("..") => {
                    rest.push(std::ffi::OsString::from(".."));
                    existing = parent;
                }
                _ => return Err(format!("cannot resolve {}: {e}", path.display())),
            },
        }
    };
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    if let Ok(root) = std::fs::canonicalize(workspace_root)
        && root.join(ROOT_MARKER).is_file()
        && resolved.starts_with(&root)
    {
        return Err(format!(
            "refusing to use {} for game-derived data: inside repo {}",
            path.display(),
            root.display()
        ));
    }
    for ancestor in resolved.ancestors() {
        if ancestor.join(ROOT_MARKER).is_file() {
            return Err(format!(
                "refusing to use {} for game-derived data: inside repo {}",
                path.display(),
                ancestor.display()
            ));
        }
    }
    Ok(())
}

/// A capture output path: absolute (so it never depends on the working
/// directory, which may be a checkout) and outside the repository.
pub(crate) fn ensure_capture_out(path: &Path, what: &str) -> Result<(), String> {
    if !path.is_absolute() {
        return Err(format!(
            "{what} must be an absolute path outside the VIctory source tree, got relative '{}' \
             (see docs/asset-policy.md)",
            path.display()
        ));
    }
    ensure_outside_repo(path).map_err(|e| format!("{what}: {e}"))
}
