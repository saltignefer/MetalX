//! Golden text for printed output: `golden/<name>` under the crate, compared byte for byte.
//!
//! Golden files hold only what our printer writes for synthetic modules our tests build
//! (`docs/asset-policy.md`). A missing golden fails its test; `VICTORY_SHADER_BLESS=1`
//! (re)writes every golden a run reaches instead of comparing.

use std::fmt::Write as _;
use std::path::PathBuf;

/// The switch that writes goldens instead of comparing them.
pub(crate) const BLESS: &str = "VICTORY_SHADER_BLESS";

/// Labelled sections of one golden: `// == <label> ==` lines, each followed by its text.
#[derive(Default)]
pub(crate) struct Golden(String);

impl Golden {
    pub(crate) fn section(&mut self, label: &str, text: &str) -> &mut Self {
        let _ = writeln!(self.0, "// == {label} ==");
        self.0.push_str(text);
        if !text.ends_with('\n') {
            self.0.push('\n');
        }
        self
    }

    /// Compares the sections with `golden/<name>` ([`assert_golden`]).
    #[track_caller]
    pub(crate) fn check(&self, name: &str) {
        assert_golden(name, &self.0);
    }
}

/// `actual` is the text of `golden/<name>`; under [`BLESS`]`=1` it becomes it.
#[track_caller]
pub(crate) fn assert_golden(name: &str, actual: &str) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("golden").join(name);
    if std::env::var_os(BLESS).is_some_and(|v| v == "1") {
        std::fs::create_dir_all(path.parent().expect("a directory")).expect("golden directory");
        std::fs::write(&path, actual).unwrap_or_else(|e| panic!("writing {}: {e}", path.display()));
        return;
    }
    let want = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!("golden {} is missing ({e}); run with {BLESS}=1 to write it", path.display())
    });
    if want == actual {
        return;
    }
    let (mut w, mut a) = (want.lines(), actual.lines());
    let mut line = 1;
    loop {
        match (w.next(), a.next()) {
            (Some(x), Some(y)) if x == y => line += 1,
            (x, y) => panic!(
                "{} differs at line {line}:\n  golden: {}\n  actual: {}\n\
                 (golden {} bytes, actual {} bytes; {BLESS}=1 rewrites it)",
                path.display(),
                x.unwrap_or("<end>"),
                y.unwrap_or("<end>"),
                want.len(),
                actual.len()
            ),
        }
    }
}
