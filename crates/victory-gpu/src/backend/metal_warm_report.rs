use std::collections::HashSet;
use std::fmt::{self, Display};
use std::io::BufRead;
use std::sync::Mutex;

// TSV: kind, requested key, attempt key, stage, reason, archive record,
// primary shader, fragment shader, and escaped error text.
const RECORD: &str = "warm-refusal-v1";
pub(super) const LIMIT_MARKER: &str = "warm-refusal-limit-v1";
#[cfg(windows)]
pub(super) const RECORD_LIMIT: usize = 1024;
const DETAIL_LIMIT: usize = 1024;

pub(super) struct BuildError {
    stage: &'static str,
    reason: &'static str,
    pub(super) detail: String,
}

impl BuildError {
    pub(super) fn new(stage: &'static str, reason: &'static str, detail: impl Display) -> Self {
        Self {
            stage,
            reason,
            detail: detail.to_string(),
        }
    }
}

impl AsRef<str> for BuildError {
    fn as_ref(&self) -> &str {
        &self.detail
    }
}

pub(super) struct Refusal<'a> {
    pub(super) kind: &'static str,
    pub(super) key: blake3::Hash,
    pub(super) attempt: blake3::Hash,
    pub(super) source: Option<u64>,
    pub(super) shaders: Option<(&'a str, &'a str)>,
    pub(super) error: &'a BuildError,
}

impl Display for Refusal<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            kind,
            key,
            attempt,
            source,
            shaders,
            error,
        } = self;
        let (primary, pixel) = shaders.unwrap_or(("-", "-"));
        let source = source.map_or_else(|| "-".to_owned(), |key| format!("{key:016x}"));
        write!(
            f,
            "{RECORD}\t{kind}\t{key}\t{attempt}\t{}\t{}\t{source}\t{primary}\t{pixel}\t",
            error.stage, error.reason
        )?;
        for ch in error.detail.chars().take(DETAIL_LIMIT) {
            if ch.is_control() || ch == '\\' {
                write!(f, "{}", ch.escape_default())?;
            } else {
                write!(f, "{ch}")?;
            }
        }
        Ok(())
    }
}

/// Selects warm jobs by their original key, including a rectangle job whose
/// final error came from the triangle fallback.
pub(super) struct Replay {
    keys: Mutex<HashSet<blake3::Hash>>,
    graphics_records: HashSet<u64>,
}

impl Replay {
    #[cfg(windows)]
    pub(super) fn read(path: &std::path::Path, pipelines: bool) -> Result<Self, String> {
        let file =
            std::fs::File::open(path).map_err(|e| format!("opening {}: {e}", path.display()))?;
        Self::parse(std::io::BufReader::new(file), pipelines)
            .map_err(|e| format!("reading {}: {e}", path.display()))
    }

    fn parse(input: impl BufRead, pipelines: bool) -> Result<Self, String> {
        let mut keys = HashSet::new();
        let mut graphics_records = HashSet::new();
        for line in input.lines() {
            let line = line.map_err(|e| e.to_string())?;
            let mut fields = line.split('\t');
            match fields.next() {
                Some(LIMIT_MARKER) => return Err("incomplete warm refusal log: record limit reached".into()),
                Some(RECORD) => {}
                _ => continue,
            }
            let kind = fields.next();
            match kind {
                Some("compute" | "graphics") if !pipelines => {
                    return Err("compute and graphics replay requires pipeline compilation; remove --no-pipelines".into());
                }
                Some("compute" | "graphics" | "vertex" | "mesh" | "pixel") => {}
                _ => return Err("invalid warm refusal kind".into()),
            }
            let key = fields
                .next()
                .and_then(|s| blake3::Hash::from_hex(s).ok())
                .ok_or("invalid warm refusal key")?;
            keys.insert(key);
            if kind == Some("graphics") {
                let source = fields
                    .nth(3)
                    .and_then(|s| u64::from_str_radix(s, 16).ok())
                    .ok_or("invalid warm refusal graphics record")?;
                graphics_records.insert(source);
            }
        }
        if keys.is_empty() {
            return Err("no warm refusal records".into());
        }
        Ok(Self {
            keys: Mutex::new(keys),
            graphics_records,
        })
    }

    pub(super) fn wants_graphics_record(&self, source: u64) -> bool {
        self.graphics_records.contains(&source)
    }

    pub(super) fn take(&self, key: blake3::Hash) -> bool {
        self.keys.lock().unwrap().remove(&key)
    }

    pub(super) fn check(&self) -> Result<(), String> {
        let remaining = self.keys.lock().unwrap().len();
        if remaining == 0 {
            Ok(())
        } else {
            Err(format!("{remaining} warm refusal keys did not match a job"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_rejects_truncated_lists_and_requires_pipelines_for_pso_keys() {
        let key = blake3::hash(b"input");
        let compute = format!("{RECORD}\tcompute\t{key}\t{key}\tpipeline\tcompute_pso\t-\t-\t-\terror\n");
        assert!(Replay::parse(compute.as_bytes(), true).is_ok());
        assert!(Replay::parse(compute.as_bytes(), false).is_err());
        let pixel = format!("{RECORD}\tpixel\t{key}\t{key}\tmsc\tshader_conversion\t-\t-\t-\terror\n");
        assert!(Replay::parse(pixel.as_bytes(), false).is_ok());
        let truncated = format!("{compute}{LIMIT_MARKER}\t1024\n");
        assert!(Replay::parse(truncated.as_bytes(), true).is_err());
    }

    #[test]
    fn report_is_one_bounded_line_and_replays_requested_key() {
        let key = blake3::hash(b"rectangle");
        let attempt = blake3::hash(b"triangle");
        let error = BuildError::new("msc", "vertex", "first\trow\n".repeat(DETAIL_LIMIT));
        let refusal = Refusal {
            kind: "graphics",
            key,
            attempt,
            source: Some(25),
            shaders: Some(("abcd", "1234")),
            error: &error,
        };
        let line = refusal.to_string();
        assert_eq!(line.lines().count(), 1);
        assert!(line.len() < 2 * DETAIL_LIMIT);
        let mut fields = line.split('\t');
        assert_eq!(fields.nth(4), Some("msc"));
        assert_eq!(fields.next(), Some("vertex"));
        assert_eq!(fields.next(), Some("0000000000000019"));
        assert!(fields.nth(2).unwrap().starts_with("first\\trow\\n"));

        let log = format!("progress\n{line}\n{line}\nsummary\n");
        let replay = Replay::parse(log.as_bytes(), true).unwrap();
        assert!(replay.check().is_err());
        assert!(replay.wants_graphics_record(25));
        assert!(!replay.wants_graphics_record(26));
        assert!(!replay.take(attempt));
        assert!(replay.take(key));
        assert!(!replay.take(key));
        replay.check().unwrap();
    }
}
