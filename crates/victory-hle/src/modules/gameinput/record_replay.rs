//! Timestamped `InputSample` recording and replay (E8 Stage 4).
//!
//! Pure Rust, zero external crates. Controlled by two runtime-only switches
//! (both off/unset by default):
//! - `VICTORY_INPUT_RECORD=<path>`: records a timestamped stream of changed
//!   `InputSample`s to `<path>`.
//! - `VICTORY_INPUT_REPLAY=<path>`: reads a recorded stream from `<path>` and
//!   feeds it through `trait Source` in place of live OS input devices,
//!   respecting microsecond timestamps and releasing cleanly to neutral at
//!   end-of-stream.
//!
//! Both paths are validated with [`victory_core::ensure_outside_repo`]; paths
//! inside any VIctory repository are refused with a warning.
//!
//! Note: `InputSample::handoff` signals (`VICTORY_GAMEINPUT_HANDOFF_DIR`) are
//! intentionally excluded from recording and replay; handoff changes alone do
//! not emit trace lines.
//!
//! # File format (`victory-input v1`)
//!
//! Line-oriented UTF-8 text:
//! - First non-empty, non-comment (`#`) line must be `victory-input v1`.
//! - Each subsequent sample line has a non-decreasing relative timestamp in
//!   microseconds followed by optional space-separated tokens:
//!   `t=<u64> [pad<0..3>=<family>,<buttons_hex>,<lt>,<rt>,<lx>,<ly>,<rx>,<ry>] ...`
//!   `[fam<0..3>=<family>] [keys=<scan_hex>:<cp_hex>:<vk_hex>:<dead01>;...]`
//!   `[mouse=<buttons_hex>,<px>,<py>,<wx>,<wy>] [look=<x>,<y>]`

use std::fmt::{self, Write as _};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::active_input::InputFamily;
use super::{InputSample, KeyState, MouseState, PADS, PadState, Source, handoff};

pub(super) const FORMAT_HEADER: &str = "victory-input v1";
const MAX_TRACE_FILE_BYTES: u64 = 256 * 1024 * 1024;
const MAX_TRACE_LINE_BYTES: usize = 64 * 1024;
const MAX_KEYS_PER_LINE: usize = 256;
const RECORD_FLUSH_LINES: usize = 64;
const RECORD_FLUSH_INTERVAL_US: u64 = 250_000;

/// One timestamped input snapshot in a recorded trace.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct RecordedSample {
    pub(super) timestamp_us: u64,
    pub(super) sample: InputSample,
}

#[derive(Debug)]
pub(super) enum TraceError {
    Policy(victory_core::PolicyError),
    Io(std::io::Error),
    Parse { line: usize, message: String },
}

impl fmt::Display for TraceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Policy(err) => write!(f, "{err}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Parse { line, message } => write!(f, "parse error on line {line}: {message}"),
        }
    }
}

impl std::error::Error for TraceError {}

impl From<victory_core::PolicyError> for TraceError {
    fn from(err: victory_core::PolicyError) -> Self {
        Self::Policy(err)
    }
}

impl From<std::io::Error> for TraceError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

type Clock = Box<dyn FnMut() -> u64 + Send>;

fn monotonic_clock() -> Clock {
    let mut start: Option<Instant> = None;
    Box::new(move || {
        let origin = *start.get_or_insert_with(Instant::now);
        origin.elapsed().as_micros() as u64
    })
}

fn sanitize_f32(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

fn parse_family(raw: &str, line: usize) -> Result<InputFamily, TraceError> {
    match raw {
        "xbox" => Ok(InputFamily::Xbox),
        "playstation" => Ok(InputFamily::PlayStation),
        "keyboard" => Ok(InputFamily::KeyboardMouse),
        _ => Err(TraceError::Parse {
            line,
            message: format!("unknown input family {raw:?}"),
        }),
    }
}

fn parse_hex_u32(raw: &str, line: usize) -> Result<u32, TraceError> {
    let digits = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")).unwrap_or(raw);
    u32::from_str_radix(digits, 16).map_err(|_| TraceError::Parse {
        line,
        message: format!("invalid hex u32 {raw:?}"),
    })
}

fn parse_hex_u8(raw: &str, line: usize) -> Result<u8, TraceError> {
    let digits = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")).unwrap_or(raw);
    u8::from_str_radix(digits, 16).map_err(|_| TraceError::Parse {
        line,
        message: format!("invalid hex u8 {raw:?}"),
    })
}

fn parse_finite_f32(raw: &str, line: usize) -> Result<f32, TraceError> {
    let value: f32 = raw.parse().map_err(|_| TraceError::Parse {
        line,
        message: format!("invalid f32 {raw:?}"),
    })?;
    if !value.is_finite() {
        return Err(TraceError::Parse {
            line,
            message: format!("non-finite f32 {raw:?}"),
        });
    }
    Ok(value)
}

fn parse_i64(raw: &str, line: usize) -> Result<i64, TraceError> {
    raw.parse().map_err(|_| TraceError::Parse {
        line,
        message: format!("invalid i64 {raw:?}"),
    })
}

/// Compares the fields of two `InputSample`s that are persisted in a trace.
/// `handoff` is intentionally excluded because it is not recorded or replayed.
fn recorded_fields_eq(a: &InputSample, b: &InputSample) -> bool {
    a.pads == b.pads
        && a.pad_families == b.pad_families
        && a.keys == b.keys
        && a.mouse == b.mouse
        && a.look == b.look
}

/// Compares the discrete button/key state of two `InputSample`s so late replay
/// polls never skip a discrete press or release edge while still allowing
/// analog-only samples to catch up.
fn discrete_state_eq(a: &InputSample, b: &InputSample) -> bool {
    let pads_eq = a
        .pads
        .iter()
        .zip(b.pads.iter())
        .all(|(pa, pb)| pa.map_or(0, |p| p.buttons) == pb.map_or(0, |p| p.buttons));
    let mouse_eq = a.mouse.map_or(0, |m| m.buttons) == b.mouse.map_or(0, |m| m.buttons);
    pads_eq && mouse_eq && a.keys == b.keys
}

/// Formats one timestamped `InputSample` as a single deterministic text line.
/// `handoff` is not part of the trace format and is omitted.
pub(super) fn format_sample(timestamp_us: u64, sample: &InputSample) -> String {
    let mut out = format!("t={timestamp_us}");
    for slot in 0..PADS {
        let family = sample.pad_families[slot];
        if let Some(pad) = sample.pads[slot] {
            let _ = write!(
                out,
                " pad{slot}={},{:#x},{},{},{},{},{},{}",
                family.as_str(),
                pad.buttons,
                sanitize_f32(pad.left_trigger),
                sanitize_f32(pad.right_trigger),
                sanitize_f32(pad.left_x),
                sanitize_f32(pad.left_y),
                sanitize_f32(pad.right_x),
                sanitize_f32(pad.right_y),
            );
        } else if family != InputFamily::Xbox {
            let _ = write!(out, " fam{slot}={}", family.as_str());
        }
    }
    if !sample.keys.is_empty() {
        out.push_str(" keys=");
        for (i, key) in sample.keys.iter().enumerate() {
            if i > 0 {
                out.push(';');
            }
            let _ = write!(
                out,
                "{:#x}:{:#x}:{:#x}:{}",
                key.scan_code,
                key.code_point,
                key.virtual_key,
                u8::from(key.dead_key),
            );
        }
    }
    if let Some(mouse) = sample.mouse {
        let _ = write!(
            out,
            " mouse={:#x},{},{},{},{}",
            mouse.buttons, mouse.position_x, mouse.position_y, mouse.wheel_x, mouse.wheel_y
        );
    }
    let lx = sanitize_f32(sample.look.0);
    let ly = sanitize_f32(sample.look.1);
    if lx != 0.0 || ly != 0.0 {
        let _ = write!(out, " look={lx},{ly}");
    }
    out
}

fn parse_pad_value(raw: &str, line: usize) -> Result<(InputFamily, PadState), TraceError> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 8 {
        return Err(TraceError::Parse {
            line,
            message: format!("expected 8 pad fields, got {}", parts.len()),
        });
    }
    let family = parse_family(parts[0], line)?;
    let pad = PadState {
        buttons: parse_hex_u32(parts[1], line)?,
        left_trigger: parse_finite_f32(parts[2], line)?,
        right_trigger: parse_finite_f32(parts[3], line)?,
        left_x: parse_finite_f32(parts[4], line)?,
        left_y: parse_finite_f32(parts[5], line)?,
        right_x: parse_finite_f32(parts[6], line)?,
        right_y: parse_finite_f32(parts[7], line)?,
    };
    Ok((family, pad))
}

fn parse_keys_value(raw: &str, line: usize) -> Result<Vec<KeyState>, TraceError> {
    if raw.is_empty() {
        return Ok(Vec::new());
    }
    let mut keys = Vec::new();
    for entry in raw.split(';') {
        if keys.len() >= MAX_KEYS_PER_LINE {
            return Err(TraceError::Parse {
                line,
                message: format!("keys count exceeds maximum of {MAX_KEYS_PER_LINE}"),
            });
        }
        let parts: Vec<&str> = entry.split(':').collect();
        if parts.len() != 4 {
            return Err(TraceError::Parse {
                line,
                message: format!("expected 4 key fields, got {}", parts.len()),
            });
        }
        let dead_key = match parts[3] {
            "0" => false,
            "1" => true,
            other => {
                return Err(TraceError::Parse {
                    line,
                    message: format!("invalid dead_key flag {other:?}"),
                });
            }
        };
        keys.push(KeyState {
            scan_code: parse_hex_u32(parts[0], line)?,
            code_point: parse_hex_u32(parts[1], line)?,
            virtual_key: parse_hex_u8(parts[2], line)?,
            dead_key,
        });
    }
    Ok(keys)
}

fn parse_mouse_value(raw: &str, line: usize) -> Result<MouseState, TraceError> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 5 {
        return Err(TraceError::Parse {
            line,
            message: format!("expected 5 mouse fields, got {}", parts.len()),
        });
    }
    Ok(MouseState {
        buttons: parse_hex_u32(parts[0], line)?,
        position_x: parse_i64(parts[1], line)?,
        position_y: parse_i64(parts[2], line)?,
        wheel_x: parse_i64(parts[3], line)?,
        wheel_y: parse_i64(parts[4], line)?,
    })
}

fn parse_look_value(raw: &str, line: usize) -> Result<(f32, f32), TraceError> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 2 {
        return Err(TraceError::Parse {
            line,
            message: format!("expected 2 look fields, got {}", parts.len()),
        });
    }
    Ok((
        parse_finite_f32(parts[0], line)?,
        parse_finite_f32(parts[1], line)?,
    ))
}

fn parse_sample_line(raw: &str, line: usize) -> Result<RecordedSample, TraceError> {
    let mut tokens = raw.split_ascii_whitespace();
    let Some(first) = tokens.next() else {
        return Err(TraceError::Parse {
            line,
            message: "empty sample line".into(),
        });
    };
    let Some(ts_str) = first.strip_prefix("t=") else {
        return Err(TraceError::Parse {
            line,
            message: format!("expected leading t=<us>, got {first:?}"),
        });
    };
    let timestamp_us: u64 = ts_str.parse().map_err(|_| TraceError::Parse {
        line,
        message: format!("invalid timestamp {ts_str:?}"),
    })?;

    let mut sample = InputSample::default();
    for token in tokens {
        let Some((key, value)) = token.split_once('=') else {
            return Err(TraceError::Parse {
                line,
                message: format!("malformed token {token:?}"),
            });
        };
        if let Some(slot_str) = key.strip_prefix("pad") {
            let slot: usize = slot_str.parse().map_err(|_| TraceError::Parse {
                line,
                message: format!("invalid pad slot {key:?}"),
            })?;
            if slot >= PADS {
                return Err(TraceError::Parse {
                    line,
                    message: format!("pad slot {slot} out of range 0..{PADS}"),
                });
            }
            let (family, pad) = parse_pad_value(value, line)?;
            sample.pad_families[slot] = family;
            sample.pads[slot] = Some(pad);
            sample.pad_connected[slot] = true;
        } else if let Some(slot_str) = key.strip_prefix("fam") {
            let slot: usize = slot_str.parse().map_err(|_| TraceError::Parse {
                line,
                message: format!("invalid family slot {key:?}"),
            })?;
            if slot >= PADS {
                return Err(TraceError::Parse {
                    line,
                    message: format!("family slot {slot} out of range 0..{PADS}"),
                });
            }
            sample.pad_families[slot] = parse_family(value, line)?;
        } else if key == "keys" {
            sample.keys = parse_keys_value(value, line)?;
        } else if key == "mouse" {
            sample.mouse = Some(parse_mouse_value(value, line)?);
        } else if key == "look" {
            sample.look = parse_look_value(value, line)?;
        } else {
            return Err(TraceError::Parse {
                line,
                message: format!("unknown field {key:?}"),
            });
        }
    }

    Ok(RecordedSample {
        timestamp_us,
        sample,
    })
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    line_no: usize,
) -> Result<Option<String>, TraceError> {
    buf.clear();
    let bytes_read = reader
        .take((MAX_TRACE_LINE_BYTES + 2) as u64)
        .read_until(b'\n', buf)?;
    if bytes_read == 0 {
        return Ok(None);
    }
    if buf.ends_with(b"\n") {
        buf.pop();
        if buf.ends_with(b"\r") {
            buf.pop();
        }
    }
    if buf.len() > MAX_TRACE_LINE_BYTES {
        return Err(TraceError::Parse {
            line: line_no,
            message: format!("line exceeds maximum length of {MAX_TRACE_LINE_BYTES} bytes"),
        });
    }
    let line = std::str::from_utf8(buf).map_err(|err| TraceError::Parse {
        line: line_no,
        message: format!("invalid UTF-8: {err}"),
    })?;
    Ok(Some(line.to_owned()))
}

/// Parses a complete `victory-input v1` trace from a buffered reader.
pub(super) fn parse_trace<R: BufRead>(mut reader: R) -> Result<Vec<RecordedSample>, TraceError> {
    let mut saw_header = false;
    let mut samples = Vec::new();
    let mut prev_ts: Option<u64> = None;
    let mut buf = Vec::new();
    let mut line_no = 0usize;

    while let Some(line) = {
        line_no += 1;
        read_bounded_line(&mut reader, &mut buf, line_no)?
    } {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !saw_header {
            if trimmed != FORMAT_HEADER {
                return Err(TraceError::Parse {
                    line: line_no,
                    message: format!("expected header {FORMAT_HEADER:?}, got {trimmed:?}"),
                });
            }
            saw_header = true;
            continue;
        }
        let rec = parse_sample_line(trimmed, line_no)?;
        if let Some(prev) = prev_ts
            && rec.timestamp_us < prev
        {
            return Err(TraceError::Parse {
                line: line_no,
                message: format!(
                    "non-monotonic timestamp {} after {prev}",
                    rec.timestamp_us
                ),
            });
        }
        prev_ts = Some(rec.timestamp_us);
        samples.push(rec);
    }

    if !saw_header {
        return Err(TraceError::Parse {
            line: 1,
            message: format!("missing header {FORMAT_HEADER:?}"),
        });
    }
    Ok(samples)
}

#[cfg(test)]
pub(super) fn save_trace_file(path: &Path, samples: &[RecordedSample]) -> Result<(), TraceError> {
    victory_core::ensure_outside_repo(path)?;
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "{FORMAT_HEADER}")?;
    for rec in samples {
        writeln!(writer, "{}", format_sample(rec.timestamp_us, &rec.sample))?;
    }
    writer.flush()?;
    Ok(())
}

/// Validates that `path` is outside any VIctory repository and loads a trace.
pub(super) fn load_trace_file(path: &Path) -> Result<Vec<RecordedSample>, TraceError> {
    victory_core::ensure_outside_repo(path)?;
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    if len > MAX_TRACE_FILE_BYTES {
        return Err(TraceError::Parse {
            line: 0,
            message: format!(
                "trace file size {len} bytes exceeds limit of {MAX_TRACE_FILE_BYTES} bytes"
            ),
        });
    }
    parse_trace(BufReader::new(file))
}

fn open_record_writer(path: &Path) -> Result<BufWriter<File>, TraceError> {
    victory_core::ensure_outside_repo(path)?;
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "{FORMAT_HEADER}")?;
    writer.flush()?;
    Ok(writer)
}

/// `Source` wrapper that records changed `InputSample`s to a file outside the repo.
pub(super) struct RecordingSource {
    inner: Box<dyn Source>,
    writer: BufWriter<File>,
    clock: Clock,
    last_recorded: Option<InputSample>,
    unflushed_lines: usize,
    last_flush_us: u64,
    write_failed: bool,
}

impl RecordingSource {
    fn from_writer(inner: Box<dyn Source>, writer: BufWriter<File>, clock: Clock) -> Self {
        Self {
            inner,
            writer,
            clock,
            last_recorded: None,
            unflushed_lines: 0,
            last_flush_us: 0,
            write_failed: false,
        }
    }

    #[cfg(test)]
    pub(super) fn to_file_with_clock(
        inner: Box<dyn Source>,
        path: &Path,
        clock: Clock,
    ) -> Result<Self, TraceError> {
        let writer = open_record_writer(path)?;
        Ok(Self::from_writer(inner, writer, clock))
    }

    pub(super) fn flush(&mut self) -> std::io::Result<()> {
        if self.write_failed || self.unflushed_lines == 0 {
            return Ok(());
        }
        if let Err(err) = self.writer.flush() {
            tracing::warn!(error = %err, "VICTORY_INPUT_RECORD flush failed; stopping recording");
            self.write_failed = true;
            return Err(err);
        }
        self.unflushed_lines = 0;
        Ok(())
    }
}

impl Drop for RecordingSource {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

impl Source for RecordingSource {
    fn sample(&mut self) -> InputSample {
        let sample = self.inner.sample();
        if !self.write_failed {
            if !self
                .last_recorded
                .as_ref()
                .is_some_and(|prev| recorded_fields_eq(prev, &sample))
            {
                let ts = (self.clock)();
                let line = format_sample(ts, &sample);
                if let Err(err) = writeln!(self.writer, "{line}") {
                    tracing::warn!(error = %err, "VICTORY_INPUT_RECORD write failed; stopping recording");
                    self.write_failed = true;
                } else {
                    self.last_recorded = Some(sample.clone());
                    self.unflushed_lines += 1;
                    if (self.unflushed_lines >= RECORD_FLUSH_LINES
                        || ts.saturating_sub(self.last_flush_us) >= RECORD_FLUSH_INTERVAL_US)
                        && self.flush().is_ok()
                    {
                        self.last_flush_us = ts;
                    }
                }
            } else if self.unflushed_lines > 0 {
                let ts = (self.clock)();
                if ts.saturating_sub(self.last_flush_us) >= RECORD_FLUSH_INTERVAL_US
                    && self.flush().is_ok()
                {
                    self.last_flush_us = ts;
                }
            }
        }
        sample
    }

    fn rumble(&mut self, slot: usize, low: u16, high: u16) {
        self.inner.rumble(slot, low, high);
    }

    fn set_capture_allowed(&mut self, allow: bool) {
        self.inner.set_capture_allowed(allow);
    }
}

/// `Source` that replays a recorded timestamped stream and releases cleanly to
/// neutral at end-of-stream (no stuck buttons, keys, or mouse buttons).
pub(super) struct ReplaySource {
    samples: Vec<RecordedSample>,
    next_idx: usize,
    current: Option<usize>,
    finished: bool,
    connected_pads: [bool; PADS],
    last_pad_families: [InputFamily; PADS],
    last_mouse: Option<MouseState>,
    clock: Clock,
}

impl ReplaySource {
    pub(super) fn from_file(path: &Path) -> Result<Self, TraceError> {
        let samples = load_trace_file(path)?;
        Ok(Self::from_samples(samples, monotonic_clock()))
    }

    pub(super) fn from_samples(samples: Vec<RecordedSample>, clock: Clock) -> Self {
        Self {
            samples,
            next_idx: 0,
            current: None,
            finished: false,
            connected_pads: [false; PADS],
            last_pad_families: [InputFamily::Xbox; PADS],
            last_mouse: None,
            clock,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.samples.len()
    }

    #[cfg(test)]
    pub(super) fn is_finished(&self) -> bool {
        self.finished
    }

    fn neutral_sample(&self) -> InputSample {
        let pads = std::array::from_fn(|i| self.connected_pads[i].then(PadState::default));
        InputSample {
            pads,
            pad_connected: pads.map(|p| p.is_some()),
            pad_families: self.last_pad_families,
            keys: Vec::new(),
            scripted_keys: Vec::new(),
            focused: true,
            mouse: self.last_mouse.map(|m| MouseState {
                buttons: 0,
                ..m
            }),
            look: (0.0, 0.0),
            handoff: handoff::Signal::default(),
        }
    }
}

impl Source for ReplaySource {
    fn sample(&mut self) -> InputSample {
        if self.finished || self.samples.is_empty() {
            self.finished = true;
            return self.neutral_sample();
        }
        let elapsed_us = (self.clock)();
        let neutral = InputSample::default();
        let prev_delivered = self
            .current
            .map_or(&neutral, |idx| &self.samples[idx].sample);
        while self.next_idx < self.samples.len()
            && self.samples[self.next_idx].timestamp_us <= elapsed_us
        {
            let idx = self.next_idx;
            self.current = Some(idx);
            self.next_idx += 1;
            if !discrete_state_eq(prev_delivered, &self.samples[idx].sample) {
                break;
            }
        }
        let Some(idx) = self.current else {
            return InputSample::default();
        };
        let sample = self.samples[idx].sample.clone();
        for slot in 0..PADS {
            self.connected_pads[slot] = sample.pads[slot].is_some();
            self.last_pad_families[slot] = sample.pad_families[slot];
        }
        self.last_mouse = sample.mouse;
        if self.next_idx == self.samples.len() {
            self.finished = true;
            tracing::info!(
                samples = self.samples.len(),
                "input replay finished; releasing to neutral on next poll"
            );
        }
        sample
    }

    fn rumble(&mut self, _: usize, _: u16, _: u16) {}
}

fn non_empty_path(raw: Option<std::ffi::OsString>) -> Option<PathBuf> {
    raw.filter(|v| !v.is_empty()).map(PathBuf::from)
}

fn resolve_path_for_comparison(path: &Path) -> PathBuf {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return canonical;
    }
    if let Some(file_name) = path.file_name() {
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        if let Ok(canonical_parent) = std::fs::canonicalize(parent) {
            return canonical_parent.join(file_name);
        }
    }
    path.to_path_buf()
}

fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    resolve_path_for_comparison(a) == resolve_path_for_comparison(b)
}

/// Applies `VICTORY_INPUT_REPLAY` and `VICTORY_INPUT_RECORD` around `live`.
/// When both are unset or empty, returns `live` untouched with zero overhead.
pub(super) fn configure_source(live: Box<dyn Source>, handoff_configured: bool) -> Box<dyn Source> {
    let replay = non_empty_path(victory_flags::flag_var_os!("VICTORY_INPUT_REPLAY"));
    let record = non_empty_path(victory_flags::flag_var_os!("VICTORY_INPUT_RECORD"));
    if replay.is_some() && handoff_configured {
        tracing::warn!(
            "VICTORY_INPUT_REPLAY is set alongside VICTORY_GAMEINPUT_HANDOFF_DIR; handoff signals are not recorded or replayed"
        );
    }
    configure_source_paths(live, replay.as_deref(), record.as_deref())
}

pub(super) fn configure_source_paths(
    live: Box<dyn Source>,
    replay_path: Option<&Path>,
    record_path: Option<&Path>,
) -> Box<dyn Source> {
    let mut source = live;
    if let Some(path) = replay_path {
        match ReplaySource::from_file(path) {
            Ok(replay) => {
                tracing::info!(
                    path = %path.display(),
                    samples = replay.len(),
                    "VICTORY_INPUT_REPLAY enabled"
                );
                source = Box::new(replay);
            }
            Err(err) => {
                tracing::error!(
                    path = %path.display(),
                    error = %err,
                    "refusing VICTORY_INPUT_REPLAY; falling back to live input"
                );
            }
        }
    }
    if let Some(path) = record_path {
        if replay_path.is_some_and(|replay| paths_refer_to_same_file(replay, path)) {
            tracing::warn!(
                path = %path.display(),
                "refusing VICTORY_INPUT_RECORD: resolves to the same file as VICTORY_INPUT_REPLAY"
            );
        } else {
            match open_record_writer(path) {
                Ok(writer) => {
                    tracing::info!(path = %path.display(), "VICTORY_INPUT_RECORD enabled");
                    source = Box::new(RecordingSource::from_writer(
                        source,
                        writer,
                        monotonic_clock(),
                    ));
                }
                Err(err) => {
                    tracing::warn!(
                        path = %path.display(),
                        error = %err,
                        "refusing VICTORY_INPUT_RECORD; recording disabled"
                    );
                }
            }
        }
    }
    source
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::modules::gameinput::{A, B, MOUSE_LEFT, MOUSE_RIGHT, X, Y};

    struct ScriptedSource {
        frames: Vec<InputSample>,
        index: usize,
        rumbles: Vec<(usize, u16, u16)>,
    }

    impl ScriptedSource {
        fn new(frames: Vec<InputSample>) -> Self {
            Self {
                frames,
                index: 0,
                rumbles: Vec::new(),
            }
        }
    }

    impl Source for ScriptedSource {
        fn sample(&mut self) -> InputSample {
            let sample = self
                .frames
                .get(self.index)
                .cloned()
                .unwrap_or_default();
            if self.index + 1 < self.frames.len() {
                self.index += 1;
            }
            sample
        }

        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            self.rumbles.push((slot, low, high));
        }
    }

    fn stepped_clock(times: Vec<u64>) -> Clock {
        let mut iter = times.into_iter();
        let mut last = 0;
        Box::new(move || {
            if let Some(t) = iter.next() {
                last = t;
            }
            last
        })
    }

    #[test]
    fn round_trip_record_and_replay_preserves_timestamps_pads_keys_mouse_and_families() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("roundtrip.vinput");

        let s0_pads = [
            Some(PadState {
                buttons: A | X,
                left_trigger: 0.25,
                right_trigger: 0.75,
                left_x: -0.5,
                left_y: 0.375,
                right_x: 0.125,
                right_y: -0.875,
            }),
            None,
            Some(PadState {
                buttons: Y,
                left_trigger: 1.0,
                ..Default::default()
            }),
            None,
        ];
        let s0 = InputSample {
            pads: s0_pads,
            pad_connected: s0_pads.map(|p| p.is_some()),
            pad_families: [
                InputFamily::PlayStation,
                InputFamily::KeyboardMouse,
                InputFamily::Xbox,
                InputFamily::PlayStation,
            ],
            keys: vec![
                KeyState {
                    scan_code: 0x11,
                    code_point: u32::from(b'w'),
                    virtual_key: b'W',
                    dead_key: false,
                },
                KeyState {
                    scan_code: 0xE048,
                    code_point: 0,
                    virtual_key: 0x26,
                    dead_key: true,
                },
            ],
            scripted_keys: Vec::new(),
            focused: true,
            mouse: Some(MouseState {
                buttons: MOUSE_LEFT | MOUSE_RIGHT,
                position_x: -42,
                position_y: 128,
                wheel_x: -120,
                wheel_y: 240,
            }),
            look: (0.625, -0.375),
            handoff: handoff::Signal::Startup,
        };

        let s1_pads = [
            Some(PadState {
                buttons: B,
                ..Default::default()
            }),
            None,
            None,
            None,
        ];
        let s1 = InputSample {
            pads: s1_pads,
            pad_connected: s1_pads.map(|p| p.is_some()),
            pad_families: [
                InputFamily::PlayStation,
                InputFamily::Xbox,
                InputFamily::Xbox,
                InputFamily::Xbox,
            ],
            keys: Vec::new(),
            scripted_keys: Vec::new(),
            focused: true,
            mouse: Some(MouseState {
                buttons: 0,
                position_x: -30,
                position_y: 140,
                wheel_x: -120,
                wheel_y: 240,
            }),
            look: (0.0, 0.0),
            handoff: handoff::Signal::Startup,
        };

        let s2 = InputSample::default();

        // Record through RecordingSource with deterministic timestamps.
        // Include a duplicate of s1 to verify unchanged samples are not duplicated.
        let scripted = ScriptedSource::new(vec![s0.clone(), s1.clone(), s1.clone(), s2.clone()]);
        let mut recorder = RecordingSource::to_file_with_clock(
            Box::new(scripted),
            &path,
            stepped_clock(vec![0, 125_000, 350_000]),
        )
        .unwrap();

        assert_eq!(recorder.sample(), s0);
        assert_eq!(recorder.sample(), s1);
        assert_eq!(recorder.sample(), s1);
        assert_eq!(recorder.sample(), s2);
        drop(recorder);

        // Reload and verify exact recorded timestamps and samples.
        let loaded = load_trace_file(&path).unwrap();
        assert_eq!(
            loaded,
            vec![
                RecordedSample {
                    timestamp_us: 0,
                    sample: s0.clone(),
                },
                RecordedSample {
                    timestamp_us: 125_000,
                    sample: s1.clone(),
                },
                RecordedSample {
                    timestamp_us: 350_000,
                    sample: s2.clone(),
                },
            ]
        );

        // Replay with a deterministic clock respecting timestamps.
        let clock_us = Arc::new(AtomicU64::new(0));
        let clock_ref = Arc::clone(&clock_us);
        let mut replay = ReplaySource::from_samples(
            loaded,
            Box::new(move || clock_ref.load(Ordering::Relaxed)),
        );

        assert_eq!(replay.sample(), s0);
        clock_us.store(124_999, Ordering::Relaxed);
        assert_eq!(replay.sample(), s0, "holds prior sample before next timestamp");
        clock_us.store(125_000, Ordering::Relaxed);
        assert_eq!(replay.sample(), s1);
        clock_us.store(350_000, Ordering::Relaxed);
        assert_eq!(replay.sample(), s2);
        assert!(replay.is_finished());
    }

    #[test]
    fn replay_end_of_stream_releases_all_buttons_keys_and_mouse_to_neutral() {
        let held_pads = [
            Some(PadState {
                buttons: A | B | X | Y,
                left_trigger: 1.0,
                right_trigger: 0.9,
                left_x: 0.8,
                left_y: -0.7,
                right_x: -0.6,
                right_y: 0.5,
            }),
            None,
            None,
            None,
        ];
        let held = InputSample {
            pads: held_pads,
            pad_connected: held_pads.map(|p| p.is_some()),
            pad_families: [
                InputFamily::PlayStation,
                InputFamily::Xbox,
                InputFamily::Xbox,
                InputFamily::Xbox,
            ],
            keys: vec![KeyState {
                scan_code: 0x11,
                code_point: u32::from(b'w'),
                virtual_key: b'W',
                dead_key: false,
            }],
            scripted_keys: Vec::new(),
            focused: true,
            mouse: Some(MouseState {
                buttons: MOUSE_LEFT | MOUSE_RIGHT,
                position_x: 200,
                position_y: -50,
                wheel_x: 0,
                wheel_y: 120,
            }),
            look: (0.9, -0.4),
            handoff: handoff::Signal::Startup,
        };

        let clock_us = Arc::new(AtomicU64::new(0));
        let clock_ref = Arc::clone(&clock_us);
        let mut replay = ReplaySource::from_samples(
            vec![RecordedSample {
                timestamp_us: 50_000,
                sample: held.clone(),
            }],
            Box::new(move || clock_ref.load(Ordering::Relaxed)),
        );

        // Before first timestamp: neutral default.
        assert_eq!(replay.sample(), InputSample::default());
        assert!(!replay.is_finished());

        // At final timestamp: delivers the held sample once.
        clock_us.store(50_000, Ordering::Relaxed);
        assert_eq!(replay.sample(), held);
        assert!(replay.is_finished());

        // After end-of-stream: all buttons, triggers, sticks, keys, look, and mouse buttons
        // are released, while mouse cumulative position stays steady (zero phantom motion).
        clock_us.store(58_000, Ordering::Relaxed);
        let neutral = replay.sample();
        assert_eq!(neutral.pads[0], Some(PadState::default()));
        assert_eq!(neutral.pad_families[0], InputFamily::PlayStation);
        assert!(neutral.keys.is_empty());
        assert_eq!(neutral.look, (0.0, 0.0));
        assert_eq!(
            neutral.mouse,
            Some(MouseState {
                buttons: 0,
                position_x: 200,
                position_y: -50,
                wheel_x: 0,
                wheel_y: 120,
            })
        );
    }

    #[test]
    fn inside_repo_paths_are_rejected_and_malformed_or_missing_files_refuse_gracefully() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("e8-illegal-trace.vinput");
        assert!(matches!(
            open_record_writer(&inside),
            Err(TraceError::Policy(_))
        ));
        assert!(matches!(
            load_trace_file(&inside),
            Err(TraceError::Policy(_))
        ));
        assert!(!inside.exists(), "inside-repo path must never be created");

        // Missing file outside repo returns Io error cleanly.
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("does-not-exist.vinput");
        assert!(matches!(load_trace_file(&missing), Err(TraceError::Io(_))));

        // Malformed inputs all fail with TraceError::Parse without panicking.
        for bad in [
            "",
            "# only a comment\n",
            "victory-input v99\nt=0\n",
            "victory-input v1\nbadline\n",
            "victory-input v1\nt=abc\n",
            "victory-input v1\nt=100\nt=50\n",
            "victory-input v1\nt=0 pad4=xbox,0x0,0,0,0,0,0,0\n",
            "victory-input v1\nt=0 pad0=unknown,0x0,0,0,0,0,0,0\n",
            "victory-input v1\nt=0 pad0=xbox,0x0,NaN,0,0,0,0,0\n",
            "victory-input v1\nt=0 pad0=xbox,0x0,inf,0,0,0,0,0\n",
            "victory-input v1\nt=0 pad0=xbox,0x0,0\n",
            "victory-input v1\nt=0 keys=0x11:0x77:0x57:2\n",
            "victory-input v1\nt=0 mouse=0x1,2,3\n",
            "victory-input v1\nt=0 look=0.5\n",
            "victory-input v1\nt=0 bogus=1\n",
        ] {
            assert!(
                matches!(parse_trace(Cursor::new(bad)), Err(TraceError::Parse { .. })),
                "expected parse error for {bad:?}"
            );
        }

        // configure_source_paths refuses inside-repo and missing/malformed files without panicking
        // and falls back to the live source.
        let bad_file = dir.path().join("corrupt.vinput");
        std::fs::write(&bad_file, "not a valid header\n").unwrap();

        let live_marker = InputSample {
            pads: [
                Some(PadState {
                    buttons: Y,
                    ..Default::default()
                }),
                None,
                None,
                None,
            ],
            ..Default::default()
        };
        let mut fallback = configure_source_paths(
            Box::new(ScriptedSource::new(vec![live_marker.clone()])),
            Some(&inside),
            Some(&inside),
        );
        assert_eq!(fallback.sample(), live_marker);

        let mut fallback_bad = configure_source_paths(
            Box::new(ScriptedSource::new(vec![live_marker.clone()])),
            Some(&bad_file),
            None,
        );
        assert_eq!(fallback_bad.sample(), live_marker);

        let mut fallback_missing = configure_source_paths(
            Box::new(ScriptedSource::new(vec![live_marker.clone()])),
            Some(&missing),
            None,
        );
        assert_eq!(fallback_missing.sample(), live_marker);
    }

    #[test]
    fn late_poll_delivers_short_key_gamepad_and_mouse_presses_without_skipping_edges() {
        // 1. Short keyboard press (Enter): t=0 empty, t=8000 Enter, t=16000 released.
        // Polls at 0 and 17000 us must deliver Enter on the 17000 us poll and released next.
        let enter_key = KeyState {
            scan_code: 0x1C,
            code_point: u32::from(b'\r'),
            virtual_key: 0x0D,
            dead_key: false,
        };
        let key_empty = InputSample::default();
        let key_enter = InputSample {
            keys: vec![enter_key],
            ..Default::default()
        };
        let clock_us = Arc::new(AtomicU64::new(0));
        let clock_ref = Arc::clone(&clock_us);
        let mut replay = ReplaySource::from_samples(
            vec![
                RecordedSample {
                    timestamp_us: 0,
                    sample: key_empty.clone(),
                },
                RecordedSample {
                    timestamp_us: 8_000,
                    sample: key_enter.clone(),
                },
                RecordedSample {
                    timestamp_us: 16_000,
                    sample: key_empty.clone(),
                },
            ],
            Box::new(move || clock_ref.load(Ordering::Relaxed)),
        );

        assert_eq!(replay.sample(), key_empty);
        clock_us.store(17_000, Ordering::Relaxed);
        assert_eq!(
            replay.sample(),
            key_enter,
            "late poll must not drop short Enter press"
        );
        assert!(!replay.is_finished());
        assert_eq!(
            replay.sample(),
            key_empty,
            "following poll delivers the release edge"
        );
        assert!(replay.is_finished());

        // 2. Short gamepad button press with preceding analog-only samples:
        // analog values catch up while discrete state is unchanged, then stop at the A press.
        let pad_idle_0 = InputSample {
            pads: [
                Some(PadState {
                    left_x: 0.1,
                    ..Default::default()
                }),
                None,
                None,
                None,
            ],
            ..Default::default()
        };
        let pad_idle_analog = InputSample {
            pads: [
                Some(PadState {
                    left_x: 0.6,
                    ..Default::default()
                }),
                None,
                None,
                None,
            ],
            ..Default::default()
        };
        let pad_press_a = InputSample {
            pads: [
                Some(PadState {
                    buttons: A,
                    left_x: 0.8,
                    ..Default::default()
                }),
                None,
                None,
                None,
            ],
            ..Default::default()
        };
        let pad_release = InputSample {
            pads: [
                Some(PadState {
                    buttons: 0,
                    left_x: 0.9,
                    ..Default::default()
                }),
                None,
                None,
                None,
            ],
            ..Default::default()
        };
        let pad_clock = Arc::new(AtomicU64::new(0));
        let pad_clock_ref = Arc::clone(&pad_clock);
        let mut pad_replay = ReplaySource::from_samples(
            vec![
                RecordedSample {
                    timestamp_us: 0,
                    sample: pad_idle_0.clone(),
                },
                RecordedSample {
                    timestamp_us: 4_000,
                    sample: pad_idle_analog.clone(),
                },
                RecordedSample {
                    timestamp_us: 8_000,
                    sample: pad_press_a.clone(),
                },
                RecordedSample {
                    timestamp_us: 16_000,
                    sample: pad_release.clone(),
                },
            ],
            Box::new(move || pad_clock_ref.load(Ordering::Relaxed)),
        );

        assert_eq!(pad_replay.sample(), pad_idle_0);
        // Late poll past all timestamps: skips analog-only t=4000, stops at A press (t=8000).
        pad_clock.store(20_000, Ordering::Relaxed);
        assert_eq!(pad_replay.sample(), pad_press_a);
        assert!(!pad_replay.is_finished());
        // Next poll delivers A release (t=16000).
        assert_eq!(pad_replay.sample(), pad_release);
        assert!(pad_replay.is_finished());

        // 3. Short mouse button press: t=0 idle, t=8000 left click, t=16000 released.
        let mouse_idle = InputSample {
            mouse: Some(MouseState {
                buttons: 0,
                position_x: 10,
                position_y: 20,
                wheel_x: 0,
                wheel_y: 0,
            }),
            ..Default::default()
        };
        let mouse_click = InputSample {
            mouse: Some(MouseState {
                buttons: MOUSE_LEFT,
                position_x: 12,
                position_y: 22,
                wheel_x: 0,
                wheel_y: 0,
            }),
            ..Default::default()
        };
        let mouse_clock = Arc::new(AtomicU64::new(0));
        let mouse_clock_ref = Arc::clone(&mouse_clock);
        let mut mouse_replay = ReplaySource::from_samples(
            vec![
                RecordedSample {
                    timestamp_us: 0,
                    sample: mouse_idle.clone(),
                },
                RecordedSample {
                    timestamp_us: 8_000,
                    sample: mouse_click.clone(),
                },
                RecordedSample {
                    timestamp_us: 16_000,
                    sample: mouse_idle.clone(),
                },
            ],
            Box::new(move || mouse_clock_ref.load(Ordering::Relaxed)),
        );

        assert_eq!(mouse_replay.sample(), mouse_idle);
        mouse_clock.store(17_000, Ordering::Relaxed);
        assert_eq!(
            mouse_replay.sample(),
            mouse_click,
            "late poll must not drop short mouse button press"
        );
        assert_eq!(mouse_replay.sample(), mouse_idle);
        assert!(mouse_replay.is_finished());
    }

    #[test]
    fn same_path_for_record_and_replay_preserves_original_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("same.vinput");
        let original_pads = [
            Some(PadState {
                buttons: A,
                ..Default::default()
            }),
            None,
            None,
            None,
        ];
        let original_samples = vec![
            RecordedSample {
                timestamp_us: 0,
                sample: InputSample {
                    pads: original_pads,
                    pad_connected: original_pads.map(|p| p.is_some()),
                    ..Default::default()
                },
            },
            RecordedSample {
                timestamp_us: 8_000,
                sample: InputSample::default(),
            },
        ];
        save_trace_file(&path, &original_samples).unwrap();
        let original_bytes = std::fs::read(&path).unwrap();

        // Exact same path: record writer must be refused, replay must still work.
        let mut src = configure_source_paths(
            Box::new(ScriptedSource::new(Vec::new())),
            Some(&path),
            Some(&path),
        );
        assert_eq!(src.sample(), original_samples[0].sample);
        drop(src);
        assert_eq!(
            std::fs::read(&path).unwrap(),
            original_bytes,
            "exact same path must not truncate replay file"
        );

        // Equivalent non-normalized path (dir/./same.vinput): also refused.
        let alias = dir.path().join(".").join("same.vinput");
        let mut src_alias = configure_source_paths(
            Box::new(ScriptedSource::new(Vec::new())),
            Some(&path),
            Some(&alias),
        );
        assert_eq!(src_alias.sample(), original_samples[0].sample);
        drop(src_alias);
        assert_eq!(
            std::fs::read(&path).unwrap(),
            original_bytes,
            "equivalent canonical path must not truncate replay file"
        );
    }

    #[test]
    fn handoff_only_change_does_not_emit_duplicate_recorded_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("handoff-dedup.vinput");

        let s_startup = InputSample {
            pads: [
                Some(PadState {
                    buttons: A,
                    ..Default::default()
                }),
                None,
                None,
                None,
            ],
            handoff: handoff::Signal::Startup,
            ..Default::default()
        };
        let s_gameplay = InputSample {
            handoff: handoff::Signal::Gameplay,
            ..s_startup.clone()
        };
        let s_skip = InputSample {
            handoff: handoff::Signal::SkipVerified,
            ..s_startup.clone()
        };
        let s_changed = InputSample {
            pads: [
                Some(PadState {
                    buttons: B,
                    ..Default::default()
                }),
                None,
                None,
                None,
            ],
            handoff: handoff::Signal::SkipVerified,
            ..Default::default()
        };

        let mut recorder = RecordingSource::to_file_with_clock(
            Box::new(ScriptedSource::new(vec![
                s_startup.clone(),
                s_gameplay.clone(),
                s_skip.clone(),
                s_changed.clone(),
            ])),
            &path,
            stepped_clock(vec![0, 10_000]),
        )
        .unwrap();

        assert_eq!(recorder.sample(), s_startup);
        assert_eq!(recorder.sample(), s_gameplay);
        assert_eq!(recorder.sample(), s_skip);
        assert_eq!(recorder.sample(), s_changed);
        drop(recorder);

        let loaded = load_trace_file(&path).unwrap();
        assert_eq!(loaded.len(), 2, "handoff-only changes must not emit lines");
        assert_eq!(loaded[0].timestamp_us, 0);
        assert_eq!(loaded[0].sample.pads[0].unwrap().buttons, A);
        assert_eq!(loaded[1].timestamp_us, 10_000);
        assert_eq!(loaded[1].sample.pads[0].unwrap().buttons, B);
    }

    #[test]
    fn parser_enforces_line_length_and_key_count_caps() {
        // Exceeding MAX_KEYS_PER_LINE (256) must fail with TraceError::Parse.
        let mut too_many_keys = format!("{FORMAT_HEADER}\nt=0 keys=");
        for i in 0..=MAX_KEYS_PER_LINE {
            if i > 0 {
                too_many_keys.push(';');
            }
            too_many_keys.push_str("0x11:0x77:0x57:0");
        }
        too_many_keys.push('\n');
        assert!(
            matches!(
                parse_trace(Cursor::new(too_many_keys)),
                Err(TraceError::Parse { line: 2, .. })
            ),
            "expected parse error when keys exceed {MAX_KEYS_PER_LINE}"
        );

        // Exactly MAX_KEYS_PER_LINE keys is accepted.
        let mut max_keys = format!("{FORMAT_HEADER}\nt=0 keys=");
        for i in 0..MAX_KEYS_PER_LINE {
            if i > 0 {
                max_keys.push(';');
            }
            max_keys.push_str("0x11:0x77:0x57:0");
        }
        max_keys.push('\n');
        let parsed = parse_trace(Cursor::new(max_keys)).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].sample.keys.len(), MAX_KEYS_PER_LINE);

        // Exceeding MAX_TRACE_LINE_BYTES (64 KiB) must fail with TraceError::Parse.
        let oversized_comment = format!(
            "{FORMAT_HEADER}\n#{}\nt=0\n",
            "x".repeat(MAX_TRACE_LINE_BYTES)
        );
        assert!(
            matches!(
                parse_trace(Cursor::new(oversized_comment)),
                Err(TraceError::Parse { line: 2, .. })
            ),
            "expected parse error when line exceeds {MAX_TRACE_LINE_BYTES} bytes"
        );
    }

    #[test]
    fn recording_source_flushes_periodically_and_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("periodic-flush.vinput");

        let frames: Vec<InputSample> = (0..(RECORD_FLUSH_LINES + 5))
            .map(|i| InputSample {
                pads: [
                    Some(PadState {
                        buttons: if i % 2 == 0 { A } else { B },
                        ..Default::default()
                    }),
                    None,
                    None,
                    None,
                ],
                ..Default::default()
            })
            .collect();
        let times: Vec<u64> = (0..frames.len()).map(|i| (i as u64) * 1_000).collect();

        let mut recorder = RecordingSource::to_file_with_clock(
            Box::new(ScriptedSource::new(frames.clone())),
            &path,
            stepped_clock(times),
        )
        .unwrap();

        // Sample RECORD_FLUSH_LINES transitions: triggers periodic line-count flush.
        for _ in 0..RECORD_FLUSH_LINES {
            let _ = recorder.sample();
        }
        assert_eq!(
            load_trace_file(&path).unwrap().len(),
            RECORD_FLUSH_LINES,
            "periodic flush must persist lines at RECORD_FLUSH_LINES boundary"
        );

        // Sample remaining 5 lines without hitting next flush threshold, then drop.
        for _ in RECORD_FLUSH_LINES..frames.len() {
            let _ = recorder.sample();
        }
        drop(recorder);

        assert_eq!(
            load_trace_file(&path).unwrap().len(),
            frames.len(),
            "Drop must flush remaining buffered lines"
        );
    }

    #[test]
    fn recording_source_flushes_tail_on_idle_polls_without_drop() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("idle-tail-flush.vinput");

        let s0_pads = [
            Some(PadState {
                buttons: A,
                ..Default::default()
            }),
            None,
            None,
            None,
        ];
        let s0 = InputSample {
            pads: s0_pads,
            pad_connected: s0_pads.map(|p| p.is_some()),
            ..Default::default()
        };
        let s1_pads = [
            Some(PadState {
                buttons: B,
                ..Default::default()
            }),
            None,
            None,
            None,
        ];
        let s1 = InputSample {
            pads: s1_pads,
            pad_connected: s1_pads.map(|p| p.is_some()),
            ..Default::default()
        };

        // 2 input changes at t=0 and t=10ms, then idle polls holding s1 past RECORD_FLUSH_INTERVAL_US.
        let clock_us = Arc::new(AtomicU64::new(0));
        let clock_ref = Arc::clone(&clock_us);
        let mut recorder = RecordingSource::to_file_with_clock(
            Box::new(ScriptedSource::new(vec![s0.clone(), s1.clone()])),
            &path,
            Box::new(move || clock_ref.load(Ordering::Relaxed)),
        )
        .unwrap();

        assert_eq!(recorder.sample(), s0);
        clock_us.store(10_000, Ordering::Relaxed);
        assert_eq!(recorder.sample(), s1);

        // Idle poll before flush interval: still buffered.
        clock_us.store(RECORD_FLUSH_INTERVAL_US - 1, Ordering::Relaxed);
        assert_eq!(recorder.sample(), s1);

        // Idle poll at/past flush interval: flushes tail without Drop.
        clock_us.store(RECORD_FLUSH_INTERVAL_US, Ordering::Relaxed);
        assert_eq!(recorder.sample(), s1);

        // Simulate leaked static &'static Hub (Drop never runs).
        std::mem::forget(recorder);

        let loaded = load_trace_file(&path).unwrap();
        assert_eq!(
            loaded,
            vec![
                RecordedSample {
                    timestamp_us: 0,
                    sample: s0,
                },
                RecordedSample {
                    timestamp_us: 10_000,
                    sample: s1,
                },
            ],
            "idle polls past RECORD_FLUSH_INTERVAL_US must flush tail even without Drop"
        );
    }
}
