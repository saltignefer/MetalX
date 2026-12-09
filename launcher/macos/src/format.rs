//! How numbers, sizes, durations and times read in the launcher (XSEmu `core/Format.cpp`).

pub fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// Bytes in decimal units, as Finder shows them: `36.8 GB`.
pub fn bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut value = n as f64;
    let mut unit = 0;
    while value >= 1000. && unit + 1 < UNITS.len() {
        value /= 1000.;
        unit += 1;
    }
    match unit {
        0 => format!("{n} B"),
        _ if value >= 100. => format!("{value:.0} {}", UNITS[unit]),
        _ => format!("{value:.1} {}", UNITS[unit]),
    }
}

/// A run's length: `45 s`, `12 min`, `2 h 14 min`.
pub fn duration(secs: u64) -> String {
    match secs {
        0..=59 => format!("{secs} s"),
        60..=3599 => format!("{} min", secs / 60),
        _ if secs % 3600 / 60 == 0 => format!("{} h", secs / 3600),
        _ => format!("{} h {} min", secs / 3600, secs % 3600 / 60),
    }
}

/// A countdown or elapsed clock: `4:05`, `1:02:03`.
pub fn clock(secs: u64) -> String {
    if secs >= 3600 {
        format!("{}:{:02}:{:02}", secs / 3600, secs % 3600 / 60, secs % 60)
    } else {
        format!("{}:{:02}", secs / 60, secs % 60)
    }
}

/// Time played: `41 h played`, `25 min played`, `Not played`.
pub fn played(secs: u64) -> String {
    match secs {
        0 => "Not played".into(),
        1..=59 => "Under a minute played".into(),
        60..=3599 => format!("{} min played", secs / 60),
        _ => format!("{} h played", secs / 3600),
    }
}

/// How long ago `then` was, at `now`: `Just now`, `12 min ago`, `3 h ago`, `2 d ago`.
pub fn ago(then: u64, now: u64) -> String {
    match now.saturating_sub(then) {
        0..=59 => "just now".into(),
        secs @ 60..=3599 => format!("{} min ago", secs / 60),
        secs @ 3600..=86_399 => format!("{} h ago", secs / 3600),
        secs => format!("{} d ago", secs / 86_400),
    }
}

/// Local calendar fields of a unix time: (days since epoch, hour, minute, day, month 1-12).
fn local(t: u64) -> Option<(i64, u32, u32, u32, u32)> {
    let time = libc::time_t::try_from(t).ok()?;
    // SAFETY: localtime_r writes into the zeroed `tm` we own and returns it or null.
    let tm = unsafe {
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&time, &mut tm).is_null() {
            return None;
        }
        tm
    };
    let local_secs = t as i64 + tm.tm_gmtoff;
    Some((
        local_secs.div_euclid(86_400),
        tm.tm_hour as u32,
        tm.tm_min as u32,
        tm.tm_mday as u32,
        tm.tm_mon as u32 + 1,
    ))
}

const MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

/// A moment as XSEmu's details page writes it: `Today 09:02`, `Yesterday 21:40`, `3 Dec 18:05`.
pub fn when(then: u64, now: u64) -> String {
    let (Some((day, hour, minute, mday, month)), Some((today, ..))) = (local(then), local(now))
    else {
        return "Unknown".into();
    };
    let prefix = match today - day {
        0 => "Today".to_owned(),
        1 => "Yesterday".to_owned(),
        _ => format!("{mday} {}", MONTHS[(month as usize).saturating_sub(1) % 12]),
    };
    format!("{prefix} {hour:02}:{minute:02}")
}

/// "1 game", "2 games".
pub fn count(n: usize, one: &str, many: &str) -> String {
    if n == 1 {
        format!("1 {one}")
    } else {
        format!("{n} {many}")
    }
}

/// A path with the home folder written as `~`.
pub fn tilde(path: &str) -> String {
    match std::env::home_dir() {
        Some(home) => {
            let home = home.to_string_lossy();
            match path.strip_prefix(home.as_ref()) {
                Some(rest) if rest.is_empty() || rest.starts_with('/') => format!("~{rest}"),
                _ => path.to_owned(),
            }
        }
        None => path.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn home_paths_shorten_to_a_tilde() {
        let home = std::env::home_dir().unwrap().to_string_lossy().into_owned();
        assert_eq!(
            tilde(&format!("{home}/metalvi-runtime")),
            "~/metalvi-runtime"
        );
        assert_eq!(tilde(&format!("{home}x/other")), format!("{home}x/other"));
        assert_eq!(tilde("/opt/x"), "/opt/x");
    }

    #[test]
    fn numbers_and_sizes() {
        assert_eq!(thousands(0), "0");
        assert_eq!(thousands(999), "999");
        assert_eq!(thousands(41_000), "41,000");
        assert_eq!(thousands(1_234_567), "1,234,567");
        assert_eq!(bytes(512), "512 B");
        assert_eq!(bytes(36_800_000_000), "36.8 GB");
        assert_eq!(bytes(156_000_000_000), "156 GB");
        assert_eq!(bytes(1_500), "1.5 KB");
    }

    #[test]
    fn durations_and_play_time() {
        assert_eq!(duration(45), "45 s");
        assert_eq!(duration(12 * 60 + 5), "12 min");
        assert_eq!(duration(2 * 3600 + 14 * 60), "2 h 14 min");
        assert_eq!(duration(3 * 3600), "3 h");
        assert_eq!(clock(245), "4:05");
        assert_eq!(clock(3723), "1:02:03");
        assert_eq!(played(0), "Not played");
        assert_eq!(played(41 * 3600 + 5), "41 h played");
        assert_eq!(played(25 * 60), "25 min played");
        assert_eq!(count(1, "game", "games"), "1 game");
        assert_eq!(count(3, "game", "games"), "3 games");
    }

    #[test]
    fn relative_and_calendar_times() {
        assert_eq!(ago(100, 110), "just now");
        assert_eq!(ago(0, 3 * 3600 + 1), "3 h ago");
        assert_eq!(ago(0, 12 * 60), "12 min ago");
        assert_eq!(ago(0, 3 * 86_400), "3 d ago");
        let now = 1_764_806_400; // 2025-12-04 00:00 UTC
        assert!(when(now, now).starts_with("Today "));
        assert!(when(now - 86_400, now).starts_with("Yesterday "));
        let old = when(now - 10 * 86_400, now);
        assert!(MONTHS.iter().any(|m| old.contains(m)), "{old}");
        assert_eq!(when(now, now).len(), "Today 00:00".len());
    }
}
