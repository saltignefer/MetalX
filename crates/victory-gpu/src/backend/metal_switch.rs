//! Parsing of default-on backend switches: levers proven in an ABBA and
//! promoted to on, whose `0` still turns them off for A/B runs and debugging.

/// A default-on switch: unset, empty or any other value keeps it on; only
/// `0`, `off` or `false` (trimmed, any case) turns it off.
pub(crate) fn default_on(value: Option<&str>) -> bool {
    value.is_none_or(|value| !matches!(value.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"))
}

#[cfg(test)]
mod tests {
    use super::default_on;

    #[test]
    fn only_an_explicit_off_turns_a_default_on_switch_off() {
        for on in [None, Some(""), Some("1"), Some(" on "), Some("2"), Some("shadow"), Some("yes")] {
            assert!(default_on(on), "{on:?}");
        }
        for off in ["0", " 0 ", "off", "OFF", "false", " False "] {
            assert!(!default_on(Some(off)), "{off:?}");
        }
    }
}
