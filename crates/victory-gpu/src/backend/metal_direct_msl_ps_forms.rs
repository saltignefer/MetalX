//! Two opt-in forms of direct MSL fragments ([`super::metal_direct_msl`]), both off by default
//! and read only with `VICTORY_SHADER_DIRECT_MSL_PS=1`:
//!
//! - `VICTORY_SHADER_DIRECT_MSL_PS_WF=1` (with `VICTORY_SHADER_DIRECT_MSL_PS_WAVE64=1`, which
//!   asks for console wave64 programs at all): such a program prints despite first-lane reads
//!   (`waveReadLaneFirst`) whose operand is the same in every lane
//!   (`victory_shader::msl::with_fragment_wave_first`). It changes the printer's answer for
//!   the same DXIL (a refusal becomes a source), so the fragment `.vmsl` keys are taken apart.
//! - `VICTORY_SHADER_DIRECT_MSL_PS_COMPACT=1`: a mesh/pixel pair compacted together
//!   (`VICTORY_METAL_MESH_COMPACT_ALWAYS`) takes a direct fragment too. Its pixel DXIL is the
//!   pair's, so the reprint translates the pair again and prints the pixel module that ended as
//!   that DXIL; the fragment links by name and type with the compacted mesh program's outputs
//!   (`Fragment::links_with`), as every direct fragment does. The answer for a DXIL does not
//!   change (that DXIL is in the `.vmsl` key), so the `.vmsl` keys stay.
//!
//! With either on, the pipelines it adds keep apart from a run without it: the direct
//! fragment archive key ([`apart`]), the render and mesh archive files ([`archive_suffix`])
//! and the PSO failure fingerprint ([`hash_failed`]). Off, every key and file name is as
//! before.

/// Which forms are on: [`Forms::default`] is neither.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Forms {
    pub wave_first: bool,
    pub compact: bool,
}

/// A lever's `value` turns it on only when it is `1` or `on`, trimmed; anything else, unset
/// included, is off. This is the launcher's `OFF_UNLESS_ON_LEVERS` reading
/// (`launcher/macos/src/runtime.rs`, as `VICTORY_METAL_PSO_TG_CAP`'s): with both levers in that
/// list, every off value stamps a warm cache as unset does and every on value as `1`.
pub(super) fn on_for(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

impl Forms {
    /// The forms for the levers' values, `fragment` (the pixel switch) and `wave64` (the
    /// wave64 switch, itself read only with the pixel switch on).
    pub(super) fn from_values(fragment: bool, wave64: bool, wave_first: Option<&str>, compact: Option<&str>) -> Self {
        Forms {
            wave_first: fragment && wave64 && on_for(wave_first),
            compact: fragment && on_for(compact),
        }
    }

    fn any(self) -> bool {
        self.wave_first || self.compact
    }

    fn tag(self) -> &'static str {
        match (self.wave_first, self.compact) {
            (false, false) => "",
            (true, false) => "wf",
            (false, true) => "cmp",
            (true, true) => "wf-cmp",
        }
    }
}

/// `key` unchanged with no form on; else a key derived from it under the forms' tag, with the
/// same first byte (shard).
pub(super) fn apart(key: [u8; 32], forms: Forms) -> [u8; 32] {
    if !forms.any() {
        return key;
    }
    let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL pixel forms v1");
    hash.update(forms.tag().as_bytes());
    hash.update(&key);
    let mut apart = *hash.finalize().as_bytes();
    apart[0] = key[0];
    if apart == key {
        apart[31] ^= 1;
    }
    apart
}

/// The fragment `.vmsl` printer version: apart only under the first-lane form, the one that
/// changes an answer.
pub(super) fn fragment_version(version: [u8; 32], forms: Forms) -> [u8; 32] {
    apart(version, Forms { compact: false, ..forms })
}

/// What the render and mesh archive file names end with: `-pswf`, `-pscmp`, both, or nothing.
pub(super) fn archive_suffix(forms: Forms) -> &'static str {
    match (forms.wave_first, forms.compact) {
        (false, false) => "",
        (true, false) => "-pswf",
        (false, true) => "-pscmp",
        (true, true) => "-pswf-pscmp",
    }
}

/// The PSO failure fingerprint takes each form that is on: a pipeline that failed without
/// one is built again with it.
pub(super) fn hash_failed(build: &mut blake3::Hasher, forms: Forms) {
    if forms.wave_first {
        build.update(b"VICTORY_SHADER_DIRECT_MSL_PS_WF=1");
    }
    if forms.compact {
        build.update(b"VICTORY_SHADER_DIRECT_MSL_PS_COMPACT=1");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Forms; 4] = [
        Forms { wave_first: false, compact: false },
        Forms { wave_first: true, compact: false },
        Forms { wave_first: false, compact: true },
        Forms { wave_first: true, compact: true },
    ];

    /// The warm stamp `OFF_UNLESS_ON_LEVERS` gives a lever's value (`runtime.rs`,
    /// `stamp_value`): `None` (as unset) for an off value, `1` for an on one.
    fn off_unless_on_stamp(value: Option<&str>) -> Option<&'static str> {
        value.and_then(|v| matches!(v.trim(), "1" | "on").then_some("1"))
    }

    /// `ON` is off: the launcher's list compares `on` byte for byte, as `on_for` does.
    const OFF: [Option<&str>; 10] = [
        None,
        Some(""),
        Some("0"),
        Some(" 0 "),
        Some("off"),
        Some("false"),
        Some("true"),
        Some("2"),
        Some("ON"),
        Some("01"),
    ];
    const ON: [Option<&str>; 5] = [Some("1"), Some(" 1"), Some("1 "), Some("on"), Some(" on\n")];

    #[test]
    fn levers_take_one_and_on_and_need_their_switches() {
        for value in OFF {
            assert_eq!(Forms::from_values(true, true, value, value), Forms::default(), "{value:?}");
        }
        for on in ON {
            assert_eq!(Forms::from_values(true, true, on, on), ALL[3], "{on:?}");
        }
        let on = Some("1");
        assert_eq!(Forms::from_values(false, true, on, on), Forms::default(), "pixel switch off");
        assert_eq!(Forms::from_values(true, false, on, on), ALL[2], "wave64 switch off: no first-lane form");
    }

    /// Both levers can join the launcher's `OFF_UNLESS_ON_LEVERS` as they are: a value turns a
    /// form on exactly when that list stamps it `1`, and every value that leaves it off stamps
    /// as unset, so a warm cache of unset (or of `1`) stays ready for every value that builds
    /// the same pipelines.
    #[test]
    fn levers_read_as_the_launchers_off_unless_on_levers() {
        for value in OFF.into_iter().chain(ON) {
            assert_eq!(on_for(value), off_unless_on_stamp(value) == Some("1"), "{value:?}");
            assert_eq!(on_for(value), off_unless_on_stamp(value).is_some(), "{value:?}");
        }
    }

    #[test]
    fn off_changes_nothing_and_each_form_keys_apart() {
        let key = *blake3::hash(b"pair key").as_bytes();
        assert_eq!(apart(key, Forms::default()), key);
        assert_eq!(fragment_version(key, Forms::default()), key);
        assert_eq!(fragment_version(key, ALL[2]), key, "the compact form keeps the .vmsl keys");
        assert_eq!(archive_suffix(Forms::default()), "");
        let mut keys: Vec<[u8; 32]> = ALL.iter().map(|&f| apart(key, f)).collect();
        assert!(keys.iter().all(|k| k[0] == key[0]), "same shard");
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), 4);
        let mut suffixes: Vec<&str> = ALL.iter().map(|&f| archive_suffix(f)).collect();
        suffixes.dedup();
        assert_eq!(suffixes.len(), 4);
        assert_ne!(fragment_version(key, ALL[1]), key);
        assert_eq!(fragment_version(key, ALL[1]), fragment_version(key, ALL[3]));
    }

    #[test]
    fn the_failure_fingerprint_takes_each_form_on() {
        let fingerprint = |forms| {
            let mut build = blake3::Hasher::new();
            build.update(b"base");
            hash_failed(&mut build, forms);
            build.finalize()
        };
        assert_eq!(fingerprint(Forms::default()), blake3::hash(b"base"));
        let mut all: Vec<_> = ALL.iter().map(|&f| fingerprint(f)).collect();
        all.dedup();
        assert_eq!(all.len(), 4);
    }
}
