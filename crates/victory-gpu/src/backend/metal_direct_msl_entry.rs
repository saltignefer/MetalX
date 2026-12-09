//! A direct MSL compute program's `.vmsl` entry ([`super::metal_direct_msl_cache`]): read from
//! disk, or printed and written there ([`load_or_print`]), and the printed source's value
//! names made canonical ([`canonical_names`]).
//!
//! **Canonical names (W12-179).** The printer names a value `v<id>` (and its parts `v<id>_<k>`,
//! `v<id>_s`) by the translated module's instruction id. Two processes translating the same
//! container write the same DXIL, but the late passes number some instructions in another order
//! (57 of the 59 ray-query programs of the Series X corpus printed with other names in a second
//! process, nothing else differing). A reprint was then a different source for the same `.vmsl`
//! key: a library Metal compiled from it is not the function a direct archive shard collected,
//! and an offline `.dmsl.metallib` no longer matches a source printed again. Under
//! `VICTORY_SHADER_RT_OPT=1` the source is renamed by first appearance (`v0`, `v1`, ...), a
//! bijection on the ids that keeps every suffix, so the same DXIL prints the same text in every
//! process; the ray-query `.vmsl` version and direct stem moved with it (`v2`, `-rtopt2`), so
//! no entry, library or archive shard of a source with names as printed is read with these.
//! Without it, sources are kept exactly as printed (their entries and libraries too).
//! Key separation and the lexer's mutants: `scripts/formal/direct_msl_canonical_names.py`.
//!
//! **Store failures and repair.** A `.vmsl` entry that is not written leaves every later run
//! printing again (`hits_disk=0`); the first failure is logged at `WARN` and every one counted
//! ([`StoreStats`]), so the `[vm-direct-msl] vmsl` line tells a missing folder, an entry never
//! written and a key that moved apart. Every print goes through [`load_or_print`], a program
//! already known this process too, so an entry that went or was never written is written
//! again as soon as its folder takes it. An entry that does not decode, or under
//! `VICTORY_SHADER_RT_OPT=1` a source whose names are not canonical, is never used: the
//! program is printed again and the entry replaced atomically in place (`repaired=`,
//! `damaged=`, `noncanonical=`).

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::msl::Addr;

use super::metal_direct_msl_cache::{self as cache, Entry};

/// The printer version a `.vmsl` key is made with for `addr` and `rays`
/// ([`super::metal_direct_msl::rays`]): the printer's own for [`Addr::Wide`] without rays (the
/// keys of the default form are unchanged), one derived from it for [`Addr::U32`], and from
/// that again with rays ([`RAYS_TAG`]).
pub(super) fn source_version(version: &[u8; 32], addr: Addr, rays: bool) -> [u8; 32] {
    let version = match addr {
        Addr::Wide => *version,
        Addr::U32 => *blake3::keyed_hash(version, b"direct MSL u32 buffer addressing v1").as_bytes(),
    };
    if rays { *blake3::keyed_hash(&version, RAYS_TAG).as_bytes() } else { version }
}

/// The tag [`source_version`] derives the ray-query (`VICTORY_SHADER_RT_OPT=1`) printer
/// version with. `v2` (W12-179): those sources are kept with canonical value names
/// ([`canonical_names`]), so no `.vmsl` entry nor `.dmsl.metallib` written under `v1`
/// (names as printed) is ever read with them. Without rays the tag is not used.
pub(super) const RAYS_TAG: &[u8] = b"direct MSL ray queries v2 canonical names";

/// `source` with every value name renumbered by first appearance: `v<digits>` alone or with
/// one of the printer's suffixes, `_<digits>` (a part) or `_s` (a local array), every
/// occurrence of an id given the same number. A tiny MSL lexer finds them, so nothing else
/// moves: comments, string and character literals and preprocessor directives (a `#` after
/// only whitespace and block comments on its line, to the end of that line, a block comment in
/// it running on over newlines) are copied as they are, as is a name after `.` or `->` (a
/// member, comments between or not; never one after the end of the directive they ended), any other identifier (`v12_foo`, `v2x`, `vm_rq3`, `_v3`)
/// and any number (`0x1v`, `1.5e+3f`, `0x1p-3`, `1'000`). Line splices (a `\` before `\n` or
/// `\r\n`, chained or not) are removed before anything is lexed, as translation phase 2 does: a
/// `\\` before a newline is a `\` and a splice, and a value name split by one is renamed whole
/// (written without the splice). Its output depends on `source` alone: identical bytes in,
/// identical bytes out, in any process.
///
/// For compute sources only (its one caller, [`kept`], is the compute path's): their structs
/// have no `v<digits>` member (the fragment printer's `vm_vary.v<id>` is not renamed). Kernel
/// parameters are `res`, `smp`, `top` and `vm_*` and no prelude helper names a value
/// `v<digits>`; one that did would be renamed at its declaration and every use alike.
pub(super) fn canonical_names(source: &str) -> String {
    let mut names: HashMap<String, usize> = HashMap::new();
    rename_values(source, |id| match names.get(id) {
        Some(&n) => n,
        None => {
            let next = names.len();
            names.insert(id.to_owned(), next);
            next
        }
    })
}

/// `source` with every value name [`canonical_names`] finds written `v<number(id)><suffix>`.
fn rename_values(source: &str, mut number: impl FnMut(&str) -> usize) -> String {
    let b = source.as_bytes();
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    // Translation phase 2: the first byte at or after `i` that does not start a line splice.
    let skip = |mut i: usize| {
        while b.get(i) == Some(&b'\\') {
            match b.get(i + 1) {
                Some(b'\n') => i += 2,
                Some(b'\r') if b.get(i + 2) == Some(&b'\n') => i += 3,
                _ => break,
            }
        }
        i
    };
    // The lexer reads spliced lines: `i` is always at a byte `skip` keeps, `next(i)` the one after.
    let next = |i: usize| skip(i + 1);
    let at = |i: usize| b.get(i).copied();
    let pair = |i: usize, two: &[u8; 2]| at(i) == Some(two[0]) && at(next(i)) == Some(two[1]);
    let mut out = String::with_capacity(source.len());
    // `line_start`: only whitespace and block comments since the line began (a `#` there starts
    // a directive). `member`: the last token (comments are not tokens) is `.` or `->`.
    // `directive`: in a preprocessor directive, which the next newline outside a comment ends.
    let (mut i, mut copied, mut line_start, mut member, mut directive) = (skip(0), 0, true, false, false);
    while let Some(c) = at(i) {
        if c == b'\n' {
            // A directive's `.` or `->` (`#define X p->`) has no member on the next line.
            member &= !directive;
            (line_start, directive) = (true, false);
            i = next(i);
            continue;
        }
        if c.is_ascii_whitespace() {
            i = next(i);
            continue;
        }
        if pair(i, b"/*") {
            i = next(next(i));
            while at(i).is_some() && !pair(i, b"*/") {
                i = next(i);
            }
            i = next(next(i));
            continue;
        }
        if pair(i, b"//") {
            while at(i).is_some_and(|c| c != b'\n') {
                i = next(i);
            }
            continue;
        }
        let first_on_line = std::mem::replace(&mut line_start, false);
        let after_member = std::mem::replace(&mut member, false);
        if c == b'#' && first_on_line {
            directive = true;
            i = next(i);
        } else if c == b'"' || c == b'\'' {
            i = next(i);
            while let Some(d) = at(i).filter(|&d| d != c && d != b'\n') {
                i = next(if d == b'\\' { next(i) } else { i });
            }
            if at(i) == Some(c) {
                i = next(i);
            }
        } else if c.is_ascii_digit() {
            // A number (C++ pp-number): digits, letters, `_`, `.`, a sign after an exponent
            // (`1e+5`, `0x1p-3`) and `'` digit separators (`1'000`), all copied.
            let mut last = c;
            i = next(i);
            while let Some(d) = at(i) {
                let sign = matches!(d, b'+' | b'-') && matches!(last, b'e' | b'E' | b'p' | b'P');
                let separator = d == b'\'' && at(next(i)).is_some_and(ident);
                if !(ident(d) || d == b'.' || sign || separator) {
                    break;
                }
                (last, i) = (d, next(i));
            }
        } else if ident(c) {
            let (start, mut end) = (i, i);
            while at(i).is_some_and(ident) {
                (end, i) = (i + 1, next(i));
            }
            let word = &source[start..end];
            let word = if word.contains('\\') { Cow::Owned(word.replace(['\\', '\r', '\n'], "")) } else { Cow::Borrowed(word) };
            let Some(id) = value_id(&word) else { continue };
            if after_member || directive {
                continue;
            }
            out.push_str(&source[copied..start]);
            out.push('v');
            out.push_str(&number(id).to_string());
            out.push_str(&word[1 + id.len()..]);
            copied = end;
        } else if pair(i, b"->") {
            member = true;
            i = next(next(i));
        } else {
            member = c == b'.';
            i = next(i);
        }
    }
    out.push_str(&source[copied..]);
    out
}

/// The id of a value name `word` (a whole identifier): `v<id>`, `v<id>_<digits>` or `v<id>_s`.
fn value_id(word: &str) -> Option<&str> {
    let rest = word.strip_prefix('v')?;
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    let suffix = &rest[digits..];
    let part = |k: &str| !k.is_empty() && k.bytes().all(|b| b.is_ascii_digit());
    (digits > 0 && (suffix.is_empty() || suffix == "_s" || suffix.strip_prefix('_').is_some_and(part))).then(|| &rest[..digits])
}

/// The printer's `entry` as it is kept: a source renamed canonically when `canonical`
/// (`VICTORY_SHADER_RT_OPT=1`), a refusal as it is.
pub(super) fn kept(entry: Entry, canonical: bool) -> Entry {
    match entry {
        Entry::Source(source) if canonical => Entry::Source(canonical_names(&source)),
        entry => entry,
    }
}

/// What [`read`] found at an entry's path.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Read {
    /// No entry (or no file to read).
    Missing,
    /// A file that [`cache::decode`] does not take whole: left in place for [`load_or_print`]
    /// to replace atomically ([`cache::store`]), so no reader ever sees the path empty in between.
    Damaged,
    Found(Entry),
}

/// The entry at `path`, read without changing anything on disk. Here, not beside
/// [`cache::load`] (which removes a damaged entry): `metal_direct_msl_cache.rs` is hashed into
/// [`cache::printer_version`], so an edit there would move every `.vmsl` key, `RT_OPT` off too.
pub(super) fn read(path: &Path) -> Read {
    let Ok(bytes) = crate::read_file(path) else { return Read::Missing };
    match cache::decode(&bytes) {
        Some(entry) => Read::Found(entry),
        None => {
            tracing::debug!(path = %path.display(), "unreadable direct MSL cache entry; printing again");
            Read::Damaged
        }
    }
}

/// What a `.vmsl` lookup came to.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Looked {
    /// The entry on disk (nothing translated or printed).
    Hit(Entry),
    /// Printed now (and written, when there is a folder and the write went through).
    Printed(Entry),
    /// The printer's answer says nothing about the program: never kept.
    Transient(String),
}

/// The `.vmsl` entry at `path` (`None`: no Metal cache folder), or else `print`'s answer, kept
/// there when it is the program's own (`Ok`). `print` gives `Err` for a transient answer.
///
/// An entry that does not decode, or (with `canonical`, `VICTORY_SHADER_RT_OPT=1`) a source
/// whose value names are not canonical, is never returned: the program is printed again and
/// its entry replaced atomically ([`cache::store`]), so a reader sees the bad entry or the new
/// one, never none. A transient answer leaves the bad entry for the next print to replace.
pub(super) fn load_or_print(path: Option<&Path>, canonical: bool, print: impl FnOnce() -> Result<Entry, String>) -> Looked {
    let found = path.map_or(Read::Missing, read);
    let bad = match found {
        Read::Found(Entry::Source(source)) if canonical && canonical_names(&source) != source => {
            STORES.note_bad(&STORES.noncanonical, "direct MSL .vmsl entry with non-canonical names: printing it again");
            true
        }
        Read::Found(entry) => {
            STORES.note(&STORES.hits);
            return Looked::Hit(entry);
        }
        Read::Damaged => {
            STORES.note_bad(&STORES.damaged, "damaged direct MSL .vmsl entry: printing it again");
            true
        }
        Read::Missing => false,
    };
    let entry = match print() {
        Ok(entry) => entry,
        Err(why) => return Looked::Transient(why),
    };
    match path {
        None => {
            STORES.note(&STORES.no_dir);
        }
        Some(path) => match cache::store(path, &entry) {
            Ok(()) => {
                STORES.note(&STORES.stored);
                if bad {
                    STORES.note(&STORES.repaired);
                }
            }
            Err(error) => {
                if STORES.note(&STORES.failed) == 0 {
                    tracing::warn!(%error, "direct MSL .vmsl entry not written: later runs print it again");
                }
            }
        },
    }
    Looked::Printed(entry)
}

/// How this process's `.vmsl` lookups went and its entries were kept. Writes count one per
/// print, so a program printed again (its entry gone, bad, or not written before) counts again,
/// and two threads that both miss a program first may both print and write it (the same bytes,
/// published atomically by [`cache::store`]) and count twice. They count writes, not programs.
pub(super) struct StoreStats {
    /// Entries read and used.
    hits: AtomicU64,
    /// Entries written (`repaired` included).
    stored: AtomicU64,
    /// Writes that replaced a `damaged` or `noncanonical` entry.
    repaired: AtomicU64,
    /// Entries read that did not decode.
    damaged: AtomicU64,
    /// Canonical-mode sources read whose names were not canonical.
    noncanonical: AtomicU64,
    failed: AtomicU64,
    no_dir: AtomicU64,
}

pub(super) static STORES: StoreStats = StoreStats::new();

impl StoreStats {
    const fn new() -> Self {
        const ZERO: AtomicU64 = AtomicU64::new(0);
        Self { hits: ZERO, stored: ZERO, repaired: ZERO, damaged: ZERO, noncanonical: ZERO, failed: ZERO, no_dir: ZERO }
    }

    /// Counts one on `counter`; its count before.
    fn note(&self, counter: &AtomicU64) -> u64 {
        counter.fetch_add(1, Ordering::Relaxed)
    }

    /// Counts a bad entry on `counter`, warning `what` for the first of its kind.
    fn note_bad(&self, counter: &AtomicU64, what: &str) {
        if self.note(counter) == 0 {
            tracing::warn!("{what}");
        }
    }

    /// `[vm-direct-msl] vmsl ...`: entries read and used, written, written over a bad one,
    /// read damaged or non-canonical, writes that failed and programs printed without a
    /// Metal cache folder.
    pub(super) fn line(&self) -> String {
        let n = |a: &AtomicU64| a.load(Ordering::Relaxed);
        format!(
            "[vm-direct-msl] vmsl hits={} stored={} repaired={} damaged={} noncanonical={} store_failed={} no_dir={}",
            n(&self.hits),
            n(&self.stored),
            n(&self.repaired),
            n(&self.damaged),
            n(&self.noncanonical),
            n(&self.failed),
            n(&self.no_dir),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::metal_direct_msl_mode::{asks, compute_on, mode_for};
    use super::*;
    use std::cell::Cell;
    use std::sync::{Mutex, MutexGuard, PoisonError};
    use victory_shader::msl::{Binding, Location, MathMode};

    /// Held by every test that looks up a `.vmsl` entry: they all count on [`STORES`], so a
    /// test reading a counter before and after its lookup sees only its own.
    static REPAIR_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn stores_lock() -> MutexGuard<'static, ()> {
        REPAIR_TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[test]
    fn names_are_renumbered_by_first_appearance() {
        let a = "uint v900, v12_0, v12_1;\nfloat v7_s[4];\nv900 = v12_0 + v12_1 * v7_s[0];\n";
        let b = "uint v3, v44_0, v44_1;\nfloat v5000_s[4];\nv3 = v44_0 + v44_1 * v5000_s[0];\n";
        let want = "uint v0, v1_0, v1_1;\nfloat v2_s[4];\nv0 = v1_0 + v1_1 * v2_s[0];\n";
        assert_eq!(canonical_names(a), want);
        assert_eq!(canonical_names(b), want, "the same program under other ids prints the same");
        assert_eq!(canonical_names(want), want, "idempotent");
    }

    #[test]
    fn only_value_names_are_renamed() {
        let text = "vm_rq3.reset(vm_heap_as(res, v9)); vm_g0[v9]; vm_d12; 0x1v; lv2; v2x; _v3; v; v9_s; vec<float, 4>";
        assert_eq!(
            canonical_names(text),
            "vm_rq3.reset(vm_heap_as(res, v0)); vm_g0[v0]; vm_d12; 0x1v; lv2; v2x; _v3; v; v0_s; vec<float, 4>"
        );
        assert_eq!(canonical_names(""), "");
        assert_eq!(canonical_names("v1"), "v0");
        assert_eq!(canonical_names("v"), "v");
    }

    /// Comments, literals, preprocessor lines, members and other identifiers are copied as they
    /// are; only value names around them move.
    #[test]
    fn text_outside_value_names_is_kept() {
        let text = concat!(
            "#include \"v42.h\"\n",
            "  #define VM_X(v5) v5 \\\n    + v6\n",
            "uint v30 = 1u; // v7 stays\n",
            "/* v8\n v9 */ v31 = v30;\n",
            "s = \"v42 \\\" v43\"; c = 'v'; e = 'v30'; d = '\\'';\n",
            "obj.v123 = p->v9 + q . v10 + v12_bar + v12_s2 + v12_ + v30_7 + v31_s[0];\n",
            "a # v30;\n",
            "f = 1.5e+3f + 0x1p-3 + 1'000 + 0x1.v2p+1 + 1.0v3 + .5f * v31;\n",
        );
        let want = concat!(
            "#include \"v42.h\"\n",
            "  #define VM_X(v5) v5 \\\n    + v6\n",
            "uint v0 = 1u; // v7 stays\n",
            "/* v8\n v9 */ v1 = v0;\n",
            "s = \"v42 \\\" v43\"; c = 'v'; e = 'v30'; d = '\\'';\n",
            "obj.v123 = p->v9 + q . v10 + v12_bar + v12_s2 + v12_ + v0_7 + v1_s[0];\n",
            "a # v0;\n",
            "f = 1.5e+3f + 0x1p-3 + 1'000 + 0x1.v2p+1 + 1.0v3 + .5f * v1;\n",
        );
        assert_eq!(canonical_names(text), want);
        assert_eq!(canonical_names(want), want, "idempotent");
        // An unterminated comment or literal runs to the end, unchanged.
        assert_eq!(canonical_names("v4 /* v5"), "v0 /* v5");
        assert_eq!(canonical_names("v4 \"v5"), "v0 \"v5");
        assert_eq!(canonical_names("v4 // v5"), "v0 // v5");
    }

    /// A member stays a member with comments between it and its `.` or `->`; a `#` after only
    /// block comments on its line starts a directive; a directive continues over `\r\n` too.
    #[test]
    fn comments_and_crlf_never_expose_protected_names() {
        let cases = [
            ("uint v72 = p-> /* field */ v42;", "uint v0 = p-> /* field */ v42;"),
            ("uint v72 = p. /* field */ v42;", "uint v0 = p. /* field */ v42;"),
            ("uint v72 = p->\n// field\n v42 + v42;", "uint v0 = p->\n// field\n v42 + v1;"),
            ("uint v72 = p . /* a */ /* b */ v42_s;", "uint v0 = p . /* a */ /* b */ v42_s;"),
            ("/* comment */ #define FOO v42\nv42;", "/* comment */ #define FOO v42\nv0;"),
            (" /* a */\t/* b\n */ #define FOO v42\nv42;", " /* a */\t/* b\n */ #define FOO v42\nv0;"),
            ("#define FOO \\\r\n v42\r\nv42;", "#define FOO \\\r\n v42\r\nv0;"),
            ("// v1 \\\r\n v42\r\nv42;", "// v1 \\\r\n v42\r\nv0;"),
            ("s = \"a \\\r\n v42\"; v42;", "s = \"a \\\r\n v42\"; v0;"),
            // Not members: a `.` or `->` with a token between, and a `#` after a token.
            ("p->x + v42; a.b v43; v44 /* c */ # v42", "p->x + v0; a.b v1; v2 /* c */ # v0"),
        ];
        for (text, want) in cases {
            assert_eq!(canonical_names(text), want, "{text:?}");
            assert_eq!(canonical_names(want), want, "idempotent: {want:?}");
        }
    }

    /// Line splices are removed before tokens are read (translation phase 2): a `\\` before `\n`
    /// or `\r\n` is a `\` and a splice, so a literal, `//` comment or directive goes on (or ends)
    /// as the joined line says, chained splices too; a block comment in a directive keeps the
    /// directive going over its newlines. Each `want` but the never-ending literal's compiles
    /// with only the canonical names declared (`g++ -fsyntax-only`): no name left as it was is code.
    #[test]
    fn line_splices_and_directive_comments_are_lexed_as_the_compiler_does() {
        let cases = [
            // `'\\<newline>n'` is `'\n'` and `"\\<newline>n"` is `"\n"`: what follows is code.
            ("c = '\\\\\r\nn'; v42 = v43;", "c = '\\\\\r\nn'; v0 = v1;"),
            ("c = '\\\\\nn'; v42 = v43;", "c = '\\\\\nn'; v0 = v1;"),
            ("s = \"\\\\\r\nn\"; v42 = v43;", "s = \"\\\\\r\nn\"; v0 = v1;"),
            ("s = \"\\\\\nn\"; v42 = v43;", "s = \"\\\\\nn\"; v0 = v1;"),
            // `'\\<newline>'` is `'\'`, a literal that never ends: nothing after it is code.
            ("c = '\\\\\r\n'; v42 = v43;", "c = '\\\\\r\n'; v42 = v43;"),
            // A `//` comment or directive ending in `\\` goes on over the next line.
            ("// a \\\\\r\n v42 = v43;\r\nv42 = v43;", "// a \\\\\r\n v42 = v43;\r\nv0 = v1;"),
            ("// a \\\\\n v42 = v43;\nv42 = v43;", "// a \\\\\n v42 = v43;\nv0 = v1;"),
            ("#define X \\\\\r\n v42\r\nv42 = v43;", "#define X \\\\\r\n v42\r\nv0 = v1;"),
            ("#define X \\\\\n v42\nv42 = v43;", "#define X \\\\\n v42\nv0 = v1;"),
            // Chained splices.
            ("// a \\\r\n\\\r\n v42\r\nv42 = v43;", "// a \\\r\n\\\r\n v42\r\nv0 = v1;"),
            ("#define X \\\\\n\\\n v42\nv42 = v43;", "#define X \\\\\n\\\n v42\nv0 = v1;"),
            // Splices inside a name, a comment's delimiters, `->` and after `.`.
            (
                "v4\\\r\n2 = v42 /\\\n* v43 *\\\n/ + p-\\\n>v44 + q.\\\r\nv45 + v46;",
                "v0 = v0 /\\\n* v43 *\\\n/ + p-\\\n>v44 + q.\\\r\nv45 + v1;",
            ),
            // A block comment over lines in a directive; a `/*` in a directive's literal.
            ("#define FIELD /* multi\n*/ v42\nv42 = v43;", "#define FIELD /* multi\n*/ v42\nv0 = v1;"),
            ("#define FIELD /* multi\r\n*/ v42 // c\r\nv42 = v43;", "#define FIELD /* multi\r\n*/ v42 // c\r\nv0 = v1;"),
            ("#define S \"a/*b\"\nv42 = v43; /* */ v44 = 1;", "#define S \"a/*b\"\nv0 = v1; /* */ v2 = 1;"),
        ];
        for (text, want) in cases {
            assert_eq!(canonical_names(text), want, "{text:?}");
            assert_eq!(canonical_names(want), want, "idempotent: {want:?}");
        }
    }

    /// A directive ending in `.` or `->` leaves no member for the next line, LF or CRLF. Each
    /// `want` compiles with only the canonical names declared (`g++ -fsyntax-only`).
    #[test]
    fn a_directive_ending_in_a_member_access_ends_it() {
        for access in ["->", "."] {
            for eol in ["\n", "\r\n"] {
                let text = format!("#define X p{access}{eol}void f() {{ int v42; v42 = 1; }}{eol}");
                let want = format!("#define X p{access}{eol}void f() {{ int v0; v0 = 1; }}{eol}");
                assert_eq!(canonical_names(&text), want, "{text:?}");
                assert_eq!(canonical_names(&want), want, "idempotent: {want:?}");
            }
        }
        // Not in a directive, a member goes on over the newline.
        assert_eq!(canonical_names("v1 = p->\nv42;"), "v0 = p->\nv42;");
    }

    /// Bounded exhaustive check against an oracle built from the tokens themselves: every
    /// sequence of up to three tokens (comments, literals, numbers, preprocessor lines, members,
    /// other identifiers and value names over two ids, joined by a space) renames exactly its
    /// value-name tokens, by first appearance, and copies every other byte.
    #[test]
    fn every_short_token_sequence_renames_exactly_its_value_names() {
        // (text with `@` for the id, whether it is a value name). A token ends with `\n` when
        // what follows it must start a line.
        let kinds: &[(&str, bool)] = &[
            ("v@", true),
            ("v@_0", true),
            ("v@_s", true),
            ("obj.v@", false),
            ("p->v@", false),
            ("v@x", false),
            ("_v@", false),
            ("vm_rq@", false),
            ("v@_foo", false),
            ("// v@\n", false),
            ("/* v@ */", false),
            ("\"v@ \\\" v@\"", false),
            ("'v@'", false),
            ("0x@v", false),
            ("1.5e+@f", false),
            ("1'@v", false),
            ("\n#define V v@ \\\n v@\n", false),
            ("p-> /* f */ v@", false),
            ("obj. /* f */ v@", false),
            ("\n/* c */ #define V v@\n", false),
            ("\n#define V \\\r\n v@\r\n", false),
            ("\n#define V p->\n", false),
            ("\n#define V p.\r\n", false),
        ];
        let tokens: Vec<(String, Option<&str>)> = kinds
            .iter()
            .flat_map(|&(text, value)| ["7", "12"].map(|id| (text.replace('@', id), value.then_some(id))))
            .collect();
        let mut seqs: Vec<Vec<usize>> = vec![vec![]];
        let mut checked = 0;
        for _ in 0..3 {
            seqs = seqs.iter().flat_map(|s| (0..tokens.len()).map(move |t| [s.clone(), vec![t]].concat())).collect();
            for seq in &seqs {
                let (mut text, mut want, mut ids) = (String::new(), String::new(), Vec::new());
                for &t in seq {
                    let (token, value) = &tokens[t];
                    text.push_str(token);
                    text.push(' ');
                    match value {
                        Some(id) => {
                            let n = ids.iter().position(|x| x == id).unwrap_or_else(|| {
                                ids.push(*id);
                                ids.len() - 1
                            });
                            want.push_str(&token.replacen(id, &n.to_string(), 1));
                        }
                        None => want.push_str(token),
                    }
                    want.push(' ');
                }
                assert_eq!(canonical_names(&text), want, "{text:?}");
                checked += 1;
            }
        }
        assert_eq!(checked, 46 + 46 * 46 + 46 * 46 * 46);
    }

    /// Distinct names stay distinct (the renaming is a bijection on the ids it meets).
    #[test]
    fn renaming_never_merges_two_names() {
        let ids = [0u32, 1, 2, 10, 11, 100, 7, 70, 700, 3];
        let text: String = ids.iter().map(|i| format!("v{i} v{i}_0 v{i}_s ")).collect();
        let renamed = canonical_names(&text);
        let names: Vec<_> = renamed.split_whitespace().collect();
        let distinct: std::collections::HashSet<_> = names.iter().collect();
        assert_eq!(distinct.len(), names.len());
        assert_eq!(names.len(), 3 * ids.len());
    }

    #[test]
    fn refusals_and_plain_sources_are_kept_as_printed() {
        let source = Entry::Source("v9 = v8;".into());
        assert_eq!(kept(source.clone(), false), source, "RT_OPT off: unchanged");
        assert_eq!(kept(source, true), Entry::Source("v0 = v1;".into()));
        let refused = Entry::Refused("v9 is refused".into());
        assert_eq!(kept(refused.clone(), true), refused);
    }

    /// The `.vmsl` key of a ray-query program as `source` computes it under `mode` and RT_OPT.
    fn key(mode: Option<&str>, rt_opt: bool) -> Option<blake3::Hash> {
        let mode = mode_for(mode);
        let on = compute_on(mode, rt_opt) && asks(mode, || true);
        on.then(|| {
            let printer = [7u8; 32];
            let version = source_version(&printer, Addr::Wide, rt_opt);
            let layout = [Location { binding: Binding::UserData, offset: 0 }, Location { binding: Binding::RootSrv(255), offset: 8 }];
            cache::key(&version, b"DXBC allocateRayQuery", &layout, [32, 1, 1], MathMode::Safe)
        })
    }

    /// W12-179: under `rt_only` + RT_OPT=1 a ray-query program's entry is written on the first
    /// run and read on the next (no print), from the same file `1` + RT_OPT=1 uses; off writes
    /// and reads nothing.
    #[test]
    fn rt_only_writes_its_entry_and_hits_it_next_run() {
        let _stores = stores_lock();
        let dir = tempfile::tempdir().unwrap();
        let rt_only = key(Some("rt_only"), true).expect("rt_only with RT_OPT asks a ray-query program");
        assert_eq!(Some(rt_only), key(Some("1"), true), "the same entry as 1");
        assert_eq!(key(Some("rt_only"), false), None, "rt_only without RT_OPT is off");
        assert_eq!(key(None, true), None, "off");
        let path = cache::path(dir.path(), &rt_only);
        let printed = Cell::new(0);
        let print = || {
            printed.set(printed.get() + 1);
            Ok(kept(Entry::Source("kernel void vm_main() { uint v41 = 0u; v41 += v41; }".into()), true))
        };
        let first = load_or_print(Some(&path), true, print);
        let source = Entry::Source("kernel void vm_main() { uint v0 = 0u; v0 += v0; }".into());
        assert_eq!(first, Looked::Printed(source.clone()));
        assert!(path.is_file(), "the first run writes the entry");
        // The next run (a fresh lookup of the same key): read, never printed.
        assert_eq!(load_or_print(Some(&path), true, print), Looked::Hit(source));
        assert_eq!(printed.get(), 1);
        // `1` + RT_OPT reads the same entry.
        let one = cache::path(dir.path(), &key(Some("1"), true).unwrap());
        assert!(matches!(load_or_print(Some(&one), true, || unreachable!()), Looked::Hit(_)));
    }

    #[test]
    fn refusals_are_kept_and_transients_are_not() {
        let _stores = stores_lock();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("refused.vmsl");
        let refused = Entry::Refused("ray flags past the printed set".into());
        assert_eq!(load_or_print(Some(&path), false, || Ok(refused.clone())), Looked::Printed(refused.clone()));
        assert_eq!(load_or_print(Some(&path), false, || unreachable!()), Looked::Hit(refused));
        let other = dir.path().join("transient.vmsl");
        assert_eq!(load_or_print(Some(&other), false, || Err("budget".into())), Looked::Transient("budget".into()));
        assert!(!other.exists());
    }

    /// No folder: printed every time, counted as such. A folder that cannot be written: printed,
    /// counted as a failed store, never a hit.
    #[test]
    fn entries_without_a_folder_or_write_are_counted() {
        let _stores = stores_lock();
        let before = STORES.line();
        let source = Entry::Source("v1".into());
        assert_eq!(load_or_print(None, false, || Ok(source.clone())), Looked::Printed(source.clone()));
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("no-such-folder").join("x.vmsl");
        assert_eq!(load_or_print(Some(&missing), false, || Ok(source.clone())), Looked::Printed(source.clone()));
        assert_eq!(load_or_print(Some(&missing), false, || Ok(source.clone())), Looked::Printed(source));
        let after = STORES.line();
        assert_ne!(before, after);
        assert!(after.starts_with("[vm-direct-msl] vmsl hits="), "{after}");
    }

    /// A damaged entry, or under RT_OPT a source whose names are not canonical (written before
    /// W12-179, or by hand), is never used: the program is printed again and the entry replaced
    /// in place, the path holding a file throughout. Counted as such. Without RT_OPT a source is
    /// used as it is.
    #[test]
    fn bad_entries_are_printed_again_and_replaced_in_place() {
        let _stores = stores_lock();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.vmsl");
        let canonical = Entry::Source("kernel void vm_main() { uint v0 = 0u; v0 += v0; }".into());
        let print = || Ok(canonical.clone());
        let n = |a: &AtomicU64| a.load(Ordering::Relaxed);
        for (bad, counter) in [
            (cache::encode(&Entry::Source("kernel void vm_main() { uint v41 = 0u; v41 += v41; }".into())), &STORES.noncanonical),
            (b"VMSC-damaged".to_vec(), &STORES.damaged),
        ] {
            std::fs::write(&path, &bad).unwrap();
            let (seen, repaired, stored) = (n(counter), n(&STORES.repaired), n(&STORES.stored));
            // A transient answer leaves the bad entry for the next print.
            assert_eq!(load_or_print(Some(&path), true, || Err("budget".into())), Looked::Transient("budget".into()));
            assert_eq!(std::fs::read(&path).unwrap(), bad);
            assert_eq!(load_or_print(Some(&path), true, print), Looked::Printed(canonical.clone()));
            assert!(n(counter) >= seen + 2, "both bad reads are counted");
            assert!(n(&STORES.repaired) > repaired && n(&STORES.stored) > stored, "the repair is counted");
            assert_eq!(read(&path), Read::Found(canonical.clone()));
            let hits = n(&STORES.hits);
            assert_eq!(load_or_print(Some(&path), true, || unreachable!()), Looked::Hit(canonical.clone()));
            assert!(n(&STORES.hits) > hits, "a hit is counted");
        }
        // RT_OPT off keeps every source byte as printed, entries too.
        let printed = Entry::Source("v41 = v41;".into());
        cache::store(&path, &printed).unwrap();
        assert_eq!(load_or_print(Some(&path), false, || unreachable!()), Looked::Hit(printed));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1, "no temporary file is left behind");
    }

    /// A program whose first write failed (or whose entry went) is written by the next print
    /// once its folder takes it, and read from there after: the path `source` takes for a
    /// program it already knows.
    #[test]
    fn a_failed_store_is_repaired_by_the_next_print() {
        let _stores = stores_lock();
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("metal");
        let path = folder.join("x.vmsl");
        let source = Entry::Source("kernel void vm_main() { uint v0 = 0u; }".into());
        let printed = Cell::new(0);
        let print = || {
            printed.set(printed.get() + 1);
            Ok(source.clone())
        };
        let failed = STORES.failed.load(Ordering::Relaxed);
        assert_eq!(load_or_print(Some(&path), false, print), Looked::Printed(source.clone()));
        assert!(!path.exists());
        assert!(STORES.failed.load(Ordering::Relaxed) > failed, "the failed write is counted");
        std::fs::create_dir(&folder).unwrap();
        let stored = STORES.stored.load(Ordering::Relaxed);
        assert_eq!(load_or_print(Some(&path), false, print), Looked::Printed(source.clone()));
        assert!(path.is_file(), "the second print writes the entry");
        assert!(STORES.stored.load(Ordering::Relaxed) > stored, "the write is counted");
        assert_eq!(load_or_print(Some(&path), false, print), Looked::Hit(source.clone()));
        assert_eq!(printed.get(), 2, "the third lookup reads it");
        // Removed later: written again.
        std::fs::remove_file(&path).unwrap();
        assert_eq!(load_or_print(Some(&path), false, print), Looked::Printed(source.clone()));
        assert_eq!(load_or_print(Some(&path), false, print), Looked::Hit(source));
        assert_eq!(printed.get(), 3);
    }

    /// W12-179c: `RT_OPT` off keeps 880369ca's `.vmsl` key derivation with the real printer
    /// version. [`cache::printer_version`] hashes `metal_direct_msl_cache.rs` itself, so that
    /// file's bytes are pinned here by their BLAKE3 and the version is still derived the way
    /// 880369ca derived it. Wave 12.7 moved the pin once: W12-196 (the DXIL/MSL source split),
    /// W12-201b (the narrowing's own version) and W12-212b (the pixel forms) edit the file, and
    /// the translator's sources changed too, so every `.vmsl` key moved with that wave.
    /// W12-227 moved it again: its test there leaves `msl/lean.rs` out as it does `msl/narrow.rs`,
    /// and the printer's own sources changed with it. W12-242 moved it once more, leaving
    /// `msl/fast_bounds.rs` out the same way. W12-255/W12-265/W12-284/W12-294/W12-316 moved it again, leaving
    /// `msl/tex_read.rs`, `msl/bool_fold.rs`, `msl/agx_uniform.rs`, `msl/agx_vec_ballot.rs`, and `msl/bounds_v3.rs`
    /// out the same way.
    #[test]
    fn rt_opt_off_keeps_the_real_880369ca_keys() {
        const CACHE_RS_PINNED: &str = "d936bbc2e2a59facabceb31f1af3efb744c1ef2be7429adda1b74e906b40880d";
        let cache_rs = include_str!("metal_direct_msl_cache.rs");
        assert_eq!(
            blake3::hash(cache_rs.as_bytes()).to_hex().as_str(),
            CACHE_RS_PINNED,
            "metal_direct_msl_cache.rs is hashed into every .vmsl key: an edit there moves the keys of RT_OPT off"
        );
        // 880369ca's derivation, spelled out (its entry FORMAT is 1).
        let mut hash = blake3::Hasher::new_derive_key("victory-gpu direct MSL printer version");
        for source in victory_shader::sources().chain([cache_rs]) {
            hash.update(&(source.len() as u64).to_le_bytes());
            hash.update(source.as_bytes());
        }
        hash.update(victory_shader::DEPENDENCY_HASH.as_bytes());
        hash.update(&[1]);
        let printer = cache::printer_version();
        assert_eq!(printer, hash.finalize().as_bytes());
        let layout = [Location { binding: Binding::UserData, offset: 0 }, Location { binding: Binding::RootSrv(3), offset: 8 }];
        for addr in [Addr::Wide, Addr::U32] {
            let before = match addr {
                Addr::Wide => *printer,
                Addr::U32 => *blake3::keyed_hash(printer, b"direct MSL u32 buffer addressing v1").as_bytes(),
            };
            for math in [MathMode::Safe, MathMode::Fast] {
                let key = |v: &[u8; 32]| cache::key(v, b"DXBC allocateRayQuery", &layout, [64, 1, 1], math);
                let (now, then) = (key(&source_version(printer, addr, false)), key(&before));
                assert_eq!(now, then, "{addr:?} {math:?}");
                let dir = Path::new("metal");
                assert_eq!(cache::path(dir, &now), cache::path(dir, &then));
                assert_eq!(cache::air_path(dir, &now), cache::air_path(dir, &then));
            }
        }
    }

    /// W12-179: canonical value names moved the ray-query tag to `v2`. `RT_OPT` off keeps the
    /// `.vmsl` key (and `.dmsl.metallib` name) and the direct stem of 880369ca; on, the key and
    /// the stem leave the ones written with names as printed (`v1`, `-rtopt`), and `rt_only`
    /// and `1` still share them.
    #[test]
    fn canonical_names_move_only_the_rt_opt_keys() {
        use super::super::metal_archive_files::{archive_file_name, compute_archive_prefix};
        let printer = [7u8; 32];
        let layout = [Location { binding: Binding::UserData, offset: 0 }];
        let vmsl = |version: &[u8; 32]| cache::key(version, b"DXBC allocateRayQuery", &layout, [64, 1, 1], MathMode::Safe);
        // 880369ca's derivation, tags spelled out.
        let u32_v = |p: &[u8; 32]| *blake3::keyed_hash(p, b"direct MSL u32 buffer addressing v1").as_bytes();
        let pre = |p: &[u8; 32], addr: Addr, rays: bool| {
            let v = if addr == Addr::U32 { u32_v(p) } else { *p };
            if rays { *blake3::keyed_hash(&v, b"direct MSL ray queries v1").as_bytes() } else { v }
        };
        let dir = std::path::Path::new("metal");
        for addr in [Addr::Wide, Addr::U32] {
            // RT_OPT unset or `0` is `rays == false`.
            assert_eq!(vmsl(&source_version(&printer, addr, false)), vmsl(&pre(&printer, addr, false)), "{addr:?}");
            let (now, before) = (vmsl(&source_version(&printer, addr, true)), vmsl(&pre(&printer, addr, true)));
            assert_ne!(now, before, "{addr:?}: RT_OPT=1 never reads a pre-canonical entry");
            assert_ne!(cache::path(dir, &now), cache::path(dir, &before));
            assert_ne!(cache::air_path(dir, &now), cache::air_path(dir, &before));
        }
        // `rt_only` and `1` under RT_OPT=1: one key, one stem (neither reads the mode).
        let on = |mode| {
            assert!(compute_on(mode_for(Some(mode)), true), "{mode}");
            (vmsl(&source_version(&printer, Addr::Wide, true)), compute_archive_prefix(true, false, true))
        };
        assert_eq!(on("rt_only"), on("1"));
        for flags in [false, true] {
            assert_ne!(compute_archive_prefix(true, flags, true), compute_archive_prefix(true, flags, false));
            assert!(compute_archive_prefix(true, flags, true).ends_with("-rtopt2"));
        }
        assert_eq!(archive_file_name(compute_archive_prefix(true, false, false), 0, true), "compute-pso-dmsl-v2-0.metallib");
    }

    /// W12-179 corpus check: `VICTORY_DMSL_CANON=<dir a>:<dir b>`, two directories of the same
    /// programs' sources printed by two processes (`rt_census`'s `VICTORY_RT_CENSUS_MSL`). Every
    /// pair is exactly the same text once renamed, and renaming changes nothing but value names
    /// (with every value name masked, the source and its renaming are the same bytes).
    #[test]
    #[ignore = "reads two printed corpora (VICTORY_DMSL_CANON)"]
    fn printed_corpora_are_the_same_once_renamed() {
        let Ok(dirs) = std::env::var("VICTORY_DMSL_CANON") else { return };
        let (a, b) = dirs.split_once(':').expect("<dir a>:<dir b>");
        let (mut same, mut raw_differ) = (0, 0);
        for file in std::fs::read_dir(a).unwrap() {
            let path = file.unwrap().path();
            if path.extension().is_none_or(|e| e != "metal") {
                continue;
            }
            let x = std::fs::read_to_string(&path).unwrap();
            let y = std::fs::read_to_string(Path::new(b).join(path.file_name().unwrap())).unwrap();
            raw_differ += usize::from(x != y);
            let (cx, cy) = (canonical_names(&x), canonical_names(&y));
            assert_eq!(cx, cy, "{}", path.display());
            let mask = |t: &str| rename_values(t, |_| 0);
            assert_eq!(mask(&x), mask(&cx), "only value names move: {}", path.display());
            same += 1;
        }
        println!("canonical: {same} programs the same, {raw_differ} differed as printed");
    }
}
