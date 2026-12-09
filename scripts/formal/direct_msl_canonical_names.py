#!/usr/bin/env python3
"""W12-179 direct MSL canonical value names under `VICTORY_SHADER_RT_OPT=1`: key separation
checked from this checkout's sources, then mutation kills against the host tests.

Static part (no build). Read from the sources, not retyped:
  * `source_version` keeps `Addr::Wide` without rays as the printer's own version and the
    `Addr::U32` tag of 880369ca, so `RT_OPT` unset or `0` keeps every `.vmsl` key and
    `.dmsl.metallib` name;
  * the ray-query tag (`RAYS_TAG`) is not 880369ca's `direct MSL ray queries v1`, so no entry
    or library written with names as printed is read under `RT_OPT=1`;
  * `compute_archive_prefix` gives the direct stems without rays as before and with rays
    `-rtopt2` stems apart from 880369ca's `-rtopt`; MSC's stems never move;
  * the `rt_only` and `1` paths share the key: `source` derives it without reading the mode;
  * `metal_direct_msl_cache.rs` is hashed into `printer_version`. Its bytes no longer match
    880369ca's (W12-196, W12-201b and W12-212b of Wave 12.7 edit it, which moved every `.vmsl`
    key once). The host test `rt_opt_off_keeps_the_real_880369ca_keys` pins them by BLAKE3
    (`CACHE_RS_PINNED`) and spells out 880369ca's derivation. This part checks that the pin and
    the derivation are there and agree with `printer_version_of`, that the pin is a live
    `#[test]` (not ignored or compiled out), and hashes cache.rs's raw bytes itself (BLAKE3, below) against
    `CACHE_RS_PINNED`. Static mutants (a pin without `#[test]`, an ignored pin, one byte of
    cache.rs changed, one LF of it made CRLF, the pin under `#[cfg_attr(test, ignore)]` or
    `#[cfg(any())]` across a blank line or comment, the pin's `#[test]` inside `/* */`,
    `#[cfg(any())]` behind a block comment holding `;`, `#[test]` only inside a `#[doc = ".."]`
    string) must fail these checks; comments and string contents (every prefix: `b`, `c`, `r#`,
    `br#`, `cr#`) are blanked before the attributes are read, and a `cr#".."#` holding `"/*`
    before the pin must pass. They run in memory, also under `--static-only`.

Mutation part. Each mutant edits one link of the lexer (`rename_values`, `value_id`), the
`.vmsl` repair (`load_or_print`, `read`) or the keys, and the host tests
(`cargo test -p victory-gpu --lib`, the direct MSL and archive name tests) must fail on it.
The checkout is restored after every mutant, also on interrupt.

Run: PYTHONDONTWRITEBYTECODE=1 python3 scripts/formal/direct_msl_canonical_names.py [--static-only] [--only N]
"""
import argparse
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
BACKEND = "crates/victory-gpu/src/backend/"
ENTRY = BACKEND + "metal_direct_msl_entry.rs"
CACHE = BACKEND + "metal_direct_msl_cache.rs"
FILES = BACKEND + "metal_archive_files.rs"
DIRECT = BACKEND + "metal_direct_msl.rs"
OLD_RAYS_TAG = "direct MSL ray queries v1"
OLD_U32_TAG = "direct MSL u32 buffer addressing v1"


def read(rel):
    return (ROOT / rel).read_text()


def read_raw(rel):
    """The file's bytes as `include_str!` sees them: `read_text` turns CRLF into LF."""
    return (ROOT / rel).read_bytes()


STRING = re.compile(r'[bc]?(r(#*))?"')
CHAR = re.compile(r"'(\\.[^']*|[^\\'])'", re.S)


def blank_comments_and_strings(text):
    """`text` with every Rust comment (line, and nested block) and the contents of every string
    literal (`"`, `b"`, `c"`, `r#"`, `br#"`, `cr#"`; quotes kept) turned into spaces, newlines kept:
    offsets do not move. `//` and `/*` inside char literals stay."""
    out, i, n = list(text), 0, len(text)
    ident = lambda k: k >= 0 and (text[k].isalnum() or text[k] == "_")

    def blank(start, end):
        for k in range(start, end):
            out[k] = text[k] if text[k] == "\n" else " "
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            while i < n and text[i] != "\n":
                out[i] = " "
                i += 1
        elif text.startswith("/*", i):
            depth = 0
            while i < n:
                if text.startswith("/*", i):
                    depth, step = depth + 1, 2
                elif text.startswith("*/", i):
                    depth, step = depth - 1, 2
                else:
                    step = 1
                for k in range(i, min(i + step, n)):
                    out[k] = text[k] if text[k] == "\n" else " "
                i += step
                if depth == 0:
                    break
        elif (c == '"' or not ident(i - 1)) and (m := STRING.match(text, i)):
            i += len(m.group(0))
            if m.group(1):
                end = text.find('"' + m.group(2), i)
                end = n if end < 0 else end
            else:
                end = i
                while end < n and text[end] != '"':
                    end += 2 if text[end] == "\\" else 1
                end = min(end, n)
            blank(i, end)
            i = end + 1 + len(m.group(2) or "")
        elif c == "'" and (m := CHAR.match(text, i)):
            i += len(m.group(0))
        else:
            i += 1
    return "".join(out)


def attribute_block(text, at):
    """The lines of attributes, comments and blank lines between the item ending before `at` and
    `at`, comments dropped first: every live attribute of the item at `at`, multi-line ones too."""
    block = []
    for line in reversed(blank_comments_and_strings(text[:at]).splitlines()):
        code = line.strip()
        if code.endswith(("{", "}", ";")):
            break
        block.append(code)
    return " ".join(reversed(block))


# BLAKE3 (hash mode, 32-byte output), after the reference implementation: this host's Python
# has no blake3 module, and the check must not trust the Rust test to hash the file it pins.
B3_IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)
B3_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
CHUNK_START, CHUNK_END, PARENT, ROOT_FLAG = 1, 2, 4, 8
M32 = 0xFFFFFFFF


def b3_compress(cv, block, counter, block_len, flags):
    m = list(int.from_bytes(block[i:i + 4], "little") for i in range(0, 64, 4))
    v = list(cv) + list(B3_IV[:4]) + [counter & M32, counter >> 32, block_len, flags]
    rotr = lambda x, n: ((x >> n) | (x << (32 - n))) & M32

    def g(a, b, c, d, x, y):
        v[a] = (v[a] + v[b] + x) & M32; v[d] = rotr(v[d] ^ v[a], 16)
        v[c] = (v[c] + v[d]) & M32; v[b] = rotr(v[b] ^ v[c], 12)
        v[a] = (v[a] + v[b] + y) & M32; v[d] = rotr(v[d] ^ v[a], 8)
        v[c] = (v[c] + v[d]) & M32; v[b] = rotr(v[b] ^ v[c], 7)
    for r in range(7):
        g(0, 4, 8, 12, m[0], m[1]); g(1, 5, 9, 13, m[2], m[3]); g(2, 6, 10, 14, m[4], m[5]); g(3, 7, 11, 15, m[6], m[7])
        g(0, 5, 10, 15, m[8], m[9]); g(1, 6, 11, 12, m[10], m[11]); g(2, 7, 8, 13, m[12], m[13]); g(3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[i] for i in B3_PERM]
    return [v[i] ^ v[i + 8] for i in range(8)]


def blake3_hex(data):
    """BLAKE3 of `data`, as `blake3::hash(..).to_hex()`."""
    def chunk_output(chunk, counter):
        # (cv, last block, its length, flags): the last block is compressed by the caller.
        cv = list(B3_IV)
        blocks = [chunk[i:i + 64] for i in range(0, len(chunk), 64)] or [b""]
        for k, block in enumerate(blocks[:-1]):
            cv = b3_compress(cv, block, counter, 64, CHUNK_START if k == 0 else 0)
        last = blocks[-1]
        return cv, last.ljust(64, b"\0"), counter, len(last), (CHUNK_START if len(blocks) == 1 else 0) | CHUNK_END

    def parent_output(left, right):
        block = b"".join(w.to_bytes(4, "little") for w in left + right)
        return list(B3_IV), block, 0, 64, PARENT

    def cv_of(out):
        return b3_compress(*out)

    chunks = [data[i:i + 1024] for i in range(0, len(data), 1024)] or [b""]
    stack = []  # chaining values of complete subtrees, merged as the reference does
    for n, chunk in enumerate(chunks):
        out = chunk_output(chunk, n)
        if n == len(chunks) - 1:
            break
        cv, total = cv_of(out), n + 1
        while total & 1 == 0:
            cv = cv_of(parent_output(stack.pop(), cv))
            total >>= 1
        stack.append(cv)
    while stack:
        out = parent_output(stack.pop(), cv_of(out))
    cv, block, counter, block_len, flags = out
    words = b3_compress(cv, block, counter, block_len, flags | ROOT_FLAG)
    return b"".join(w.to_bytes(4, "little") for w in words).hex()


B3_VECTORS = {
    b"": "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
    b"abc": "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85",
}


def in_order(text, steps):
    """Each of `steps` occurs in `text` after the one before it."""
    at = 0
    for step in steps:
        found = text.find(step, at)
        assert found >= 0, f"{step!r} missing or out of order"
        at = found + len(step)


def static_checks(read=read, read_raw=read_raw, quiet=False):
    entry, files, direct = read(ENTRY), read(FILES), read(DIRECT)
    body = entry[entry.index("pub(super) fn source_version("):]
    body = body[: body.index("\n}\n")]
    assert "Addr::Wide => *version," in body, "Wide without rays must keep the printer's version"
    assert f'Addr::U32 => *blake3::keyed_hash(version, b"{OLD_U32_TAG}")' in body, "u32 tag moved"
    assert "if rays { *blake3::keyed_hash(&version, RAYS_TAG).as_bytes() } else { version }" in body, body
    tag = re.search(r'pub\(super\) const RAYS_TAG: &\[u8\] = b"([^"]*)";', entry).group(1)
    assert tag != OLD_RAYS_TAG and tag, f"RAYS_TAG {tag!r} reads pre-canonical entries"
    assert entry.count(OLD_RAYS_TAG) == 1, "880369ca's tag is spelled only in the test that compares"

    arms = dict(
        ((d == "true", f == "true", r), stem)
        for d, f, r, stem in re.findall(r'\((true|false), (true|false), (true|false|_)\) => "([^"]+)"', files)
    )
    want = {
        (False, False, "_"): "compute-pso",
        (False, True, "_"): "compute-pso-flags",
        (True, False, "false"): "compute-pso-dmsl-v2",
        (True, True, "false"): "compute-pso-dmsl-v2-flags",
    }
    for k, v in want.items():
        assert arms.get(k) == v, f"stem {k} moved: {arms.get(k)}"
    for flags in (False, True):
        stem = arms[(True, flags, "true")]
        assert stem.endswith("-rtopt2") and stem != arms[(True, flags, "false")], stem
        assert not stem.endswith("-rtopt"), stem
    assert len(set(arms.values())) == len(arms) == 6, arms
    assert "match (direct, flags, rays && direct)" in files, "MSC stems must ignore rays"

    src = direct[direct.index("pub(super) fn source("):]
    src = src[: src.index("\n}\n")]
    assert "mode" not in re.sub(r"//.*", "", src).replace("math_mode", ""), "source reads the mode"
    assert src.count("entry::load_or_print(path.as_deref(), options.rays, print_now)") == 2, src
    cache = read(CACHE)
    pin = entry[entry.index("fn rt_opt_off_keeps_the_real_880369ca_keys()"):]
    pin = pin[: pin.index("\n    }\n")]
    assert re.search(r'const CACHE_RS_PINNED: &str = "[0-9a-f]{64}";', pin), "the cache.rs bytes are not pinned"
    assert 'let cache_rs = include_str!("metal_direct_msl_cache.rs");' in pin, "the pin reads another file"
    assert "blake3::hash(cache_rs.as_bytes()).to_hex().as_str()," in pin, "the pin does not hash cache.rs"
    # The test's spelled-out derivation is the one printer_version_of makes.
    derive = 'blake3::Hasher::new_derive_key("victory-gpu direct MSL printer version");'
    common = ["hash.update(&(source.len() as u64).to_le_bytes());", "hash.update(source.as_bytes());",
              "hash.update(victory_shader::DEPENDENCY_HASH.as_bytes());"]
    in_order(pin, [derive, "for source in victory_shader::sources().chain([cache_rs]) {", *common, "hash.update(&[1]);"])
    body = cache[cache.index("fn printer_version_of<'a>("):]
    body = body[: body.index("\n}\n")]
    in_order(body, [derive, 'for source in sources.chain([include_str!("metal_direct_msl_cache.rs")]) {', *common,
                    "hash.update(&[FORMAT]);"])
    assert re.search(r"^const FORMAT: u8 = 1;$", cache, re.M), "the entry FORMAT is not 880369ca's 1"
    # The pin runs: a `#[test]` among its attributes, not ignored or compiled out.
    at = entry.index("    fn rt_opt_off_keeps_the_real_880369ca_keys()")
    attrs = attribute_block(entry, at)
    assert "#[test]" in attrs, f"the pin is no test: {attrs}"
    assert "ignore" not in attrs and "cfg" not in attrs, f"the pin does not run: {attrs}"
    assert re.search(r"^#\[cfg\(test\)\]\nmod tests \{", entry[:at], re.M), "the pin's module is not the tests"
    # The pin is cache.rs's BLAKE3, hashed here.
    pinned = re.search(r'const CACHE_RS_PINNED: &str = "([0-9a-f]{64})";', pin).group(1)
    for data, want in B3_VECTORS.items():
        assert blake3_hex(data) == want, f"BLAKE3 of {data!r}"
    actual = blake3_hex(read_raw(CACHE))
    assert actual == pinned, f"cache.rs hashes to {actual}, CACHE_RS_PINNED is {pinned}"
    if not quiet:
        print(f"static: keys and stems as required; cache.rs pinned by CACHE_RS_PINNED ({pinned[:12]}, hashed here) "
              "in a live #[test] with 880369ca's derivation")


def flip_comment_byte(text):
    """One byte of the first comment past the middle of `text`, flipped: no anchor moves."""
    at = text.index("// ", len(text) // 2) + 3
    return text[:at] + chr(ord(text[at]) ^ 1) + text[at + 1:]


# (file, mutate, what it breaks, the check that must kill it): static mutants, applied in memory.
PIN = "    #[test]\n    fn rt_opt_off_keeps_the_real_880369ca_keys()"
STATIC_MUTANTS = [
    (ENTRY, lambda t: t.replace(PIN, PIN.replace("#[test]\n    ", ""), 1), "the pin without #[test]", "the pin is no test"),
    (ENTRY, lambda t: t.replace(PIN, PIN.replace("#[test]", "#[test]\n    #[ignore]"), 1), "the pin ignored",
     "the pin does not run"),
    (CACHE, lambda t: t + "\n", "one byte appended to cache.rs", "cache.rs hashes to"),
    (CACHE, flip_comment_byte, "one byte of cache.rs flipped", "cache.rs hashes to"),
    (CACHE, lambda t: t.replace("\n", "\r\n", 1), "one LF of cache.rs as CRLF", "cache.rs hashes to"),
    (ENTRY, lambda t: t.replace(PIN, PIN.replace("#[test]", "#[cfg_attr(test, ignore)]\n    #[test]"), 1),
     "the pin cfg_attr-ignored", "the pin does not run"),
    (ENTRY, lambda t: t.replace(PIN, PIN.replace("#[test]", "#[cfg(any())]\n\n    #[test]"), 1),
     "the pin compiled out past a blank line", "the pin does not run"),
    (ENTRY, lambda t: t.replace(PIN, PIN.replace("#[test]", "#[cfg(any())]\n    // a comment\n\n    #[test]"), 1),
     "the pin compiled out past a comment", "the pin does not run"),
    (ENTRY, lambda t: t.replace(PIN, PIN.replace("#[test]", "/* #[test] */"), 1),
     "the pin's #[test] in a block comment", "the pin is no test"),
    (ENTRY, lambda t: t.replace(PIN, PIN.replace("#[test]", "#[cfg(any())]\n/* ; */\n#[test]"), 1),
     "the pin compiled out past /* ; */", "the pin does not run"),
    (ENTRY, lambda t: t.replace(PIN, PIN.replace("#[test]", "#[cfg(any())]\n    /* a;\n    b; */\n    #[test]"), 1),
     "the pin compiled out past a ; in /* */", "the pin does not run"),
    (ENTRY, lambda t: t.replace(PIN, PIN.replace("#[test]", '#[doc = "Use // #[test] to comment out the annotation."]'), 1),
     "the pin's #[test] only in a doc string", "the pin is no test"),
]
# Static edits the checks must accept: a valid literal before the pin is no comment.
STATIC_PASSES = [
    (ENTRY, lambda t: t.replace(PIN, '    const _: &core::ffi::CStr = cr#"example "/*"#;\n' + PIN, 1),
     'a cr#".."# holding "/* before the pin'),
]


def static_checks_on(rel, mutate, what):
    """`static_checks` on the checkout with `rel` edited by `mutate`: the failure, or None."""
    text = read(rel)
    changed = mutate(text)
    assert changed != text, f"static edit ({what}) changes nothing"
    # The edit's bytes, and its text as `read_text` gives it (universal newlines).
    raw = changed.encode()
    text_of = raw.decode().replace("\r\n", "\n").replace("\r", "\n")
    try:
        static_checks(lambda r: text_of if r == rel else read(r),
                      lambda r: raw if r == rel else read_raw(r), quiet=True)
    except AssertionError as e:
        return str(e)
    return None


def static_mutation():
    for rel, mutate, what, reason in STATIC_MUTANTS:
        error = static_checks_on(rel, mutate, what)
        assert error is not None, f"static mutant {what} survived"
        assert error.startswith(reason), f"static mutant {what} killed by another check: {error}"
        print(f"static mutant {what:32} killed ({reason})")
    for rel, mutate, what in STATIC_PASSES:
        error = static_checks_on(rel, mutate, what)
        assert error is None, f"static self-check {what} rejected: {error}"
        print(f"static self-check {what} passes")
    print(f"static mutation: {len(STATIC_MUTANTS)} killed, {len(STATIC_PASSES)} valid edit(s) accepted")


# (file, old, new, what it breaks). `old` occurs once in `file`.
MUTANTS = [
    (ENTRY, 'b"direct MSL ray queries v2 canonical names"', f'b"{OLD_RAYS_TAG}"', "RT_OPT key back to v1"),
    (FILES, '"compute-pso-dmsl-v2-rtopt2"', '"compute-pso-dmsl-v2-rtopt"', "direct stem back to -rtopt"),
    (ENTRY, "if c == b'#' && first_on_line {", "if false {", "preprocessor lines lexed"),
    (ENTRY, 'if pair(i, b"//") {', 'if false {', "line comments lexed"),
    (ENTRY, "Some(b'\\n') => i += 2,\n", "", "LF line splices kept"),
    (ENTRY, "Some(b'\\r') if b.get(i + 2) == Some(&b'\\n') => i += 3,\n", "", "CRLF line splices kept"),
    (ENTRY, 'if pair(i, b"/*") {', 'if false {', "block comments lexed"),
    (ENTRY, "            i = next(next(i));\n            continue;",
     "            i = next(next(i));\n            line_start = false;\n            continue;",
     "block comment before # ends the line start"),
    (ENTRY, "} else if c == b'\"' || c == b'\\'' {", "} else if c == b'\\'' {", "string literals lexed"),
    (ENTRY, "} else if c == b'\"' || c == b'\\'' {", "} else if c == b'\"' {", "char literals lexed"),
    (ENTRY, "} else if c.is_ascii_digit() {", "} else if false {", "numbers lexed"),
    (ENTRY, "let separator = d == b'\\'' && at(next(i)).is_some_and(ident);",
     "let separator = false;", "digit separators"),
    (ENTRY, "if after_member || directive {", "if directive {", "members renamed"),
    (ENTRY, "            member = true;\n            i = next(next(i));", "            i = next(next(i));", "-> members renamed"),
    (ENTRY, "            member = c == b'.';", "", ". members renamed"),
    (ENTRY, "        let after_member = std::mem::replace(&mut member, false);",
     "        let after_member = member;", "a token between . and a name ignored"),
    (ENTRY, "        if pair(i, b\"/*\") {\n", "        member = false;\n        if pair(i, b\"/*\") {\n",
     "comment between -> and member renames it"),
    (ENTRY, 'suffix == "_s" ||', "", "local arrays not renamed"),
    (ENTRY, "suffix.strip_prefix('_').is_some_and(part)", "suffix.starts_with('_')", "any suffix renamed"),
    (ENTRY, "let next = names.len();", "let next = names.len() + 1;", "numbering from 1"),
    (ENTRY, "if canonical && canonical_names(&source) != source =>", "if false =>",
     "non-canonical entries hit"),
    (ENTRY, "                if bad {\n                    STORES.note(&STORES.repaired);",
     "                if !bad {\n                    STORES.note(&STORES.repaired);", "repairs miscounted"),
    (ENTRY, "            STORES.note(&STORES.hits);\n", "", "hits uncounted"),
    (ENTRY, "            Read::Damaged\n", "            let _ = std::fs::remove_file(path);\n            Read::Damaged\n",
     "damaged entry removed before its repair"),
    (ENTRY, "i = next(if d == b'\\\\' { next(i) } else { i });", "i = if d == b'\\\\' { skip(i + 2) } else { next(i) };",
     "a \\\\ before a newline read as an escape pair"),
    (ENTRY, 'if pair(i, b"/*") {', 'if !directive && pair(i, b"/*") {', "block comments in directives not lexed"),
    (CACHE, 'new_derive_key("victory-gpu direct MSL printer version");\n    for source in sources.chain(',
     'new_derive_key("victory-gpu direct MSL printer version v2");\n    for source in sources.chain(',
     "RT_OPT off printer version moved"),
    (ENTRY, "            member &= !directive;\n", "", "a directive's -> or . makes a member of the next line"),
]


def run_tests():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    cmd = ["cargo", "test", "-q", "-p", "victory-gpu", "--lib", "--",
           "metal_direct_msl", "metal_archive_files", "pso_tests"]
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def mutation(only):
    rc, out = run_tests()
    assert rc == 0, "the tests fail unmutated:\n" + out[-4000:]
    survived = []
    for n, (rel, old, new, what) in enumerate(MUTANTS):
        if only is not None and n != only:
            continue
        path = ROOT / rel
        text = path.read_text()
        assert text.count(old) == 1, f"mutant {n} ({what}): {old!r} occurs {text.count(old)} times"
        try:
            path.write_text(text.replace(old, new))
            rc, out = run_tests()
        finally:
            path.write_text(text)
        built = "error[" not in out
        killed = rc != 0 and built
        print(f"mutant {n:2} {what:44} {'killed' if killed else 'SURVIVED' if built else 'NOT BUILT'}", flush=True)
        if not killed:
            survived.append((n, what, out[-2000:]))
    for n, what, out in survived:
        print(f"--- mutant {n} ({what}) ---\n{out}")
    assert not survived, f"{len(survived)} mutant(s) survived or did not build"
    print(f"mutation: {len(MUTANTS) if only is None else 1} killed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--static-only", action="store_true")
    ap.add_argument("--only", type=int)
    args = ap.parse_args()
    static_checks()
    static_mutation()
    if not args.static_only:
        mutation(args.only)


if __name__ == "__main__":
    sys.exit(main())
