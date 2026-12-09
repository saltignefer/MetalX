"""Tests of the dead default-on codemod: python3 -m unittest discover -s scripts/lint"""

import subprocess
import tempfile
import unittest
from pathlib import Path

import dead_flag
from ast_grep_gate import find_ast_grep

BEFORE = """fn f(m: &mut u32) -> bool {
    if std::env::var_os("VICTORY_DEAD").is_none_or(|v| v != "0") {
        *m += 1;
        *m *= 2;
    }
    if std::env::var_os("VICTORY_LIVE").is_none_or(|v| v != "0") {
        *m += 3;
    }
    let off = !std::env::var_os("VICTORY_DEAD").is_none_or(|v| v != "0");
    off || std::env::var_os("VICTORY_DEAD").is_none_or(|v| v != "0")
}
"""

AFTER = """fn f(m: &mut u32) -> bool {
    {
        *m += 1;
        *m *= 2;
    }
    if std::env::var_os("VICTORY_LIVE").is_none_or(|v| v != "0") {
        *m += 3;
    }
    let off = false;
    off || true
}
"""


@unittest.skipIf(find_ast_grep() is None, "ast-grep is not installed")
class Codemod(unittest.TestCase):
    def test_rewrites_only_the_named_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.rs"
            path.write_text(BEFORE)
            subprocess.run(
                [find_ast_grep(), "scan", "--inline-rules", dead_flag.rules_for("VICTORY_DEAD"), "-U", str(path)],
                check=True, capture_output=True, timeout=60,
            )
            self.assertEqual(path.read_text(), AFTER)


class Registry(unittest.TestCase):
    def test_only_default_on_entries_are_dead(self):
        text = (
            'const FLAGS: &[Flag] = &[\n    dead("VICTORY_A"),\n    dead_hashed("VICTORY_B"),\n'
            '    live("VICTORY_C"),\n    setting("VICTORY_RT", "x", Default::Off),\n];\n'
        )
        self.assertEqual(dead_flag.dead_flags(text), {"VICTORY_A"})

    def test_the_registry_marks_41_dead_census_flags(self):
        self.assertEqual(len(dead_flag.dead_flags(dead_flag.REGISTRY.read_text())), 41)

    def test_flag_name_is_checked_before_substitution(self):
        with self.assertRaises(ValueError):
            dead_flag.rules_for('VICTORY_X"$\nfix: boom')


if __name__ == "__main__":
    unittest.main()
