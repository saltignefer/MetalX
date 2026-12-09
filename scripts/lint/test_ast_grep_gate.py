"""Tests of the ast-grep ratchet: python3 -m unittest discover -s scripts/lint"""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import ast_grep_gate as gate

ROOT = Path(__file__).resolve().parents[2]


ENV, HOT = "victory-env-adhoc", "hot-instant-now"
RULES = {ENV, HOT}
A, B = '"VICTORY_A"', '"VICTORY_B"'


class Ratchet(unittest.TestCase):
    base = {(ENV, "a.rs", A): 2, (HOT, "b.rs", ""): 1}

    def test_tree_equal_to_baseline_passes(self):
        self.assertEqual(gate.compare(dict(self.base), self.base), [])

    def test_new_finding_in_a_baselined_file_fails(self):
        tree = {**self.base, (ENV, "a.rs", A): 3}
        (problem,) = gate.compare(tree, self.base, {(ENV, "a.rs", A): [4, 9, 12]})
        self.assertIn('1 new victory-env-adhoc "VICTORY_A"', problem)
        self.assertIn("lines 4, 9, 12", problem)

    def test_new_finding_in_a_new_file_fails(self):
        tree = {**self.base, (HOT, "c.rs", ""): 1}
        (problem,) = gate.compare(tree, self.base)
        self.assertTrue(problem.startswith("c.rs: 1 new hot-instant-now"))

    def test_swapping_a_switch_name_in_the_same_file_fails(self):
        # review R13: one read of A replaced by a read of a new lever B
        tree = {(ENV, "a.rs", A): 1, (ENV, "a.rs", B): 1, (HOT, "b.rs", ""): 1}
        problems = gate.compare(tree, self.base)
        self.assertEqual(len(problems), 2, problems)
        self.assertIn("stale", problems[0])
        self.assertIn('1 new victory-env-adhoc "VICTORY_B"', problems[1])
        # ... and --update cannot launder it
        (grown,) = gate.growth(tree, self.base, RULES)
        self.assertIn('a.rs: victory-env-adhoc "VICTORY_B" grew from 0 to 1', grown)

    def test_fixed_finding_asks_to_shrink_the_baseline(self):
        tree = {(ENV, "a.rs", A): 1, (HOT, "b.rs", ""): 1}
        (problem,) = gate.compare(tree, self.base)
        self.assertIn("stale", problem)

    def test_baseline_growth_against_head_fails(self):
        grown = {**self.base, (ENV, "a.rs", A): 3}
        (problem,) = gate.growth(grown, self.base, RULES)
        self.assertIn('victory-env-adhoc "VICTORY_A" grew from 2 to 3', problem)

    def test_moving_a_finding_into_another_file_is_growth(self):
        # review R4: a read moved from a.rs into a new file z.rs, then --update
        moved = {(ENV, "a.rs", A): 1, (ENV, "z.rs", A): 1, (HOT, "b.rs", ""): 1}
        (problem,) = gate.growth(moved, self.base, RULES)
        self.assertIn("z.rs: victory-env-adhoc", problem)

    def test_a_renamed_file_keeps_its_baseline(self):
        renamed = {(ENV, "renamed.rs", A): 2, (HOT, "b.rs", ""): 1}
        self.assertEqual(gate.growth(renamed, self.base, RULES, {"renamed.rs": "a.rs"}), [])

    def test_a_rule_new_since_head_brings_its_baseline(self):
        added = {**self.base, ("py-subprocess-no-timeout", "s.py", ""): 5}
        self.assertEqual(gate.growth(added, self.base, RULES), [])

    def test_a_head_baseline_without_labels_is_compared_per_file(self):
        head = gate.parse_baseline("victory-env-adhoc\ta.rs\t2\n", legacy=True)
        same = {(ENV, "a.rs", A): 1, (ENV, "a.rs", B): 1}
        self.assertEqual(gate.growth(same, head, RULES), [])
        (problem,) = gate.growth({**same, (ENV, "a.rs", '"VICTORY_C"'): 1}, head, RULES)
        self.assertIn("grew from 2 to 3", problem)

    def test_baseline_round_trips_and_drops_zero_counts(self):
        text = gate.format_baseline({**self.base, ("x", "gone.rs", ""): 0})
        self.assertEqual(gate.parse_baseline(text), self.base)

    def test_malformed_baseline_line_is_an_error(self):
        with self.assertRaises(ValueError):
            gate.parse_baseline("victory-env-adhoc a.rs 2\n")
        with self.assertRaises(ValueError):
            gate.parse_baseline("victory-env-adhoc\ta.rs\t2\n")

    def test_rule_ids_come_from_id_lines(self):
        text = "id: one\nlanguage: rust\n---\nid: 'two' # note\nrule:\n  pattern: x\n"
        self.assertEqual(gate.rule_ids(text), {"one", "two"})

    def test_fallback_dirs_cover_cargo_and_homebrew(self):
        dirs = [str(d) for d in gate.fallback_dirs(Path("/h"))]
        self.assertEqual(dirs, ["/h/.local/bin", "/h/.cargo/bin", "/opt/homebrew/bin", "/usr/local/bin"])

    def test_the_label_is_the_key_binding(self):
        hit = {"metaVariables": {"single": {"KEY": {"text": '"VICTORY_X"'}}}}
        self.assertEqual(gate.label_of(hit), '"VICTORY_X"')
        self.assertEqual(gate.label_of({"metaVariables": {"single": {}}}), "")
        literal = {"text": '"VICTORY_Y"', "metadata": {"label": "text"}, "metaVariables": {"single": {}}}
        self.assertEqual(gate.label_of(literal), '"VICTORY_Y"')

    def test_added_suppressions_reads_new_line_numbers(self):
        diff = (
            "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -3,0 +4,2 @@\n"
            "+ok = 1\n+run()  # " + gate.SUPPRESS + "\n"
            "--- a/gone.rs\n+++ /dev/null\n@@ -1 +0,0 @@\n-// " + gate.SUPPRESS + "\n"
        )
        self.assertEqual(gate.added_suppressions(diff), ["x.py:5"])


@unittest.skipIf(gate.find_ast_grep() is None, "ast-grep is not installed")
class Staged(unittest.TestCase):
    """--staged scans the index: a staged violation fails with the working file
    fixed, and an untracked violation does not block a commit."""

    BAD = 'fn f() -> bool { std::env::var_os("VICTORY_STAGED_PROBE").is_some() }\n'
    GOOD = "fn f() -> bool { true }\n"

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.repo = Path(self.dir.name)
        shutil.copy(ROOT / "sgconfig.yml", self.repo)
        shutil.copytree(ROOT / ".ast-grep/rules", self.repo / ".ast-grep/rules")
        (self.repo / gate.BASELINE).write_text(gate.HEADER)
        (self.repo / "a.rs").write_text(self.GOOD)
        self.git("init", "-q")
        self.git("add", "-A")
        self.git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")

    def tearDown(self):
        self.dir.cleanup()

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.repo, check=True, capture_output=True, timeout=60)

    def staged(self):
        return gate.staged_scan(gate.find_ast_grep(), self.repo)

    def test_staged_violation_with_a_clean_working_file_is_found(self):
        (self.repo / "a.rs").write_text(self.BAD)
        self.git("add", "a.rs")
        (self.repo / "a.rs").write_text(self.GOOD)
        current, _, baseline, paths = self.staged()
        self.assertEqual(paths, {"a.rs"})
        (problem,) = gate.compare(current, baseline, None, paths)
        self.assertIn("1 new victory-env-adhoc", problem)

    def test_added_suppression_comment_fails(self):
        (self.repo / "a.rs").write_text("// " + gate.SUPPRESS + "\n" + self.BAD)
        self.git("add", "a.rs")
        (problem,) = gate.suppressions(self.repo, staged=True)
        self.assertTrue(problem.startswith("a.rs:1: "), problem)
        self.assertEqual(len(gate.suppressions(self.repo, staged=False)), 1)

    def test_only_rules_unchanged_since_head_are_ratcheted(self):
        rule = self.repo / ".ast-grep/rules/victory-env-adhoc.yml"
        renamed = self.repo / ".ast-grep/rules/renamed-file.yml"
        renamed.write_text("id: other-id\nlanguage: rust\nrule:\n  pattern: nothing_matches_this()\n")
        self.git("add", "-A")
        self.git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "two rules")
        _, before = gate.head_state(self.repo, staged=False)
        self.assertTrue({"victory-env-adhoc", "other-id"} <= before, before)
        self.assertNotIn("renamed-file", before)
        rule.write_text(rule.read_text() + "# widened\n")
        _, frozen = gate.head_state(self.repo, staged=False)
        self.assertEqual(frozen, before - {"victory-env-adhoc"})
        _, frozen = gate.head_state(self.repo, staged=True)
        self.assertIn("victory-env-adhoc", frozen, "the index still holds HEAD's rule")

    def test_untracked_violation_is_not_scanned(self):
        (self.repo / "scratch.rs").write_text(self.BAD)
        (self.repo / "a.rs").write_text(self.GOOD + "// touched\n")
        self.git("add", "a.rs")
        current, _, baseline, paths = self.staged()
        self.assertEqual(gate.compare(current, baseline, None, paths), [])


if __name__ == "__main__":
    unittest.main()
