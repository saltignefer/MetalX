#!/usr/bin/env python3
"""Red/green tests for scripts/pstack_check.py. Run: PYTHONDONTWRITEBYTECODE=1 python3 scripts/test_pstack_check.py"""
import os
import pathlib
import re
import subprocess
import sys
import unittest

SCRIPT = pathlib.Path(__file__).with_name("pstack_check.py")
ROLE_SKILLS = {
    "new": "sharpen, figure-it-out, arena",
    "code": "sequence-verifiable-units, fix-root-causes, subtract-before-you-add",
    "measure": "benchmark-checklist, explain-the-number",
    "land": "blast-radius, thermo-nuclear-code-quality-review",
    "victory": "prove-it-works",
    "daily": "correct",
}

# Роли команды -> обязательные скиллы: строка «- pstack: …» в разделе «Устав» файла
# /work/metalvi-team/<роль>/NOTES.md. None = в уставе нет списка, проверяется только строка.
TEAM_SKILLS = {
    "porty": "sharpen, figure-it-out, arena, principle-sequence-verifiable-units, principle-fix-root-causes, "
             "benchmark-checklist, principle-explain-the-number, blast-radius, "
             "thermo-nuclear-code-quality-review, principle-prove-it-works",
    "resy": "sharpen, figure-it-out, principle-explain-the-number, swarm",
    "steely": None,
    "benchy": "benchmark-checklist, principle-explain-the-number, arena, swarm",
    "pixy": "create-verification-skill, principle-prove-it-works, swarm",
    "loopy": "correct, reflect, principle-encode-lessons-in-structure, principle-build-the-lever, "
             "create-verification-skill, maintain-verification-skill, principle-fix-root-causes",
    "routy": "principle-explain-the-number",
}
TEAM_DIR = pathlib.Path("/work/metalvi-team")
AUDIT_DIR = TEAM_DIR / "loopy" / "pstack-audit-0812"
# Прогон реальных отчётов аудита 08.12 с --role по имени файла (probe-mid — с --role steely,
# чтобы красным было только правило последней строки).
AUDIT_EXPECTED = {
    "benchy": (1, "не названы arena, swarm"),
    "loopy": (1, "не названы correct, reflect"),
    "pixy": (1, "не названы swarm"),
    "porty": (1, "не названы sharpen"),
    "resy": (1, "не названы sharpen"),
    "routy": (0, "ok: report routy"),
    "steely": (0, "ok: report steely"),
    "probe-mid": (1, "[PSTACK_LINE_MISSING]"),
}


def run_args(args, text=""):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, str(SCRIPT), *args], input=text,
                       capture_output=True, text=True, encoding="utf-8", env=env, timeout=60)
    return p.returncode, p.stdout


def run(kind, role, text):
    return run_args([kind, role, "-"], text)


def load_script():
    ns = {}
    exec(compile(SCRIPT.read_text(encoding="utf-8").replace('if __name__ == "__main__"', "if False"),
                 str(SCRIPT), "exec"), ns)
    return ns


def notes_skills(role):
    """Список из строки «- pstack: …» раздела «Устав» в NOTES.md роли; None, если списка нет."""
    text = (TEAM_DIR / role / "NOTES.md").read_text(encoding="utf-8")
    section = re.search(r"^## Устав.*?$(.*?)(?=^## |\Z)", text, re.M | re.S).group(1)
    m = re.search(r"^- pstack:\s*(.*)$", section, re.M)
    if not m:
        return None
    first = re.sub(r"\([^)]*\)", "", m.group(1).split(". ")[0]).rstrip(".")
    return ", ".join(s.strip() for s in re.split(r"[,;]", first) if s.strip())


class PstackCheck(unittest.TestCase):
    def test_roles_match_script(self):
        ns = load_script()
        self.assertEqual({r: ", ".join(s) for r, s in ns["ROLES"].items()}, ROLE_SKILLS)

    def test_team_roles_match_script(self):
        ns = load_script()
        self.assertEqual({r: s and ", ".join(s) for r, s in ns["TEAM_ROLES"].items()}, TEAM_SKILLS)

    @unittest.skipUnless(TEAM_DIR.is_dir(), "нет /work/metalvi-team")
    def test_team_roles_match_notes(self):
        # Карта не должна молча разойтись с уставами: правка NOTES.md красит этот тест.
        for role, skills in TEAM_SKILLS.items():
            with self.subTest(role=role):
                self.assertEqual(notes_skills(role), skills)

    # --- R6: строка «pstack: …» должна быть последней непустой строкой отчёта.
    def test_report_line_not_last_is_red(self):
        # Форма probe-mid.txt: строка первой, хвост без неё.
        code, out = run("report", "daily", "pstack: correct\n\nДальше текст отчёта без строки.\n")
        self.assertEqual(code, 1)
        self.assertIn("[PSTACK_LINE_MISSING]", out)

    def test_report_trailing_blanks_ignored(self):
        code, out = run("report", "daily", "Done.\n\npstack: correct \t\n\n   \n\n")
        self.assertEqual((code, out.strip()), (0, "ok: report daily"))

    def test_report_line_in_trailing_fence_is_red(self):
        # Решение: строка внутри ``` в конце НЕ засчитывается. Последняя непустая строка такого
        # отчёта — «```», а не «pstack: …»; ограда превращает строку в цитату/пример, и правило
        # R6 «отчёт кончается строкой pstack» буквально не выполнено. Пишите строку без обрамления.
        code, out = run("report", "daily", "Done.\n\n```\npstack: correct\n```\n")
        self.assertEqual(code, 1)
        self.assertIn("[PSTACK_LINE_MISSING]", out)

    @unittest.skipUnless((AUDIT_DIR / "probe-mid.txt").is_file(), "нет probe-mid.txt")
    def test_probe_mid_file_is_red(self):
        code, out = run_args(["report", "daily", str(AUDIT_DIR / "probe-mid.txt")])
        self.assertEqual(code, 1)
        self.assertIn("[PSTACK_LINE_MISSING]", out)

    @unittest.skipUnless(AUDIT_DIR.is_dir(), "нет pstack-audit-0812")
    def test_audit_files(self):
        self.assertEqual(sorted(p.stem for p in AUDIT_DIR.glob("*.txt")), sorted(AUDIT_EXPECTED))
        for name, (want_code, want_out) in AUDIT_EXPECTED.items():
            with self.subTest(file=name):
                role = "steely" if name == "probe-mid" else name
                code, out = run_args(["report", "--role", role, str(AUDIT_DIR / f"{name}.txt")])
                self.assertEqual(code, want_code, out)
                self.assertIn(want_out, out)

    # --- Роли команды (--role): по тесту на роль.
    def _team_role(self, role):
        skills = TEAM_SKILLS[role]
        code, out = run_args(["report", "--role", role, "-"], "Done.\n")
        self.assertEqual(code, 1)
        self.assertIn("[PSTACK_LINE_MISSING]", out)
        line = skills or "principle-prove-it-works"
        code, out = run_args(["report", "--role", role, "-"], f"Done.\n\npstack: {line}\n")
        self.assertEqual(code, 0, out)
        self.assertEqual(out.splitlines()[0], f"ok: report {role}")
        if skills is None:
            self.assertIn("[PSTACK_ROLE_NO_LIST]", out)
            return
        first, *rest = skills.split(", ")
        code, out = run_args(["report", "--role", role, "-"], "Done.\npstack: " + ", ".join(rest or ["x"]) + "\n")
        self.assertEqual(code, 1)
        self.assertIn(f"роль {role}: не названы {first}", out)

    def test_role_porty(self): self._team_role("porty")
    def test_role_resy(self): self._team_role("resy")
    def test_role_steely(self): self._team_role("steely")
    def test_role_benchy(self): self._team_role("benchy")
    def test_role_pixy(self): self._team_role("pixy")
    def test_role_loopy(self): self._team_role("loopy")
    def test_role_routy(self): self._team_role("routy")

    def test_role_with_brief_type(self):
        # Тип брифа и роль команды вместе: нужны скиллы обоих.
        code, out = run_args(["report", "victory", "--role", "routy", "-"],
                             "pstack: principle-explain-the-number\n")
        self.assertEqual(code, 1)
        self.assertIn("роль victory: не названы prove-it-works", out)
        code, out = run_args(["report", "victory", "--role", "routy", "-"],
                             "pstack: principle-explain-the-number, principle-prove-it-works\n")
        self.assertEqual((code, out.strip()), (0, "ok: report victory routy"))

    def test_brief_without_line_is_red(self):
        code, out = run("brief", "code", "Fix the depth bug.\n")
        self.assertEqual(code, 1)
        self.assertIn("[PSTACK_LINE_MISSING]", out)
        self.assertIn("[PSTACK_ROLE_SKILLS_MISSING]", out)

    def test_brief_with_line_is_green(self):
        code, out = run("brief", "code", f"pstack: {ROLE_SKILLS['code']}\n\nFix the depth bug.\n")
        self.assertEqual((code, out.strip()), (0, "ok: brief code"))

    def test_brief_missing_one_skill_is_red(self):
        code, out = run("brief", "code", "pstack: sequence-verifiable-units, fix-root-causes\n")
        self.assertEqual(code, 1)
        self.assertNotIn("[PSTACK_LINE_MISSING]", out)
        self.assertIn("не названы subtract-before-you-add", out)

    def test_reports_every_role(self):
        for role, skills in ROLE_SKILLS.items():
            with self.subTest(role=role):
                code, out = run("report", role, "Done.\n")
                self.assertEqual(code, 1)
                self.assertIn("[PSTACK_LINE_MISSING]", out)
                code, out = run("report", role, f"Done.\n\n- **pstack**: {skills}\n")
                self.assertEqual((code, out.strip()), (0, f"ok: report {role}"))

    def test_report_skills_outside_line_do_not_count(self):
        code, out = run("report", "victory", "Used prove-it-works.\npstack: correct\n")
        self.assertEqual(code, 1)
        self.assertIn("[PSTACK_ROLE_SKILLS_MISSING]", out)

    def test_usage_error(self):
        code, _ = run("brief", "nope", "")
        self.assertEqual(code, 2)
        code, _ = run_args(["report", "--role", "nobody", "-"], "")
        self.assertEqual(code, 2)
        code, _ = run_args(["report", "-"], "")
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
