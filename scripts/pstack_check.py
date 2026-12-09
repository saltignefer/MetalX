#!/usr/bin/env python3
"""Проверка правила pstack (слово Иисуса 07.12 17:01: «мы всегда работаем через pstack, всегда, без исключений»).
Бриф: должен называть скиллы pstack для своего типа. Отчёт (R6): последняя непустая строка — «pstack: …»
(строка внутри ``` не засчитывается), и в ней названы скиллы типа и/или роли команды.
Использование: pstack_check.py {brief|report} [TYPE] [--role ROLE] FILE   (FILE='-' = stdin; TYPE или --role обязателен).
Код 0 — ок, 1 — нарушение, 2 — ошибка вызова.
"""
import re, sys
ROLES = {
  "new":     ["sharpen", "figure-it-out", "arena"],
  "code":    ["sequence-verifiable-units", "fix-root-causes", "subtract-before-you-add"],
  "measure": ["benchmark-checklist", "explain-the-number"],
  "land":    ["blast-radius", "thermo-nuclear-code-quality-review"],
  "victory": ["prove-it-works"],
  "daily":   ["correct"],
}
# Роли команды: строка «- pstack: …» раздела «Устав» в /work/metalvi-team/<роль>/NOTES.md
# (сверка — test_team_roles_match_notes). None: в уставе списка нет, проверяется только строка.
TEAM_ROLES = {
  "porty":  ["sharpen", "figure-it-out", "arena", "principle-sequence-verifiable-units", "principle-fix-root-causes",
             "benchmark-checklist", "principle-explain-the-number", "blast-radius",
             "thermo-nuclear-code-quality-review", "principle-prove-it-works"],
  "resy":   ["sharpen", "figure-it-out", "principle-explain-the-number", "swarm"],
  "steely": None,
  "benchy": ["benchmark-checklist", "principle-explain-the-number", "arena", "swarm"],
  "pixy":   ["create-verification-skill", "principle-prove-it-works", "swarm"],
  "loopy":  ["correct", "reflect", "principle-encode-lessons-in-structure", "principle-build-the-lever",
             "create-verification-skill", "maintain-verification-skill", "principle-fix-root-causes"],
  "routy":  ["principle-explain-the-number"],
}
LINE = re.compile(r"^\s*[-*]?\s*\**pstack\**\s*:\s*(\S.*)$", re.I | re.M)
def parse(a):
    a = list(a)
    team = None
    if "--role" in a:
        i = a.index("--role")
        if i + 1 >= len(a): return None
        team = a[i + 1]; del a[i:i + 2]
    if team is not None and team not in TEAM_ROLES: return None
    if len(a) == 2: kind, typ, path = a[0], None, a[1]
    elif len(a) == 3: kind, typ, path = a
    else: return None
    if kind not in ("brief", "report") or (typ is None and team is None) or (typ is not None and typ not in ROLES):
        return None
    return kind, typ, team, path
def main(a):
    args = parse(a)
    if not args:
        print(__doc__, "типы:", ", ".join(ROLES), "\nроли команды:", ", ".join(TEAM_ROLES)); return 2
    kind, typ, team, path = args
    text = sys.stdin.read() if path == "-" else open(path, encoding="utf-8").read()
    errs = []
    if kind == "report":
        lines = [l for l in text.splitlines() if l.strip()]
        m = LINE.match(lines[-1]) if lines else None
        missing_msg = "[PSTACK_LINE_MISSING] последняя непустая строка отчёта — не «pstack: …»"
    else:
        m = LINE.search(text)
        missing_msg = "[PSTACK_LINE_MISSING] нет строки «pstack: …»"
    if not m:
        errs.append(missing_msg)
    body = (m.group(1) if (m and kind == "report") else text).lower()
    for name, skills in ((typ, typ and ROLES[typ]), (team, team and TEAM_ROLES[team])):
        missing = [s for s in (skills or []) if s not in body]
        if missing:
            errs.append(f"[PSTACK_ROLE_SKILLS_MISSING] роль {name}: не названы " + ", ".join(missing))
    for e in errs: print(e)
    if not errs: print(f"ok: {kind} " + " ".join(x for x in (typ, team) if x))
    if team and TEAM_ROLES[team] is None:
        print(f"[PSTACK_ROLE_NO_LIST] роль {team}: в уставе NOTES.md нет списка скиллов, проверена только строка")
    return 1 if errs else 0
if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
