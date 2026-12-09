# Refused discard arms: audit (W12-196)

W12-175b's `VICTORY_SHADER_DIRECT_MSL_PS_DISCARD_RETURN=1` keeps an early `return` at a
discard only when no later lane reads another lane. It refused 738 pixel programs of
`shaders.rpf` (a later derivative or quad read). This audit asks whether a looser rule
rescues any of them.

## Rule checked (`check.py`, Z3)

An arm may return early when its kill is the same on every lane of each quad and no wave
op follows, or the same on every lane of the wave. `check.py` proves both (3/3 properties)
and kills 10/10 mutants. A kill uniform only on lane pairs, a quad-uniform kill before a
wave op, and a dropped `discard_fragment()` all fail. Each mutant that pins a cross-lane op
keeps every other op lane-local and turns unsat once that op reads its own lane only (6/6
controls). Z3's `unknown` fails a case.

## Census

`ps_discard_census` on scratch branch `t3/w12-196-ps-audit-scratch` with
`/work/gpu-next/data/shaders.rpf`. It classifies the guard of each refused arm. The full
run took 1,444 s.

```
SUMMARY pixel=12056 printed=7680 discarding=4076 demoting=1969 restored=1231 refused=738
ARMS returned=1231 refused_derivative=635 refused_quad=103 refused_wave=0
```

| Guard of the refused arm (first in program) | programs |
|---|---|
| `dx.op:22` | 537 |
| `dx.op:6` | 139 |
| `dx.op:139` | 31 |
| `dx.op:46` | 12 |
| `input:Position` | 9 |
| `dx.op:73` | 4 |
| `input:varying` | 3 |
| `dx.op:60`, `dx.op:66`, `phi` | 1 each |

Every refused arm's guard depends on a per-lane value: a sample, a computed value, the pixel
position or a varying. No guard is uniform across a quad or the wave, so the rule above
rescues **0 of 738** programs (`any_rescuable=false` for all). Rescuing these would need
helper-lane execution, which is today's run-on form, so the refusal stays.
