# VICTORY_SHADER_OPT on the Series X shader pack (CPU only)

Measured 2026-11-28 at `t3/opt-syncheap-and-last-cs` (base `2cf8bf8` plus
the stale-register fix), with `victory_shader::emit::translate` as the Metal
backend calls it (`set_host_max_wave(32)`, `set_host_f64(false)`) and
`VICTORY_SHADER_CENSUS=1`.
The corpus is every SGD5 record and raw DXBC container in `shaders.rpf` of
Xbox Series X build v1.0.2.1, 25,889 unique containers.

## Translation

| `VICTORY_SHADER_OPT` | translated | refused | new refusals vs 63 |
|---|---|---|---|
| 63 (default) | 25,551 | 338 | n/a |
| 1471 (63 + EXT_FOLD + MEM_FWD + BARRIERS) | 25,551 | 338 | 0 |
| 4095 (every pass) | 25,551 | 338 | 0 |

## Instructions in the written modules (25,550 programs translated by all three)

| census kind | 63 | 1471 | 4095 |
|---|---|---|---|
| total | 102,886,592 | 102,553,878 (-0.32%) | 102,432,079 (-0.44%) |
| arith | 45,770,687 | 45,477,339 (-0.64%) | 45,402,318 (-0.80%) |
| select | 12,847,234 | 12,828,974 (-0.14%) | 12,824,218 (-0.18%) |
| phi | 3,994,187 | 3,994,162 | 3,994,022 |
| buffer_load | 2,859,955 | 2,859,934 | 2,859,934 |
| lds_load / lds_store | 115,740 / 86,773 | unchanged | unchanged |
| barrier | 108,036 | 107,851 (-185, 84 programs) | 107,851 |
| DXIL bytes | 903,575,048 | 903,001,564 (-0.06%) | 902,298,864 (-0.14%) |

1471 changes the DXIL of 21,992 programs; 4095 changes 22,115.

## Checks

- Metal Shader Converter 4.0.3 (`--validateNone`) on 333 programs: the 84
  whose barriers drop, plus 250 others drawn at random from the changed
  ones. 331 convert under each setting. The same 2 fail under all three,
  63 included: MSC does not support `dx.op.attributeAtVertex.f32`.
- `cargo test -p victory-shader --lib`: 355 pass with 63. With 1471 and
  4095, 354 pass and 1 fails:
  `a_declared_structured_buffer_can_be_loaded_only_for_its_record_count`.
  That test asserts the module still divides the dimension by 16, and
  EXT_FOLD turns the division into a shift.

## Decision

The default stays 63. The opt-in passes take 0.3-0.4% of instructions and
0.17% of barriers off. That is too little to show up in `gpu_exec_ms`, and
the switch's bar is zero regressions, which one test failure breaks.
`VICTORY_SHADER_OPT` stays the switch for a live A/B run.
`VICTORY_REMAP_LEAN` is an HLE page-remap switch, not a shader pass. It has
no CPU-side measure here.
