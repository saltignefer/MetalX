# Offline texture eviction comparison

Run the self-test with `python3 scripts/macos/eviction-oracle.py --selftest`. It checks the bounds against exhaustive whole-texture choices on synthetic sweeps. For an existing runner log use `--log run-360f.log`. The log mode reports only available counters. It cannot infer which unchosen textures a different policy could have discarded.

Use `--trace sweeps.jsonl --output results.json` for per-sweep analysis. Store captures and results outside the repository. One input line contains a sweep ID, two coverage flags and its candidate list:

```json
{"sweep":1,"horizon_complete":true,"candidates_complete":true,"candidates":[{"id":"A/1","bytes":4096,"evicted":true,"reused":true,"eligible":true},{"id":"B/1","bytes":4096,"evicted":false,"reused":false,"eligible":true}]}
```

Use one identity per live resource instance. Record the same future time window for every candidate, including candidates left resident. `reused` means a subsequent observed request in that window. A missing observation is `null`. `eligible` means the texture could be released at this decision under the same residency, age, binding and completion constraints. Unknown eligibility is allowed only on the optimistic side of the comparison unless actual eviction proves eligibility. With complete coverage but censored reuse, the tool reports savings bounds over both extreme assignments and labels the result `partially_observed`. Set `candidates_complete` to false when sampling or a cap omits alternatives, and `horizon_complete` to false when capture stops early.

The example actually frees 4096 bytes from A, which returns. Selecting B would free the same 4096 bytes with no observed return, so both ends of `possible_byte_savings` are 4096. The model charges each returning object once at its logical size. A future use after the horizon, fractional subresource uploads, driver-side release delay and I/O latency are outside this objective. Separate per-sweep optima depend on the recorded state at each decision and should not be added together as a realizable policy for an entire run.
