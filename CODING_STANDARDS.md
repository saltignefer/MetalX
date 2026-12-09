# MetalVI Coding Standards (Review Only)

Apply these judgement checks during code review. Mechanical rules (formatting, `clippy -D warnings`, asset policy, `#[cfg(windows)]` build parity) belong in `scripts/macos/check.sh` and `.githooks/pre-commit`, not here.

## Native Metal & Wine FFI (`crates/victory-metal`, `crates/victory-gpu/src/backend/metal*.rs`, `native/victorymetal/`)

- **Resource ownership & clean teardown:** Every retained Objective-C/Metal object, `MTLResidencySet`, and `MTLSharedEvent` must have a matching release/wake path on both normal exit and timeout/shutdown (`metal_shutdown.rs`). Never leave an un-signaled event or unreleased residency set that leaks wired GPU memory across process exit.
- **Lifetime-branded FFI wrappers and dropck.** When teardown uses borrowed handles or pointers, implement `Drop` on the outer safe wrapper so drop checking covers those borrows. Add a `compile_fail` doctest for a resource that drops before the wrapper's implicit `Drop`. Run `cargo test --doc` where the API is available and verify the example fails with `E0597`.
- **Bounded GPU waits:** Command-buffer drains and PSO waits must be bounded and honor shutdown cancellation so a stalled shader or `SIGTERM` cannot wedge `wine` in uninterruptible `?E` state.
- **Bounded & admitted no-copy wraps.** Cap guest and alias `newBufferWithBytesNoCopy` ranges to canonical aligned windows that cover the request and fit inside the valid mapping.
  Account for each wrap in the total VRAM admission and eviction budgets.
- **No-copy eviction completeness & conditional drains.** Evict all overlapping views and unregister their provenance before `VirtualFree` or `UnmapViewOfFile2`.
  Check for overlapping in-flight GPU use before `wait_submission`. Rate-limit blocking waits only and keep `due()` and `release_retired` non-blocking and ungated.
  On an encode failure, skip dependent operations and keep encoding independent work in the same command buffer.
- **Warm/runtime PSO key parity.** Derive warm and runtime graphics PSO keys through `crate::pipeline::graphics_pso_key`.
  Preserve the parity covered by `precompiled_rasterizer_state_and_runtime_have_the_same_pso_key`.
- **GPU-written textures.** Preserve `CopyResource` and resolve destinations without RT/DSV/UAV flags from `SHOW_AFTER`, idle eviction, and stale CPU uploads.
  Refresh provisional bindless slots when a change in visible backing advances `heap_epoch`.
- **Wine low-4 GiB VA budget.** `VirtualAlloc(NULL)` can consume low VA under Wine. Check the address and size of large early reservations.
  Reject large unpinned reservations before title `XMemVirtualAlloc(ADDRESS_32BIT)` unless proven to land above 4 GiB.
- **Unsafe invariants:** Every new `unsafe` block across Wine/Metal FFI must document pointer validity, thread/lifetime ownership, and alignment invariants in a `// SAFETY:` comment.
- **FFI parameter structs.** Declare a `pub` Rust wrapper that forwards raw pointers or unchecked Metal handles in a `#[repr(C)]` struct as `unsafe fn` when the caller must ensure their validity.
  State the caller's obligations under `# Safety` and validate `abi_version` before using fields from a versioned bridge reply.
- **Runtime pressure thresholds.** Replay a recorded clean-host fixture through warmup when adding a circuit breaker, admission ceiling, or pressure heuristic. Verify that warmup does not trip it.
  Use a consistent snapshot when the decision combines host metrics that update together.

## Apple Silicon AGX & RDNA2 Shader Lowering (`crates/victory-shader`, `crates/victory-gpu`)

- **Wave64-on-Wave32 correctness:** Preserve per-lane descriptor proofs, ballot masks, and half-wave synchronization semantics for Apple Silicon SIMD32. Reject unsupported wave shapes cleanly instead of emitting miscompiled shaders.
- **AGX hardware budgets:** Respect the 32 KiB threadgroup LDS limit (spill overflows cleanly) and AGX/MSC mesh-shader output budgets.
- **Zero-copy & placed views:** Placed texture/UAV/SRV aliasing (including `RGB9E5` / `R32_UINT` lighting views and depth-UAV companions) must share backing storage or synchronize at render boundaries without duplicating full-size textures per frame.

## Concurrency & Lock Ordering

- **No blocking under submission locks:** Never hold `chunks`, descriptor heap, or command-submission mutexes across Metal PSO compilation, disk archive I/O, or blocking waits.
- **Never silently drop GPU commands on lock contention.** On a `try_lock` miss, release conflicting locks before acquiring or defer the work until before the first dependent use.
  Preserve the order and effects of draws, dispatches, and state updates.
- **No panicking assertions under mutexes.** Log failures under shared residency or heap locks. Recover and continue only if the state invariant holds.
- **Re-entrancy:** Lazy buffer/resource helpers invoked from render or compute paths must not re-acquire a lock already held by their caller.

## Upstream Ports & Merges

- **Preserve local Metal guarantees:** When porting from Windows/D3D12 or other macOS forks into `local-native-metal`, verify existing native Metal invariants remain intact (RGB9E5 placed lighting views, async submission pipelining, parallel PSO worker with blocking timeout, binary archive persistence, and `VICTORY_EXIT_AFTER_SECS` GPU drain).
- **Avoid bloat in monoliths:** Do not grow `crates/victory-shader/src/emit/lower.rs` past the `xtask/src/policy.rs` size cap; extract coherent lowering groups into sibling modules when adding substantial logic.
