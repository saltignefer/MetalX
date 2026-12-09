# Compare the loading handoff with the same input

Build `68314306` and `4b04421c` with the handoff diagnostic commit. The original
executables lack the input control. In a separate worktree based on `4b04421c`,
cherry-pick only the diagnostic commit and rebuild. Use the same compiler,
profile, and features for both executables. Record both revisions and executable
hashes. Seed separate worker directories from the same data and cache snapshots.
Use the same title build, Metal bridge, starting save, console, viewport, and
graphics settings. Run one worker at a time with the controller disconnected.

For each run, set `worker`, `repo`, and `exe` to the worker name, worktree with
the staged bridge, and rebuilt executable. Use a fresh marker directory, even
when reusing a worker. In the run shell, set up the paths and flags below.

```sh
runtime="${METALVI_RUNTIME_DIR:-$HOME/metalvi-runtime}"
worker_dir="$runtime/workers/$worker"
mkdir -p "$worker_dir"
handoff=$(mktemp -d "$worker_dir/handoff.XXXXXX")
log="$handoff/run.log"
wine_handoff=$(python3 -c 'import sys; print("Z:" + sys.argv[1].replace("/", "\\"))' "$handoff")
printf '%s\n' "$handoff"

env VICTORY_REPO="$repo" VICTORY_BIN="$exe" \
    VICTORY_GAMEINPUT_HANDOFF_DIR="$wine_handoff" \
    VICTORY_KEYS= VICTORY_AUTO_ACCEPT_SECS=180 VICTORY_AUTO_ACCEPT_IGNORE_HOST=1 \
    VICTORY_CONSOLE=series-x VICTORY_WINDOW_SIZE=1280x720 VICTORY_NATIVE_1440P=1 \
    VICTORY_METAL=render VICTORY_METALFX_FG=0 \
    VICTORY_LIVE_STATS=1 VICTORY_METAL_FRAME_PROFILE=1 VICTORY_METAL_FRAME_PROFILE_EVERY=1 \
    VICTORY_EXIT_AFTER_3D_FRAMES=0 VICTORY_TIMEOUT_SECS=360 \
    VICTORY_LOG=info,victory_hle::modules::gameinput=debug \
    "$runtime/run-worker.sh" "$worker" -1 > "$log" 2>&1
```

1. GameInput stops startup auto-accept at the first input sample after a
   successful native 3D present. Verify that this event matches gameplay entry
   in both recordings.
2. In the observer shell, set `handoff` to the printed path. Confirm the
   `GameInput handoff guest read neutral A` log line. When a live image shows
   the Skip prompt with its A indicator, save that image and touch
   `"$handoff/skip-verified"` while the prompt is still present. Use a cropped
   template check only when it matches the capture's size and position. If the
   prompt never appears, leave the marker absent and record that outcome.
3. Confirm one `GameInput handoff guest read A down` and one `GameInput handoff
   guest read A up` after `GameInput handoff received verified Skip`. Compare
   the recordings around the same scene or loading transition. A run without a
   verified prompt or both guest reads has a different input history.
4. Align input log timestamps and video with `Metal native present` and
   `MetalFrameProfile frame=… frames=1`. Compare `guest_submit_draws` and
   `guest_submit_mesh_draws` with `draws` and `mesh_draws` across the handoff.
   Use the reference scene's mesh workload to distinguish scene work from UI
   draws. If guest scene work reaches the queue and encoded scene draws stay
   absent, check held queues and `Metal dropped work`. If encoded scene draws
   return under a black present, check the recorded output and present path.
   A zero guest count covers draw ops that reached this submit boundary. Check
   earlier drop logs before attributing it to the title.
