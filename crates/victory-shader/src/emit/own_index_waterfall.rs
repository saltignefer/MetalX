//! `VICTORY_SHADER_OWN_INDEX_WATERFALL` (off by default; `1` or `on`): a register-index
//! waterfall ([`super::lower::first_lane::index_waterfalls_of`]) runs once, each lane with its own
//! index, in place of once per index value among the lanes left.
//!
//! The console compiler writes `v[idx]` for a lane-dependent `idx` as a loop of one block:
//!
//! ```text
//! loop: v_readfirstlane_b32 s, v_idx      ; an index one lane left holds
//!       v_cmp_eq_u32 c, s, v_idx          ; the lanes holding it
//!       s_and_saveexec_b64 m, c           ; run just those
//!       s_mov_b32 m0, s
//!       v_movrels_b32 / v_movreld_b32 …   ; lane-local, m0-relative
//!       s_xor_b64 exec, exec, m           ; drop them
//!       s_cbranch_execnz loop
//! ```
//!
//! The translation keeps the loop: each round reads the host wave's first lane
//! (`waveReadLaneFirst`) and runs the 32-way select chain `v_movrels`/`v_movreld` lower to, so a
//! SIMD-group whose lanes hold `n` index values pays `n` chains per waterfall. With the switch
//! the read is the lane's own `v_idx`: the compare is true in every active lane, every lane
//! runs the body in the first round and leaves, and the compiler folds the loop away.
//!
//! Exact: the recognizer admits only bodies of lane-local VALU work by `m0` (no cross-lane op,
//! no compare, no EXEC/VCC/M0 operand) and a read, `m0`, compare and saved mask seen nowhere
//! outside the loop. In the waterfall a lane runs the body once, in the round whose `s` equals
//! its own index, so `s` there *is* its own index; which lanes share its round, and how many
//! rounds there are, are never seen (`scripts/formal/own_index_waterfall.py`). The translator's
//! loop guards (`0x1000` trips a loop, `0x4000` in all) count fewer trips; they cut only a loop
//! the console would not have ended either, and a waterfall ends in at most 32 rounds.
//!
//! Part of the translation: `victory-gpu`'s shader cache hashes [`key`] (only when on, so off
//! keeps every key).

/// Whether a `VICTORY_SHADER_OWN_INDEX_WATERFALL` value (unset: `None`) turns the switch on:
/// `1` or `on`, trimmed. Pure: the host reads the switch (`victory-gpu`
/// `dxil_warm::set_metal_shader_target`) and hands the answer to [`set_on`].
pub fn on_for(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "on"))
}

thread_local! {
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with the switch read as `on` on this thread (tests and offline probes).
pub fn with_on<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_ON.set(self.0);
        }
    }
    let _restore = Restore(TEST_ON.replace(Some(on)));
    f()
}

/// Whether the switch is on ([`set_on`]).
static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Sets [`on`] for the translations to come. Part of the translation: the shader cache and the
/// Metal PSO identity hash [`key`].
pub fn set_on(on: bool) {
    ON.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether `VICTORY_SHADER_OWN_INDEX_WATERFALL` is on ([`set_on`]; off by default).
pub fn on() -> bool {
    if let Some(value) = crate::emit::overrides::get(crate::emit::overrides::Switch::OwnIndexWaterfall) {
        return on_for(value.as_deref());
    }
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    ON.load(std::sync::atomic::Ordering::Relaxed)
}

/// What the shader cache hashes: `None` while off.
pub fn key() -> Option<&'static str> {
    on().then_some("VICTORY_SHADER_OWN_INDEX_WATERFALL=1")
}

/// The `v_readfirstlane_b32` results of `p` the lowering takes as the lane's own value: every
/// register-index waterfall's read while the switch is on, none while off.
pub(super) fn reads(p: &crate::ir::Program) -> crate::fxhash::FxHashSet<crate::ir::Value> {
    if on() { super::lower::first_lane::index_waterfalls_of(p) } else { Default::default() }
}
