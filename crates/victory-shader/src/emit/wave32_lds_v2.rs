//! `VICTORY_SHADER_WAVE32_LDS_V2` (Wave 12 W12-220, off by default; `1` or `all` turns it on).
//!
//! W12-218's corpus X-ray blamed the console wave64 compute programs that keep many
//! `threadgroup_barrier`s (`shadowmask:CS_GenerateShadowMasks_HairOnly` 153,
//! `indirect_light_probes:CS_IrradianceCache_Shade` 286, `scattering_transmittance_system:
//! CS_Gather` 127) on their LDS. Counted by origin over the title's 2,682 compute programs,
//! those programs run in scheduled waves (cross-lane reads keep the console's 64 lanes), and
//! their barriers are the meetings of the two host waves' exchanges, not LDS accesses: in
//! the three above, one or two barriers before LDS accesses, already gone through the
//! scheduled form's `wave_xcl::elide_split_lds`. Over the corpus, 10,539 exchanges against
//! 1,415 kept LDS barriers.
//!
//! An exchange is a publication (store, meeting) and reads, then a completion meeting that
//! keeps the next exchange's store off those reads. `VICTORY_SHADER_EXCHANGE_BANKS` removes
//! the completions whose reads reach the next write of their scratch only through another
//! meeting, by giving consecutive exchanges different scratch banks, at 64 dwords a bank.
//! This switch is the same certificate over banks of two dwords per batched exchange
//! (`bitcode::xcl_banks::compact`): the barrier count of the banks for 48 dwords of
//! threadgroup memory. The choice between the scheduled and the paired form reads the barrier
//! count without it (`bitcode::census::note_form`), so no program changes form. Over the
//! corpus: 16,919 barriers become 11,637 in 280 programs (HairOnly 153 to 92, Shade 286 to
//! 177, ShadeSecondary 263 to 161, CS_Gather 127 to 67); no program's wave size changes.
//!
//! Off: the switch is read nowhere else and nothing is hashed, so every translation is as
//! before.

/// Whether a `VICTORY_SHADER_WAVE32_LDS_V2` value (unset: `None`) turns the switch on:
/// `1` or `all` (trimmed). Pure, for testing.
pub fn parse(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "all"))
}

#[cfg(test)]
thread_local! {
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with the switch read as `on` on this thread (tests).
#[cfg(test)]
pub(super) fn with<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let was = TEST_ON.replace(Some(on));
    let r = f();
    TEST_ON.set(was);
    r
}

/// Whether the switch is on for this process (read once).
pub(super) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse(std::env::var("VICTORY_SHADER_WAVE32_LDS_V2").ok().as_deref())
    })
}

/// What the shader cache hashes for the switch: `None` while it is off.
pub(super) fn key() -> Option<String> {
    on().then(|| "1".to_owned())
}
