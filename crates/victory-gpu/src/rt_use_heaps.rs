//! `VICTORY_RT_USE_HEAPS` (`0 | 1`, unset `0`): a compute encoder with a
//! lifted dispatch (one that takes `USER_RT_BASE`, as `rt_gpu_probe` and
//! `pipeline::metal_sight` tell it) names every native ray-tracing
//! structure and the RT slot table to Metal with `useResource` (read), once
//! per encoder, before its first lifted dispatch.
//!
//! The structures' residency set already sits on every queue title work
//! goes to (`metal_async_queue::add_residency_set`); this tests whether the
//! encoder-level declaration changes what `intersect()` finds. Metal
//! structures are resources of their pool heaps, so naming each makes the
//! heap pages they live on resident for the encoder (victorymetal has no
//! `useHeap:` command).
//!
//! The set ([`UseSet`]) is a snapshot taken under the RT lock and rebuilt
//! only when the bridge's structures changed ([`cached`]); each op holds it,
//! so the handles it encodes stay alive until the op is dropped.
//!
//! Off: nothing but the switch's read ([`on`]).

// The host side is Windows-only; other targets build this for its tests.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::{Arc, OnceLock};

/// Unset, empty and `0` are off, `1` on; `Err` carries a value it does not know.
pub(crate) fn parse(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(other.to_owned()),
    }
}

/// The run's switch, read once (a value it does not know: off, with a warning).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(victory_flags::flag_var!("VICTORY_RT_USE_HEAPS").as_deref()).unwrap_or_else(|value| {
            tracing::warn!(value, "VICTORY_RT_USE_HEAPS not understood (0, 1): off");
            false
        });
        if on {
            tracing::info!("[vm-rt-use-heaps] on: every ray-tracing structure and the slot table resident in each encoder with a lifted dispatch");
        }
        on
    })
}

/// True for the first call only: an encoder declares the set once.
#[derive(Debug, Default)]
pub(crate) struct EncoderOnce(bool);

impl EncoderOnce {
    pub(crate) fn first(&mut self) -> bool {
        !std::mem::replace(&mut self.0, true)
    }
}

/// The set kept in `slot`, made anew by `make` when it was made at another
/// `generation` (or never).
pub(crate) fn cached<T>(slot: &mut Option<(u64, Arc<T>)>, generation: u64, make: impl FnOnce() -> T) -> Arc<T> {
    match slot {
        Some((made_at, set)) if *made_at == generation => Arc::clone(set),
        _ => {
            let set = Arc::new(make());
            *slot = Some((generation, Arc::clone(&set)));
            set
        }
    }
}

/// The run's one `[vm-rt-use-heaps]` line (after the tag).
pub(crate) fn encoder_line(structures: usize) -> String {
    format!("encoder resources={} structures={structures} slot_table=1", structures + 1)
}

/// What a lifted encoder makes resident.
#[cfg(windows)]
pub(crate) struct UseSet {
    /// Every structure the bridge owns, the empty top level too.
    pub(crate) structures: Vec<victory_metal::accel::AccelerationStructure>,
    /// The C4 slot table (outside the pool heaps).
    pub(crate) slots: victory_metal::Buffer,
}

#[cfg(not(windows))]
pub(crate) struct UseSet;

#[cfg(windows)]
mod host {
    use super::*;
    use victory_metal::Compute;

    /// At the push of a compute dispatch of `shader` (translated to `host`):
    /// for a lifted one (it takes `USER_RT_BASE`, as `draw.rs`
    /// `metal_memory` tells), under the probe its ray flags line (once a
    /// shader), under `1` the set its encoder makes resident. Both switches
    /// off: nothing but their reads.
    pub(crate) fn at_push(shader: &crate::pipeline::Shader, host: &victory_shader::emit::HostShader) -> Option<Arc<UseSet>> {
        let (uses, probe) = (on(), crate::rt_gpu_probe::on());
        if !(uses || probe) || !crate::backend::metal_rt::lifted(host.user_data.iter().map(|u| u.root)) {
            return None;
        }
        if probe {
            crate::rt_ray_flags::note_shader(shader);
        }
        if uses { crate::backend::metal_rt_bridge::use_set() } else { None }
    }

    /// The set's `useResource` steps, before the encoder's first lifted
    /// dispatch. They bind nothing.
    pub(crate) fn append_steps<'a>(set: &'a UseSet, steps: &mut Vec<Compute<'a>>) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::info!("[vm-rt-use-heaps] {}", encoder_line(set.structures.len())));
        steps.reserve(set.structures.len() + 1);
        steps.push(Compute::UseBuffer { buffer: &set.slots });
        steps.extend(set.structures.iter().map(|structure| Compute::UseStructure { structure }));
    }
}

#[cfg(windows)]
pub(crate) use host::{append_steps, at_push};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_takes_0_and_1_and_refuses_the_rest() {
        for v in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert_eq!(parse(v), Ok(false), "{v:?}");
        }
        assert_eq!(parse(Some("1")), Ok(true));
        assert_eq!(parse(Some("1\n")), Ok(true));
        assert_eq!(parse(Some("on")), Err("on".to_owned()));
        assert_eq!(parse(Some("2")), Err("2".to_owned()));
    }

    #[test]
    fn once_per_encoder() {
        let mut encoder = EncoderOnce::default();
        assert!(encoder.first());
        assert!(!encoder.first());
        assert!(!encoder.first());
        // The next encoder starts again.
        assert!(EncoderOnce::default().first());
    }

    #[test]
    fn the_set_is_made_again_only_at_another_generation() {
        let mut slot = None;
        let mut made = 0;
        let mut make = |n: u32| {
            made += 1;
            vec![n]
        };
        let a = cached(&mut slot, 0, || make(1));
        let b = cached(&mut slot, 0, || make(2));
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(*b, [1]);
        let c = cached(&mut slot, 1, || make(3));
        assert_eq!(*c, [3]);
        assert!(!Arc::ptr_eq(&a, &c));
        assert!(Arc::ptr_eq(&c, &cached(&mut slot, 1, || make(4))));
        assert_eq!(made, 2);
    }

    #[test]
    fn encoder_line_counts_the_slot_table() {
        assert_eq!(encoder_line(0), "encoder resources=1 structures=0 slot_table=1");
        assert_eq!(encoder_line(2047), "encoder resources=2048 structures=2047 slot_table=1");
    }
}
