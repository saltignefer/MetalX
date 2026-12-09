//! `VICTORY_METAL_OFFSET_REBIND=0|1` (default 0), read once per process.
//!
//! On, a tracked buffer slot of one encoder whose buffer stays bound and only
//! moves (the argument buffer of consecutive draws and dispatches) encodes
//! `set{Vertex,Fragment,Mesh,Object}BufferOffset` / `setBufferOffset`
//! instead of a full `set*Buffer`. The bridge has handled these opcodes since
//! the first native backend. Pass states start empty per encoder, and a
//! pipeline change, stage switch, `setBytes` or invalidation forgets a slot,
//! so the offset form only follows a full bind of the same buffer in the
//! same encoder under the same pipeline.
//! Off, every binding encodes as before.

use std::sync::OnceLock;

use victory_metal::render::Render;

/// A buffer slot of an encoder: (buffer handle, byte offset).
pub(super) type BufferBinding = (victory_metal::sys::obj_handle_t, u64);

/// What a new binding of a tracked slot costs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rebind {
    /// Already bound as asked: nothing.
    Keep,
    /// The same buffer at another offset: `set*BufferOffset`.
    Offset,
    /// `set*Buffer` (or `setBytes`).
    Full,
}

fn parse(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim() == "1")
}

/// The process-wide switch.
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("VICTORY_METAL_OFFSET_REBIND").ok().as_deref());
        if on {
            tracing::info!("Metal offset-only rebinds on (VICTORY_METAL_OFFSET_REBIND=1)");
        }
        on
    })
}

/// A slot that held `previous` (already known to differ) now takes `value`.
pub(super) fn moved(previous: BufferBinding, value: BufferBinding, on: bool) -> Rebind {
    if on && previous.0 == value.0 { Rebind::Offset } else { Rebind::Full }
}

/// Binds `value` at a slot that holds `slot` (`None`: unknown in this
/// encoder) and records it.
pub(super) fn rebind(slot: &mut Option<BufferBinding>, value: BufferBinding, on: bool) -> Rebind {
    match slot.replace(value) {
        Some(previous) if previous == value => Rebind::Keep,
        Some(previous) => moved(previous, value, on),
        None => Rebind::Full,
    }
}

/// The offset-only form of a buffer binding step.
pub(super) fn offset_step(step: Render<'_>) -> Render<'_> {
    match step {
        Render::VertexBuffer { offset, index, .. } => Render::VertexBufferOffset { offset, index },
        Render::FragmentBuffer { offset, index, .. } => Render::FragmentBufferOffset { offset, index },
        Render::MeshBuffer { offset, index, .. } => Render::MeshBufferOffset { offset, index },
        Render::ObjectBuffer { offset, index, .. } => Render::ObjectBufferOffset { offset, index },
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_moved_buffer_takes_the_offset_call() {
        for on in [false, true] {
            let mut slot = None;
            assert_eq!(rebind(&mut slot, (7, 0), on), Rebind::Full, "unknown slot");
            assert_eq!(rebind(&mut slot, (7, 0), on), Rebind::Keep, "same binding");
            let moved = if on { Rebind::Offset } else { Rebind::Full };
            assert_eq!(rebind(&mut slot, (7, 256), on), moved, "same buffer, new offset");
            assert_eq!(slot, Some((7, 256)));
            assert_eq!(rebind(&mut slot, (8, 256), on), Rebind::Full, "another buffer");
            assert_eq!(rebind(&mut slot, (8, 512), on), moved);
            let mut fresh = None;
            assert_eq!(rebind(&mut fresh, (8, 768), on), Rebind::Full, "a new encoder knows nothing");
        }
    }

    #[test]
    fn moved_compares_handles_only() {
        assert_eq!(moved((1, 0), (1, 64), true), Rebind::Offset);
        assert_eq!(moved((1, 0), (2, 0), true), Rebind::Full);
        assert_eq!(moved((1, 0), (1, 64), false), Rebind::Full);
    }

    #[test]
    fn switch_reads_one_only() {
        assert!(parse(Some("1")));
        assert!(parse(Some(" 1 ")));
        for off in [None, Some("0"), Some(""), Some("on"), Some("2")] {
            assert!(!parse(off), "{off:?}");
        }
    }

    #[test]
    fn offset_step_passes_other_steps_through() {
        assert!(matches!(offset_step(Render::StencilRef(3)), Render::StencilRef(3)));
        assert!(matches!(offset_step(Render::Barrier), Render::Barrier));
    }
}
