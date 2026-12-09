//! A render target view draws in the format it names.
//!
//! A D3D12 render target view names the format its writes are stored in.
//! The Metal pass used to bind the texture itself, in its storage format, so
//! a write through a UNORM view of an sRGB texture was encoded once more by
//! the hardware (the title's boot movie: `ps_srgb_write` encodes by hand,
//! then writes through R8G8B8A8_UNORM into R8G8B8A8_UNORM_SRGB storage).
//!
//! When a view names the other half of its texture's sRGB pair (RGBA8 or
//! BGRA8), or the other half of the R32 pair (an `R32_FLOAT` view of
//! `R32_TYPELESS` UAV storage, which is `R32Uint`), or an `R32G32_FLOAT` view
//! of `R32G32_TYPELESS` UAV storage with native 64-bit atomics (`RG32Uint`),
//! draws and whole clears go
//! through a Metal view of the texture in that format, one per texture
//! ([`TwinKey`]), and the pipeline is built for it. sRGB rectangle clears
//! keep the texture's attachment and convert the clear value instead
//! ([`clear_color`]); R32 rectangle clears, whose value no conversion keeps
//! (a float stored as an integer), go through the view as well
//! ([`clear_converts`]). The first [`LOGGED`] distinct mismatches before 3D
//! and the first [`LOGGED`] in 3D are logged, so a run names the passes this
//! touches.

use std::sync::atomic::{AtomicU64, Ordering};

use super::metal_map::MtlPixelFormat as P;

/// Distinct (texture format, view format, user) mismatches logged, before
/// 3D and again in 3D.
const LOGGED: usize = 32;

static DRAWS: AtomicU64 = AtomicU64::new(0);
static CLEARS: AtomicU64 = AtomicU64::new(0);

/// The other format of an sRGB pair, for a Metal pixel format.
fn srgb_twin(pixel: u32) -> Option<u32> {
    const RGBA: u32 = P::RGBA8Unorm as u32;
    const RGBA_SRGB: u32 = P::RGBA8Unorm_sRGB as u32;
    const BGRA: u32 = P::BGRA8Unorm as u32;
    const BGRA_SRGB: u32 = P::BGRA8Unorm_sRGB as u32;
    Some(match pixel {
        RGBA => RGBA_SRGB,
        RGBA_SRGB => RGBA,
        BGRA => BGRA_SRGB,
        BGRA_SRGB => BGRA,
        _ => return None,
    })
}

/// The other format of the R32 pair: `R32_TYPELESS` storage is `R32Uint`
/// with a UAV (atomic-capable), `R32Float` without one, and a render target
/// view of it may name either.
fn r32_twin(pixel: u32) -> Option<u32> {
    const FLOAT: u32 = P::R32Float as u32;
    const UINT: u32 = P::R32Uint as u32;
    Some(match pixel {
        FLOAT => UINT,
        UINT => FLOAT,
        _ => return None,
    })
}

/// The float format of `R32G32_TYPELESS` UAV storage made `RG32Uint` for
/// native 64-bit atomics (W12-35, `format_view::storage_pixel_for`). Only
/// that direction: an `RG32Float` texture is never typeless UAV storage.
fn rg32_twin(pixel: u32) -> Option<u32> {
    (pixel == P::RG32Uint as u32).then_some(P::RG32Float as u32)
}

/// The Metal format a render target view that names DXGI format `named`
/// (0: none, the texture's own) draws in, for a texture stored as Metal
/// format `storage`: its sRGB, R32 or RG32 twin when the view names that,
/// else `None` (the texture's own format).
pub(crate) fn twin_format(storage: u32, named: u32) -> Option<u32> {
    let twin = srgb_twin(storage).or_else(|| r32_twin(storage)).or_else(|| rg32_twin(storage))?;
    (named_pixel(named)? == twin).then_some(twin)
}

/// Whether a rectangle clear through twin format `view` keeps the texture's
/// attachment and converts its value ([`clear_color`]): sRGB pairs only. An
/// R32 one clears through the view, as no value cleared into the integer
/// storage stores a float's bits.
pub(crate) fn clear_converts(view: u32) -> bool {
    srgb_twin(view).is_some()
}

/// The Metal format of a DXGI render target view format of the pairs:
/// R8G8B8A8_UNORM(_SRGB) 28/29, B8G8R8A8_UNORM(_SRGB) 87/91,
/// B8G8R8X8_UNORM(_SRGB) 88/93 (stored as BGRA8 in Metal) and
/// R32_FLOAT / R32_UINT 41/42 and R32G32_FLOAT 16.
fn named_pixel(named: u32) -> Option<u32> {
    Some(match named {
        28 => P::RGBA8Unorm as u32,
        29 => P::RGBA8Unorm_sRGB as u32,
        87 | 88 => P::BGRA8Unorm as u32,
        91 | 93 => P::BGRA8Unorm_sRGB as u32,
        41 => P::R32Float as u32,
        42 => P::R32Uint as u32,
        16 => P::RG32Float as u32,
        _ => return None,
    })
}

/// The one view a texture gets for its render target views: the whole
/// texture (every level and slice, its own type) in the twin format. A
/// view's level and slice stay the attachment's, so every render target
/// view of a texture shares it.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TwinKey {
    pub(crate) format: u32,
    pub(crate) type_: u32,
    pub(crate) levels: (u16, u16),
    pub(crate) slices: (u16, u16),
}

impl TwinKey {
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn whole(format: u32, type_: u32, mips: u32, slices: u32) -> Self {
        Self { format, type_, levels: (0, mips as u16), slices: (0, slices as u16) }
    }
}

fn is_srgb(pixel: u32) -> bool {
    pixel == P::RGBA8Unorm_sRGB as u32 || pixel == P::BGRA8Unorm_sRGB as u32
}

fn eotf(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn oetf(v: f32) -> f32 {
    if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

/// The clear value that, cleared into storage format `storage`, stores what
/// `color` cleared through a view in its twin `view` would: decoded when
/// the storage encodes and the view does not, encoded the other way round.
/// Alpha is never encoded.
pub(crate) fn clear_color(storage: u32, view: u32, color: [f32; 4]) -> [f32; 4] {
    let convert: fn(f32) -> f32 = match (is_srgb(storage), is_srgb(view)) {
        (true, false) => eotf,
        (false, true) => oetf,
        _ => return color,
    };
    let [r, g, b, a] = color;
    [convert(r.clamp(0.0, 1.0)), convert(g.clamp(0.0, 1.0)), convert(b.clamp(0.0, 1.0)), a]
}

/// What wrote through a twin view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum User<'a> {
    Draw(&'a str),
    Clear,
}

/// Counts one draw or clear that went through a twin view.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn count(user: User<'_>) {
    match user {
        User::Draw(_) => DRAWS.fetch_add(1, Ordering::Relaxed),
        User::Clear => CLEARS.fetch_add(1, Ordering::Relaxed),
    };
}

/// Draws and clears that went through a twin view in this run.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn counts() -> [u64; 2] {
    [DRAWS.load(Ordering::Relaxed), CLEARS.load(Ordering::Relaxed)]
}

fn mix(mut x: u64) -> u64 {
    // splitmix64's finalizer.
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// A nonzero 64-bit key of (texture DXGI format, view DXGI format, user),
/// made without allocating. A pixel shader hash is 16 hex digits; any
/// other string is hashed (FNV-1a). Two keys that collide share a log line.
fn key(texture: u32, view: u32, user: User<'_>) -> u64 {
    let user = match user {
        User::Draw(hash) => u64::from_str_radix(hash, 16).unwrap_or_else(|_| {
            hash.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
        }),
        User::Clear => u64::MAX,
    };
    mix(user ^ mix((u64::from(texture) << 32) | u64::from(view))).max(1)
}

/// The first [`LOGGED`] distinct keys, each admitted once, without a lock:
/// a key already seen, or one past the budget, costs at most [`LOGGED`]
/// atomic loads.
struct Seen {
    /// Admitted keys, then zeros.
    keys: [AtomicU64; LOGGED],
}

impl Seen {
    const fn new() -> Self {
        Self { keys: [const { AtomicU64::new(0) }; LOGGED] }
    }

    fn admit(&self, key: u64) -> bool {
        for slot in &self.keys {
            // Plain loads first: a failed exchange would still take the
            // cache line from every other recording thread.
            let mut held = slot.load(Ordering::Relaxed);
            if held == 0 {
                match slot.compare_exchange(0, key, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => return true,
                    Err(now) => held = now,
                }
            }
            if held == key {
                return false;
            }
        }
        false
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.keys.iter().filter(|k| k.load(Ordering::Relaxed) != 0).count()
    }
}

/// Mismatches logged before 3D, and in 3D: menus and splash screens never
/// use up the budget of the 3D passes.
static SEEN: [Seen; 2] = [Seen::new(), Seen::new()];

/// Logs a render target view that names the twin of its texture's format,
/// once per distinct (texture DXGI format, view DXGI format, user), for the
/// first [`LOGGED`] before 3D and the first [`LOGGED`] in 3D (`frame_3d >
/// 0`). `applied`: drawn through the twin view.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn note(texture_dxgi: u32, storage: u32, view_dxgi: u32, view: u32, user: User<'_>, applied: bool, frame_3d: u64) {
    if !SEEN[usize::from(frame_3d > 0)].admit(key(texture_dxgi, view_dxgi, user)) {
        return;
    }
    let (pixel_shader, kind) = match user {
        User::Draw(hash) => (hash, "draw"),
        User::Clear => ("-", "clear"),
    };
    let frame = if frame_3d == 0 { String::from("pre-3D") } else { frame_3d.to_string() };
    let [draws, clears] = counts();
    tracing::info!(
        texture_dxgi, texture_metal = storage, view_dxgi, view_metal = view, pixel_shader, kind,
        frame_3d = %frame, applied, twin_draws = draws, twin_clears = clears,
        "Metal render target view names the twin of its texture's format"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const RGBA: u32 = P::RGBA8Unorm as u32;
    const RGBA_SRGB: u32 = P::RGBA8Unorm_sRGB as u32;
    const BGRA: u32 = P::BGRA8Unorm as u32;
    const BGRA_SRGB: u32 = P::BGRA8Unorm_sRGB as u32;

    #[test]
    fn a_view_naming_the_srgb_twin_draws_in_it() {
        // (storage, DXGI format the view names, attachment format)
        let table = [
            // The boot movie: a UNORM view of sRGB storage.
            (RGBA_SRGB, 28, Some(RGBA)),
            (RGBA, 29, Some(RGBA_SRGB)),
            (BGRA_SRGB, 87, Some(BGRA)),
            (BGRA, 91, Some(BGRA_SRGB)),
            // BGRX views of BGRA storage are the same pair in Metal.
            (BGRA, 93, Some(BGRA_SRGB)),
            (BGRA_SRGB, 88, Some(BGRA)),
            // The texture's own format, or no format named.
            (RGBA, 28, None),
            (RGBA_SRGB, 29, None),
            (BGRA, 87, None),
            (RGBA_SRGB, 0, None),
            (RGBA, 0, None),
            // Not a pair: another layout, or another family.
            (RGBA, 91, None),
            (BGRA_SRGB, 28, None),
            (RGBA, 24, None),
            (P::RGBA16Float as u32, 29, None),
            (P::RGB10A2Unorm as u32, 29, None),
            (P::RGBA8Uint as u32, 29, None),
            // A typeless name gives no twin.
            (RGBA_SRGB, 27, None),
            // An R32_FLOAT view of R32_TYPELESS UAV storage (R32Uint), and
            // an R32_UINT one of its storage without a UAV (R32Float).
            (P::R32Uint as u32, 41, Some(P::R32Float as u32)),
            (P::R32Float as u32, 42, Some(P::R32Uint as u32)),
            (P::R32Uint as u32, 42, None),
            (P::R32Float as u32, 41, None),
            (P::R32Uint as u32, 0, None),
            (P::R32Uint as u32, 39, None),
            (P::R32Uint as u32, 43, None),
            (RGBA, 41, None),
            (P::R32Uint as u32, 28, None),
            // An R32G32_FLOAT view of R32G32_TYPELESS UAV storage with native
            // 64-bit atomics (RG32Uint); never the other way.
            (P::RG32Uint as u32, 16, Some(P::RG32Float as u32)),
            (P::RG32Uint as u32, 17, None),
            (P::RG32Uint as u32, 0, None),
            (P::RG32Float as u32, 17, None),
            (P::RG32Float as u32, 16, None),
            (P::R32Uint as u32, 16, None),
        ];
        for (storage, named, attachment) in table {
            assert_eq!(twin_format(storage, named), attachment, "storage {storage} view {named}");
        }
    }


    #[test]
    fn only_srgb_rectangle_clears_convert_their_value() {
        for view in [RGBA, RGBA_SRGB, BGRA, BGRA_SRGB] {
            assert!(clear_converts(view), "{view}");
        }
        // 0.5 cleared into R32Uint storage would store 0: the view clears.
        assert!(!clear_converts(P::R32Float as u32));
        assert!(!clear_converts(P::R32Uint as u32));
    }

    #[test]
    fn a_rectangle_clear_stores_what_the_view_would() {
        let grey = [0.5, 0.25, 1.0, 0.5];
        assert_eq!(clear_color(RGBA, RGBA, grey), grey);
        assert_eq!(clear_color(RGBA_SRGB, RGBA_SRGB, grey), grey);
        // UNORM view of sRGB storage: the hardware encodes, so the value is decoded first.
        let decoded = clear_color(RGBA_SRGB, RGBA, grey);
        assert_eq!(decoded[3], 0.5);
        for (stored, wanted) in decoded[..3].iter().map(|&v| oetf(v)).zip(&grey[..3]) {
            assert!((stored - wanted).abs() < 1e-5, "{stored} {wanted}");
        }
        // sRGB view of UNORM storage: encoded here, as the view would.
        let encoded = clear_color(BGRA, BGRA_SRGB, [0.214, 0.0, 1.0, 1.0]);
        for (got, wanted) in encoded.iter().zip([0.5, 0.0, 1.0, 1.0]) {
            assert!((got - wanted).abs() < 1e-3, "{encoded:?}");
        }
        assert_eq!(encoded[3], 1.0);
    }

    #[test]
    fn each_mismatch_is_logged_once_and_only_the_first_32() {
        let seen = Seen::new();
        assert!(seen.admit(key(29, 28, User::Draw("f9bf13c6c099ccec"))));
        assert!(!seen.admit(key(29, 28, User::Draw("f9bf13c6c099ccec"))));
        assert!(seen.admit(key(29, 28, User::Clear)));
        assert!(seen.admit(key(29, 28, User::Draw("3bfe730f7e24ee1a"))));
        // The same user through another pair of formats is another key.
        assert!(seen.admit(key(28, 29, User::Draw("3bfe730f7e24ee1a"))));
        assert!(seen.admit(key(29, 28, User::Draw("not a hash"))));
        for i in 0..64 {
            seen.admit(key(28, 29, User::Draw(&format!("{i:016x}"))));
        }
        assert_eq!(seen.len(), LOGGED);
        assert!(!seen.admit(key(87, 91, User::Clear)));
    }

    #[test]
    fn mismatches_before_3d_leave_the_3d_budget_whole() {
        let [before, in_3d] = [Seen::new(), Seen::new()];
        for i in 0..64 {
            before.admit(key(29, 28, User::Draw(&format!("{i:016x}"))));
        }
        assert!(!before.admit(key(29, 28, User::Clear)));
        // A key logged before 3D is logged again in 3D.
        assert!(in_3d.admit(key(29, 28, User::Draw(&format!("{:016x}", 0)))));
        assert!(in_3d.admit(key(29, 28, User::Clear)));
    }

    #[test]
    fn a_full_budget_admits_nothing_from_any_thread() {
        let seen = Seen::new();
        let admitted: usize = std::thread::scope(|s| {
            let workers: Vec<_> = (0..4u32)
                .map(|t| {
                    let seen = &seen;
                    s.spawn(move || (0..32u32).filter(|i| seen.admit(key(t, *i, User::Clear))).count())
                })
                .collect();
            workers.into_iter().map(|w| w.join().unwrap()).sum()
        });
        assert_eq!(admitted, LOGGED);
        assert_eq!(seen.len(), LOGGED);
    }
}
