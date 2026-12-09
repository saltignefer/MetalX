//! Constant windows (W7-1, `VICTORY_SHADER_CONST_WINDOW`, on by default since Wave 8).
//!
//! A scalar buffer load (`s_buffer_load_dword*`) reads a constant buffer
//! through a descriptor it loads from a table or from the view heap. Lowered
//! through the heap (`createHandleFromHeap`), Metal Shader Converter types the
//! buffer as device memory (`ptr addrspace(1)`), so the title's constants are
//! device loads at uniform addresses that stay in the shader body and hold
//! registers. A root CBV is constant memory (`ptr addrspace(2)`), which the
//! backend may load once per dispatch.
//!
//! Where the heap slot of the descriptor is a pure function of user data
//! and constants (the descriptor load's base is a table's or root constant's
//! user-data dword, plus constants, at most two such dwords), the load reads
//! a root CBV `b<SLOT_CONST_WINDOWS + k>` instead, and [`ConstantWindow`]
//! tells the host how to find that slot from the user data it binds: the
//! host evaluates the expression and binds the buffer of the view there.
//! User data is fixed for a dispatch, so the host's slot is the one the
//! shader would compute. The console reads such loads through its scalar
//! cache, which sees the dispatch's own writes only after `s_dcache_inv`:
//! a program with a scalar cache invalidation, write-back or scalar store
//! gets no windows. At most [`MAX_WINDOWS`] windows per program, fewer
//! where the root signature's 64 dwords have less room ([`window_cap`]);
//! other loads keep the heap path.
//!
//! The host decides per binding whether a window may be read at all: a
//! root CBV is a bare address with no size, so where the slot's view is
//! shorter than the window's reads (or a typed buffer view) the host sets
//! the window's bit in [`USER_CONST_WINDOW_HEAP`], and that load takes the
//! heap path in a uniform branch, as with the windows off. The root CBV is
//! read unconditionally (the host binds a zero buffer at least
//! [`MAX_BYTES`] long where the bit is set), so the window's own loads stay
//! straight-line constant loads.
//!
//! Modes: `1` (also unset or empty) reads through the windows; `shadow`
//! reads both, keeps the heap read, and counts the loads whose two reads
//! differ in the root UAV [`SLOT_CONST_WINDOW_FAULTS`] (bit clear only).
//! Anything else (`0` say): off, and the translation is what it was without
//! this module. The host
//! enables the windows for itself ([`set_host_const_window`], the Metal
//! backend); the shader cache keys on the variable and on that.
//!
//! Bounded windows (`VICTORY_SHADER_CONST_WINDOW_BOUNDED=1`, with the
//! windows `1`; off by default). A window with the heap fallback keeps the
//! heap read of every load in the program and merges both reads in a phi,
//! so Metal Shader Converter still sees a device (`addrspace(1)`) load
//! behind every constant and cannot keep it in constant memory or hoist it
//! out of the body. A load through a table's CBV takes a bounded window
//! instead: no heap path, and the host binds the view's own buffer for a
//! short or typed view too, with the rows the view holds in the window's
//! [`USER_CONST_WINDOW_ROWS`] word (0: the zero buffer). A row at or past
//! that count reads 0 (row 0 of the root instead), as a bounds-checked
//! read past a view's end does; the root is never read past the rows the
//! view holds. Bounded and fallback windows never share a root
//! (`place_bounded`); a bounded window needs one more root dword
//! ([`window_cap_bounded`], which only a program that places one takes).
//!
//! [`SLOT_CONST_WINDOW_FAULTS`]: super::shader::SLOT_CONST_WINDOW_FAULTS
//! [`USER_CONST_WINDOW_HEAP`]: super::shader::USER_CONST_WINDOW_HEAP
//! [`USER_CONST_WINDOW_ROWS`]: super::shader::USER_CONST_WINDOW_ROWS

use super::shader::SLOT_CONST_WINDOWS;

/// Windows per program.
pub const MAX_WINDOWS: usize = 8;
/// User-data dwords one window's expression sums.
pub const MAX_TERMS: usize = 2;
/// Bytes a root CBV can hold (4,096 rows of 16 bytes): reads past them keep the heap.
pub const MAX_BYTES: u32 = 65536;
/// The heap slot of a descriptor at a byte offset (32-byte view descriptors).
pub const VIEW_SHIFT: u8 = 5;
/// Dwords of a root signature (D3D12's limit): a root view takes 2, a root
/// constant 1.
pub const ROOT_DWORDS: u32 = 64;
/// Dwords kept for the host's own roots and words beside a program's: six
/// root views (strides, memory directory and faults, view addresses, sampler
/// heap, shadow counters) and four host words.
const OWN_DWORDS: u32 = 6 * 2 + 4;

/// The windows a program may have: [`MAX_WINDOWS`], or fewer where its
/// `user_words` of user data and `root_views` root descriptors leave less
/// than 2 dwords each in the root signature, past the one host word the
/// windows share ([`USER_CONST_WINDOW_HEAP`]).
///
/// [`USER_CONST_WINDOW_HEAP`]: super::shader::USER_CONST_WINDOW_HEAP
pub fn window_cap(user_words: u32, root_views: u32) -> usize {
    let left = ROOT_DWORDS.saturating_sub(user_words + 2 * root_views + OWN_DWORDS);
    MAX_WINDOWS.min((left.saturating_sub(1) / 2) as usize)
}

/// [`window_cap`] where any window may be bounded: 3 dwords each (the root
/// CBV and its rows word).
pub fn window_cap_bounded(user_words: u32, root_views: u32) -> usize {
    let left = ROOT_DWORDS.saturating_sub(user_words + 2 * root_views + OWN_DWORDS);
    MAX_WINDOWS.min((left.saturating_sub(1) / 3) as usize)
}

/// `VICTORY_SHADER_CONST_WINDOW_BOUNDED`'s value: `1` on, anything else off.
pub fn parse_bounded(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// Whether windows in `mode` are bounded where the variable reads `value`:
/// [`parse_bounded`], with the windows on (not in shadow mode, which keeps
/// the heap read). The shader cache keys on this, not on the spelling.
pub fn bounded_for(mode: Mode, value: Option<&str>) -> bool {
    mode == Mode::On && parse_bounded(value)
}

/// Whether a program in `mode` takes bounded windows ([`bounded_for`] the
/// variable).
pub fn bounded(mode: Mode) -> bool {
    if mode != Mode::On {
        return false;
    }
    #[cfg(test)]
    if let Some(on) = TEST_BOUNDED.get() {
        return on;
    }
    static BOUNDED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BOUNDED.get_or_init(|| bounded_for(mode, std::env::var("VICTORY_SHADER_CONST_WINDOW_BOUNDED").ok().as_deref()))
}

/// What `VICTORY_SHADER_CONST_WINDOW` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    /// Window and heap reads both, mismatches counted; the heap read is used.
    Shadow,
    /// Window reads only.
    On,
}

/// `VICTORY_SHADER_CONST_WINDOW`'s value: `1`, unset or empty on, `shadow` shadow, anything
/// else (`0` say) off.
pub fn parse_mode(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        None | Some("" | "1") => Mode::On,
        Some("shadow") => Mode::Shadow,
        _ => Mode::Off,
    }
}

/// The mode the variable asks for (read once).
pub fn mode() -> Mode {
    #[cfg(test)]
    if let Some(mode) = TEST_MODE.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var("VICTORY_SHADER_CONST_WINDOW").ok().as_deref()))
}

/// Whether the host binds constant windows (the Metal backend does).
static HOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// See [`HOST`].
pub fn set_host_const_window(on: bool) {
    HOST.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// See [`HOST`].
pub fn host_const_window() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HOST.get() {
        return on;
    }
    HOST.load(std::sync::atomic::Ordering::Relaxed)
}

/// The mode translations take: [`mode`] where the host binds windows, else off.
pub fn effective() -> Mode {
    if host_const_window() { mode() } else { Mode::Off }
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_MODE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_HOST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_BOUNDED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether an instruction may change what the scalar cache shows within the
/// dispatch: an invalidation, a write-back, a scalar store or atomic.
pub fn touches_scalar_cache(name: &str) -> bool {
    ["s_dcache_", "s_store_", "s_buffer_store", "s_scratch_store", "s_atomic_", "s_buffer_atomic_"]
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

/// The mode a program with these instructions takes: [`effective`], or off
/// where one [`touches_scalar_cache`].
pub fn program_mode<'n>(names: impl IntoIterator<Item = &'n str>) -> Mode {
    match effective() {
        Mode::Off => Mode::Off,
        _ if names.into_iter().any(touches_scalar_cache) => Mode::Off,
        mode => mode,
    }
}

/// User-data dword `user` (the host's user-data index), shifted left by `shl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WindowTerm {
    pub user: u32,
    pub shl: u8,
}

/// One constant window: the root CBV `b<slot>` holds the buffer of the view
/// at heap slot `(Σ user[term.user] << term.shl + add) >> shift` (32-bit
/// wrapping sums), as the shader's heap path computes it before its clamps.
/// The loads through it read below `bytes` (a multiple of 16).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ConstantWindow {
    pub slot: u8,
    pub terms: Vec<WindowTerm>,
    pub add: u32,
    pub shift: u8,
    pub bytes: u32,
}

impl ConstantWindow {
    /// The heap slot for user data `user` (user-data index → dword).
    pub fn heap_index(&self, user: impl Fn(u32) -> u32) -> u32 {
        let sum = self.terms.iter().fold(self.add, |sum, t| {
            sum.wrapping_add(user(t.user).wrapping_shl(u32::from(t.shl)))
        });
        sum >> self.shift
    }
}

/// A 32-bit value as user-data dwords and a constant (wrapping sums).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Affine {
    pub terms: Vec<WindowTerm>,
    pub add: u32,
}

impl Affine {
    pub fn constant(add: u32) -> Self {
        Self { terms: Vec::new(), add }
    }

    pub fn user(user: u32) -> Self {
        Self { terms: vec![WindowTerm { user, shl: 0 }], add: 0 }
    }

    /// The sum, if it has at most [`MAX_TERMS`] terms.
    pub fn plus(mut self, other: Self) -> Option<Self> {
        self.terms.extend(other.terms);
        self.add = self.add.wrapping_add(other.add);
        (self.terms.len() <= MAX_TERMS).then_some(self)
    }

    /// The value shifted left by `k` (below 32), if no term moves past bit 31.
    pub fn shifted(mut self, k: u32) -> Option<Self> {
        if k > 31 {
            return None;
        }
        for t in &mut self.terms {
            let shl = u32::from(t.shl) + k;
            if shl > 31 {
                return None;
            }
            t.shl = shl as u8;
        }
        self.add = self.add.wrapping_shl(k);
        Some(self)
    }

    pub fn as_constant(&self) -> Option<u32> {
        self.terms.is_empty().then_some(self.add)
    }
}

/// The window for heap slot `(index) >> VIEW_SHIFT` read below byte `end`: an
/// existing one with the same expression (its bytes grown), or a new one while
/// there are fewer than `cap` ([`window_cap`]). Its position in `windows`.
pub(crate) fn place(windows: &mut Vec<ConstantWindow>, index: Affine, end: u32, cap: usize) -> Option<usize> {
    if end > MAX_BYTES {
        return None;
    }
    let bytes = end.next_multiple_of(16);
    if let Some(k) = windows.iter().position(|w| w.terms == index.terms && w.add == index.add) {
        windows[k].bytes = windows[k].bytes.max(bytes);
        return Some(k);
    }
    if windows.len() >= cap.min(MAX_WINDOWS) {
        return None;
    }
    windows.push(ConstantWindow {
        slot: SLOT_CONST_WINDOWS + windows.len() as u8,
        terms: index.terms,
        add: index.add,
        shift: VIEW_SHIFT,
        bytes,
    });
    Some(windows.len() - 1)
}

/// [`place`] for a program with bounded windows: only a window of the same
/// kind (`is_bounded(k)` equal to `bounded`) is shared, since the host binds
/// a short view differently for each (the view and its rows, or the zero
/// buffer and the heap bit). Whether a window is bounded is the caller's to
/// keep (the program reads its rows word).
pub(crate) fn place_bounded(
    windows: &mut Vec<ConstantWindow>,
    is_bounded: impl Fn(usize) -> bool,
    index: Affine,
    end: u32,
    cap: usize,
    bounded: bool,
) -> Option<usize> {
    if end > MAX_BYTES {
        return None;
    }
    let bytes = end.next_multiple_of(16);
    let same = |(k, w): &(usize, &ConstantWindow)| w.terms == index.terms && w.add == index.add && is_bounded(*k) == bounded;
    if let Some(k) = windows.iter().enumerate().find(same).map(|(k, _)| k) {
        windows[k].bytes = windows[k].bytes.max(bytes);
        return Some(k);
    }
    if windows.len() >= cap.min(MAX_WINDOWS) {
        return None;
    }
    windows.push(ConstantWindow {
        slot: SLOT_CONST_WINDOWS + windows.len() as u8,
        terms: index.terms,
        add: index.add,
        shift: VIEW_SHIFT,
        bytes,
    });
    Some(windows.len() - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with<R>(mode: Option<Mode>, host: Option<bool>, f: impl FnOnce() -> R) -> R {
        let (m, h) = (TEST_MODE.replace(mode), TEST_HOST.replace(host));
        let r = f();
        TEST_MODE.set(m);
        TEST_HOST.set(h);
        r
    }

    #[test]
    fn modes_parse_and_need_the_host() {
        assert_eq!(parse_mode(None), Mode::On, "unset: the default");
        assert_eq!(parse_mode(Some("")), Mode::On, "empty: the default");
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("off")), Mode::Off);
        assert_eq!(parse_mode(Some("1")), Mode::On);
        assert_eq!(parse_mode(Some(" shadow ")), Mode::Shadow);
        assert_eq!(parse_mode(Some("on")), Mode::Off);
        assert_eq!(with(Some(Mode::On), Some(false), effective), Mode::Off);
        assert_eq!(with(Some(Mode::On), Some(true), effective), Mode::On);
        assert_eq!(with(Some(Mode::Shadow), Some(true), effective), Mode::Shadow);
    }

    #[test]
    fn scalar_cache_writers_and_invalidations_refuse_windows() {
        for name in ["s_dcache_inv", "s_dcache_wb", "s_store_dword", "s_buffer_store_dwordx2",
            "s_scratch_store_dword", "s_atomic_add", "s_buffer_atomic_or"]
        {
            assert!(touches_scalar_cache(name), "{name}");
            let names = ["s_load_dwordx4", name, "s_buffer_load_dword"];
            assert_eq!(with(Some(Mode::On), Some(true), || program_mode(names)), Mode::Off, "{name}");
        }
        for name in ["s_buffer_load_dwordx4", "s_load_dwordx8", "buffer_gl0_inv", "buffer_store_dword"] {
            assert!(!touches_scalar_cache(name), "{name}");
        }
        let names = ["s_load_dwordx4", "s_buffer_load_dword", "buffer_store_dword"];
        assert_eq!(with(Some(Mode::On), Some(true), || program_mode(names)), Mode::On);
        assert_eq!(with(Some(Mode::Shadow), Some(true), || program_mode(names)), Mode::Shadow);
        assert_eq!(with(Some(Mode::On), Some(false), || program_mode(names)), Mode::Off);
    }

    /// Every supported shape, built as the translator builds it, evaluates
    /// as the heap path's `(base + offset + soffset) >> 5`.
    #[test]
    fn window_expressions_round_trip() {
        let user = |i: u32| [0x0000_1240, 7, 0xffff_ffe0, 3][i as usize];
        let shapes: [(Affine, u32); 6] = [
            // (table + 3232) >> 5: Gather31's shape.
            (Affine::user(0).plus(Affine::constant(3232)).unwrap(), (0x1240 + 3232) >> 5),
            // A heap-rooted load at a constant byte.
            (Affine::constant(0).plus(Affine::constant(17 * 32)).unwrap(), 17),
            // (table + (constant << 5) + 32) >> 5: a root-constant index.
            (
                Affine::user(0).plus(Affine::user(1).shifted(5).unwrap()).unwrap().plus(Affine::constant(32)).unwrap(),
                (0x1240 + (7 << 5) + 32) >> 5,
            ),
            // ((constant + 2) << 5) >> 5.
            (Affine::user(1).plus(Affine::constant(2)).unwrap().shifted(5).unwrap(), 9),
            // A wrapping sum: (0xffffffe0 + 64) >> 5.
            (Affine::user(2).plus(Affine::constant(64)).unwrap(), 1),
            // A soffset of its own user dword.
            (Affine::user(3).plus(Affine::user(0)).unwrap(), (3 + 0x1240) >> 5),
        ];
        for (n, (index, slot)) in shapes.into_iter().enumerate() {
            let mut windows = Vec::new();
            let k = place(&mut windows, index, 4, MAX_WINDOWS).unwrap();
            assert_eq!(windows[k].heap_index(user), slot, "shape {n}");
            assert_eq!(windows[k].slot, SLOT_CONST_WINDOWS);
            assert_eq!(windows[k].bytes, 16);
        }
        // A third user dword, or a term shifted past bit 31, has no window.
        let two = Affine::user(0).plus(Affine::user(1)).unwrap();
        assert!(two.clone().plus(Affine::user(2)).is_none());
        assert!(Affine::user(0).shifted(31).unwrap().shifted(1).is_none());
        assert_eq!(Affine::constant(3).shifted(4).unwrap().as_constant(), Some(48));
        assert_eq!(two.as_constant(), None);
    }

    #[test]
    fn windows_are_shared_by_expression_and_capped() {
        let mut windows = Vec::new();
        let at = |n: u32| Affine::user(0).plus(Affine::constant(32 * n)).unwrap();
        let cap = MAX_WINDOWS;
        assert_eq!(place(&mut windows, at(1), 20, cap), Some(0));
        // The same slot read further: one window, its bytes grown to whole rows.
        assert_eq!(place(&mut windows, at(1), 100, cap), Some(0));
        assert_eq!(windows[0].bytes, 112);
        assert_eq!(place(&mut windows, at(1), 8, cap), Some(0));
        assert_eq!(windows[0].bytes, 112);
        for n in 2..=MAX_WINDOWS as u32 {
            assert_eq!(place(&mut windows, at(n), 4, cap), Some(n as usize - 1));
        }
        assert_eq!(windows.len(), MAX_WINDOWS);
        let slots: Vec<u8> = windows.iter().map(|w| w.slot).collect();
        assert_eq!(slots, (0..MAX_WINDOWS as u8).map(|k| SLOT_CONST_WINDOWS + k).collect::<Vec<_>>());
        // A ninth expression keeps the heap; known ones still find theirs.
        assert_eq!(place(&mut windows, at(100), 4, cap), None);
        assert_eq!(place(&mut windows, at(3), 4, cap), Some(2));
        // Past a root CBV's 64 KiB: the heap.
        assert_eq!(place(&mut Vec::new(), at(1), MAX_BYTES + 4, cap), None);
        assert_eq!(place(&mut Vec::new(), at(1), MAX_BYTES, cap), Some(0));
        // A smaller cap (the root signature's room) stops sooner; 0 allows none.
        let mut two = Vec::new();
        assert_eq!(place(&mut two, at(1), 4, 2), Some(0));
        assert_eq!(place(&mut two, at(2), 4, 2), Some(1));
        assert_eq!(place(&mut two, at(3), 4, 2), None);
        assert_eq!(place(&mut two, at(2), 4, 2), Some(1));
        assert_eq!(place(&mut Vec::new(), at(1), 4, 0), None);
    }

    #[test]
    fn bounded_windows_need_the_variable_and_windows_on() {
        assert!(!parse_bounded(None));
        assert!(!parse_bounded(Some("0")));
        assert!(!parse_bounded(Some("on")));
        assert!(parse_bounded(Some(" 1 ")));
        assert!(bounded_for(Mode::On, Some(" 1 ")));
        for mode in [Mode::Off, Mode::Shadow] {
            assert!(!bounded_for(mode, Some("1")), "{mode:?}");
        }
        assert!(!bounded_for(Mode::On, Some("0")));
        assert!(!bounded_for(Mode::On, None));
        let bounded_in = |mode, on| {
            let old = TEST_BOUNDED.replace(on);
            let r = bounded(mode);
            TEST_BOUNDED.set(old);
            r
        };
        assert!(bounded_in(Mode::On, Some(true)));
        assert!(!bounded_in(Mode::On, Some(false)));
        // Shadow keeps the heap read; off has no windows.
        assert!(!bounded_in(Mode::Shadow, Some(true)));
        assert!(!bounded_in(Mode::Off, Some(true)));
    }

    #[test]
    fn bounded_and_fallback_windows_never_share_a_root() {
        let at = |n: u32| Affine::user(0).plus(Affine::constant(32 * n)).unwrap();
        fn put(windows: &mut Vec<ConstantWindow>, kinds: &mut Vec<bool>, index: Affine, end: u32, bounded: bool) -> Option<usize> {
            let snapshot = kinds.clone();
            let k = place_bounded(windows, |k| snapshot[k], index, end, MAX_WINDOWS, bounded)?;
            if k == kinds.len() {
                kinds.push(bounded);
            }
            Some(k)
        }
        let mut windows = Vec::new();
        let mut kinds = Vec::new();
        assert_eq!(put(&mut windows, &mut kinds, at(1), 16, true), Some(0));
        // The same slot read through a fallback window: a root of its own.
        assert_eq!(put(&mut windows, &mut kinds, at(1), 16, false), Some(1));
        // Same kind, same slot: shared, its bytes grown.
        assert_eq!(put(&mut windows, &mut kinds, at(1), 100, true), Some(0));
        assert_eq!(windows[0].bytes, 112);
        assert_eq!(windows[1].bytes, 16);
        assert_eq!(windows.iter().map(|w| w.slot).collect::<Vec<_>>(), [SLOT_CONST_WINDOWS, SLOT_CONST_WINDOWS + 1]);
        // As `place` otherwise: past 64 KiB or the cap, the heap.
        assert_eq!(place_bounded(&mut Vec::new(), |_| true, at(1), MAX_BYTES + 4, MAX_WINDOWS, true), None);
        assert_eq!(place_bounded(&mut Vec::new(), |_| true, at(1), 4, 0, true), None);
    }

    #[test]
    fn bounded_windows_fit_the_root_signature() {
        assert_eq!(window_cap_bounded(0, 0), MAX_WINDOWS);
        // 64 - 40 - 4 - 16 = 4 dwords: the shared word and one bounded window.
        assert_eq!(window_cap_bounded(40, 2), 1);
        // 6 dwords: still one (two need 7).
        assert_eq!(window_cap_bounded(38, 2), 1);
        assert_eq!(window_cap_bounded(37, 2), 2);
        assert_eq!(window_cap_bounded(41, 2), 0);
        for words in 0..64 {
            assert!(window_cap_bounded(words, 2) <= window_cap(words, 2), "{words}");
        }
    }

    #[test]
    fn windows_fit_the_root_signature() {
        assert_eq!(window_cap(0, 0), MAX_WINDOWS);
        assert_eq!(window_cap(16, 2), MAX_WINDOWS);
        // 64 - 40 - 4 - 16 = 4 dwords: the shared host word and one window.
        assert_eq!(window_cap(40, 2), 1);
        // 5 dwords: the word and two windows.
        assert_eq!(window_cap(39, 2), 2);
        // 2 dwords: no room for a window beside its word.
        assert_eq!(window_cap(42, 2), 0);
        assert_eq!(window_cap(47, 0), 0);
        assert_eq!(window_cap(64, 8), 0);
    }
}
