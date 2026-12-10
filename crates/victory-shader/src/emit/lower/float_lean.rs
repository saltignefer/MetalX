//! Leaner float minimum, maximum and legacy multiply (`VICTORY_FLOAT_LEAN`, `3` by default).
//!
//! The emitter matches RDNA2 bit for bit:
//! - `v_max_f32` and `v_min_f32` order -0 below +0 ([`Lower::max_min`]): FMax or FMin, then an
//!   integer test for "both zero" and a select of the zero's sign;
//! - `v_mul_legacy_f32` gives +0 when a factor is zero or subnormal, whatever the other factor
//!   is (an infinity or a NaN too) ([`Lower::legacy_mul`]): two integer zero tests and a select.
//!
//! `VICTORY_FLOAT_LEAN=1` drops that scaffolding only where the result cannot change:
//! - a minimum or maximum whose value reaches no consumer that tells -0 from +0 drops the zero
//!   fixup: the two results differ only in the sign of a zero ([`Facts::sign_free`]);
//! - a legacy multiply becomes a plain one when its value reaches no consumer that tells -0 from
//!   +0 and its factors are proven ([`Num`]) never subnormal, and each one that may be zero has a
//!   finite partner. The two multiplies then differ only in the sign of a zero.
//!
//! `0` (or any other value), nothing here runs: the emitter calls [`Lower::max_min`] and
//! [`Lower::legacy_mul`] as before.
//!
//! `VICTORY_FLOAT_LEAN=all` drops it everywhere (multiply-adds stay legacy). NOT EXACT: `0 × inf`
//! and `0 × NaN` become NaN instead of 0, a subnormal factor no longer reads as zero, and a zero's
//! sign can change. For measuring the ceiling only, never for landing.
//!
//! A consumer tells -0 from +0 unless it is a float compare (not `v_cmp_class`), a float-to-int
//! conversion, `v_exp_f32`, `v_log_f32`, `v_cos_f32`, a legacy multiply (a zero factor gives +0
//! either way), or a read through an `abs` modifier of a 32-bit float source. Additions,
//! multiplies, multiply-adds, moves, selects and phis pass the sign of a zero on: their own value
//! is followed. A minimum or maximum passes it on only when its other operand is proven never
//! subnormal; otherwise it tells: DXIL FMax and FMin may flush a subnormal for the comparison and
//! not in the result, so `max(+0, s)` and `max(-0, s)` of a subnormal `s` may each return either
//! operand, a zero or `s`. A full-dword VGPR write passes the register's old value on
//! too (lanes outside EXEC keep it), whatever the instruction; a 16-bit result keeps the rest of
//! its dword (bit 31 too), so there the old value tells: a zero's sign becomes the sign of a
//! non-zero value. A store, an export, a cross-lane or integer read, DPP, SDWA, anything else:
//! tells.
//!
//! The facts of a value follow its defining instruction, for its float VGPR result only (not a
//! carry or a second destination). Under a narrowed EXEC the lanes outside it keep the
//! register's old value: such a write is proven only what the new value, the old value and +0
//! are. +0 is what `Lower::write_placed` keeps when it cannot build the old value (a value left
//! `Val::Missing`, such as a select on an untracked mask), whatever that value's facts say.
//!
//! The rules are proven with Z3 in `ergo-wave/d-veha5-float-lean/formal/` (`MAP.md` maps each
//! query to this file).
//!
//! `VICTORY_FLOAT_LEAN=2` keeps every rule of `1` and adds rules that give the legacy result bit
//! for bit (Z3: `ergo-wave/d-shader-float-lean-exec-ssa/formal/float_lean_v2.py`):
//! - each factor of a legacy multiply keeps its own zero test, and drops it alone
//!   ([`Facts::legacy_mul_tests`]): a factor never zero and never subnormal can never make the
//!   product +0; a factor never subnormal beside a finite partner drops it where the product is
//!   sign-free, or where both factors are never negative ([`Facts::nonneg`]: a zero factor is +0
//!   and `+0 × finite ≥ 0` is +0);
//! - `x × x` (one value, the same modifiers) is a plain multiply: a zero or subnormal `x` gives
//!   +0 either way (a positive product far below the smallest subnormal), anything else the
//!   same product;
//! - a legacy multiply-add ([`Facts::legacy_fmad_plan`]) never flushes its factors (the fused
//!   term is taken only where neither is zero or subnormal, and there the flush is the
//!   identity), flushes its accumulator only where it may be subnormal, and drops the zero test
//!   of a factor never zero and never subnormal;
//! - `v_rsq_f32` of a value never +inf is never zero (1/√FLT_MAX ≈ 5.4e-20); `v_sqrt_f32` of a
//!   value never zero and never subnormal is never zero.
//!
//! `VICTORY_FLOAT_LEAN=3` (also unset or empty, the default since Wave 8) keeps every rule of `2`
//! and adds what an interval lattice proves
//! ([`range`]): each value's range of floats, carried through loop phis with widening, from
//! producers finite by construction (integers converted, `v_exp_f32` of a value at most 127,
//! `v_rcp_f32` and `v_rsq_f32` of a value at least 2^-126, minimums, maximums and medians of
//! finite values, clamps) and the exact arithmetic between them. Memory and image results are
//! never claimed. A value's [`Num`] and never-negative facts are those of `2` joined with what
//! its range holds; the rules of `2` read them as before (Z3:
//! `ergo-wave/d-veha5-gpu/z3_float_lean_v3.py`).

use std::collections::BTreeMap;
use crate::fxhash::{FxHashMap, FxHashSet};

use super::{Bool, Fields, Inst, Lower, Operand, Program, Reg, V, Value};

#[path = "float_range.rs"]
mod range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    Exact,
    /// `2`: the rules of [`Mode::Exact`] and the exact ones of the module notes.
    Exact2,
    /// `3`: the rules of [`Mode::Exact2`] with the facts of the interval lattice ([`range`]).
    Exact3,
    All,
}

pub(super) fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse(std::env::var("VICTORY_FLOAT_LEAN").ok().as_deref()))
}

fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("1") => Mode::Exact,
        Some("2") => Mode::Exact2,
        None | Some("" | "3") => Mode::Exact3,
        Some("all") => Mode::All,
        _ => Mode::Off,
    }
}

/// What the program's values allow (module notes).
#[derive(Default)]
pub(super) struct Facts {
    sign_free: FxHashSet<Value>,
    num: FxHashMap<Value, Num>,
    /// `VICTORY_FLOAT_LEAN=2` only: the factors and sources of legacy multiplies never negative
    /// (bit 31 clear unless a NaN: never -0) ([`Defs::nonneg`]).
    nonneg: FxHashSet<Value>,
}

/// What is proven about a float value, as bits: [`Num::NS`], [`Num::NZ`], [`Num::UB`],
/// [`Num::LB`], [`Num::NN`]. A finite value is bounded above and below.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Num(u8);

impl Num {
    /// Never subnormal.
    const NS: u8 = 1;
    /// Never zero.
    const NZ: u8 = 2;
    /// Never NaN, never +inf.
    const UB: u8 = 4;
    /// Never NaN, never -inf.
    const LB: u8 = 8;
    const FIN: u8 = Self::UB | Self::LB;
    /// Never NaN, whatever its bounds (`VICTORY_SHADER_NAN_LATTICE=1` only: [`nn`]); a bound
    /// ([`Num::UB`], [`Num::LB`]) says it too.
    const NN: u8 = 16;

    fn has(self, bits: u8) -> bool {
        self.0 & bits == bits
    }

    /// Never NaN: bounded on a side, or [`Num::NN`].
    pub(super) fn never_nan(self) -> bool {
        self.0 & (Self::FIN | Self::NN) != 0
    }

    /// [`nn`] when `x` is never NaN, else nothing.
    fn nn_if(x: bool) -> u8 {
        if x { nn() } else { 0 }
    }

    fn of_bits(bits: u32) -> Self {
        let exponent = bits >> 23 & 0xff;
        let nan = bits & 0x7fff_ffff > 0x7f80_0000;
        Num(Self::nn_if(!nan) | if bits & 0x7fff_ffff == 0 {
            Self::NS | Self::FIN
        } else if exponent == 0 {
            // A subnormal: a host that flushes subnormals reads it as a zero.
            Self::FIN
        } else if exponent == 0xff {
            Self::NS | Self::NZ
        } else {
            Self::NS | Self::NZ | Self::FIN
        })
    }

    /// A constant operand; `None` for registers. Inline integers other than 0 read as subnormal
    /// or NaN floats: nothing is claimed for them.
    fn of_constant(op: &Operand) -> Option<Self> {
        match *op {
            Operand::Literal(bits) => Some(Self::of_bits(bits)),
            Operand::Const(128) => Some(Self::of_bits(0)),
            // ±0.5, ±1, ±2, ±4, 1/(2π).
            Operand::Const(240..=248) => Some(Num(Self::NS | Self::NZ | Self::FIN | nn())),
            Operand::Const(_) => Some(Num(0)),
            _ => None,
        }
    }

    /// Whether a constant operand is never negative (bit 31 clear, or a NaN); `None` for
    /// registers. Inline integers 0-64 have bit 31 clear.
    fn nonneg_constant(op: &Operand) -> Option<bool> {
        match *op {
            Operand::Literal(bits) => Some(bits >> 31 == 0),
            // 0-64; 0.5, 1, 2, 4, 1/(2π).
            Operand::Const(128..=192 | 240 | 242 | 244 | 246 | 248) => Some(true),
            Operand::Const(_) => Some(false),
            _ => None,
        }
    }

    /// What holds of `|x|` (with `abs`), then of its negation (with `neg`), the order the
    /// hardware applies the source modifiers in. Neither makes a subnormal; a host that flushes
    /// subnormals may make a zero of one, so "never zero" stays only with "never subnormal".
    /// `|x|` is never -inf, and never NaN when `x` is not; it is never +inf only when `x` is
    /// finite. `-x` swaps the bounds. Neither makes a NaN ([`Num::NN`] stays).
    fn with_modifiers(self, abs: bool, neg: bool) -> Self {
        if !abs && !neg {
            return self;
        }
        let mut n = self;
        if !n.has(Self::NS) {
            n.0 &= !Self::NZ;
        }
        if abs {
            let not_nan = n.never_nan();
            let mut bits = n.0 & (Self::NS | Self::NZ | Self::NN);
            if not_nan {
                bits |= Self::LB;
            }
            if n.has(Self::FIN) {
                bits |= Self::UB;
            }
            n = Num(bits);
        }
        if neg {
            let mut bits = n.0 & (Self::NS | Self::NZ | Self::NN);
            if n.0 & Self::LB != 0 {
                bits |= Self::UB;
            }
            if n.0 & Self::UB != 0 {
                bits |= Self::LB;
            }
            n = Num(bits);
        }
        n
    }

    /// Whether a legacy multiply of `a` and `b` equals a plain one up to the sign of a zero:
    /// no factor is subnormal, and a factor that may be zero has a finite partner.
    fn plain_product(a: Self, b: Self) -> bool {
        a.has(Self::NS) && b.has(Self::NS) && (a.has(Self::NZ) || b.has(Self::FIN)) && (b.has(Self::NZ) || a.has(Self::FIN))
    }

    /// The facts of `v_max_f32` (`max`) or `v_min_f32` of `a` and `b`. The host's minimum and
    /// maximum skip a NaN operand: one operand bounded on the side the operation moves away
    /// from bounds the result there; both bounded on the other side bound it there. One
    /// operand never NaN makes the result never NaN.
    fn max_min(max: bool, a: Self, b: Self) -> Self {
        let (one, both) = if max { (Self::LB, Self::UB) } else { (Self::UB, Self::LB) };
        let mut bits = Self::nn_if(a.never_nan() || b.never_nan());
        if a.has(one) || b.has(one) {
            bits |= one;
        }
        if a.has(both) && b.has(both) {
            bits |= both;
        }
        Num(bits)
    }

    /// The facts of `v_med3_f32`: the median lies between two finite operands; with a NaN it is
    /// the least of them, which the host's minimum takes over the NaN (so one operand never NaN
    /// makes it never NaN).
    fn med3(ops: [Self; 3]) -> Self {
        let finite = ops.iter().filter(|n| n.has(Self::FIN)).count();
        Num(Self::nn_if(ops.iter().any(|n| n.never_nan())) | if finite >= 2 { Self::FIN } else { 0 })
    }
}

enum Use {
    /// The consumer gives the same result for -0 and +0.
    Free,
    /// The consumer passes the sign of a zero on to this value of its own.
    Through(Value),
    Tells,
}

const FREE: &[&str] = &[
    "v_cvt_i32_f32",
    "v_cvt_u32_f32",
    "v_cvt_flr_i32_f32",
    "v_cvt_rpi_i32_f32",
    "v_exp_f32",
    "v_log_f32",
    "v_cos_f32",
    "v_mul_legacy_f32",
];

const THROUGH: &[&str] = &[
    "v_add_f32",
    "v_sub_f32",
    "v_subrev_f32",
    "v_mul_f32",
    "v_mov_b32",
    "v_cndmask_b32",
    "v_fma_f32",
    "v_fmac_f32",
    "v_mac_f32",
    "v_mad_f32",
    "v_fmaak_f32",
    "v_fmamk_f32",
    "v_madak_f32",
    "v_madmk_f32",
];

/// Integers converted to float: zero or normal, finite.
const CONVERTED: &[&str] = &[
    "v_cvt_f32_i32",
    "v_cvt_f32_u32",
    "v_cvt_f32_ubyte0",
    "v_cvt_f32_ubyte1",
    "v_cvt_f32_ubyte2",
    "v_cvt_f32_ubyte3",
];

/// Never subnormal whatever the source: `1/√x` at least ~5.4e-20, `√x` of a subnormal ~3.7e-23 or
/// more (both within a relative error), a half converted to single is zero or normal. Not `log2`:
/// DXIL allows it an absolute error of 2^-21 near 1, which holds every subnormal.
const NEVER_SUBNORMAL: &[&str] = &["v_rsq_f32", "v_sqrt_f32", "v_cvt_f32_f16"];

/// Integers: never subnormal, and finite when the source is.
const ROUNDED: &[&str] = &["v_floor_f32", "v_ceil_f32", "v_trunc_f32", "v_rndne_f32"];

/// Whether the lowering of `name` tests its float sources for NaN by their bits
/// (`Lower::is_nan_f32`): a 32-bit float compare other than a class test, and the median.
fn tests_nan(name: &str) -> bool {
    let compare = (name.starts_with("v_cmp_") || name.starts_with("v_cmpx_")) && name.ends_with("_f32");
    (compare && !name.contains("class")) || name == "v_med3_f32"
}

/// The register an operand reads, if any.
fn operand_reg(op: &Operand) -> Option<Reg> {
    match *op {
        Operand::Vector { reg, .. } => Some(Reg::V(reg)),
        Operand::Scalar { code, .. } if code != crate::gfx10::NULL => Some(Reg::S(code)),
        _ => None,
    }
}

/// Whether the `abs` modifier of a source of `name` clears bit 31 of the dword it reads: a
/// 32-bit float source, or the bitwise one of a move or select. (A 64-bit source's `abs` clears
/// bit 63, which the low dword does not hold; VOP3P carries no `abs`.)
fn abs_clears_the_dword_sign(name: &str) -> bool {
    (name.ends_with("_f32") && !name.contains("mix")) || matches!(name, "v_mov_b32" | "v_cndmask_b32")
}

/// Whether the VALU op `name` writes part of its destination dword and keeps the rest: a 16-bit
/// result keeps the register's high half (or low, with op_sel) on GFX10 (`Lower::write_half`,
/// `Lower::low_half`). The type after the operation names the destination; packed results fill
/// the dword. An op with no such type counts as partial.
fn keeps_part_of_the_dword(name: &str) -> bool {
    if name.starts_with("v_pk_") || name.starts_with("v_cvt_pk") {
        return false;
    }
    let width = name.split('_').skip(2).find_map(|t| {
        let (kind, bits) = t.split_at_checked(1)?;
        let typed = matches!(kind, "f" | "i" | "u" | "b") && !bits.is_empty() && bits.bytes().all(|c| c.is_ascii_digit());
        typed.then(|| bits.parse::<u32>().ok()).flatten()
    });
    width.is_none_or(|w| w < 32)
}

/// The value `inst` writes to its VGPR destination, if it is a plain VALU op (no DPP, SDWA,
/// clamp or output modifier).
fn lean_dst(inst: &Inst) -> Option<Value> {
    let Fields::Valu(valu) = &inst.fields else { return None };
    let Some(Operand::Vector { reg, .. }) = valu.dst else { return None };
    let plain = valu.dpp.is_none() && valu.sdwa.is_none() && !valu.clamp && valu.omod == 0;
    plain.then(|| inst.write(Reg::V(reg))).flatten()
}

struct Defs<'p> {
    p: &'p Program,
    /// Per block and instruction: `Some` when the instruction runs under a narrowed EXEC.
    guards: &'p [Vec<Option<Bool>>],
    /// `VICTORY_FLOAT_LEAN=3`: structured lane-mask maps (`masks` / `highs`). Ballot-derived words
    /// are treated as unknown because a partial wave's ballot can differ from a literal written to
    /// `EXEC`.
    st_v3: Option<&'p crate::structure::Structured>,
    defs: FxHashMap<Value, (usize, usize)>,
    memo: FxHashMap<Value, Num>,
    /// `VICTORY_FLOAT_LEAN=2` (and `3`): the rules of the module notes for it.
    v2: bool,
    nonneg_memo: FxHashMap<Value, bool>,
    /// `VICTORY_FLOAT_LEAN=3`: the value ranges of the program ([`range::ranges`]); empty
    /// otherwise.
    ranges: FxHashMap<Value, range::Range>,
    /// The instructions inside whole-wave sections, as [`range::ranges`] collects them. Their
    /// writes are the wave shape's, which may forward a NaN past the identity (`min(+inf, NaN)`):
    /// never [`Num::NN`].
    sectioned: FxHashSet<(usize, usize)>,
}

impl Defs<'_> {
    fn is_v3_mask(&self, v: Value) -> bool {
        self.st_v3.is_some_and(|st| st.masks.contains_key(&v) || st.highs.contains_key(&v))
    }

    /// What is proven about `v`, made by its defining instruction (none for phis and inputs).
    fn num(&mut self, v: Value, depth: u32) -> Num {
        if let Some(&known) = self.memo.get(&v) {
            return known;
        }
        if self.is_v3_mask(v) {
            self.memo.insert(v, Num(0));
            return Num(0);
        }
        let p = self.p;
        let result = match self.defs.get(&v) {
            Some(&(b, i)) if depth < 16 => {
                let inst = &p.blocks[b].insts[i];
                let mut n = self.num_of_inst(inst, v, depth);
                // Lanes outside EXEC keep the register's old value, or +0 where the emitter
                // cannot build it (`Lower::write_placed`).
                let guarded = self.guards.get(b).and_then(|g| g.get(i)).is_none_or(Option::is_some);
                if guarded && let Some(&(reg @ Reg::V(_), _)) = inst.writes.iter().find(|w| w.1 == v) {
                    let old = inst.read(reg).map_or(Num(0), |o| self.num(o, depth + 1));
                    n = Num(n.0 & old.0 & Num::of_bits(0).0);
                }
                if self.sectioned.contains(&(b, i)) {
                    n = Num(n.0 & !Num::NN);
                }
                n
            }
            _ => Num(0),
        };
        // `=3`: and what the value's range holds (phis too).
        let result = self.ranges.get(&v).map_or(result, |r| Num(result.0 | r.num().0));
        self.memo.insert(v, result);
        result
    }

    /// Source `k` of `inst`: a constant or what its register's value is proven, then the source
    /// modifiers of a VALU op.
    fn operand(&mut self, inst: &Inst, src: &[Operand], k: usize, depth: u32) -> Num {
        let Some(op) = src.get(k) else { return Num(0) };
        let n = Num::of_constant(op).unwrap_or_else(|| match operand_reg(op) {
            Some(Reg::S(126 | 127)) if self.st_v3.is_some() => Num(0),
            Some(r) => inst.read(r).map_or(Num(0), |x| self.num(x, depth + 1)),
            None => Num(0),
        });
        match &inst.fields {
            Fields::Valu(valu) if k < 8 => n.with_modifiers(valu.abs >> k & 1 != 0, valu.neg >> k & 1 != 0),
            _ => n,
        }
    }

    /// What `inst` makes of `v`, one of its writes. A VALU op's facts are those of its float
    /// result in its VGPR destination: none for a carry or other scalar destination (a clamped
    /// `v_div_scale_f32` still writes a lane mask), nor for a second dword.
    fn num_of_inst(&mut self, inst: &Inst, v: Value, depth: u32) -> Num {
        let name = inst.name();
        let src: &[Operand] = match &inst.fields {
            Fields::Sop { src, .. } if name == "s_mov_b32" => src,
            Fields::Valu(valu) if valu.dpp.is_none() && valu.sdwa.is_none() => {
                let primary = matches!(valu.dst, Some(Operand::Vector { reg, .. }) if inst.write(Reg::V(reg)) == Some(v));
                if !primary {
                    return Num(0);
                }
                if valu.clamp {
                    // The clamp saturates the float result after any output modifier: [0, 1],
                    // a NaN becomes 0. A converted integer stays 0 or 1.
                    let float = (name.ends_with("_f32") && !name.contains("cvt") && !name.contains("mix") && !name.starts_with("v_cmp"))
                        || name == "v_mov_b32";
                    return Num(if CONVERTED.contains(&name) {
                        Num::NS | Num::FIN
                    } else if float {
                        Num::FIN
                    } else {
                        0
                    });
                }
                if valu.omod != 0 {
                    return Num(0);
                }
                &valu.src
            }
            _ => return Num(0),
        };
        match name {
            "s_mov_b32" | "v_mov_b32" => self.operand(inst, src, 0, depth),
            "v_cndmask_b32" => Num(self.operand(inst, src, 0, depth).0 & self.operand(inst, src, 1, depth).0),
            _ if CONVERTED.contains(&name) => Num(Num::NS | Num::FIN),
            // 1/√x of anything but +inf is at least 1/√FLT_MAX ≈ 5.4e-20, +inf or NaN.
            "v_rsq_f32" if self.v2 => {
                let never_inf = self.operand(inst, src, 0, depth).has(Num::UB);
                Num(Num::NS | if never_inf { Num::NZ } else { 0 })
            }
            // √x of a value never zero and never subnormal is at least √(2^-126) = 2^-63, +inf
            // or NaN.
            "v_sqrt_f32" if self.v2 => {
                let normal = self.operand(inst, src, 0, depth).has(Num::NS | Num::NZ);
                Num(Num::NS | if normal { Num::NZ } else { 0 })
            }
            _ if NEVER_SUBNORMAL.contains(&name) => Num(Num::NS),
            _ if ROUNDED.contains(&name) => {
                let x = self.operand(inst, src, 0, depth);
                Num(Num::NS | (x.0 & Num::FIN) | Num::nn_if(x.never_nan()))
            }
            // 2^x and 1/x of a value never NaN: never NaN (2^-inf = 0, 1/0 = inf, 1/inf = 0).
            // Lattice off: no source is visited, so the memo (filled at the depth cutoff) stays
            // the one before.
            "v_exp_f32" | "v_rcp_f32" if nan_lattice() => Num(Num::nn_if(self.operand(inst, src, 0, depth).never_nan())),
            "v_max_f32" | "v_min_f32" => {
                let (a, b) = (self.operand(inst, src, 0, depth), self.operand(inst, src, 1, depth));
                Num::max_min(name == "v_max_f32", a, b)
            }
            "v_med3_f32" => Num::med3([0, 1, 2].map(|k| self.operand(inst, src, k, depth))),
            _ => Num(0),
        }
    }

    /// Whether `v` is never negative: bit 31 clear unless it is a NaN, so never -0. Made by its
    /// defining instruction as [`Defs::num`] is, from sources no lean minimum or maximum (whose
    /// zero may take either sign) feeds.
    fn nonneg(&mut self, v: Value, depth: u32) -> bool {
        if let Some(&known) = self.nonneg_memo.get(&v) {
            return known;
        }
        if self.is_v3_mask(v) {
            self.nonneg_memo.insert(v, false);
            return false;
        }
        let p = self.p;
        let result = match self.defs.get(&v) {
            Some(&(b, i)) if depth < 16 => {
                let inst = &p.blocks[b].insts[i];
                let mut n = self.nonneg_of_inst(inst, v, depth);
                // Lanes outside EXEC keep the old value, or +0 (never negative).
                let guarded = self.guards.get(b).and_then(|g| g.get(i)).is_none_or(Option::is_some);
                if n && guarded && let Some(&(reg @ Reg::V(_), _)) = inst.writes.iter().find(|w| w.1 == v) {
                    n = inst.read(reg).is_some_and(|o| self.nonneg(o, depth + 1));
                }
                n
            }
            _ => false,
        };
        let result = result || self.ranges.get(&v).is_some_and(|r| r.nonneg());
        self.nonneg_memo.insert(v, result);
        result
    }

    /// Source `k` of `inst` never negative: `|x|` is, `-x` and `-|x|` are not claimed.
    fn nonneg_operand(&mut self, inst: &Inst, src: &[Operand], k: usize, depth: u32) -> bool {
        let Some(op) = src.get(k) else { return false };
        let (abs, neg) = match &inst.fields {
            Fields::Valu(valu) if k < 8 => (valu.abs >> k & 1 != 0, valu.neg >> k & 1 != 0),
            _ => (false, false),
        };
        if neg {
            return false;
        }
        abs || Num::nonneg_constant(op).unwrap_or_else(|| match operand_reg(op) {
            Some(Reg::S(126 | 127)) if self.st_v3.is_some() => false,
            Some(r) => inst.read(r).is_some_and(|x| self.nonneg(x, depth + 1)),
            None => false,
        })
    }

    /// Whether `inst` makes `v` (its float VGPR result) never negative: an unsigned integer
    /// converted, a move or select of such values, an integer rounding of one. No clamp, output
    /// modifier, DPP or SDWA.
    fn nonneg_of_inst(&mut self, inst: &Inst, v: Value, depth: u32) -> bool {
        let name = inst.name();
        let src: &[Operand] = match &inst.fields {
            Fields::Sop { src, .. } if name == "s_mov_b32" => src,
            Fields::Valu(valu) if valu.dpp.is_none() && valu.sdwa.is_none() && !valu.clamp && valu.omod == 0 => {
                let primary = matches!(valu.dst, Some(Operand::Vector { reg, .. }) if inst.write(Reg::V(reg)) == Some(v));
                if !primary {
                    return false;
                }
                &valu.src
            }
            _ => return false,
        };
        match name {
            "s_mov_b32" | "v_mov_b32" => self.nonneg_operand(inst, src, 0, depth),
            "v_cndmask_b32" => self.nonneg_operand(inst, src, 0, depth) && self.nonneg_operand(inst, src, 1, depth),
            "v_cvt_f32_u32" | "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => true,
            _ if ROUNDED.contains(&name) => self.nonneg_operand(inst, src, 0, depth),
            _ => false,
        }
    }
}

/// What `inst` does with the sign of a zero in `v`, which it reads: each way pushed to `out`.
fn uses_of(d: &mut Defs<'_>, v: Value, inst: &Inst, out: &mut Vec<Use>) {
    let p = d.p;
    let Fields::Valu(valu) = &inst.fields else {
        out.push(Use::Tells);
        return;
    };
    if valu.dpp.is_some() || valu.sdwa.is_some() {
        out.push(Use::Tells);
        return;
    }
    let name = inst.name();
    let operands = crate::ir::operand_reads(p, inst);
    let mut operand = false;
    for &(reg, x) in &inst.reads {
        if x != v {
            continue;
        }
        let written = matches!(reg, Reg::V(_)).then(|| inst.write(reg)).flatten();
        // Lanes outside EXEC keep the old value of a VGPR the instruction writes (and the
        // accumulator of a multiply-add is that register): it passes on to the new one. A partial
        // write keeps the old bit 31 beside new bits: -0 and +0 there are two non-zero values.
        if let Some(new) = written {
            out.push(if keeps_part_of_the_dword(name) { Use::Tells } else { Use::Through(new) });
        }
        if written.is_none() || operands.contains(&reg) {
            operand = true;
        }
    }
    if !operand {
        return;
    }
    if (name.starts_with("v_cmp_") || name.starts_with("v_cmpx_")) && name.ends_with("_f32") && !name.contains("class") {
        out.push(Use::Free);
        return;
    }
    // The sources that read `v`.
    let positions: Vec<usize> = valu.src.iter().enumerate()
        .filter(|(_, op)| operand_reg(op).is_some_and(|r| inst.read(r) == Some(v)))
        .map(|(k, _)| k)
        .collect();
    if !positions.is_empty() {
        if abs_clears_the_dword_sign(name) && positions.iter().all(|&k| k < 8 && valu.abs >> k & 1 != 0) {
            out.push(Use::Free);
            return;
        }
        if FREE.contains(&name) {
            out.push(Use::Free);
            return;
        }
    }
    // A minimum or maximum passes a zero's sign on only beside an operand never subnormal
    // (module notes).
    let min_max = matches!(name, "v_max_f32" | "v_min_f32");
    let passes = if min_max {
        !positions.is_empty() && positions.iter().all(|&k| k < 2 && d.operand(inst, &valu.src, 1 - k, 0).has(Num::NS))
    } else {
        THROUGH.contains(&name) && (name != "v_cndmask_b32" || positions.iter().all(|&k| k < 2))
    };
    if passes
        && let Some(Operand::Vector { reg, .. }) = valu.dst
        && let Some(new) = inst.write(Reg::V(reg))
    {
        out.push(Use::Through(new));
        return;
    }
    out.push(Use::Tells);
}

impl Facts {
    /// The facts of `p` for `VICTORY_FLOAT_LEAN=1`; `guards` are its instructions' EXEC guards
    /// ([`crate::structure::Structured::guards`]).
    #[cfg(test)]
    pub(super) fn of(p: &Program, guards: &[Vec<Option<Bool>>]) -> Self {
        Self::of_mode(p, guards, false)
    }

    /// The facts of `p`, with the rules of `VICTORY_FLOAT_LEAN=2` when `v2`.
    pub(super) fn of_mode(p: &Program, guards: &[Vec<Option<Bool>>], v2: bool) -> Self {
        Self::build(p, guards, v2, None)
    }

    /// The facts of `p` for `VICTORY_FLOAT_LEAN=3`: those of `2` and the value ranges.
    pub(super) fn of_v3(p: &Program, st: &crate::structure::Structured) -> Self {
        Self::build(p, &st.guards, true, Some(st))
    }

    fn build(p: &Program, guards: &[Vec<Option<Bool>>], v2: bool, st_v3: Option<&crate::structure::Structured>) -> Self {
        let mut uses: BTreeMap<Value, Vec<(usize, usize)>> = BTreeMap::new();
        let mut defs: FxHashMap<Value, (usize, usize)> = FxHashMap::default();
        // Phi argument -> the phi values it feeds.
        let mut phi_uses: FxHashMap<Value, Vec<Value>> = FxHashMap::default();
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                for &arg in &phi.args {
                    phi_uses.entry(arg).or_default().push(phi.value);
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.reads {
                    let list = uses.entry(v).or_default();
                    if list.last() != Some(&(b, i)) {
                        list.push((b, i));
                    }
                }
                for &(_, v) in &inst.writes {
                    defs.insert(v, (b, i));
                }
            }
        }
        let ranges = st_v3.map_or_else(FxHashMap::default, |st| range::ranges(p, st));
        // Lattice only: off, no [`Num::NN`] is made, so there is nothing to clear.
        let mut sectioned = FxHashSet::default();
        if nan_lattice() {
            for b in 0..p.blocks.len() {
                for (&start, s) in &crate::emit::wave::sections(p, b) {
                    sectioned.extend((start + 1..s.end).map(|i| (b, i)));
                }
            }
        }
        let memo = FxHashMap::default();
        let nonneg_memo = FxHashMap::default();
        let mut d = Defs { p, guards, st_v3, defs, memo, v2, nonneg_memo, ranges, sectioned };
        // A value tells the sign of a zero if a use tells, or a value it passes the sign on to
        // tells: the least fixed point, found backwards from the uses that tell (phi cycles that
        // reach no such use stay sign-free).
        let mut passed_from: FxHashMap<Value, Vec<Value>> = FxHashMap::default();
        let mut tells: FxHashSet<Value> = FxHashSet::default();
        let mut work = Vec::new();
        let mut found = Vec::new();
        for (&v, list) in &uses {
            for &(b, i) in list {
                found.clear();
                uses_of(&mut d, v, &p.blocks[b].insts[i], &mut found);
                for u in &found {
                    match *u {
                        Use::Free => {}
                        Use::Through(out) => passed_from.entry(out).or_default().push(v),
                        Use::Tells => {
                            if tells.insert(v) {
                                work.push(v);
                            }
                        }
                    }
                }
            }
        }
        for (&arg, phis) in &phi_uses {
            for &phi in phis {
                passed_from.entry(phi).or_default().push(arg);
            }
        }
        while let Some(v) = work.pop() {
            for &from in passed_from.get(&v).map_or(&[][..], Vec::as_slice) {
                if tells.insert(from) {
                    work.push(from);
                }
            }
        }
        let mut facts = Facts::default();
        for block in &p.blocks {
            for inst in &block.insts {
                let name = inst.name();
                let fmad = v2 && matches!(name, "v_mad_legacy_f32" | "v_mac_legacy_f32");
                if !fmad && !matches!(name, "v_max_f32" | "v_min_f32" | "v_mul_legacy_f32") {
                    continue;
                }
                let Fields::Valu(valu) = &inst.fields else { continue };
                if !fmad
                    && let Some(Operand::Vector { reg, .. }) = valu.dst
                    && let Some(out) = inst.write(Reg::V(reg))
                    && !tells.contains(&out)
                {
                    facts.sign_free.insert(out);
                }
                if name == "v_mul_legacy_f32" || fmad {
                    // The factors, and the accumulator of a multiply-add: its third source, or
                    // the destination's old value (`v_mac_legacy_f32`).
                    let mut sources: Vec<Value> = valu.src.iter().take(if fmad { 3 } else { 2 })
                        .filter_map(|op| operand_reg(op).and_then(|r| inst.read(r)))
                        .collect();
                    if name == "v_mac_legacy_f32"
                        && let Some(Operand::Vector { reg, .. }) = valu.dst
                        && let Some(x) = inst.read(Reg::V(reg))
                    {
                        sources.push(x);
                    }
                    for x in sources {
                        let num = d.num(x, 0);
                        facts.num.insert(x, num);
                        if v2 && d.nonneg(x, 0) {
                            facts.nonneg.insert(x);
                        }
                    }
                }
            }
        }
        // `VICTORY_SHADER_INT_OPT=1` or `VICTORY_SHADER_NAN_LATTICE=1` with `=3`: what the sources
        // of float compares and medians are proven, for [`Facts::never_nan`], and with the
        // lattice what exports write, for [`Lower::hdr_no_nan`]. Optional work: none in a
        // translation made again past the host's budget (`crate::budget::degraded`).
        if st_v3.is_some() && nan_tests_drop() {
            for inst in p.blocks.iter().flat_map(|b| &b.insts) {
                crate::budget::tick();
                if nan_lattice() && matches!(inst.fields, Fields::Exp { .. }) {
                    for &(_, x) in &inst.reads {
                        let num = d.num(x, 0);
                        facts.num.insert(x, num);
                    }
                }
                if !tests_nan(inst.name()) {
                    continue;
                }
                let Fields::Valu(valu) = &inst.fields else { continue };
                for op in valu.src.iter().take(3) {
                    // (no lane mask: `Defs::operand` claims nothing of one under `=3`)
                    let reg = operand_reg(op).filter(|r| !matches!(r, Reg::S(126 | 127)));
                    if let Some(x) = reg.and_then(|r| inst.read(r)) {
                        let num = d.num(x, 0);
                        facts.num.insert(x, num);
                    }
                }
            }
        }
        facts
    }

    /// `VICTORY_SHADER_INT_OPT=1`: whether source `k` of the float compare or median `inst` is
    /// proven never NaN after its modifiers (its range has a bound on either side: [`Num::UB`],
    /// [`Num::LB`]; or, with `VICTORY_SHADER_NAN_LATTICE=1`, [`Num::NN`]), so the lowering's
    /// bit test for NaN of it is false. Not for a source read
    /// through DPP (another lane's value) or SDWA (a part of the dword).
    pub(super) fn never_nan(&self, inst: &Inst, k: usize) -> bool {
        let Fields::Valu(valu) = &inst.fields else { return false };
        if valu.dpp.is_some() || valu.sdwa.is_some() || k >= 3 {
            return false;
        }
        let Some(op) = valu.src.get(k) else { return false };
        let (n, _) = self.source(inst, op, valu.abs >> k & 1 != 0, valu.neg >> k & 1 != 0);
        n.never_nan()
    }

    /// What is proven of the source `op` of `inst` (a constant, or what its register's value is)
    /// after the modifiers `abs` and `neg`, and whether it is then never negative.
    fn source(&self, inst: &Inst, op: &Operand, abs: bool, neg: bool) -> (Num, bool) {
        let value = operand_reg(op).and_then(|r| inst.read(r));
        let n = Num::of_constant(op)
            .unwrap_or_else(|| value.and_then(|x| self.num.get(&x).copied()).unwrap_or_default());
        let nonneg = Num::nonneg_constant(op).unwrap_or_else(|| value.is_some_and(|x| self.nonneg.contains(&x)));
        (n.with_modifiers(abs, neg), !neg && (abs || nonneg))
    }

    /// `VICTORY_FLOAT_LEAN=2`: which factors of the `v_mul_legacy_f32` `inst` keep their zero
    /// test, `(src0, src1)` (module notes). Neither: a plain multiply.
    pub(super) fn legacy_mul_tests(&self, inst: &Inst) -> (bool, bool) {
        let Fields::Valu(valu) = &inst.fields else { return (true, true) };
        if valu.dpp.is_some() || valu.sdwa.is_some() || valu.src.len() < 2 {
            return (true, true);
        }
        if same_source(inst, &valu.src, valu.abs, valu.neg) {
            return (false, false);
        }
        let free = lean_dst(inst).is_some_and(|v| self.sign_free.contains(&v));
        let (a, a_nonneg) = self.source(inst, &valu.src[0], valu.abs & 1 != 0, valu.neg & 1 != 0);
        let (b, b_nonneg) = self.source(inst, &valu.src[1], valu.abs >> 1 & 1 != 0, valu.neg >> 1 & 1 != 0);
        let both_nonneg = a_nonneg && b_nonneg;
        // A factor's test goes when it is never zero (nor subnormal), or when it is a zero (never
        // subnormal) whose product with a finite partner is a zero the result may carry: any
        // where sign-free, +0 where both factors are never negative.
        let drops = |x: Num, partner: Num| {
            x.has(Num::NS | Num::NZ) || (x.has(Num::NS) && partner.has(Num::FIN) && (free || both_nonneg))
        };
        (!drops(a, b), !drops(b, a))
    }

    /// `VICTORY_FLOAT_LEAN=2`: what the `v_mad_legacy_f32` or `v_mac_legacy_f32` `inst` keeps
    /// (module notes).
    pub(super) fn legacy_fmad_plan(&self, inst: &Inst) -> FmadPlan {
        let full = FmadPlan { flush_acc: true, test: [true; 2] };
        let Fields::Valu(valu) = &inst.fields else { return full };
        if valu.dpp.is_some() || valu.sdwa.is_some() || valu.src.len() < 2 {
            return full;
        }
        let fact = |k: usize, op: &Operand| self.source(inst, op, valu.abs >> k & 1 != 0, valu.neg >> k & 1 != 0).0;
        let (a, b) = (fact(0, &valu.src[0]), fact(1, &valu.src[1]));
        let acc = if inst.name() == "v_mac_legacy_f32" {
            match valu.dst {
                Some(op @ Operand::Vector { .. }) => fact(2, &op),
                _ => Num(0),
            }
        } else {
            valu.src.get(2).map_or(Num(0), |op| fact(2, op))
        };
        let normal = Num::NS | Num::NZ;
        FmadPlan { flush_acc: !acc.has(Num::NS), test: [!a.has(normal), !b.has(normal)] }
    }

    /// Whether the `v_max_f32` or `v_min_f32` `inst` can go without its zero fixup.
    fn lean_max_min(&self, inst: &Inst) -> bool {
        lean_dst(inst).is_some_and(|v| self.sign_free.contains(&v))
    }

    /// Whether the `v_mul_legacy_f32` `inst` can be a plain multiply. The source modifiers keep
    /// what [`Num::plain_product`] reads (zero, subnormal, finite) but are applied all the same.
    fn lean_legacy_mul(&self, inst: &Inst) -> bool {
        let Some(out) = lean_dst(inst) else { return false };
        let Fields::Valu(valu) = &inst.fields else { return false };
        if !self.sign_free.contains(&out) || valu.src.len() < 2 {
            return false;
        }
        let num = |k: usize| {
            let op = &valu.src[k];
            let n = Num::of_constant(op).unwrap_or_else(|| {
                operand_reg(op).and_then(|r| inst.read(r)).and_then(|x| self.num.get(&x).copied()).unwrap_or_default()
            });
            n.with_modifiers(valu.abs >> k & 1 != 0, valu.neg >> k & 1 != 0)
        };
        Num::plain_product(num(0), num(1))
    }
}

/// What a legacy multiply-add keeps: the flush of its accumulator and the zero test of each
/// factor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FmadPlan {
    pub(super) flush_acc: bool,
    pub(super) test: [bool; 2],
}

/// Whether the two factors of `src` are one value under the same modifiers: a register's one
/// value, or one constant.
pub(super) fn same_source(inst: &Inst, src: &[Operand], abs: u8, neg: u8) -> bool {
    let (x, y) = (&src[0], &src[1]);
    let same = match (operand_reg(x), operand_reg(y)) {
        (Some(r), Some(s)) => inst.read(r).is_some() && inst.read(r) == inst.read(s),
        (None, None) => x == y && matches!(x, Operand::Literal(_) | Operand::Const(128..=248)),
        _ => false,
    };
    same && matches!(abs & 3, 0 | 3) && matches!(neg & 3, 0 | 3)
}

impl Lower<'_> {
    fn float_facts(&mut self) -> &Facts {
        if self.float_facts.is_none() {
            let facts = match mode() {
                Mode::Exact3 => Facts::of_v3(self.x.p, self.x.st),
                m => Facts::of_mode(self.x.p, &self.x.st.guards, m == Mode::Exact2),
            };
            self.float_facts = Some(Box::new(facts));
        }
        self.float_facts.as_deref().expect("just made")
    }

    /// Per source of the float compare or median `inst` (`n` of them): whether its bit test for
    /// NaN can go ([`Facts::never_nan`]). Only with `VICTORY_SHADER_INT_OPT=1` and
    /// `VICTORY_FLOAT_LEAN=3`, and not in a translation made again past the host's budget
    /// (`crate::budget::degraded`, optional work off); otherwise none, and the lowering is the
    /// one before. `VICTORY_SHADER_NAN_LATTICE=1` turns it on as `VICTORY_SHADER_INT_OPT=1` does.
    pub(super) fn nan_free<const N: usize>(&mut self, inst: &Inst) -> [bool; N] {
        if !(nan_tests_drop() && mode() == Mode::Exact3) {
            return [false; N];
        }
        let facts = self.float_facts();
        std::array::from_fn(|k| facts.never_nan(inst, k))
    }

    /// `VICTORY_SHADER_NAN_LATTICE=1`: whether the HDR clamp of a colour export can leave out its
    /// NaN test ([`Lower::clamp_hdr`]): the NaN guard ran before it (`guarded`: no NaN is left),
    /// or the export's 32-bit `value` is proven never NaN ([`Num::NN`] or a bound). Off: never.
    pub(super) fn hdr_no_nan(&mut self, guarded: bool, value: Option<Value>) -> bool {
        if !nan_lattice() {
            return false;
        }
        guarded
            || value.is_some_and(|v| {
                nan_tests_drop()
                    && mode() == Mode::Exact3
                    && self.float_facts().num.get(&v).is_some_and(|n| n.never_nan())
            })
    }

    /// [`Lower::max_min`] for `inst`, without the zero fixup where the module allows it.
    pub(super) fn max_min_at(&mut self, inst: &Inst, max: bool, a: V, b: V) -> V {
        let lean = match mode() {
            Mode::Off => false,
            Mode::All => true,
            Mode::Exact | Mode::Exact2 | Mode::Exact3 => self.float_facts().lean_max_min(inst),
        };
        if lean {
            self.binary(if max { 35 } else { 36 }, a, b)
        } else {
            self.max_min(max, a, b)
        }
    }

    /// [`Lower::legacy_mul`] for `inst`, a plain multiply or one with a single zero test where
    /// the module allows it.
    pub(super) fn legacy_mul_at(&mut self, inst: &Inst, a: V, b: V) -> V {
        let tests = match mode() {
            Mode::Off => (true, true),
            Mode::All => (false, false),
            Mode::Exact => {
                let lean = self.float_facts().lean_legacy_mul(inst);
                (!lean, !lean)
            }
            Mode::Exact2 | Mode::Exact3 => self.float_facts().legacy_mul_tests(inst),
        };
        match tests {
            (true, true) => self.legacy_mul(a, b),
            (false, false) => self.s.m.bin(self.cur, super::Bin::Mul, a, b),
            (test_a, _) => {
                let c = self.cur;
                let m = self.s.m.bin(c, super::Bin::Mul, a, b);
                let z = self.zero_or_subnormal(if test_a { a } else { b });
                let zero = self.s.m.f32(0);
                self.s.m.select(c, z, zero, m)
            }
        }
    }

    /// [`Lower::legacy_fmad`] for `inst` (`v_mad_legacy_f32`, `v_mac_legacy_f32`): with
    /// `VICTORY_FLOAT_LEAN=2`, without the flushes and zero tests the module drops.
    pub(super) fn legacy_fmad_at(&mut self, inst: &Inst, a: V, b: V, acc: V) -> V {
        if !matches!(mode(), Mode::Exact2 | Mode::Exact3) {
            return self.legacy_fmad(a, b, acc);
        }
        let plan = self.float_facts().legacy_fmad_plan(inst);
        let one_test = plan.test == [true; 2] && self.min_zero_test_applies(a, b);
        let za = (plan.test[0] && !one_test).then(|| self.zero_or_subnormal(a));
        let zb = (plan.test[1] && !one_test).then(|| self.zero_or_subnormal(b));
        let acc = if plan.flush_acc { self.ftz(acc) } else { acc };
        let c = self.cur;
        let fused = self.fmad(a, b, acc);
        let z = match (za, zb) {
            _ if one_test => self.min_zero_test(a, b),
            (None, None) => return fused,
            (Some(z), None) | (None, Some(z)) => z,
            (Some(x), Some(y)) => self.s.m.bin(c, super::Bin::Or, x, y),
        };
        let sum = self.legacy_zero_product_sum(acc);
        self.s.m.select(c, z, sum, fused)
    }
}

/// Whether [`Lower::zero_or_subnormal`] is an ordered float compare (Wave 7 W7-FP:
/// `VICTORY_SHADER_FP_ZERO_TEST=1`, also unset or empty, the default since Wave 8; any other
/// value, `0` say: the exponent bit test). Read once. Part of the translation: `victory-gpu`'s
/// shader cache hashes the switch (`TRANSLATION_SWITCHES`, unset and empty as `1`).
pub(in crate::emit) fn fp_zero_test() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FP_ZERO_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_fp_zero_test(std::env::var("VICTORY_SHADER_FP_ZERO_TEST").ok().as_deref())
    })
}

/// `VICTORY_SHADER_FP_ZERO_TEST`'s value ([`fp_zero_test`]): on unset, empty or `1`. Pure, for
/// testing.
pub(in crate::emit) fn parse_fp_zero_test(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), None | Some("" | "1"))
}

#[cfg(test)]
thread_local! {
    pub(super) static TEST_FP_ZERO_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

impl Lower<'_> {
    /// Whether `x` (an f32) is a zero or a subnormal of either sign: its exponent bits are all
    /// clear. Used by the legacy multiply, multiply-add and flush, whose arms keep `x` itself
    /// (sign and bits). By default a bit test (`bitcast`, `and 0x7f800000`, `icmp eq 0`).
    ///
    /// With [`fp_zero_test`], a value that is not a literal is tested as `fcmp olt |x|,
    /// 0x00800000` (`FAbs`, the smallest normal): the same truth for all 2^32 inputs (Z3, both
    /// with subnormals kept and flushed to the zero of their sign, which is under the bound
    /// too; ±0 and subnormals give true, ±min normal, infinities and every NaN false). It
    /// needs the compare ordered: `<=` fails at 0x00800000, unordered at 0x7f880000, no `abs`
    /// at 0xc0800000. NaN reaches it only through an ordered compare, which a host compiling
    /// with no-NaN fast math could fold differently (`is_nan_f32` tests bits for that
    /// reason): a picture check of the switch must cover NaN inputs. A literal keeps the bit
    /// test, which the clean-up folds to a constant as before.
    pub(super) fn zero_or_subnormal(&mut self, x: V) -> V {
        let c = self.cur;
        // `fsrc` wraps guest literals in `bitcast i32 -> f32`, so unwrap a bitcast of a constant
        // before deciding whether `x` is a literal.
        if fp_zero_test() && !self.s.m.is_const_or_bitcast(x) {
            let magnitude = self.unary(6, x); // FAbs
            let min_normal = self.s.m.f32(0x0080_0000);
            return self.s.m.cmp(c, super::pred::OLT, magnitude, min_normal);
        }
        let bits = self.as_int(x);
        let exp = self.s.m.i32(0x7F80_0000);
        let izero = self.s.m.i32(0);
        let e = self.s.m.bin(c, super::Bin::And, bits, exp);
        self.s.m.cmp(c, super::pred::EQ, e, izero)
    }

    /// Whether `a` or `b` (f32s) is a zero or a subnormal: the two zero tests of a legacy
    /// multiply or multiply-add. By default [`Self::zero_or_subnormal`] of each and an `or`;
    /// with [`legacy_mul_opt`] and neither a literal, one compare ([`Self::min_zero_test`]).
    pub(super) fn either_zero_or_subnormal(&mut self, a: V, b: V) -> V {
        let one_test = self.min_zero_test_applies(a, b);
        self.either_zero_or_subnormal_as(one_test, a, b)
    }

    /// [`Self::either_zero_or_subnormal`] with [`Self::min_zero_test_applies`] given: decided
    /// on the factors before [`Lower::ftz`] wraps a literal in a select.
    pub(super) fn either_zero_or_subnormal_as(&mut self, one_test: bool, a: V, b: V) -> V {
        if one_test {
            return self.min_zero_test(a, b);
        }
        let az = self.zero_or_subnormal(a);
        let bz = self.zero_or_subnormal(b);
        self.s.m.bin(self.cur, super::Bin::Or, az, bz)
    }

    /// Whether [`Self::either_zero_or_subnormal`] of `a` and `b` takes [`Self::min_zero_test`]:
    /// with [`legacy_mul_opt`] on and neither a literal (a literal keeps its test, which the
    /// clean-up folds to a constant).
    pub(super) fn min_zero_test_applies(&self, a: V, b: V) -> bool {
        legacy_mul_opt() && !self.s.m.is_const_or_bitcast(a) && !self.s.m.is_const_or_bitcast(b)
    }

    /// W11-10: `fcmp olt FMin(FAbs a, FAbs b), 0x00800000`, the same truth as
    /// `zero_or_subnormal(a) | zero_or_subnormal(b)` for all 2^64 pairs. Both NaN: FMin is a
    /// NaN and the ordered compare false, as both tests. One NaN: DXIL FMin is IEEE minNum
    /// and gives the other magnitude, whose own test the NaN's (false) leaves alone. Neither:
    /// the least magnitude is under the smallest normal exactly when one is. A host that
    /// flushes subnormals in FMin's compare or result picks a value under the bound either
    /// way. The host assumptions are those every `v_min_f32` already makes
    /// ([`Lower::max_min`]: FMin of a NaN and a number is the number) and the ordered
    /// compare of [`Self::zero_or_subnormal`]. One compare instead of two and an `or`; the
    /// minimum runs on the float pipe.
    pub(super) fn min_zero_test(&mut self, a: V, b: V) -> V {
        let (a, b) = (self.unary(6, a), self.unary(6, b)); // FAbs
        let least = self.binary(36, a, b); // FMin
        let min_normal = self.s.m.f32(0x0080_0000);
        self.s.m.cmp(self.cur, super::pred::OLT, least, min_normal)
    }
}

/// Whether [`Lower::either_zero_or_subnormal`] is one compare of the least magnitude
/// (`VICTORY_SHADER_LEGACY_MUL_OPT=1`, W11-10; default off, [`crate::emit::legacy_mul_opt_for`]).
/// Read once. Part of the translation: `victory-gpu`'s shader cache hashes the switch.
pub(in crate::emit) fn legacy_mul_opt() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LEGACY_MUL_OPT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::emit::legacy_mul_opt_for(std::env::var("VICTORY_SHADER_LEGACY_MUL_OPT").ok().as_deref())
    })
}

#[cfg(test)]
thread_local! {
    pub(super) static TEST_LEGACY_MUL_OPT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the never-NaN lattice is on (`VICTORY_SHADER_NAN_LATTICE=1`, W12-18; default off,
/// [`crate::emit::nan_lattice_for`]): [`Num::NN`] kept where a range widens to the infinities
/// and made by `v_exp_f32`, `v_rcp_f32`, roundings, minimums, maximums and medians; the HDR
/// clamp's NaN test left out where no NaN reaches it ([`Lower::hdr_no_nan`]); a float compare
/// of one value with itself told by one NaN test or none (`compare.rs`). Off, no fact and no
/// lowering changes. Read once. Part of the translation: `victory-gpu`'s shader cache hashes it.
pub(in crate::emit) fn nan_lattice() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NAN_LATTICE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::emit::nan_lattice_for(std::env::var("VICTORY_SHADER_NAN_LATTICE").ok().as_deref()))
}

#[cfg(test)]
thread_local! {
    pub(in crate::emit) static TEST_NAN_LATTICE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// [`Num::NN`] with the lattice on ([`nan_lattice`]), else nothing: off, no fact changes.
fn nn() -> u8 {
    if nan_lattice() { Num::NN } else { 0 }
}

/// Whether NaN tests of sources proven never NaN may go: `VICTORY_SHADER_INT_OPT=1` or
/// [`nan_lattice`], not in a translation made again past the host's budget.
fn nan_tests_drop() -> bool {
    (crate::emit::shader_int_opt() || nan_lattice()) && !crate::budget::degraded()
}

#[cfg(test)]
#[path = "float_lean_tests.rs"]
mod tests;
