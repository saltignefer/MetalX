#!/usr/bin/env python3
"""W12-209: VICTORY_LOADER_INSERTQ_JUMP, the near-pool jump for SSE4a `insertq` / `extrq`
sites (crates/victory-loader/src/console_patch.rs, console_insn_decode.rs, near_code.rs).

When no function padding is in short-jump reach, an immediate-form site's own bytes become
`jmp rel32 tramp` and NOPs; the trampoline does the bit field with SSE2 and general-register
instructions and jumps back to `site + len`. The Python below mirrors the Rust byte for byte
(the prefix loop of `decode`, `rel32`, `jump_patch`, `trampoline_image`, `extrq_body`,
`insertq_body`, `Areas::take`'s reach, `Book`, `replace_with`, `padding_in`, `page_spans`,
`flips_through_rx`, `sse4a_route`, and the order of `console_insn::emulate`'s steps).

Proved:
  A ENCODING  every immediate form `decode` accepts (any run of up to 10 prefixes, Z3, and
              every run of up to 3 enumerated) is at least 6 bytes and exactly prefixes + 5,
              so `E9 rel32` and len-5 NOPs cover [ip, ip+len) and nothing past it. No
              encoding past 15 bytes is accepted.
  B REACH     `rel32` on any two 64-bit addresses lands on the target (no wrap). `jump_patch`
              gives bytes iff len >= 5 and both rel32 fit; then the jump out
              lands on the trampoline and the jump back on site+len (Z3, 64-bit addresses
              in user space). Any room `Areas` hands out (an area whose base `reaches` the
              site, room inside its AREA bytes) passes both checks.
  C SEMANTICS for every length and index (0..63; their upper bits change no byte), and every
              register pair: the trampoline body, run by a small x86-64 interpreter over Z3
              bit-vectors, leaves the destination equal to `decode::insertq` / `extrq` with
              the high quadword zeroed (the reference emulation; a Zen 5 does the same, see
              the native Rust test), and every other XMM register, rax/rcx/rdx, rsp and the
              status flags as they were. The immediates' upper bits are ignored like the CPU.
  D CONCURRENT 2 and 3 threads running one site while one of them patches it, byte by byte
              (explicit state, every interleaving). The #UD handler runs in preemptible
              steps as the Rust does: the book looked up (`site_state`), the site's bytes
              read one at a time, the book looked up again, then decode. No thread ever
              fetches a torn instruction or an unwritten trampoline, a breakpoint is always
              mapped back, no exception is lost (NoLostException: a site claimed between the
              first look and the decode runs again, it is never decoded as an `E9` or int3
              and handed to the title) and no torn read is emulated, every thread gets
              exactly one insertq effect, at most one patch starts, a refused site is never
              claimed again, and every state can still finish; also with any one write of
              the patch failing (nothing written, or written but unsettled), when the site
              must end as it was. Instruction fetch is taken as atomic per instruction:
              Rosetta translates a block from one snapshot of its bytes, and on x86 the int3
              bracket is the cross-modifying-code protocol.
  D WRITE     `replace_with` under every pattern of write failures (up to six writes): every
              byte state is old, int3-headed or new, the outcome names what is left, an `E9`
              never stands over a tail that is not the new one, one failure never strands,
              and the tail is never rewritten while an `E9` whose flush failed may still run
              (the rollback's `int3` unsettled too: stranded, the tail left as it is).
  E PARITY    lever off: the jump is never tried and every outcome is the old one; lever
              on: padding first, so a site padding can take is patched as before. A title
              page is never taken through RX, and with the lever off no page is.
  F PADDING   one to eight int3 of padding right before a site, a second patcher taking
              padding at every point of the first one's writes: no slot taken overlaps the
              site (its int3 after four padding bytes reads as a run of five).
  F PAGES     a write near a page boundary is split into one piece per page, in order,
              covering it exactly.

Each mutant must break one of them:
  len4_register_form    routes a register form (4-5 bytes) to the 5-byte jump
  decode_len_short      takes the length as prefixes + 4 (an immediate left behind)
  reach_no_area_slack   Areas reach without an area's length of slack
  out_from_site         the jump out measured from site, not site+5
  back_to_site          the jump back to site, not site+len
  rel32_u32_check       a displacement fits if it is below 2^32
  rel32_strict_min      i32::MIN refused (incomplete)
  no_pushfq             no pushfq/popfq around the body
  len0_is_zero          field length 0 taken as 0 bits, not 64
  idx_unmasked          insertq's index used unmasked for the mask
  keep_high             the high quadword kept (pinsrq), not zeroed
  pop_order             pop rcx and rdx swapped
  extrq_sar             extrq shifts arithmetically
  no_int3_first         the site written front to back
  first_byte_second     int3, then the first byte, then the rest
  no_claim              every trapping thread patches
  bp_unmapped           a breakpoint just past a site is not run again
  bp_resume_mid         a breakpoint resumes at site+1
  emulate_and_retry     a trap at a claimed site is emulated and run again
  site_before_tramp     the site jumps before the trampoline is written
  split_refusal         a refusal leaves the site, then marks it, under two locks
  jump_ignores_lever    the jump is tried with the lever off
  jump_before_padding   the jump is tried before the padding
  no_post_decode_recheck   the book is not looked up again after the bytes are read
  recheck_only_undecodable the book is looked up again only when the bytes decode as nothing
  tail_fail_writes_e9   the E9 is written though the tail was not
  no_undo               a failed write is left as it is
  rollback_ignores_flush the tail is rewritten after the rollback's int3 failed to flush
  refuse_before_restore the site is refused before its old bytes are back
  pad_ignores_sites     a padding slot is checked against other slots only
  claim_after_int3      the site's span is recorded after its int3 is written
  one_protect_span      one protection change for a write across two pages
  flip_title_rwx        an RWX title page is taken through RX
  overlong_accepted     an encoding past 15 bytes is accepted
  rel32_i64_wrap        rel32 subtracts in 64 bits and reads the result as i64

Run: PYTHONDONTWRITEBYTECODE=1 ~/formal-venv/bin/python -I scripts/formal/insertq_jump_pool/check.py
"""
import itertools
import sys

from z3 import (
    And, BitVec, BitVecVal, BoolVal, Extract, If, Implies, LShR, Not, Or, SignExt, Solver,
    ULE, ULT, ZeroExt, sat, simplify, unsat,
)

MUTANTS = [
    "len4_register_form", "decode_len_short", "reach_no_area_slack", "out_from_site",
    "back_to_site", "rel32_u32_check", "rel32_strict_min", "no_pushfq", "len0_is_zero",
    "idx_unmasked", "keep_high", "pop_order", "extrq_sar", "no_int3_first",
    "first_byte_second", "no_claim", "bp_unmapped", "bp_resume_mid", "emulate_and_retry",
    "site_before_tramp", "split_refusal", "jump_ignores_lever", "jump_before_padding",
    "no_post_decode_recheck", "recheck_only_undecodable", "tail_fail_writes_e9", "no_undo",
    "rollback_ignores_flush",
    "refuse_before_restore", "pad_ignores_sites", "claim_after_int3", "one_protect_span",
    "flip_title_rwx", "overlong_accepted", "rel32_i64_wrap",
]

M64 = (1 << 64) - 1
AREA = 1 << 20

# ======================================================================================
# A: encodings
# ======================================================================================

LEGACY = [0x66, 0xF2, 0xF3, 0x2E, 0x3E, 0x26, 0x36, 0x64, 0x65, 0x67]
REX = list(range(0x40, 0x50))


def decode_sse4a(code, mutant=None):
    """The prefix loop and SSE4a arm of `decode`: (kind, len) or None. kind 'imm' / 'reg'."""
    i, p66, rep, rex = 0, False, 0, 0
    while i < len(code):
        b = code[i]
        if b == 0x66:
            p66 = True
        elif b in (0xF2, 0xF3):
            rep = b
        elif b in (0x2E, 0x3E, 0x26, 0x36, 0x64, 0x65, 0x67):
            pass
        elif 0x40 <= b <= 0x4F:
            rex = b
            i += 1
            continue
        else:
            break
        rex = 0
        i += 1
    if i + 2 >= len(code) or code[i] != 0x0F or code[i + 1] not in (0x78, 0x79):
        return None
    m = code[i + 2]
    if not (rep == 0xF2 or (rep == 0 and p66)) or m >> 6 != 3:
        return None
    if code[i + 1] == 0x78:
        if rep != 0xF2 and (m >> 3) & 7 != 0:
            return None
        if i + 4 >= len(code):
            return None
        length = i + (4 if mutant == "decode_len_short" else 5)
    else:
        length = i + 3
    if length > 15 and mutant != "overlong_accepted":
        return None  # the CPU's 15-byte limit
    return ("imm" if code[i + 1] == 0x78 else "reg", length)


def cpu_len(code):
    """The CPU's length of an accepted SSE4a form: its prefixes, 0F, the opcode, ModRM and,
    for 0x78, two immediates."""
    i = 0
    while code[i] != 0x0F:
        i += 1
    return i + (5 if code[i + 1] == 0x78 else 3)


def routed_to_jump(kind, mutant=None):
    return kind == "imm" or (mutant == "len4_register_form" and kind == "reg")


def patch_span(length):
    """The bytes the jump route writes at the site: jmp rel32 then NOPs, `length` in all."""
    return [0xE9, 0, 0, 0, 0] + [0x90] * (length - 5)


def check_encoding(mutant=None):
    """Every accepted form routed to the jump: decoded length = the CPU's, >= 6, and the
    written span is exactly it. Enumerates up to 3 prefixes."""
    tails = [[0x0F, op, m, 0x10, 0x08] for op in (0x78, 0x79) for m in (0xC0, 0xC1, 0xC8, 0xFF)]
    for n in range(0, 4):
        for pre in itertools.product(LEGACY + REX, repeat=n):
            for tail in tails:
                code = list(pre) + tail + [0x90]
                d = decode_sse4a(code, mutant)
                if d is None:
                    continue
                kind, length = d
                if not routed_to_jump(kind, mutant):
                    continue
                if length != cpu_len(code) or length < 6 or len(patch_span(length)) != cpu_len(code):
                    return f"{bytes(code).hex()} decoded {length}, CPU {cpu_len(code)}"
    # past 15 bytes the CPU raises #UD on any form: none is accepted
    for n in range(1, 14):
        for tail in tails:
            code = [0x66] * (n - 1) + [0xF2] + tail + [0x90]
            d = decode_sse4a(code, mutant)
            if d is not None and d[1] > 15:
                return f"{n} prefixes: accepted {d[1]} bytes"
            if d is None and cpu_len(code) <= 15 and tail[2] >> 6 == 3:
                return f"{n} prefixes: refused {cpu_len(code)} bytes"
    return None


def check_encoding_z3(mutant=None):
    """The same over any run of up to 10 prefixes (x86's 15-byte limit), symbolically: an
    accepted immediate form consumed at least one 66 or F2 byte, so len = i + 5 >= 6."""
    P = 10
    b = [BitVec(f"b{k}", 8) for k in range(P + 5)]
    s = Solver()
    # an unrolled prefix loop: n prefix bytes, then 0F
    n = BitVec("n", 8)
    s.add(ULE(n, P))
    any_66_or_f2 = BoolVal(False)
    rep_last = BitVecVal(0, 8)
    for k in range(P):
        inrun = ULT(BitVecVal(k, 8), n)
        is_prefix = Or([b[k] == v for v in LEGACY + REX])
        s.add(Implies(inrun, is_prefix))
        rep_last = If(And(inrun, Or(b[k] == 0xF2, b[k] == 0xF3)), b[k], rep_last)
        any_66_or_f2 = Or(any_66_or_f2, And(inrun, Or(b[k] == 0x66, b[k] == 0xF2)))
    p66 = Or([And(ULT(BitVecVal(k, 8), n), b[k] == 0x66) for k in range(P)])
    accepted = Or(rep_last == 0xF2, And(rep_last == 0, p66))
    length = n + (4 if mutant == "decode_len_short" else 5)
    cpu = n + 5
    s.add(accepted, Or(length != cpu, ULT(length, 6)))
    return None if s.check() == unsat else f"counterexample {s.model()}"


# ======================================================================================
# B: rel32 reach
# ======================================================================================

USER_TOP = 1 << 47


def rel32_fits(d, mutant=None):
    if mutant == "rel32_u32_check":
        return And(d >= -(1 << 32), d < (1 << 32))
    lo = -(1 << 31) + (1 if mutant == "rel32_strict_min" else 0)
    return And(d >= lo, d <= (1 << 31) - 1)


def jump_patch(site, length, tramp, blen, mutant=None):
    """(ok, out displacement, back displacement) as `jump_patch` computes them, on 66-bit
    integers (no wrap: user-space addresses)."""
    out_from = site + (0 if mutant == "out_from_site" else 5)
    back_to = site if mutant == "back_to_site" else site + length
    out = tramp - out_from
    back = back_to - (tramp + blen + 5)
    ok = And(length >= 5, rel32_fits(out, mutant), rel32_fits(back, mutant))
    return ok, out, back


def rel32_full(from_end, to, mutant=None):
    """`rel32` on full-width addresses: the true distance (i128), or with `rel32_i64_wrap`
    a 64-bit subtraction read as i64. Returns the displacement or None."""
    if mutant == "rel32_i64_wrap":
        d = (to - from_end) & M64
        d = d - (1 << 64) if d >> 63 else d
    else:
        d = to - from_end
    return d if -(1 << 31) <= d <= (1 << 31) - 1 else None


def check_rel32_full_width(mutant=None):
    """Any two 64-bit addresses (Z3 over 66-bit integers): a displacement given lands on
    the target with no wrap, and the target-minus-origin one is given whenever it fits."""
    f, t = BitVec("from", 66), BitVec("to", 66)
    s = Solver()
    s.add(ULT(f, 1 << 64), ULT(t, 1 << 64))
    if mutant == "rel32_i64_wrap":
        d64 = Extract(63, 0, t - f)
        d = SignExt(2, d64)
    else:
        d = t - f
    fits = And(d >= -(1 << 31), d <= (1 << 31) - 1)
    s.add(fits, f + d != t)
    if s.check() == sat:
        m = s.model()
        return f"lands elsewhere: from {m[f]} to {m[t]}"
    for fe, to in ((M64, 0), (0, M64), (M64 - 5, M64), (M64, M64 - (1 << 31))):
        d = rel32_full(fe, to, mutant)
        true = to - fe
        want = true if -(1 << 31) <= true <= (1 << 31) - 1 else None
        if d != want:
            return f"rel32({fe:#x}, {to:#x}) = {d}, true {want}"
    return None


def check_reach(mutant=None):
    e = check_rel32_full_width(mutant)
    if e:
        return e
    W = 72
    site, tramp, length, blen = (BitVec(x, W) for x in ("site", "tramp", "len", "blen"))
    s = Solver()
    s.add(ULT(site, USER_TOP), ULT(tramp, USER_TOP), ULE(6, length), ULE(length, 15), ULE(blen, 200))
    ok, out, back = jump_patch(site, length, tramp, blen, mutant)
    def fits(d):
        return And(d >= -(1 << 31), d <= (1 << 31) - 1)  # signed compare on BitVec

    def land(from_end, d):
        field = SignExt(W - 32, Extract(31, 0, d))
        return Extract(63, 0, from_end + field)

    # soundness: patched → the CPU lands where it should
    bad_out = And(ok, land(site + 5, out) != Extract(63, 0, tramp))
    bad_back = And(ok, land(tramp + blen + 5, back) != Extract(63, 0, site + length))
    s1 = Solver()
    s1.add(s.assertions())
    s1.add(Or(bad_out, bad_back))
    if s1.check() == sat:
        return f"lands elsewhere: {s1.model()}"
    # completeness: both true displacements fit → patched
    true_out, true_back = tramp - (site + 5), site + length - (tramp + blen + 5)
    s2 = Solver()
    s2.add(s.assertions())
    s2.add(fits(true_out), fits(true_back), Not(ok))
    if s2.check() == sat:
        return f"refused in reach: {s2.model()}"
    # the pool: room inside an area whose base reaches the site is always in reach
    base = BitVec("base", W)
    reach = (1 << 31) - (0 if mutant == "reach_no_area_slack" else AREA)
    s3 = Solver()
    s3.add(s.assertions())
    diff = If(base >= site, base - site, site - base)
    s3.add(ULT(base, USER_TOP), ULT(diff, reach))
    s3.add(ULE(base, tramp), ULE(tramp + blen + 5, base + AREA), ULE(blen + 5, AREA))
    true_ok = And(fits(true_out), fits(true_back))
    s3.add(Not(true_ok))
    if s3.check() == sat:
        return f"pool room out of reach: {s3.model()}"
    return None


# ======================================================================================
# C: trampoline semantics
# ======================================================================================


def modrm_reg(reg, rm):
    return 0xC0 | ((reg & 7) << 3) | (rm & 7)


def movq_gpr_from_xmm(gpr, xmm):
    return [0x66, 0x48 | ((xmm & 8) >> 1) | (gpr & 8), 0x0F, 0x7E, modrm_reg(xmm, gpr)]


def movq_xmm_from_gpr(xmm, gpr, mutant=None):
    if mutant == "keep_high":
        # pinsrq xmm, r64, 0: the low quadword only
        return [0x66, 0x48 | ((xmm & 8) >> 1) | (gpr & 8), 0x0F, 0x3A, 0x22, modrm_reg(xmm, gpr), 0]
    return [0x66, 0x48 | ((xmm & 8) >> 1) | (gpr & 8), 0x0F, 0x6E, modrm_reg(xmm, gpr)]


def movabs(gpr, imm):
    return [0x48 | (gpr >> 3), 0xB8 + (gpr & 7)] + list(imm.to_bytes(8, "little"))


def field_ones(length, mutant=None):
    n = length & 63
    if n == 0:
        return 0 if mutant == "len0_is_zero" else M64
    return (1 << n) - 1


def wrap(body, mutant, scratch):
    """pushfq; push scratch...; body; pop scratch (reversed); popfq."""
    pushes = [0x50 + r for r in scratch]
    pops = [0x58 + r for r in reversed(scratch)]
    if mutant == "pop_order" and len(pops) == 3:
        pops = [pops[1], pops[0], pops[2]]
    if mutant == "no_pushfq":
        return pushes + body + pops
    return [0x9C] + pushes + body + pops + [0x9D]


def extrq_body(dst, length, idx, mutant=None):
    idx &= 63
    ones = field_ones(length, mutant)
    t = movq_gpr_from_xmm(0, dst)
    if idx > 0:
        t += [0x48, 0xC1, 0xF8 if mutant == "extrq_sar" else 0xE8, idx]
    if ones != M64:
        t += movabs(1, ones) + [0x48, 0x21, 0xC8]
    t += movq_xmm_from_gpr(dst, 0, mutant)
    return wrap(t, mutant, [0, 1])


def insertq_body(dst, src, length, idx, mutant=None):
    if mutant != "idx_unmasked":
        idx &= 63
    ones = field_ones(length, mutant)
    mask = (ones << idx) & M64 if idx < 64 else 0
    t = movq_gpr_from_xmm(0, dst) + movq_gpr_from_xmm(2, src)
    t += movabs(1, ~mask & M64) + [0x48, 0x21, 0xC8]
    t += movabs(1, ones) + [0x48, 0x21, 0xCA]
    if idx > 0:
        t += [0x48, 0xC1, 0xE2, idx & 0xFF]
    t += movabs(1, mask) + [0x48, 0x21, 0xCA]
    t += [0x48, 0x09, 0xD0]
    t += movq_xmm_from_gpr(dst, 0, mutant)
    return wrap(t, mutant, [0, 1, 2])


class Unknown(Exception):
    pass


def run(code, xmm, gpr, flags, fresh):
    """Interprets the bytes the encoders emit. xmm: 16 128-bit terms, gpr: 16 64-bit terms;
    an ALU instruction leaves the flags unknown (`fresh`). Returns (xmm, gpr, flags, rsp
    offset)."""
    xmm, gpr = list(xmm), list(gpr)
    stack, sp, i = {}, 0, 0
    while i < len(code):
        b = code[i]
        if b == 0x9C:
            sp -= 8
            stack[sp] = flags
            i += 1
            continue
        if b == 0x9D:
            flags = stack.pop(sp)
            sp += 8
            i += 1
            continue
        if 0x50 <= b <= 0x57:
            sp -= 8
            stack[sp] = gpr[b - 0x50]
            i += 1
            continue
        if 0x58 <= b <= 0x5F:
            gpr[b - 0x58] = stack.pop(sp)
            sp += 8
            i += 1
            continue
        p66 = b == 0x66
        if p66:
            i += 1
            b = code[i]
        rex = 0
        if 0x40 <= b <= 0x4F:
            rex = b
            i += 1
            b = code[i]
        w, r, x_, bb = rex >> 3 & 1, rex >> 2 & 1, rex >> 1 & 1, rex & 1
        if p66 and b == 0x0F and w:
            op = code[i + 1]
            if op in (0x7E, 0x6E):
                m = code[i + 2]
                reg, rm = (m >> 3 & 7) | r << 3, (m & 7) | bb << 3
                if op == 0x7E:
                    gpr[rm] = Extract(63, 0, xmm[reg])
                else:
                    xmm[reg] = ZeroExt(64, gpr[rm])
                i += 3
                continue
            if op == 0x3A and code[i + 2] == 0x22:
                m = code[i + 3]
                reg, rm = (m >> 3 & 7) | r << 3, (m & 7) | bb << 3
                xmm[reg] = ZeroExt(64, gpr[rm]) | (LShR(xmm[reg], 64) << 64)
                i += 5
                continue
            raise Unknown(bytes(code[i - 2:i + 4]).hex())
        if p66:
            raise Unknown(bytes(code[i - 1:i + 3]).hex())
        if w and 0xB8 <= b <= 0xBF:
            gpr[(b - 0xB8) | bb << 3] = BitVecVal(int.from_bytes(bytes(code[i + 1:i + 9]), "little"), 64)
            i += 9
            continue
        if w and b == 0xC1:
            m, n = code[i + 1], code[i + 2] & 63
            rm, ext = (m & 7) | bb << 3, m >> 3 & 7
            if ext == 5:
                gpr[rm] = LShR(gpr[rm], n)
            elif ext == 4:
                gpr[rm] = gpr[rm] << n
            elif ext == 7:
                gpr[rm] = gpr[rm] >> n
            else:
                raise Unknown("C1 /%d" % ext)
            flags = fresh()
            i += 3
            continue
        if w and b in (0x21, 0x09):
            m = code[i + 1]
            reg, rm = (m >> 3 & 7) | r << 3, (m & 7) | bb << 3
            gpr[rm] = gpr[rm] & gpr[reg] if b == 0x21 else gpr[rm] | gpr[reg]
            flags = fresh()
            i += 2
            continue
        raise Unknown(bytes(code[i:i + 4]).hex())
    return xmm, gpr, flags, sp


def ref_extrq(v, length, idx):
    n, idx = (length & 63) or 64, idx & 63
    field = LShR(v, idx)
    return field if n >= 64 else field & BitVecVal((1 << n) - 1, 64)


def ref_insertq(dst, src, length, idx):
    n, idx = (length & 63) or 64, idx & 63
    ones = M64 if n >= 64 else (1 << n) - 1
    mask = (ones << idx) & M64
    return (dst & BitVecVal(~mask & M64, 64)) | ((src & BitVecVal(ones, 64)) << idx) & BitVecVal(mask, 64)


class Sem:
    def __init__(self):
        self.xmm = [BitVec(f"x{k}", 128) for k in range(16)]
        self.gpr = [BitVec(f"g{k}", 64) for k in range(16)]
        self.flags = BitVec("fl", 64)
        self.n = 0

    def fresh(self):
        self.n += 1
        return BitVec(f"h{self.n}", 64)

    def prove(self, body, dst, want_low):
        try:
            x, g, f, sp = run(body, self.xmm, self.gpr, self.flags, self.fresh)
        except (Unknown, KeyError, IndexError) as e:
            return f"bad code {e}"
        if sp != 0:
            return "rsp moved"
        want = [ZeroExt(64, want_low) if k == dst else self.xmm[k] for k in range(16)]
        eqs = [x[k] == want[k] for k in range(16)] + [g[k] == self.gpr[k] for k in range(16)] + [f == self.flags]
        goal = simplify(And(eqs))
        if goal.eq(BoolVal(True)):
            return None
        s = Solver()
        s.add(Not(goal))
        return None if s.check() == unsat else "differs"


def check_semantics(mutant=None, quick=False):
    sem = Sem()
    x, lo = sem.xmm, lambda v: Extract(63, 0, v)
    # the immediates' upper bits change no byte of the body
    for length in range(256):
        for idx in ((0, 63, 64, 65, 127, 128, 200, 255) if quick else range(256)):
            if extrq_body(5, length, idx, mutant) != extrq_body(5, length & 63, idx & 63, mutant) \
                    or insertq_body(5, 9, length, idx, mutant) != insertq_body(5, 9, length & 63, idx & 63, mutant):
                return f"upper bits used: len {length:#x} idx {idx:#x}"
    for length in range(64):
        for idx in range(64):
            e = sem.prove(extrq_body(3, length, idx, mutant), 3, ref_extrq(lo(x[3]), length, idx))
            if e:
                return f"extrq len {length} idx {idx}: {e}"
            e = sem.prove(insertq_body(0, 1, length, idx, mutant), 0, ref_insertq(lo(x[0]), lo(x[1]), length, idx))
            if e:
                return f"insertq len {length} idx {idx}: {e}"
    for dst in range(16):
        e = sem.prove(extrq_body(dst, 13, 21, mutant), dst, ref_extrq(lo(x[dst]), 13, 21))
        if e:
            return f"extrq xmm{dst}: {e}"
        for src in range(16):
            e = sem.prove(insertq_body(dst, src, 13, 21, mutant), dst, ref_insertq(lo(x[dst]), lo(x[src]), 13, 21))
            if e:
                return f"insertq xmm{dst}, xmm{src}: {e}"
    return None


# ======================================================================================
# D: concurrent traps and the patch
# ======================================================================================

OLD = (0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x08)
NEW = (0xE9, 0x11, 0x22, 0x33, 0x00, 0x90)
L = len(OLD)


def replace_writes(old, new, fail, mutant=None, log=None):
    """`replace_with` with a writer that fails as `fail(k)` says for its k-th write (None,
    'unwritten': nothing written, 'unsettled': written, then an error). Returns (the bytes
    written in order as (offset, value), the outcome 'new' / 'old' / 'stranded', the index
    in the writes where the first failure was seen or None). `log` gets every write tried
    as (offset, bytes, failure)."""
    out, k, first = [], [0], [None]

    def write(at, bs):
        f = fail(k[0])
        k[0] += 1
        if log is not None:
            log.append((at, list(bs), f))
        if f != "unwritten":
            out.extend((at + i, b) for i, b in enumerate(bs))
        if f is not None and first[0] is None:
            first[0] = len(out)
        return f

    def undo_head():
        return "stranded" if write(0, old[:1]) == "unwritten" else "old"

    def undo_tail():
        if len(old) > 1 and write(1, old[1:]) == "unwritten":
            return "stranded" if write(0, new[:1]) == "unwritten" else "new"
        return undo_head()

    def run():
        r = write(0, [0xCC])
        if r is not None and mutant == "no_undo":
            return "old"
        if r == "unwritten":
            return "old"
        if r == "unsettled":
            return undo_head()
        r = write(1, list(new[1:]))
        if r is not None and mutant == "no_undo":
            return "old"
        if r == "unwritten":
            if mutant == "tail_fail_writes_e9":
                write(0, new[:1])
                return "new"
            return undo_head()
        if r == "unsettled":
            return undo_tail()
        r = write(0, new[:1])
        if r is None:
            return "new"
        if mutant == "no_undo":
            return "old"
        if r == "unwritten":
            return undo_tail()
        r = write(0, [0xCC])
        if r == "unwritten":
            return "new"
        if r == "unsettled" and mutant != "rollback_ignores_flush":
            return "stranded"  # the E9 may still run: the tail stays new
        return undo_tail()

    outcome = run()
    return out, outcome, first[0]


def patch_steps(mutant=None, failure=None):
    """The steps of one patch: ('tramp',), the site's byte writes ('w', k, v) a byte at a
    time (write_volatile), then ('end', outcome): the book takes the outcome (refused with
    its bytes back, or stranded). `failure`: None, 'pool' (nothing written), or (k, kind):
    the k-th write fails that way."""
    if failure == "pool":
        return [("end", "old")]
    if mutant == "no_int3_first":
        writes, outcome, first = [(k, NEW[k]) for k in range(L)], "new", None
    elif mutant == "first_byte_second":
        writes, outcome, first = [(0, 0xCC), (0, NEW[0])] + [(k, NEW[k]) for k in range(1, L)], "new", None
    else:
        fail = (lambda k: None) if failure is None else (lambda k: failure[1] if k == failure[0] else None)
        writes, outcome, first = replace_writes(OLD, NEW, fail, mutant)
    steps = [("w", k, v) for k, v in writes]
    end = ("end", outcome)
    if mutant == "refuse_before_restore" and first is not None:
        steps = steps[:first] + [end] + steps[first:]
    else:
        steps = steps + [end]
    tramp = [("tramp",)]
    return steps + tramp if mutant == "site_before_tramp" else tramp + steps


def check_concurrent(threads, mutant=None, failure=None):
    """Explicit-state search over every interleaving. A thread: fetch → (old: #UD; int3:
    breakpoint; new: done via the trampoline). The #UD handler, as `crash::handler` and
    `console_insn::emulate` run it, in preemptible steps: look up the book (claimed → run
    the site again; else keep what it said), read the site's bytes one at a time, look up
    the book again (changed → run it again), then decode (old → emulate, `claim`, patch;
    anything else → return 0, the exception goes on to the title: lost). The patcher's
    writes come from `replace_writes`. Book: free / claimed / refused (old bytes back) /
    stranded."""
    steps = patch_steps(mutant, failure)
    # state: (mem, tramp, book, pcs, effects, patches)
    start = (OLD, False, "free", (("fetch",),) * threads, (0,) * threads, 0)
    seen, todo, edges = {start}, [start], {}

    def violation(msg, st):
        return f"{msg} in {st}"

    while todo:
        st = todo.pop()
        mem, tramp, book, pcs, eff, patches = st
        succ = []
        for t, pc in enumerate(pcs):
            def go(npc, **ch):
                v = dict(mem=mem, tramp=tramp, book=book, eff=eff, patches=patches)
                v.update(ch)
                p = list(pcs)
                p[t] = npc
                succ.append((v["mem"], v["tramp"], v["book"], tuple(p), v["eff"], v["patches"]))

            def bump(e, k, n=1):
                e = list(e)
                e[k] += n
                return tuple(e)

            kind = pc[0]
            if kind == "fetch":
                if mem[0] == 0xCC:
                    go(("bp",))
                elif mem == OLD:
                    go(("ud",))
                elif mem == NEW:
                    if not tramp:
                        return violation("ran an unwritten trampoline", st)
                    go(("done",), eff=bump(eff, t))
                else:
                    return violation("fetched a torn instruction " + bytes(mem).hex(), st)
            elif kind == "bp":
                # `retry_at(rip, true)`: the breakpoint's rip is site+1
                mapped = book == "claimed" or book == "refused"
                if mutant == "bp_unmapped" or not mapped:
                    return violation("an unhandled breakpoint", st)
                if mutant == "bp_resume_mid":
                    return violation("resumed at site+1, inside the instruction", st)
                go(("fetch",))
            elif kind == "ud":
                # `retry_at` / `site_state` before the bytes are read
                if book == "claimed" and mutant != "emulate_and_retry":
                    go(("fetch",))
                elif book == "claimed":
                    go(("fetch",), eff=bump(eff, t))  # emulated, then run again too
                else:
                    go(("read", book, ()))
            elif kind == "read":
                _, snap, got = pc
                if len(got) < L:
                    go(("read", snap, got + (mem[len(got)],)))
                else:
                    go(("check", snap, got))
            elif kind == "check":
                _, snap, got = pc
                decodable = got != NEW and got[0] != 0xCC  # old, or a torn mix that may decode
                if mutant == "no_post_decode_recheck":
                    recheck = False
                elif mutant == "recheck_only_undecodable":
                    recheck = not decodable
                else:
                    recheck = True
                if recheck and book != snap:
                    go(("fetch",))  # the site runs again
                elif got == OLD:
                    go(("claim",), eff=bump(eff, t))  # emulated; Rip += len after the patch
                elif decodable:
                    return violation("emulated torn bytes " + bytes(got).hex(), st)
                else:
                    return violation("lost exception: decoded " + bytes(got).hex() + " as nothing", st)
            elif kind == "claim":
                if book == "free" or (mutant == "no_claim" and book == "claimed"):
                    go(("patch", 0), book="claimed", patches=patches + 1)
                else:
                    go(("done",))
            elif kind == "refuse2":
                # split_refusal: the site left the set, then (a separate lock) marked refused
                go(("done",), book=pc[1])
            elif kind == "patch":
                k = pc[1]
                if k == len(steps):
                    go(("done",))
                    continue
                s = steps[k]
                if s[0] == "tramp":
                    go(("patch", k + 1), tramp=True)
                elif s[0] == "end":
                    if s[1] == "new":
                        go(("patch", k + 1))
                    elif mutant == "split_refusal":
                        to = "refused" if s[1] == "old" else "stranded"
                        go(("refuse2", to), book="free")
                    else:
                        go(("patch", k + 1), book="refused" if s[1] == "old" else "stranded")
                else:
                    m = list(mem)
                    m[s[1]] = s[2]
                    go(("patch", k + 1), mem=tuple(m))
        if patches > 1:
            return violation("patched twice" + (" (a refused site claimed again)" if failure else ""), st)
        if any(e > 1 for e in eff):
            return violation("an insertq took effect twice", st)
        if not succ:
            if any(pc[0] != "done" for pc in pcs):
                return violation("stuck", st)
            if any(e != 1 for e in eff):
                return violation("an insertq never took effect", st)
            if patches:
                want = {"claimed": NEW, "refused": OLD}.get(book)
                if want is None or mem != want:
                    return violation("left half patched", st)
        edges[st] = succ
        for n in succ:
            if n not in seen:
                seen.add(n)
                todo.append(n)
    # every state can still finish (no livelock: spinning on the int3 ends once the patcher
    # moves on)
    done = {st for st in seen if all(pc[0] == "done" for pc in st[3])}
    rev = {}
    for a, bs in edges.items():
        for b in bs:
            rev.setdefault(b, []).append(a)
    can, todo = set(done), list(done)
    while todo:
        b = todo.pop()
        for a in rev.get(b, []):
            if a not in can:
                can.add(a)
                todo.append(a)
    if can != seen:
        return f"{len(seen - can)} states cannot finish"
    return None


# a single failed write at every step of `replace_with`, nothing written or written but
# unsettled (the undo's own writes go through)
WRITE_FAILURES = [(k, kind) for k in range(3) for kind in ("unwritten", "unsettled")]


def check_concurrency(mutant=None):
    for threads, failures in ((2, [None, "pool"] + WRITE_FAILURES), (3, [None, "pool"])):
        for failure in failures:
            e = check_concurrent(threads, mutant, failure)
            if e:
                return f"{threads} threads, failure {failure}: {e}"
    return None


def check_write_failures(mutant=None):
    """`replace_writes` alone, every failure pattern (each write ok / unwritten / unsettled,
    up to six writes): each byte state on the way is old, int3-headed or new; the end is
    what the outcome says (stranded: int3 before the old or new tail); no `E9` ever stands
    over a tail that is not the new one; with only one failure the site is never stranded."""
    kinds = (None, "unwritten", "unsettled")
    for pattern in itertools.product(kinds, repeat=6):
        log = []
        writes, outcome, _ = replace_writes(OLD, NEW, lambda k: pattern[k], mutant, log)
        # an E9 written but not flushed may run until an int3 over it is flushed
        stale = False
        for at, bs, f in log:
            if at == 0 and f != "unwritten":
                stale = f is not None and bs[0] == NEW[0] or (stale and f is not None)
            elif at >= 1 and f != "unwritten" and stale:
                return f"{pattern}: tail rewritten while an unflushed E9 may run"
        mem = list(OLD)
        for at, v in writes:
            mem[at] = v
            t = tuple(mem)
            if not (t == OLD or t == NEW or mem[0] == 0xCC):
                return f"{pattern}: torn {bytes(t).hex()}"
        t = tuple(mem)
        want_ok = {"new": t == NEW, "old": t == OLD, "stranded": mem[0] == 0xCC and (t[1:] == OLD[1:] or t[1:] == NEW[1:])}[outcome]
        if not want_ok:
            return f"{pattern}: outcome {outcome} but {bytes(t).hex()}"
        if sum(f is not None for f in pattern) == 1 and outcome == "stranded":
            return f"{pattern}: one failure stranded the site"
    return None


# ======================================================================================
# F: padding next to an active site, and page-split writes
# ======================================================================================


def padding_in(w, lo, from_end, free):
    """`padding_in`: the last five bytes of the first run of >= 5 int3 that is padding and
    that `free` allows."""
    i = 0
    while i < len(w):
        if w[i] != 0xCC:
            i += 1
            continue
        s0 = i
        while i < len(w) and w[i] == 0xCC:
            i += 1
        run = i - s0
        after_ret = s0 >= 1 and w[s0 - 1] == 0xC3
        after_jmp = (s0 >= 5 and w[s0 - 5] == 0xE9) or (s0 >= 2 and w[s0 - 2] == 0xEB)
        if run >= 5 and (after_ret or after_jmp or run >= 9) and s0 > 0 and i < len(w):
            at = lo + i - 5
            if -128 <= at - from_end <= 127 and free(at):
                return at
    return None


def check_padding(mutant=None):
    """A patcher A on a site with `pre` int3 of padding right before it (after a ret), and
    a patcher B that takes padding in the same window under the book's lock, at every point
    of A's steps: B never takes a slot overlapping A's site, whatever A's writes have made
    of its first byte. A records the span (`claim`) before any byte changes."""
    lo = 0x100
    for pre in range(1, 9):
        site = lo + 1 + pre
        w0 = [0x90] * 64
        w0[0] = 0xC3
        for k in range(pre):
            w0[1 + k] = 0xCC
        w0[1 + pre:1 + pre + L] = list(OLD)
        a_steps = [("claim",), ("w", 0, 0xCC)] + [("w", k, NEW[k]) for k in range(1, L)] + [("w", 0, NEW[0])]
        if mutant == "claim_after_int3":
            a_steps = [a_steps[1], a_steps[0]] + a_steps[2:]
        for b_at in range(len(a_steps) + 1):
            w = list(w0)
            sites, pads = [], []
            for k, step in enumerate(a_steps):
                if k == b_at:
                    break
                if step[0] == "claim":
                    sites.append((site, L))
                else:
                    w[site - lo + step[1]] = step[2]

            def free(at):
                if any(not (at + 5 <= a or at >= b) for a, b in pads):
                    return False
                if mutant == "pad_ignores_sites":
                    return True
                return all(at + 5 <= s or at >= s + n for s, n in sites)

            got = padding_in(w, lo, site + 2, free)
            if got is not None and not (got + 5 <= site or got >= site + L):
                return f"{pre} int3 before the site, B after {b_at} steps of A: slot {got:#x} over site {site:#x}"
    return None


PAGE = 0x1000


def page_spans(at, length, mutant=None):
    if mutant == "one_protect_span":
        return [(at, length)] if length else []
    end, p, out = at + length, at, []
    while p < end:
        nxt = min((p & ~(PAGE - 1)) + PAGE, end)
        out.append((p, nxt - p))
        p = nxt
    return out


def check_pages(mutant=None):
    """Every write of up to a page, anywhere near a page boundary: its pieces are in order,
    cover it exactly, and each lies on one page (so each page keeps its own protection)."""
    for at in range(3 * PAGE - 200, 3 * PAGE + 50):
        for length in (1, 2, 5, 6, 15, 64, 100, PAGE - 1, PAGE):
            sp = page_spans(at, length, mutant)
            if len(sp) > 2:
                return f"{at:#x}+{length}: {len(sp)} pages"
            q = at
            for p, n in sp:
                if p != q or n <= 0 or p // PAGE != (p + n - 1) // PAGE:
                    return f"{at:#x}+{length}: piece {p:#x}+{n}"
                q = p + n
            if q != at + length:
                return f"{at:#x}+{length}: covers to {q:#x}"
    return None


def flips_through_rx(pages, was_rwx, lever, mutant=None):
    if mutant == "flip_title_rwx":
        return was_rwx and (lever or pages == "pool")
    return pages == "pool" and was_rwx and lever


# ======================================================================================
# E: the lever
# ======================================================================================


def route(kind, lever, pad_ok, pool_ok, mutant=None):
    """`sse4a_route`: the outcome and whether the jump was tried."""
    if kind == "reg":
        return "reg", False
    if mutant == "jump_before_padding" and lever:
        if pool_ok:
            return "jump", True
        return ("pad" if pad_ok else "no_pool"), True
    if pad_ok:
        return "pad", False
    if lever or mutant == "jump_ignores_lever":
        return ("jump" if pool_ok else "no_pool"), True
    return "no_pool", False


def check_parity(mutant=None):
    # write(): a title page is never taken through RX (a title thread writing an RWX page
    # would fault), and with the lever off no page is (the protection steps of before)
    for pages, was_rwx, lever in itertools.product(("title", "pool"), (False, True), (False, True)):
        if flips_through_rx(pages, was_rwx, lever, mutant) and (pages == "title" or not lever):
            return f"flips a {pages} page through RX (was RWX {was_rwx}, lever {lever})"
    for kind, pad_ok, pool_ok in itertools.product(("imm", "reg"), (False, True), (False, True)):
        legacy = "reg" if kind == "reg" else ("pad" if pad_ok else "no_pool")
        off, tried = route(kind, False, pad_ok, pool_ok, mutant)
        if off != legacy or tried:
            return f"lever off differs: {kind} pad {pad_ok} pool {pool_ok}"
        on, _ = route(kind, True, pad_ok, pool_ok, mutant)
        if pad_ok and on != legacy:
            return f"lever on changes a padding site: {kind}"
    return None


# ======================================================================================

PROPS = {
    "A_ENCODING": lambda m: check_encoding(m) or check_encoding_z3(m),
    "B_REACH": check_reach,
    "C_SEMANTICS": check_semantics,
    "D_CONCURRENT": check_concurrency,
    "D_WRITE_FAILURE": check_write_failures,
    "E_PARITY": check_parity,
    "F_PADDING": check_padding,
    "F_PAGES": check_pages,
}

# the properties a mutant is aimed at (each is still checked against all of them, cheapest
# first, until one breaks)
AIMED = {
    "len4_register_form": "A_ENCODING", "decode_len_short": "A_ENCODING",
    "reach_no_area_slack": "B_REACH", "out_from_site": "B_REACH", "back_to_site": "B_REACH",
    "rel32_u32_check": "B_REACH", "rel32_strict_min": "B_REACH",
    "no_pushfq": "C_SEMANTICS", "len0_is_zero": "C_SEMANTICS", "idx_unmasked": "C_SEMANTICS",
    "keep_high": "C_SEMANTICS", "pop_order": "C_SEMANTICS", "extrq_sar": "C_SEMANTICS",
    "no_int3_first": "D_CONCURRENT", "first_byte_second": "D_CONCURRENT", "no_claim": "D_CONCURRENT",
    "bp_unmapped": "D_CONCURRENT", "bp_resume_mid": "D_CONCURRENT", "emulate_and_retry": "D_CONCURRENT",
    "site_before_tramp": "D_CONCURRENT", "split_refusal": "D_CONCURRENT",
    "jump_ignores_lever": "E_PARITY", "jump_before_padding": "E_PARITY",
    "no_post_decode_recheck": "D_CONCURRENT", "recheck_only_undecodable": "D_CONCURRENT",
    "tail_fail_writes_e9": "D_WRITE_FAILURE", "no_undo": "D_WRITE_FAILURE",
    "rollback_ignores_flush": "D_WRITE_FAILURE",
    "refuse_before_restore": "D_CONCURRENT", "pad_ignores_sites": "F_PADDING",
    "claim_after_int3": "F_PADDING", "one_protect_span": "F_PAGES", "flip_title_rwx": "E_PARITY",
    "overlong_accepted": "A_ENCODING", "rel32_i64_wrap": "B_REACH",
}


def main():
    ok = True
    for name, prop in PROPS.items():
        e = prop(None)
        print(f"{name}: {'proved' if e is None else 'FAILED: ' + e}")
        ok &= e is None
    killed = 0
    for mutant in MUTANTS:
        aimed = AIMED[mutant]
        order = [aimed] + [p for p in PROPS if p != aimed]
        by = None
        for p in order:
            e = check_semantics(mutant, quick=True) if p == "C_SEMANTICS" else PROPS[p](mutant)
            if e is not None:
                by = (p, e)
                break
        print(f"  mutant {mutant}: " + (f"killed by {by[0]} ({by[1][:90]})" if by else "SURVIVED"))
        killed += by is not None
    print(f"mutants killed: {killed}/{len(MUTANTS)}")
    ok &= killed == len(MUTANTS) and len(MUTANTS) >= 10
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
